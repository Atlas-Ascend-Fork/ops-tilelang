# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""WeightQuantBatchMatmul TileLang Ascend950 implementation.

y = x @ ANTIQUANT(weight) + bias, ANTIQUANT(w) = (w + offset) * scale.

Single MixedKernel (AIC + AIV pair per block). Each AIV dequantizes half of
every inner_dim-subtile ((int8 -> T) + off) * s in the T domain, matching the golden's
rounding, and stores it into its own zero-origin L1 buffer (nd2nz); the AIC
runs two half-inner_dim GEMM chains per inner_dim tile with zero-origin L0A/L0B buffers and
fp32 L0C accumulation.  The epilogue adds bias in fp32 and casts to x.dtype.
All casts and arithmetic live inside the kernel; the host wrapper only
validates shapes, picks tiles and launches.

With offsets, each core stages scale and offset vectors once for all its tiles.
Without offsets, each K iteration loads the scale vector directly. A 32-column
tile repeats each vector twice so one SIMD operation covers two adjacent rows.

Device-verified structural constraints (see operators/weight_quant_batch_matmul):
- UB->L1 copies and L1->L0B transposed loads require zero-origin regions, so
  each inner_dim-half owns separate L1/L0 buffers instead of slicing one buffer.
- 16-bit SIMD loads use the UNPK_B16 distribution; int8 loads use UNPK4_B8.
- Cube-side statements must stay outside `if sid == ...` AIV guards.
- 16-bit SIMD vadd/vmul on unpacked (64-valid-lane) forms produce garbage;
  additions run in fp32 and bf16 multiplies cast back per step.
- Fully-idle cores (all task-guard slots false) trip an AutoSchedule bug;
  task counts per core are clamped inside the core instead of guarded.
- num_rows < bm leaves garbage rows in L1/L0A; they only produce garbage output rows
  that are never stored (output copy uses the valid row count).
"""

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

_KSUB = 128


def _ceil16(m):
    return max(16, (m + 15) // 16 * 16)


@tilelang.jit(out_idx=None)
def get_weight_quant_batch_matmul_kernel(
    dtype, bias_dtype, num_rows, num_cols, inner_dim, has_offset, has_bias, num_cores
):
    # At K=256 keep one 64-lane vector per step to avoid masks escaping a SIMD scope.
    pack_rows = inner_dim == 256 and num_rows <= 16 and num_cols // 32 <= num_cores
    short_rows = num_rows <= 4 and num_cores > num_cols // 128
    bn = 64 if inner_dim == 256 or num_cols % 128 or short_rows else 128
    if pack_rows:
        bn = 32
    row_step = 2 if pack_rows else 1
    vector_cols = bn * row_step
    output_rows = (num_rows + row_step - 1) // row_step
    # The L0C-to-UB source stride must cover the column tile.
    bm = max(_ceil16(num_rows), bn)
    # Smaller K tiles overlap loads for short rows. Offsets favor fewer conversions.
    ksub = 64 if num_rows <= 16 and bn == 64 and not has_offset else _KSUB
    half = ksub
    n_tiles = num_cols // bn
    # Give each launched core at least one column tile.
    tiles_per_core = (n_tiles + num_cores - 1) // num_cores
    grid = (n_tiles + tiles_per_core - 1) // tiles_per_core
    k_tiles = inner_dim // (2 * ksub)
    ncv = vector_cols // 64
    n_stages = 3 if (k_tiles >= 32 and bm <= 64) else 2

    @T.macro
    def dequantize_row(w_ub, wq_ub, r, scale0, scale1, o0, o1):
        for c in T.unroll(ncv, explicit=True):
            wi = S.vcvt(S.vld(w_ub[r, c * 64], dist='UNPK4_B8'), 'float16')
            if has_offset or dtype == 'bfloat16':
                wi = S.vcvt(wi, T.float32, part=0)
            if has_offset:
                wi = S.vadd(wi, o0 if c == 0 else o1)
            if dtype == 'float16':
                if has_offset:
                    wi = S.vcvt(wi, dtype)
                wq = S.vmul(wi, scale0 if c == 0 else scale1)
            else:
                if has_offset:
                    wi = S.vcvt(S.vcvt(wi, dtype), T.float32, part=0)
                wq = S.vcvt(S.vmul(wi, scale0 if c == 0 else scale1), dtype)
            S.vsts(wq_ub[r, c * 64], wq, dist='PK_B32')

    @T.macro
    def dequantize_weight_tile(w_ub, wq_ub, s_task, s_big, o_big, s32_big, o32_big, soff):
        with T.SimdVF():
            if has_offset:
                if k_tiles == 1:
                    o0 = S.vcvt(S.vld(o_big[soff], dist='UNPK_B16'), T.float32, part=0)
                    o1 = S.vcvt(S.vld(o_big[soff + (ncv - 1) * 64], dist='UNPK_B16'), T.float32, part=0)
                else:
                    o0 = S.vld(o32_big[soff])
                    o1 = S.vld(o32_big[soff + (ncv - 1) * 64])
                if dtype == 'float16':
                    scale0 = S.vld(s_big[soff], dist='UNPK_B16')
                    scale1 = S.vld(s_big[soff + (ncv - 1) * 64], dist='UNPK_B16')
                elif k_tiles == 1:
                    scale0 = S.vcvt(S.vld(s_big[soff], dist='UNPK_B16'), T.float32, part=0)
                    scale1 = S.vcvt(S.vld(s_big[soff + (ncv - 1) * 64], dist='UNPK_B16'), T.float32, part=0)
                else:
                    scale0 = S.vld(s32_big[soff])
                    scale1 = S.vld(s32_big[soff + (ncv - 1) * 64])
            else:
                if dtype == 'float16':
                    scale0 = S.vld(s_task[0 * 64], dist='UNPK_B16')
                    scale1 = S.vld(s_task[(ncv - 1) * 64], dist='UNPK_B16')
                else:
                    scale0 = S.vcvt(
                        S.vld(s_task[0 * 64], dist='UNPK_B16'),
                        T.float32,
                        part=0,
                    )
                    scale1 = S.vcvt(
                        S.vld(s_task[(ncv - 1) * 64], dist='UNPK_B16'),
                        T.float32,
                        part=0,
                    )
            for r in T.serial(half // row_step):
                if has_offset:
                    dequantize_row(w_ub, wq_ub, r * row_step, scale0, scale1, o0, o1)
                else:
                    dequantize_row(w_ub, wq_ub, r * row_step, scale0, scale1, 0, 0)

    @T.macro
    def expand_scale_offset(my, n_my, s_big, o_big, s32_big, o32_big):
        with T.SimdVF():
            for v in T.serial(my * ncv):
                vc = T.min(v, n_my * ncv - 1)
                sv2 = S.vcvt(S.vld(s_big[vc * 64], dist='UNPK_B16'), T.float32, part=0)
                S.vsts(s32_big[v * 64], sv2)
                ov = S.vcvt(S.vld(o_big[vc * 64], dist='UNPK_B16'), T.float32, part=0)
                S.vsts(o32_big[v * 64], ov)
            S.mem_bar('VST_VLD')

    @T.macro
    def accumulate_k_tiles(inputs, tile_info, scale_buffers, weight_buffers, cube_inputs, l0c):
        x, w, s = inputs
        n0, soff, sid = tile_info
        s_task, s_big, o_big, s32_big, o32_big = scale_buffers
        w_ub, wq_ub, w_l1a, w_l1b = weight_buffers
        x_l1, l0a_a, l0a_b, l0b_a, l0b_b = cube_inputs
        krow = sid * half
        for kt in T.Pipelined(k_tiles, num_stages=n_stages):
            k0 = kt * 2 * ksub
            col_end = n0 + bn
            if not has_offset:
                T.copy(s[n0:col_end], s_task[0:bn])
                if pack_rows:
                    T.copy(s[n0:col_end], s_task[bn:vector_cols])
            weight_start = k0 + krow
            weight_end = k0 + krow + half
            T.copy(w[weight_start:weight_end, n0:col_end], w_ub)
            dequantize_weight_tile(w_ub, wq_ub, s_task, s_big, o_big, s32_big, o32_big, soff)
            if sid == 0:
                T.copy(wq_ub, w_l1a)
            else:
                T.copy(wq_ub, w_l1b)
            k_end = k0 + 2 * half
            tile_depth = 2 * half
            T.copy(x[0:num_rows, k0:k_end], x_l1[0:num_rows, 0:tile_depth])
            T.copy(x_l1[0:bm, 0:half], l0a_a)
            T.copy(x_l1[0:bm, half:tile_depth], l0a_b)
            T.copy(w_l1a[0:half, 0:bn], l0b_a[0:bn, 0:half], transpose=True)
            T.copy(w_l1b[0:half, 0:bn], l0b_b[0:bn, 0:half], transpose=True)
            if kt == 0:
                T.gemm(l0a_a, l0b_a, l0c, transpose_B=True, clear_accum=True)
            else:
                T.gemm(l0a_a, l0b_a, l0c, transpose_B=True, clear_accum=False)
            T.gemm(l0a_b, l0b_b, l0c, transpose_B=True, clear_accum=False)

    @T.macro
    def load_bias(bias, bias_ub, n0):
        bias_end = n0 + bn
        T.copy(bias[n0:bias_end], bias_ub[0:bn])
        if pack_rows:
            T.copy(bias[n0:bias_end], bias_ub[bn:vector_cols])

    @T.macro
    def cast_column(acc_ub, bias_ub, y_ub, c):
        if has_bias:
            if bias_dtype == 'float32':
                bias_vec = S.vld(bias_ub[c * 64])
            else:
                bias_vec = S.vcvt(S.vld(bias_ub[c * 64], dist='UNPK_B16'), T.float32, part=0)
        for r in T.serial(output_rows):
            av = S.vld(acc_ub[r * row_step, c * 64])
            if has_bias:
                av = S.vadd(av, bias_vec)
            S.vsts(y_ub[r * row_step, c * 64], S.vcvt(av, dtype), dist='PK_B32')

    @T.macro
    def cast_output(acc_ub, bias_ub, y_ub):
        with T.SimdVF():
            for c in T.unroll(ncv, explicit=True):
                cast_column(acc_ub, bias_ub, y_ub, c)

    @T.macro
    def load_columns(s, off, t0, t1, my, buffers):
        n_my = t1 - t0
        s_big, o_big, s32_big, o32_big = buffers
        scale_start = t0 * bn
        scale_end = t1 * bn
        local_cols = n_my * bn
        T.copy(s[scale_start:scale_end], s_big[0:local_cols])
        T.copy(off[scale_start:scale_end], o_big[0:local_cols])
        if pack_rows:
            T.copy(s[scale_start:scale_end], s_big[bn:vector_cols])
            T.copy(off[scale_start:scale_end], o_big[bn:vector_cols])
        if k_tiles > 1:
            expand_scale_offset(my, n_my, s_big, o_big, s32_big, o32_big)

    @T.macro
    def store_tile(l0c, acc_ub, bias_ub, y_ub, y, n0, sid):
        # L0C->UB fixup must stay outside `if sid == ...`: the guard's
        # sid scalar is AIV-only, while l0c access forces Cube cores,
        # and no core satisfies both (assign_core "scalar/register
        # inputs unavailable" fatal).  Cube statements in MixedKernel
        # are issued once by the shared AIC of the block.
        T.copy(l0c[0:bm, 0:bn], acc_ub)
        if sid == 0:
            cast_output(acc_ub, bias_ub, y_ub)
            col_end = n0 + bn
            T.copy(y_ub[0:num_rows, 0:bn], y[0:num_rows, n0:col_end])

    @T.prim_func
    def weight_quant_batch_matmul_kernel(
        x: T.Tensor((num_rows, inner_dim), dtype),
        w: T.Tensor((inner_dim, num_cols), 'int8'),
        s: T.Tensor((num_cols,), dtype),
        off: T.Tensor((num_cols,), dtype),
        bias: T.Tensor((num_cols,), bias_dtype),
        y: T.Tensor((num_rows, num_cols), dtype),
    ):
        with T.MixedKernel(grid, sids=2) as (bx, sid):
            my = tiles_per_core
            w_ub = T.alloc_shared((half, bn), 'int8')
            wq_ub = T.alloc_shared((half, bn), dtype)
            w_l1a = T.alloc_l1((half, bn), dtype)
            w_l1b = T.alloc_l1((half, bn), dtype)
            x_l1 = T.alloc_l1((bm, 2 * half), dtype)
            l0a_a = T.alloc_l0a((bm, half), dtype)
            l0a_b = T.alloc_l0a((bm, half), dtype)
            l0b_a = T.alloc_l0b((bn, half), dtype)
            l0b_b = T.alloc_l0b((bn, half), dtype)
            l0c = T.alloc_l0c((bm, bn), 'float32')
            acc_ub = T.alloc_shared((bm, bn), 'float32')
            y_ub = T.alloc_shared((output_rows * row_step, bn), dtype)
            s_big = T.alloc_shared((my * vector_cols,), dtype)
            s_task = T.alloc_shared((vector_cols,), dtype)
            o_big = T.alloc_shared((my * vector_cols,), dtype)
            o32_big = T.alloc_shared((my * bn,), 'float32')
            s32_big = T.alloc_shared((my * bn,), 'float32')
            bias_ub = T.alloc_shared((vector_cols,), bias_dtype)

            t0 = bx * my
            t1 = T.min(t0 + my, n_tiles)
            if has_offset:
                load_columns(s, off, t0, t1, my, (s_big, o_big, s32_big, o32_big))
            for ti in T.serial(my):
                t = T.min(t0 + ti, t1 - 1)
                n0 = t * bn
                soff = (t - t0) * bn

                if has_bias:
                    load_bias(bias, bias_ub, n0)
                accumulate_k_tiles(
                    (x, w, s),
                    (n0, soff, sid),
                    (s_task, s_big, o_big, s32_big, o32_big),
                    (w_ub, wq_ub, w_l1a, w_l1b),
                    (x_l1, l0a_a, l0a_b, l0b_a, l0b_b),
                    l0c,
                )
                store_tile(l0c, acc_ub, bias_ub, y_ub, y, n0, sid)

    return weight_quant_batch_matmul_kernel
