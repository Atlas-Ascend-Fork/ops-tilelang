# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""GroupedMatmulSwigluQuant TileLang Ascend950 implementation.

Semantics (per expert g with row range from cumsum ``group_list``):
    mm    = x[rows_g] @ weight[g]                    (int8 x int8 -> int32)
    deq   = mm * x_scale[rows_g] * weight_scale[g]   (fp32)
    act   = SiLU(deq[:, :num_cols/2]) * deq[:, num_cols/2:]        (SwiGLU)
    y, y_scale = per-token int8 quantization of act

The mixed kernel uses FP16 inputs with exact FP32 accumulation up to
K=1024. Aligned groups with 64 output columns fuse quantization. Wider
outputs use separate expert tiles and a second pass over tile maxima.
The rowwise INT32 path also handles graph replay with changing groups.
"""

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from cann_ops_tilelang.config import get_num_ai_cores, get_num_vector_cores

_VC = 64  # SIMD vector lanes
_EPS = 1.1754944e-38  # torch.finfo(torch.float32).tiny
_RCP_FLOOR = 1e-30  # keeps 127/amax finite for all-zero rows


def _static_reduce(count, step, initial, *args):
    """Expand SIMD reductions in Python so register values never escape a TIR loop."""
    value = initial
    for index in range(count):
        value = step(index, value, *args)
    return value


@T.macro
def _swiglu(left, right):
    # Split exp(left) between both factors for negative gates. Computing
    # SiLU first would flush a tiny gate before a large right factor rescales it.
    magnitude = S.vabs(left)
    half_exp = S.vexp(S.vmuls(magnitude, -0.5))
    one = S.vdup(1.0, T.float32)
    factor = S.vsel(half_exp, one, S.vcmps(left, 0.0, op='lt'))
    denominator = S.vadd(one, S.vmul(half_exp, half_exp))
    gate = S.vmul(left, factor)
    value = S.vmul(right, factor)
    # Divide the larger operand to preserve small normal inputs near zero.
    smaller = S.vcmp(S.vabs(gate), S.vabs(value), op='lt')
    large = S.vsel(value, gate, smaller)
    small = S.vsel(gate, value, smaller)
    return S.vmul(S.vdiv(large, denominator, precision='ftz_true'), small)


@T.macro
def _find_expert(groups, row, num_experts, levels):
    """Find the first cumulative expert boundary strictly above row."""
    expert = T.alloc_var(T.int32, init=0)
    for level in T.unroll(levels, explicit=True):
        step = 1 << (levels - 1 - level)
        probe = T.min(expert + step, num_experts - 1)
        end = T.cast(groups[T.max(0, probe - 1)], 'int32')
        expert += T.Select(row >= end, probe - expert, 0)
    return expert


@tilelang.jit(out_idx=None)
def get_tiled_matmul_kernel(inner_dim, num_cols, num_experts, grid, group_dtype, bm, bk):
    """Use exact FP16 inputs and FP32 accumulation for K <= 1024."""
    levels = (num_experts - 1).bit_length()
    fused = num_cols == 128
    tail = inner_dim % bk
    out_cols = num_cols // 2
    tiles = (out_cols + 63) // 64
    chunks = bk // 64
    weight_rows = 2 * bk
    num_rows = T.dynamic('num_rows')

    @T.macro
    def convert_inputs(w_i8, w_f16, x_i8, x_f16, depth):
        with T.SimdVF():
            for kk in T.serial(weight_rows):
                weight = S.vcvt(S.vld(w_i8[kk, 0], dist='UNPK4_B8'), 'float16')
                S.vsts(w_f16[kk, 0], weight, dist='PK_B32')
            for item in T.serial(bm * chunks):
                r = item // chunks
                c = item % chunks * 64
                v = S.vcvt(S.vld(x_i8[r, c], dist='UNPK4_B8'), 'float16')
                if tail:
                    valid = S.vcmps(S.vci(0, T.int32), depth - c, op='lt')
                    v = S.vcvt(S.vsel(S.vcvt(v, T.float32, part=0), S.vdup(0.0, T.float32), valid), T.float16)
                S.vsts(x_f16[r, c], v, dist='PK_B32')

    @T.macro
    def multiply_tile(x, w, tile_info, staging, l1, l0, accum, results):
        base, expert, height, j0, width = tile_info
        x_i8, x_f16, w_i8, w_f16 = staging
        x_l1, wl_l1, wr_l1 = l1
        x_l0, wl_l0, wr_l0 = l0
        left_acc, right_acc = accum
        left, right = results
        for kt in T.serial((inner_dim + bk - 1) // bk):
            k0 = kt * bk
            row_end = base + height
            depth = T.min(bk, inner_dim - k0)
            k_end = k0 + depth
            T.copy(x[base:row_end, k0:k_end], x_i8[:height, :depth])
            col_end = j0 + width
            right_start = j0 + out_cols
            right_end = col_end + out_cols
            depth_end = bk + depth
            T.copy(w[expert, k0:k_end, j0:col_end], w_i8[:depth, :width])
            T.copy(w[expert, k0:k_end, right_start:right_end], w_i8[bk:depth_end, :width])
            convert_inputs(w_i8, w_f16, x_i8, x_f16, depth)
            T.copy(x_f16, x_l1[:bm, :bk])
            T.copy(w_f16[:bk, :], wl_l1)
            T.copy(w_f16[bk:weight_rows, :], wr_l1)
            T.copy(x_l1, x_l0)
            T.copy(wl_l1, wl_l0, transpose=True)
            T.copy(wr_l1, wr_l0, transpose=True)
            T.gemm(x_l0, wl_l0, left_acc, transpose_B=True, clear_accum=(kt == 0))
            T.gemm(x_l0, wr_l0, right_acc, transpose_B=True, clear_accum=(kt == 0))
        T.copy(left_acc, left)
        T.copy(right_acc, right)

    @T.macro
    def resolve_block(groups, mb):
        expert = T.alloc_var(T.int32, init=0)
        base = T.alloc_var(T.int32, init=mb * bm)
        # Skip the padding at each preceding expert boundary.
        for e in T.serial(num_experts - 1):
            end = T.cast(groups[e], 'int32')
            if base >= end:
                expert += 1
                start = T.Select(e > 0, T.cast(groups[T.max(0, e - 1)], 'int32'), 0)
                base -= (bm - (end - start) % bm) % bm
        return expert, base

    @T.macro
    def finish_tile(inputs, tile_info, scales, products, output, act, pmax):
        ws, xs = inputs
        expert, base, height, j0, width, ji = tile_info
        sl, sr, sx = scales
        left, right = products
        values, peaks = output
        row_end = base + height
        col_end = j0 + width
        right_start = j0 + out_cols
        right_end = col_end + out_cols
        T.copy(xs[base:row_end], sx[:height])
        T.copy(ws[expert, j0:col_end], sl[:width])
        T.copy(ws[expert, right_start:right_end], sr[:width])
        with T.SimdVF():
            for r in T.serial(height):
                xv = S.vld(sx[r], dist='BRC_B32')
                dl = S.vmul(S.vmul(S.vld(left[r, 0]), xv), S.vld(sl[0]))
                dr = S.vmul(S.vmul(S.vld(right[r, 0]), xv), S.vld(sr[0]))
                zero = S.vdup(0.0, T.float32)
                av = _swiglu(dl, dr)
                if fused:
                    peak = S.vdupv(S.vcmax(S.vabs(av)))
                    recip = S.vdiv(S.vdup(127.0, T.float32), S.vmaxs(peak, _RCP_FLOOR), precision='ftz_true')
                    v = S.vmul(av, recip)
                    S.vsts(values[r, 0], S.vcvt(S.vcvt(v, 'float16'), T.int8), dist='PK4_B32')
                    S.vsts(peaks[r], S.vdiv(peak, S.vdup(127.0, T.float32)), dist='ONEPT_B32')
                else:
                    S.vsts(values[r, 0], av)
                    mask = S.vcmps(S.vci(0, T.int32), width, op='lt')
                    S.vsts(peaks[r], S.vcmax(S.vsel(S.vabs(av), zero, mask)), dist='ONEPT_B32')
        T.copy(values[:height, :width], act[base:row_end, j0:col_end])
        if fused:
            T.copy(peaks[:height], pmax[base:row_end])
        else:
            T.copy(peaks[:height], pmax[ji, base:row_end])

    @T.macro
    def process_tile(task, inputs, staging, l1, l0, accum, results, scales, outputs):
        x, w, ws, xs, groups = inputs
        values, peaks, act, pmax = outputs
        ji = task % tiles
        j0 = ji * 64
        width = T.min(64, out_cols - j0)
        if fused:
            base = task * bm
            expert = _find_expert(groups, base, num_experts, levels)
        else:
            expert, base = resolve_block(groups, task // tiles)
        height = bm if fused else T.min(bm, T.cast(groups[expert], 'int32') - base)
        tile = (base, expert, height, j0, width)
        multiply_tile(x, w, tile, staging, l1, l0, accum, results)
        info = (expert, base, height, j0, width, ji)
        finish_tile((ws, xs), info, scales, results, (values, peaks), act, pmax)

    @T.prim_func
    def grouped_swiglu_quant_tiled_kernel(
        x: T.Tensor((num_rows, inner_dim), 'int8'),
        w: T.Tensor((num_experts, inner_dim, num_cols), 'int8'),
        ws: T.Tensor((num_experts, num_cols), 'float32'),
        xs: T.Tensor((num_rows,), 'float32'),
        groups: T.Tensor((num_experts,), group_dtype),
        act: T.Tensor((num_rows, out_cols), 'int8' if fused else 'float32'),
        pmax: T.Tensor((num_rows,) if fused else (tiles, num_rows), 'float32'),
        blocks: T.int32,
    ):
        # One vector sub-core stages both weights and consumes both products.
        # This keeps all synchronization between AIV and Cube within a tile.
        with T.MixedKernel(grid, sids=1) as (bx, _):
            x_i8 = T.alloc_shared((bm, bk), 'int8')
            x_f16 = T.alloc_shared((bm, bk), 'float16')
            w_i8 = T.alloc_shared((weight_rows, 64), 'int8')
            w_f16 = T.alloc_shared((weight_rows, 64), 'float16')
            x_l1 = T.alloc_l1((64, bk), 'float16')
            wl_l1 = T.alloc_l1((bk, 64), 'float16')
            wr_l1 = T.alloc_l1((bk, 64), 'float16')
            x_l0 = T.alloc_l0a((64, bk), 'float16')
            wl_l0 = T.alloc_l0b((64, bk), 'float16')
            wr_l0 = T.alloc_l0b((64, bk), 'float16')
            # The L0C-to-UB copy needs a source stride of at least 64.
            left_acc = T.alloc_l0c((64, 64), 'float32')
            right_acc = T.alloc_l0c((64, 64), 'float32')
            left = T.alloc_shared((64, 64), 'float32')
            right = T.alloc_shared((64, 64), 'float32')
            sl = T.alloc_shared((64,), 'float32')
            sr = T.alloc_shared((64,), 'float32')
            sx = T.alloc_shared((64,), 'float32')
            values = T.alloc_shared((bm, 64), 'int8' if fused else 'float32')
            peaks = T.alloc_shared((64,), 'float32')
            for task in T.Persistent([blocks * tiles], grid, bx):
                process_tile(
                    task,
                    (x, w, ws, xs, groups),
                    (x_i8, x_f16, w_i8, w_f16),
                    (x_l1, wl_l1, wr_l1),
                    (x_l0, wl_l0, wr_l0),
                    (left_acc, right_acc),
                    (left, right),
                    (sl, sr, sx),
                    (values, peaks, act, pmax),
                )

    return grouped_swiglu_quant_tiled_kernel


@tilelang.jit(out_idx=None)
def get_rowwise_matmul_kernel(inner_dim, num_cols, out_cols, num_experts, grid, group_dtype, replay):
    """Compute int8 dot products one row at a time on vector cores."""
    levels = (num_experts - 1).bit_length()
    num_rows = T.dynamic('num_rows')
    bj = 64
    bk = 64 if inner_dim % 64 == 0 else 32
    tiles = (out_cols + bj - 1) // bj
    single_tile = tiles == 1 and not replay

    @T.macro
    def accumulate_lane(kk, accum, xi, wl, wr):
        a, b = accum
        xv = S.vld(xi[kk], dist='BRC_B32')
        lv = S.vcvt(S.vcvt(S.vld(wl[kk, 0], dist='UNPK4_B8'), 'float16'), T.int32, part=0)
        rv = S.vcvt(S.vcvt(S.vld(wr[kk, 0], dist='UNPK4_B8'), 'float16'), T.int32, part=0)
        return S.vadd(a, S.vmul(xv, lv)), S.vadd(b, S.vmul(xv, rv))

    @T.macro
    def accumulate_dot_products(left, right, xi, wl, wr):
        with T.SimdVF():
            a = S.vld(left[0])
            b = S.vld(right[0])
            a, b = _static_reduce(bk, accumulate_lane, (a, b), xi, wl, wr)
            S.vsts(left[0], a)
            S.vsts(right[0], b)

    @T.macro
    def compute_dot_products(x, w, row, expert, j0, width, staging, left, right):
        xb, xi, wl, wr = staging
        for kt in T.serial((inner_dim + bk - 1) // bk):
            k0 = kt * bk
            count = T.min(bk, inner_dim - k0)
            k_end = k0 + count
            T.copy(x[row, k0:k_end], xb[:count])
            col_end = j0 + width
            T.copy(w[expert, k0:k_end, j0:col_end], wl[:count, :width])
            right_start = out_cols + j0
            right_end = out_cols + j0 + width
            T.copy(w[expert, k0:k_end, right_start:right_end], wr[:count, :width])
            with T.SimdVF():
                values = S.vcvt(S.vcvt(S.vld(xb[0], dist='UNPK4_B8'), 'float16'), T.int32, part=0)
                valid = S.vcmps(S.vci(0, T.int32), count, op='lt')
                S.vsts(xi[0], S.vsel(values, S.vdup(0, T.int32), valid))
            accumulate_dot_products(left, right, xi, wl, wr)

    @T.macro
    def quantize_single_tile(peak, out, quant):
        with T.SimdVF():
            am = S.vld(peak[0], dist='BRC_B32')
            recip = S.vdiv(S.vdup(127.0, T.float32), S.vmaxs(am, _RCP_FLOOR), precision='ftz_true')
            values = S.vmul(S.vld(out[0]), recip)
            S.vsts(quant[0], S.vcvt(S.vcvt(values, 'float16'), T.int8), dist='PK4_B32')
            S.vsts(peak[0], S.vdiv(am, S.vdup(127.0, T.float32)), dist='ONEPT_B32')

    @T.macro
    def activate_row(sx, sl, sr, left, right, out, peak, width):
        with T.SimdVF():
            xv = S.vld(sx[0], dist='BRC_B32')
            dl = S.vmul(S.vmul(S.vcvt(S.vld(left[0]), T.float32), xv), S.vld(sl[0]))
            dr = S.vmul(S.vmul(S.vcvt(S.vld(right[0]), T.float32), xv), S.vld(sr[0]))
            zero = S.vdup(0.0, T.float32)
            av = _swiglu(dl, dr)
            S.vsts(out[0], av)
            mask = S.vcmps(S.vci(0, T.int32), width, op='lt')
            S.vsts(peak[0], S.vcmax(S.vsel(S.vabs(av), zero, mask)), dist='ONEPT_B32')

    @T.prim_func
    def grouped_swiglu_quant_rowwise_kernel(
        x: T.Tensor((num_rows, inner_dim), 'int8'),
        w: T.Tensor((num_experts, inner_dim, num_cols), 'int8'),
        ws: T.Tensor((num_experts, num_cols), 'float32'),
        xs: T.Tensor((num_rows,), 'float32'),
        groups: T.Tensor((num_experts,), group_dtype),
        act: T.Tensor((num_rows, out_cols), 'int8' if single_tile else 'float32'),
        pmax: T.Tensor((num_rows,) if single_tile else (tiles, num_rows), 'float32'),
    ):
        with T.Kernel(grid) as bx:
            xb = T.alloc_shared((64,), 'int8')
            xi = T.alloc_shared((64,), 'int32')
            wl = T.alloc_shared((bk, bj), 'int8')
            wr = T.alloc_shared((bk, bj), 'int8')
            left = T.alloc_shared((bj,), 'int32')
            right = T.alloc_shared((bj,), 'int32')
            sl = T.alloc_shared((bj,), 'float32')
            sr = T.alloc_shared((bj,), 'float32')
            sx = T.alloc_shared((8,), 'float32')
            if single_tile:
                quant = T.alloc_shared((bj,), 'int8')
            out = T.alloc_shared((bj,), 'float32')
            peak = T.alloc_shared((8,), 'float32')
            for task in T.Persistent([num_rows * tiles], grid, bx):
                row = task // tiles
                ji = task % tiles
                j0 = ji * bj
                width = T.min(bj, out_cols - j0)
                expert = _find_expert(groups, row, num_experts, levels)
                with T.SimdVF():
                    S.vsts(left[0], S.vdup(0, T.int32))
                    S.vsts(right[0], S.vdup(0, T.int32))
                compute_dot_products(x, w, row, expert, j0, width, (xb, xi, wl, wr), left, right)
                col_end = j0 + width
                T.copy(ws[expert, j0:col_end], sl[:width])
                right_start = out_cols + j0
                right_end = out_cols + j0 + width
                T.copy(ws[expert, right_start:right_end], sr[:width])
                row_end = row + 1
                T.copy(xs[row:row_end], sx[:1])
                activate_row(sx, sl, sr, left, right, out, peak, width)
                if single_tile:
                    quantize_single_tile(peak, out, quant)
                    T.copy(quant[:width], act[row, :width])
                    T.copy(peak[:1], pmax[row:row_end])
                else:
                    T.copy(out[:width], act[row, j0:col_end])
                    T.copy(peak[:1], pmax[ji, row:row_end])

    return grouped_swiglu_quant_rowwise_kernel


@tilelang.jit(out_idx=None)
def get_requantize_kernel(out_cols, tiles, bm, bj, grid, num_experts, group_dtype, replay):
    num_rows = T.dynamic('num_rows')
    nchunk = (bj + _VC - 1) // _VC
    bjc = nchunk * _VC
    row_tiles = (num_rows + bm - 1) // bm
    column_tiles = (out_cols + bj - 1) // bj
    last_width = out_cols - (column_tiles - 1) * bj

    @T.macro
    def merge_maximum(index, current, pmax_ub, r0):
        return S.vmax(current, S.vld(pmax_ub[index + 1, r0]))

    @T.macro
    def compute_row_scales(blen, pmax_ub, ys_ub, rcp_ub):
        with T.SimdVF():
            for rv in T.serial((blen + _VC - 1) // _VC):
                r0 = rv * _VC
                nrow = T.min(_VC, blen - r0)
                mask = S.vcmps(S.vci(0, T.int32), nrow, op='lt')
                am = S.vld(pmax_ub[0, r0])
                am = _static_reduce(tiles - 1, merge_maximum, am, pmax_ub, r0)
                am = S.vsel(am, S.vdup(_EPS, T.float32), mask)
                S.vsts(ys_ub[r0], S.vdiv(am, S.vdup(127.0, T.float32)))
                amc = S.vmaxs(am, _RCP_FLOOR)
                S.vsts(
                    rcp_ub[r0],
                    S.vdiv(S.vdup(127.0, T.float32), amc, precision='ftz_true'),
                )

    @T.macro
    def quantize_rows(blen, rcp_ub, act_ub, y_ub):
        with T.SimdVF():
            for r in T.serial(blen):
                rcp_v = S.vld(rcp_ub[r], dist='BRC_B32')
                for c in T.unroll(nchunk, explicit=True):
                    av = S.vld(act_ub[r, c * _VC])
                    q = S.vmul(av, rcp_v)
                    S.vsts(
                        y_ub[r, c * _VC],
                        S.vcvt(S.vcvt(q, 'float16'), T.int8),
                        dist='PK4_B32',
                    )

    @T.macro
    def emit_invalid_rows(blen, ys_ub, y_ub):
        with T.SimdVF():
            S.vsts(ys_ub[0], S.vdup(T.float32(float('nan')), T.float32))
            for r in T.serial(blen):
                S.vsts(y_ub[r, 0], S.vcvt(S.vcvt(S.vdup(0.0, T.float32), 'float16'), T.int8), dist='PK4_B32')

    @T.prim_func
    def grouped_swiglu_requantize_kernel(
        act: T.Tensor((num_rows, out_cols), 'float32'),
        pmax: T.Tensor((tiles, num_rows), 'float32'),
        groups: T.Tensor((num_experts,), group_dtype),
        y: T.Tensor((num_rows, out_cols), 'int8'),
        ysc: T.Tensor((num_rows,), 'float32'),
    ):
        with T.Kernel(grid) as bx:
            act_ub = T.alloc_shared((bm, bjc), 'float32')
            pmax_ub = T.alloc_shared((tiles, bm), 'float32')
            ys_ub = T.alloc_shared((bm,), 'float32')
            rcp_ub = T.alloc_shared((bm,), 'float32')
            y_ub = T.alloc_shared((bm, bjc), 'int8')
            # Captured inputs can change without running the Python checks again.
            invalid = T.alloc_var(T.int32, init=0)
            if replay:
                if groups[0] < 0:
                    invalid += 1
                if groups[num_experts - 1] != num_rows:
                    invalid += 1
                for e in T.serial(num_experts - 1):
                    invalid += T.Select(groups[e + 1] < groups[e], 1, 0)
            # Skip padding iterations so DMA/vector flag lifetimes follow actual tile visits.
            for wave in T.serial((row_tiles * column_tiles - 1 - bx) // grid + 1):
                t = wave * grid + bx
                mi = t // column_tiles
                jc = t % column_tiles
                m0 = mi * bm
                blen = T.min(bm, num_rows - m0)
                j0 = jc * bj
                vj = T.Select(jc == (column_tiles - 1), last_width, bj)
                row_end = m0 + blen
                col_end = j0 + vj
                if invalid == 0:
                    T.copy(pmax[0:tiles, m0:row_end], pmax_ub[0:tiles, 0:blen])
                    compute_row_scales(blen, pmax_ub, ys_ub, rcp_ub)
                    T.copy(act[m0:row_end, j0:col_end], act_ub[0:blen, 0:vj])
                    quantize_rows(blen, rcp_ub, act_ub, y_ub)
                else:
                    emit_invalid_rows(blen, ys_ub, y_ub)
                if jc == 0:
                    T.copy(ys_ub[0:blen], ysc[m0:row_end])
                T.copy(y_ub[0:blen, 0:vj], y[m0:row_end, j0:col_end])

    return grouped_swiglu_requantize_kernel


def _grid_size(tasks, cores):
    """Use small launch buckets to limit idle cores without specializing every task count."""
    for size in (4, 16):
        if tasks <= size:
            return min(cores, size)
    return cores


def get_grouped_matmul_swiglu_quant_kernels(num_rows, inner_dim, num_cols, num_experts, ends, group_dtype='int64'):
    out_cols = num_cols // 2
    replay = ends is None
    vector_cores = get_num_vector_cores()
    tiles = (out_cols + _VC - 1) // _VC
    blocks = 0
    aligned = out_cols == 64 and inner_dim % 64 == 0
    fused = aligned and ends is not None and all(end % 16 == 0 for end in ends)
    use_tiles = fused or tiles > 1
    if not replay and inner_dim <= 1024 and use_tiles:
        # A deeper K tile amortizes transfers. Limit its row count to fit in UB.
        bk = 128 if inner_dim % 128 == 0 and not fused else 64
        bm = 16 if fused else (32 if bk == 128 else 64)
        starts = [0] + ends[:-1]
        blocks = sum((b - a + bm - 1) // bm for a, b in zip(starts, ends, strict=True))
        grid = _grid_size(blocks * tiles, get_num_ai_cores())
        main = get_tiled_matmul_kernel(inner_dim, num_cols, num_experts, grid, group_dtype, bm, bk)
    else:
        main = get_rowwise_matmul_kernel(inner_dim, num_cols, out_cols, num_experts, vector_cores, group_dtype, replay)
    if tiles == 1 and not replay:
        return main, None, tiles, blocks

    tasks = ((num_rows + 63) // 64) * tiles
    requantize = get_requantize_kernel(
        out_cols, tiles, 64, 64, _grid_size(tasks, vector_cores), num_experts, group_dtype, replay
    )
    return main, requantize, tiles, blocks
