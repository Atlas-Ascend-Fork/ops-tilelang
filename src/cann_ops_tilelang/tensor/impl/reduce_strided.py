# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

from . import reduce_common as rc

_STRIDED_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}


def _strided_fullslice_f32_macro(is_max: bool, is_mean: bool, pow2_mean: bool, out_dtype: str):
    combine = rc.combine_vec_macro(is_max)
    norm_zero = rc.norm_sum_zero_macro(is_max)
    scale_vec = rc.scale_vec_macro(is_mean, pow2_mean)
    store_vec = rc.store_vec64_macro(out_dtype)

    @T.macro
    def run_fullslice_f32(x_ub, y_ub, r_dyn, s_dyn, scale_f32):
        with T.SimdVF():
            scale_v = S.vdup(scale_f32, T.float32)
            zero_v = S.vdup(T.float32(0.0), T.float32)
            for idx in T.serial(T.ceildiv(s_dyn, 64)):
                off = idx * 64
                acc = S.alloc_var(T.float32)
                acc = S.vld(x_ub[off])
                for rr in T.serial(1, r_dyn):
                    acc = combine(acc, S.vld(x_ub[rr * s_dyn + off]))
                store_vec(y_ub, off, scale_vec(norm_zero(acc, zero_v), scale_v))

    return run_fullslice_f32


def _strided_fullslice_b16_unroll2_macro(is_max: bool, is_mean: bool, pow2_mean: bool, out_dtype: str):
    combine = rc.combine_vec_macro(is_max)
    norm_zero = rc.norm_sum_zero_macro(is_max)
    scale_vec = rc.scale_vec_macro(is_mean, pow2_mean)
    store_pair = rc.store_pair128_macro(out_dtype)

    @T.macro
    def run_b16_256(x_ub, y_ub, off0, r_dyn, s_dyn, scale_v, zero_v):
        lo = S.alloc_local((2,), T.float32)
        hi = S.alloc_local((2,), T.float32)
        for j in T.unroll(2, explicit=True):
            p = S.vld(x_ub[off0 + j * 128])
            lo[j] = S.vcvt(p, T.float32, part=0)
            hi[j] = S.vcvt(p, T.float32, part=1)
        for rr in T.serial(1, r_dyn):
            rbase = rr * s_dyn
            for j in T.unroll(2, explicit=True):
                pr = S.vld(x_ub[rbase + off0 + j * 128])
                lo[j] = combine(lo[j], S.vcvt(pr, T.float32, part=0))
                hi[j] = combine(hi[j], S.vcvt(pr, T.float32, part=1))
        for j in T.unroll(2, explicit=True):
            store_pair(
                y_ub,
                off0 + j * 128,
                scale_vec(norm_zero(lo[j], zero_v), scale_v),
                scale_vec(norm_zero(hi[j], zero_v), scale_v),
            )

    return run_b16_256


def _strided_fullslice_b16_tail_macro(is_max: bool, is_mean: bool, pow2_mean: bool, out_dtype: str):
    combine = rc.combine_vec_macro(is_max)
    norm_zero = rc.norm_sum_zero_macro(is_max)
    scale_vec = rc.scale_vec_macro(is_mean, pow2_mean)
    store_pair = rc.store_pair128_macro(out_dtype)
    store_vec = rc.store_vec64_macro(out_dtype)

    @T.macro
    def run_b16_rem(x_ub, y_ub, n256, rem256, r_dyn, s_dyn, scale_v, zero_v):
        if rem256 >= 128:
            off = n256 * 256
            a0 = S.alloc_var(T.float32)
            a1 = S.alloc_var(T.float32)
            p0 = S.vld(x_ub[off])
            a0 = S.vcvt(p0, T.float32, part=0)
            a1 = S.vcvt(p0, T.float32, part=1)
            for rr in T.serial(1, r_dyn):
                pr = S.vld(x_ub[rr * s_dyn + off])
                a0 = combine(a0, S.vcvt(pr, T.float32, part=0))
                a1 = combine(a1, S.vcvt(pr, T.float32, part=1))
            store_pair(
                y_ub,
                off,
                scale_vec(norm_zero(a0, zero_v), scale_v),
                scale_vec(norm_zero(a1, zero_v), scale_v),
            )
        rem128 = rem256 % 128
        if rem128 > 0:
            base_off = n256 * 256 + (rem256 // 128) * 128
            for tv in T.serial(T.ceildiv(rem128, 64)):
                off = base_off + tv * 64
                acc = S.alloc_var(T.float32)
                acc = S.vcvt(S.vld(x_ub[off], dist='UNPK_B16'), T.float32, part=0)
                for rr in T.serial(1, r_dyn):
                    cur = S.vcvt(S.vld(x_ub[rr * s_dyn + off], dist='UNPK_B16'), T.float32, part=0)
                    acc = combine(acc, cur)
                store_vec(y_ub, off, scale_vec(norm_zero(acc, zero_v), scale_v))

    return run_b16_rem


def _strided_fullslice_b16_macro(is_max: bool, is_mean: bool, pow2_mean: bool, out_dtype: str):
    run_256 = _strided_fullslice_b16_unroll2_macro(is_max, is_mean, pow2_mean, out_dtype)
    run_rem = _strided_fullslice_b16_tail_macro(is_max, is_mean, pow2_mean, out_dtype)

    @T.macro
    def run_fullslice_b16(x_ub, y_ub, r_dyn, s_dyn, scale_f32):
        with T.SimdVF():
            scale_v = S.vdup(scale_f32, T.float32)
            zero_v = S.vdup(T.float32(0.0), T.float32)
            n256 = s_dyn // 256
            rem256 = s_dyn % 256
            for idx in T.serial(n256):
                run_256(x_ub, y_ub, idx * 256, r_dyn, s_dyn, scale_v, zero_v)
            run_rem(x_ub, y_ub, n256, rem256, r_dyn, s_dyn, scale_v, zero_v)

    return run_fullslice_b16


@tilelang.jit(out_idx=None, pass_configs=_STRIDED_PASS_CONFIGS)
def get_strided_fullslice_kernel(op: str, in_dtype: str, out_dtype: str, cores: int, pow2_mean: bool):
    o_dyn = T.dynamic('o', dtype='int64')
    r_dyn = T.dynamic('r', dtype='int64')
    s_dyn = T.dynamic('s', dtype='int64')
    tile_elems = 12288 if in_dtype == 'float32' else 24576
    max_s = 6144 if out_dtype == 'float32' else 8192
    if in_dtype == 'float32':
        run_slice = _strided_fullslice_f32_macro(op == 'max', op == 'mean', pow2_mean, out_dtype)
    else:
        run_slice = _strided_fullslice_b16_macro(op == 'max', op == 'mean', pow2_mean, out_dtype)

    @T.prim_func
    def strided_fullslice_simd(
        x_in: T.Tensor((o_dyn, r_dyn, s_dyn), in_dtype),
        y_out: T.Tensor((o_dyn, s_dyn), out_dtype),
        scale_f32: T.float32,
    ):
        rs_dyn = r_dyn * s_dyn
        x_flat = T.reshape(x_in, (o_dyn * rs_dyn,))
        with T.Kernel(cores) as core:
            x_ub = T.alloc_shared((tile_elems + 128,), in_dtype)
            y_ub = T.alloc_shared((max_s + 128,), out_dtype)
            T.annotate_buffer_versions({x_ub: 2, y_ub: 2})
            o_count = T.Select(core < o_dyn, (o_dyn - core + cores - 1) // cores, T.int64(0))
            for local_o in T.Pipelined(o_count, num_stages=2):
                o_idx = local_o * cores + core
                x_base = o_idx * rs_dyn
                T.copy(x_flat[slice(x_base, x_base + rs_dyn)], x_ub[:rs_dyn])
                run_slice(x_ub, y_ub, r_dyn, s_dyn, scale_f32)
                T.copy(y_ub[:s_dyn], y_out[o_idx, :s_dyn])

    return strided_fullslice_simd


def _strided_accum_f32_macro(is_max: bool, unroll_f32: bool):
    combine = rc.combine_vec_macro(is_max)
    if unroll_f32:

        @T.macro
        def accum_f32_unroll2(x_ub, acc_ub, valid_r, s_dyn, init_scalar):
            with T.SimdVF():
                ident = S.vdup(init_scalar, T.float32)
                n2 = valid_r // 2
                for idx in T.serial(T.ceildiv(s_dyn, 64)):
                    off = idx * 64
                    a0 = S.alloc_var(T.float32)
                    a1 = S.alloc_var(T.float32)
                    a0 = ident
                    a1 = ident
                    for rr in T.serial(n2):
                        a0 = combine(a0, S.vld(x_ub[(rr * 2) * s_dyn + off]))
                        a1 = combine(a1, S.vld(x_ub[(rr * 2 + 1) * s_dyn + off]))
                    a0 = combine(a0, a1)
                    if (valid_r % 2) == 1:
                        a0 = combine(a0, S.vld(x_ub[(n2 * 2) * s_dyn + off]))
                    S.vsts(acc_ub[off], combine(S.vld(acc_ub[off]), a0))

        return accum_f32_unroll2

    @T.macro
    def accum_f32_plain(x_ub, acc_ub, valid_r, s_dyn, init_scalar):
        with T.SimdVF():
            ident = S.vdup(init_scalar, T.float32)
            for idx in T.serial(T.ceildiv(s_dyn, 64)):
                off = idx * 64
                acc = S.alloc_var(T.float32)
                acc = ident
                for rr in T.serial(valid_r):
                    acc = combine(acc, S.vld(x_ub[rr * s_dyn + off]))
                S.vsts(acc_ub[off], combine(S.vld(acc_ub[off]), acc))

    return accum_f32_plain


def _strided_accum_b16_tail_macro(is_max: bool):
    combine = rc.combine_vec_macro(is_max)

    @T.macro
    def accum_b16_tail(x_ub, acc_ub, base_t, rem128, valid_r, s_dyn, ident):
        for tv in T.serial(T.ceildiv(rem128, 64)):
            off = base_t + tv * 64
            acc = S.alloc_var(T.float32)
            acc = ident
            for rr in T.serial(valid_r):
                cur = S.vcvt(S.vld(x_ub[rr * s_dyn + off], dist='UNPK_B16'), T.float32, part=0)
                acc = combine(acc, cur)
            S.vsts(acc_ub[off], combine(S.vld(acc_ub[off]), acc))

    return accum_b16_tail


def _strided_accum_b16_macro(is_max: bool):
    combine = rc.combine_vec_macro(is_max)
    accum_tail = _strided_accum_b16_tail_macro(is_max)

    @T.macro
    def accum_b16_rows(x_ub, acc_ub, valid_r, s_dyn, init_scalar):
        with T.SimdVF():
            ident = S.vdup(init_scalar, T.float32)
            n128 = s_dyn // 128
            rem128 = s_dyn % 128
            for idx in T.serial(n128):
                off = idx * 128
                a0 = S.alloc_var(T.float32)
                a1 = S.alloc_var(T.float32)
                a0 = ident
                a1 = ident
                for rr in T.serial(valid_r):
                    pr = S.vld(x_ub[rr * s_dyn + off])
                    a0 = combine(a0, S.vcvt(pr, T.float32, part=0))
                    a1 = combine(a1, S.vcvt(pr, T.float32, part=1))
                S.vsts(acc_ub[off], combine(S.vld(acc_ub[off]), a0))
                S.vsts(acc_ub[off + 64], combine(S.vld(acc_ub[off + 64]), a1))
            if rem128 > 0:
                accum_tail(x_ub, acc_ub, n128 * 128, rem128, valid_r, s_dyn, ident)

    return accum_b16_rows


def _merge_reset_ub_macro(is_max: bool):
    combine = rc.combine_vec_macro(is_max)

    @T.macro
    def merge_reset_ub(acc_ub, blk_ub, width, init_scalar):
        T.ascend_pipe_barrier('PIPE_V')
        with T.SimdVF():
            ident = S.vdup(init_scalar, T.float32)
            for idx in T.serial(T.ceildiv(width, 64)):
                off = idx * 64
                S.vsts(acc_ub[off], combine(S.vld(acc_ub[off]), S.vld(blk_ub[off])))
                S.vsts(blk_ub[off], ident)
        T.ascend_pipe_barrier('PIPE_V')

    return merge_reset_ub


def _strided_accum_rows_macro(in_dtype: str, is_max: bool, unroll_f32: bool):
    if in_dtype == 'float32':
        return _strided_accum_f32_macro(is_max, unroll_f32)
    return _strided_accum_b16_macro(is_max)


def _splitr_restore_b16_macro(in_dtype: str):
    if in_dtype == 'float32':

        @T.macro
        def restore_noop(acc_ub, s_dyn):
            pass

        return restore_noop

    @T.macro
    def restore_b16_order(acc_ub, s_dyn):
        with T.SimdVF():
            for idx in T.serial(s_dyn // 128):
                off = idx * 128
                lo, hi = S.vintlv(S.vld(acc_ub[off]), S.vld(acc_ub[off + 64]))
                S.vsts(acc_ub[off], lo)
                S.vsts(acc_ub[off + 64], hi)

    return restore_b16_order


def _splitr_combine_vec_macro(op: str, out_dtype: str, cores: int, pow2_mean: bool):
    combine = rc.combine_vec_macro(op == 'max')
    scale_vec = rc.scale_vec_macro(op == 'mean', pow2_mean)
    store_vec = rc.store_vec64_macro(out_dtype)

    @T.macro
    def combine_vec_block(scratch, s_ub, y_ub, y_out, vec_idx, s_dyn, scale_f32):
        T.copy(scratch[vec_idx, :cores, :64], s_ub[: cores * 64])
        with T.SimdVF():
            a0 = S.alloc_var(T.float32)
            a1 = S.alloc_var(T.float32)
            a0 = S.vld(s_ub[0])
            a1 = S.vld(s_ub[64])
            for c_idx in T.serial(1, cores // 2):
                a0 = combine(a0, S.vld(s_ub[c_idx * 128]))
                a1 = combine(a1, S.vld(s_ub[c_idx * 128 + 64]))
            val = combine(a0, a1)
            if cores % 2 == 1:
                val = combine(val, S.vld(s_ub[(cores - 1) * 64]))
            store_vec(y_ub, T.int64(0), scale_vec(val, S.vdup(scale_f32, T.float32)))
        off_y = vec_idx * 64
        vy = T.min(T.int64(64), s_dyn - off_y)
        T.copy(y_ub[:vy], y_out[slice(off_y, off_y + vy)])

    return combine_vec_block


def _splitr_reduce_phase_macro(in_dtype: str, is_max: bool, cores: int):
    accum_rows = _strided_accum_rows_macro(in_dtype, is_max, True)
    merge_reset = _merge_reset_ub_macro(is_max)

    @T.macro
    def run_splitr_reduce(x_flat, x_ub, acc_ub, blk_ub, core, r_dyn, s_dyn, r_blk, n_batches, super_k):
        init_scalar = -T.infinity('float32') if is_max else T.float32(0.0)
        r_per = T.ceildiv(r_dyn, cores)
        r_start = core * r_per
        r_end = T.min(r_dyn, r_start + r_per)
        cnt = T.alloc_var('int64', init=T.int64(0))
        for batch in T.Pipelined(n_batches, num_stages=2):
            rb0 = r_start + batch * r_blk
            if rb0 < r_end:
                valid_r = T.min(r_blk, r_end - rb0)
                base_off = rb0 * s_dyn
                elems = valid_r * s_dyn
                T.copy(x_flat[slice(base_off, base_off + elems)], x_ub[:elems])
                accum_rows(x_ub, blk_ub, valid_r, s_dyn, init_scalar)
                cnt = cnt + 1
                if cnt == super_k:
                    merge_reset(acc_ub, blk_ub, s_dyn, init_scalar)
                    cnt = T.int64(0)
        merge_reset(acc_ub, blk_ub, s_dyn, init_scalar)

    return run_splitr_reduce


@tilelang.jit(out_idx=None, pass_configs=_STRIDED_PASS_CONFIGS)
def get_strided_splitr_kernel(op: str, in_dtype: str, out_dtype: str, cores: int, pow2_mean: bool):
    r_dyn = T.dynamic('r', dtype='int64')
    s_dyn = T.dynamic('s', dtype='int64')
    nv_dyn = T.dynamic('nv', dtype='int64')
    tile_elems = 16384 if in_dtype == 'float32' else 32768
    is_max = op == 'max'
    run_reduce = _splitr_reduce_phase_macro(in_dtype, is_max, cores)
    restore_b16 = _splitr_restore_b16_macro(in_dtype)
    combine_vec = _splitr_combine_vec_macro(op, out_dtype, cores, pow2_mean)

    @T.prim_func
    def strided_splitr_simd(
        x_in: T.Tensor((r_dyn, s_dyn), in_dtype),
        scratch: T.Tensor((nv_dyn, cores, 64), 'float32'),
        y_out: T.Tensor((s_dyn,), out_dtype),
        r_blk: T.int64,
        n_batches: T.int64,
        super_k: T.int64,
        scale_f32: T.float32,
    ):
        x_flat = T.reshape(x_in, (r_dyn * s_dyn,))
        with T.Kernel(cores) as core:
            x_ub = T.alloc_shared((tile_elems + 128,), in_dtype)
            acc_ub = T.alloc_shared((2048 + 128,), 'float32')
            blk_ub = T.alloc_shared((2048 + 128,), 'float32')
            s_ub = T.alloc_shared((cores * 64,), 'float32')
            y_ub = T.alloc_shared((128,), out_dtype)
            T.annotate_buffer_versions({x_ub: 2})
            init_scalar = -T.infinity('float32') if is_max else T.float32(0.0)
            n_vec64 = T.ceildiv(s_dyn, 64)
            rc.init_acc_ub(acc_ub, s_dyn, init_scalar)
            rc.init_acc_ub(blk_ub, s_dyn, init_scalar)
            run_reduce(x_flat, x_ub, acc_ub, blk_ub, core, r_dyn, s_dyn, r_blk, n_batches, super_k)
            restore_b16(acc_ub, s_dyn)
            for idx in T.serial(n_vec64):
                T.copy(acc_ub[slice(idx * 64, (idx + 1) * 64)], scratch[idx, core, :64])
            T.ascend_pipe_barrier('PIPE_MTE3')
            T.ascend_sync_inter_arrive('PIPE_MTE3', 0)
            T.ascend_sync_inter_wait('PIPE_S', 0)
            for v_step in T.serial(T.ceildiv(n_vec64, cores)):
                v_idx = v_step * cores + core
                if v_idx < n_vec64:
                    combine_vec(scratch, s_ub, y_ub, y_out, v_idx, s_dyn, scale_f32)

    return strided_splitr_simd


def _strided_finalize_acc_macro(in_dtype: str, is_mean: bool, out_dtype: str):
    scale_vec = rc.scale_vec_macro(is_mean, False)
    store_vec = rc.store_vec64_macro(out_dtype)
    store_pair = rc.store_pair128_macro(out_dtype)
    if in_dtype == 'float32':

        @T.macro
        def finalize_f32_acc(acc_ub, y_ub, width, r_f32):
            with T.SimdVF():
                div_v = S.vdup(r_f32, T.float32)
                for idx in T.serial(T.ceildiv(width, 64)):
                    off = idx * 64
                    store_vec(y_ub, off, scale_vec(S.vld(acc_ub[off]), div_v))

        return finalize_f32_acc

    @T.macro
    def finalize_b16_acc(acc_ub, y_ub, width, r_f32):
        with T.SimdVF():
            div_v = S.vdup(r_f32, T.float32)
            n128 = width // 128
            rem128 = width % 128
            for idx in T.serial(n128):
                off = idx * 128
                a0 = scale_vec(S.vld(acc_ub[off]), div_v)
                a1 = scale_vec(S.vld(acc_ub[off + 64]), div_v)
                store_pair(y_ub, off, a0, a1)
            if rem128 > 0:
                base_t = n128 * 128
                for tv in T.serial(T.ceildiv(rem128, 64)):
                    off = base_t + tv * 64
                    store_vec(y_ub, off, scale_vec(S.vld(acc_ub[off]), div_v))

    return finalize_b16_acc


def _rowbatch_slice_macro(in_dtype: str, is_max: bool):
    accum_rows = _strided_accum_rows_macro(in_dtype, is_max, False)
    merge_reset = _merge_reset_ub_macro(is_max)

    @T.macro
    def run_rowbatch_slice(x_flat, x_ub, acc_ub, blk_ub, o_base, r_dyn, s_dyn, r_blk, n_batches, super_k):
        init_scalar = -T.infinity('float32') if is_max else T.float32(0.0)
        rc.init_acc_ub(acc_ub, s_dyn, init_scalar)
        rc.init_acc_ub(blk_ub, s_dyn, init_scalar)
        cnt = T.alloc_var('int64', init=T.int64(0))
        for batch in T.Pipelined(n_batches, num_stages=2):
            rb0 = batch * r_blk
            valid_r = T.min(r_blk, r_dyn - rb0)
            elems = valid_r * s_dyn
            base_off = o_base + rb0 * s_dyn
            T.copy(x_flat[slice(base_off, base_off + elems)], x_ub[:elems])
            accum_rows(x_ub, blk_ub, valid_r, s_dyn, init_scalar)
            cnt = cnt + 1
            if cnt == super_k:
                merge_reset(acc_ub, blk_ub, s_dyn, init_scalar)
                cnt = T.int64(0)
        merge_reset(acc_ub, blk_ub, s_dyn, init_scalar)

    return run_rowbatch_slice


@tilelang.jit(out_idx=None, pass_configs=_STRIDED_PASS_CONFIGS)
def get_strided_rowbatch_kernel(op: str, in_dtype: str, out_dtype: str, cores: int):
    o_dyn = T.dynamic('o', dtype='int64')
    r_dyn = T.dynamic('r', dtype='int64')
    s_dyn = T.dynamic('s', dtype='int64')
    tile_elems = 8192 if in_dtype == 'float32' else 16384
    is_max = op == 'max'
    run_slice = _rowbatch_slice_macro(in_dtype, is_max)
    finalize_acc = _strided_finalize_acc_macro(in_dtype, op == 'mean', out_dtype)

    @T.prim_func
    def strided_rowbatch_simd(
        x_in: T.Tensor((o_dyn, r_dyn, s_dyn), in_dtype),
        y_out: T.Tensor((o_dyn, s_dyn), out_dtype),
        r_blk: T.int64,
        n_batches: T.int64,
        super_k: T.int64,
        r_f32: T.float32,
    ):
        rs_dyn = r_dyn * s_dyn
        x_flat = T.reshape(x_in, (o_dyn * rs_dyn,))
        with T.Kernel(cores) as core:
            x_ub = T.alloc_shared((tile_elems + 128,), in_dtype)
            acc_ub = T.alloc_shared((2048 + 128,), 'float32')
            blk_ub = T.alloc_shared((2048 + 128,), 'float32')
            y_ub = T.alloc_shared((2048 + 128,), out_dtype)
            T.annotate_buffer_versions({x_ub: 2})
            per_core = T.ceildiv(o_dyn, cores)
            o_start = core * per_core
            o_cnt = T.max(T.int64(0), T.min(o_dyn, o_start + per_core) - o_start)
            for local_o in T.serial(o_cnt):
                o_idx = o_start + local_o
                run_slice(x_flat, x_ub, acc_ub, blk_ub, o_idx * rs_dyn, r_dyn, s_dyn, r_blk, n_batches, super_k)
                finalize_acc(acc_ub, y_ub, s_dyn, r_f32)
                T.copy(y_ub[:s_dyn], y_out[o_idx, :s_dyn])

    return strided_rowbatch_simd


def _strided_aligned_step_macro(in_dtype: str, is_max: bool):
    combine = rc.combine_vec_macro(is_max)
    if in_dtype == 'float32':

        @T.macro
        def step_aligned_f32(x_ub, acc_ub, valid_s):
            with T.SimdVF():
                for idx in T.serial(T.ceildiv(valid_s, 64)):
                    off = idx * 64
                    S.vsts(acc_ub[off], combine(S.vld(acc_ub[off]), S.vld(x_ub[off])))

        return step_aligned_f32

    @T.macro
    def step_aligned_b16(x_ub, acc_ub, valid_s):
        with T.SimdVF():
            n128 = valid_s // 128
            rem128 = valid_s % 128
            for idx in T.serial(n128):
                off = idx * 128
                pr = S.vld(x_ub[off])
                S.vsts(acc_ub[off], combine(S.vld(acc_ub[off]), S.vcvt(pr, T.float32, part=0)))
                S.vsts(acc_ub[off + 64], combine(S.vld(acc_ub[off + 64]), S.vcvt(pr, T.float32, part=1)))
            if rem128 > 0:
                base_t = n128 * 128
                for tv in T.serial(T.ceildiv(rem128, 64)):
                    off = base_t + tv * 64
                    cur = S.vcvt(S.vld(x_ub[off], dist='UNPK_B16'), T.float32, part=0)
                    S.vsts(acc_ub[off], combine(S.vld(acc_ub[off]), cur))

    return step_aligned_b16


def _aligned_task_macro(in_dtype: str, is_max: bool):
    step_row = _strided_aligned_step_macro(in_dtype, is_max)
    merge_reset = _merge_reset_ub_macro(is_max)

    @T.macro
    def run_aligned_task(x_in, x_ub, acc_ub, blk_ub, o_idx, s0, valid_s, r_dyn, super_k):
        init_scalar = -T.infinity('float32') if is_max else T.float32(0.0)
        rc.init_acc_ub(acc_ub, valid_s, init_scalar)
        rc.init_acc_ub(blk_ub, valid_s, init_scalar)
        cnt = T.alloc_var('int64', init=T.int64(0))
        for r_idx in T.Pipelined(r_dyn, num_stages=2):
            T.copy(x_in[o_idx, r_idx, slice(s0, s0 + valid_s)], x_ub[:valid_s])
            step_row(x_ub, blk_ub, valid_s)
            cnt = cnt + 1
            if cnt == super_k:
                merge_reset(acc_ub, blk_ub, valid_s, init_scalar)
                cnt = T.int64(0)
        merge_reset(acc_ub, blk_ub, valid_s, init_scalar)

    return run_aligned_task


@tilelang.jit(out_idx=None, pass_configs=_STRIDED_PASS_CONFIGS)
def get_strided_aligned_kernel(op: str, in_dtype: str, out_dtype: str, cores: int):
    o_dyn = T.dynamic('o', dtype='int64')
    r_dyn = T.dynamic('r', dtype='int64')
    s_dyn = T.dynamic('s', dtype='int64')
    tile_s = 2048 if in_dtype == 'float32' else 4096
    is_max = op == 'max'
    run_task = _aligned_task_macro(in_dtype, is_max)
    finalize_acc = _strided_finalize_acc_macro(in_dtype, op == 'mean', out_dtype)

    @T.prim_func
    def strided_aligned_simd(
        x_in: T.Tensor((o_dyn, r_dyn, s_dyn), in_dtype),
        y_out: T.Tensor((o_dyn, s_dyn), out_dtype),
        super_k: T.int64,
        r_f32: T.float32,
    ):
        with T.Kernel(cores) as core:
            x_ub = T.alloc_shared((tile_s + 128,), in_dtype)
            acc_ub = T.alloc_shared((tile_s + 128,), 'float32')
            blk_ub = T.alloc_shared((tile_s + 128,), 'float32')
            y_ub = T.alloc_shared((tile_s + 128,), out_dtype)
            T.annotate_buffer_versions({x_ub: 2})
            s_blocks = T.ceildiv(s_dyn, tile_s)
            total_tasks = o_dyn * s_blocks
            tasks_per_core = T.ceildiv(total_tasks, cores)
            task_start = core * tasks_per_core
            task_cnt = T.max(T.int64(0), T.min(total_tasks, task_start + tasks_per_core) - task_start)
            for local_t in T.serial(task_cnt):
                task = task_start + local_t
                o_idx = task // s_blocks
                s0 = (task % s_blocks) * tile_s
                valid_s = T.min(T.int64(tile_s), s_dyn - s0)
                run_task(x_in, x_ub, acc_ub, blk_ub, o_idx, s0, valid_s, r_dyn, super_k)
                finalize_acc(acc_ub, y_ub, valid_s, r_f32)
                T.copy(y_ub[:valid_s], y_out[o_idx, slice(s0, s0 + valid_s)])

    return strided_aligned_simd
