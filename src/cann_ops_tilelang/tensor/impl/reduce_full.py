# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

from . import reduce_common as rc

_FULL_SIMD_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}
_FULL_SIMT_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}


def _full_wave_body_macro(in_dtype: str, is_max: bool, tile_n: int):
    combine = rc.combine_vec_macro(is_max)
    if in_dtype == 'float32':

        @T.macro
        def run_wave_f32(x_ub, acc_ub, init_scalar):
            with T.SimdVF():
                ident = S.vdup(init_scalar, T.float32)
                a0 = S.alloc_var(T.float32)
                a1 = S.alloc_var(T.float32)
                a0 = ident
                a1 = ident
                for idx in T.serial(tile_n // 128):
                    a0 = combine(a0, S.vld(x_ub[idx * 128]))
                    a1 = combine(a1, S.vld(x_ub[idx * 128 + 64]))
                S.vsts(acc_ub[0], combine(S.vld(acc_ub[0]), combine(a0, a1)))

        return run_wave_f32

    load_pair = rc.load_b16_pair_macro(is_max)

    @T.macro
    def run_wave_b16(x_ub, acc_ub, init_scalar):
        with T.SimdVF():
            ident = S.vdup(init_scalar, T.float32)
            a0 = S.alloc_var(T.float32)
            a1 = S.alloc_var(T.float32)
            a0 = ident
            a1 = ident
            for idx in T.serial(tile_n // 256):
                a0 = combine(a0, load_pair(x_ub, idx * 256))
                a1 = combine(a1, load_pair(x_ub, idx * 256 + 128))
            S.vsts(acc_ub[0], combine(S.vld(acc_ub[0]), combine(a0, a1)))

    return run_wave_b16


def _full_tail_macro(in_dtype: str, is_max: bool, cores: int):
    reduce_span = rc.reduce_span_macro(in_dtype, is_max)

    @T.macro
    def run_full_tail(x_in, x_ub, acc_ub, core, tail_base, rem, init_scalar):
        per = T.ceildiv(T.ceildiv(rem, 128), cores) * 128
        c0 = core * per
        if c0 < rem:
            cvalid = T.min(per, rem - c0)
            T.copy(x_in[slice(tail_base + c0, tail_base + c0 + cvalid)], x_ub[:cvalid])
            with T.SimdVF():
                ident = S.vdup(init_scalar, T.float32)
                acc_slot = S.alloc_local((1,), T.float32)
                acc_slot[0] = S.vld(acc_ub[0])
                reduce_span(x_ub, T.int64(0), cvalid, ident, acc_slot)
                S.vsts(acc_ub[0], acc_slot[0])

    return run_full_tail


def _full_final_combine_macro(op: str, out_dtype: str, cores: int):
    combine = rc.combine_vec_macro(op == 'max')
    collapse = rc.collapse_vec_macro(op == 'max')
    scale_vec = rc.scale_vec_macro(op == 'mean', False)
    store_vec = rc.store_vec64_macro(out_dtype)

    @T.macro
    def combine_all_cores(scratch, all_ub, res_ub, y_out, n_f32):
        T.copy(scratch[:cores, :64], all_ub)
        with T.SimdVF():
            acc = S.alloc_var(T.float32)
            acc = S.vld(all_ub[0, 0])
            for c_idx in T.serial(1, cores):
                acc = combine(acc, S.vld(all_ub[c_idx, 0]))
            sv = scale_vec(collapse(acc), S.vdup(n_f32, T.float32))
            store_vec(res_ub, T.int64(0), sv)
        T.copy(res_ub[:1], y_out[:1])

    return combine_all_cores


@tilelang.jit(out_idx=None, pass_configs=_FULL_SIMD_PASS_CONFIGS)
def get_full_tensor_multicore_kernel(op: str, in_dtype: str, out_dtype: str, cores: int):
    n_dyn = T.dynamic('n', dtype='int64')
    tile_n = 16384 if in_dtype == 'float32' else 32768
    is_max = op == 'max'
    run_wave = _full_wave_body_macro(in_dtype, is_max, tile_n)
    run_tail = _full_tail_macro(in_dtype, is_max, cores)
    combine_all = _full_final_combine_macro(op, out_dtype, cores)

    @T.prim_func
    def full_tensor_multicore_simd(
        x_in: T.Tensor((n_dyn,), in_dtype),
        scratch: T.Tensor((cores, 64), 'float32'),
        y_out: T.Tensor((1,), out_dtype),
        n_f32: T.float32,
    ):
        with T.Kernel(cores) as core:
            x_ub = T.alloc_shared((tile_n + 128,), in_dtype)
            acc_ub = T.alloc_shared((64,), 'float32')
            all_ub = T.alloc_shared((cores, 64), 'float32')
            res_ub = T.alloc_shared((64,), out_dtype)
            T.annotate_buffer_versions({x_ub: 2})
            init_scalar = -T.infinity('float32') if is_max else T.float32(0.0)
            with T.SimdVF():
                S.vsts(acc_ub[0], S.vdup(init_scalar, T.float32))
            waves = n_dyn // (cores * tile_n)
            for wave in T.Pipelined(waves, num_stages=2):
                off0 = (wave * cores + core) * tile_n
                T.copy(x_in[slice(off0, off0 + tile_n)], x_ub[:tile_n])
                run_wave(x_ub, acc_ub, init_scalar)
            tail_base = waves * cores * tile_n
            rem = n_dyn - tail_base
            for _ in T.Pipelined(T.Select(rem > 0, T.int64(1), T.int64(0)), num_stages=2):
                run_tail(x_in, x_ub, acc_ub, core, tail_base, rem, init_scalar)
            T.copy(acc_ub, scratch[core, :64])
            T.ascend_pipe_barrier('PIPE_MTE3')
            T.ascend_sync_inter_arrive('PIPE_MTE3', 0)
            T.ascend_sync_inter_wait('PIPE_S', 0)
            if core == 0:
                combine_all(scratch, all_ub, res_ub, y_out, n_f32)

    return full_tensor_multicore_simd


def _full_1core_loop_macro(in_dtype: str, is_max: bool, tile_n: int):
    combine = rc.combine_vec_macro(is_max)
    reduce_span = rc.reduce_span_macro(in_dtype, is_max)

    @T.macro
    def run_1core_tiles(x_in, x_ub, acc_ub, blk_ub, n_dyn, super_k, init_scalar):
        cnt = T.alloc_var('int64', init=T.int64(0))
        for tile_idx in T.Pipelined(T.ceildiv(n_dyn, tile_n), num_stages=2):
            off0 = tile_idx * tile_n
            valid = T.min(T.int64(tile_n), n_dyn - off0)
            T.copy(x_in[slice(off0, off0 + valid)], x_ub[:valid])
            with T.SimdVF():
                ident = S.vdup(init_scalar, T.float32)
                acc_slot = S.alloc_local((1,), T.float32)
                acc_slot[0] = S.vld(blk_ub[0])
                reduce_span(x_ub, T.int64(0), valid, ident, acc_slot)
                S.vsts(blk_ub[0], acc_slot[0])
            cnt = cnt + 1
            if cnt == super_k:
                T.ascend_pipe_barrier('PIPE_V')
                with T.SimdVF():
                    S.vsts(acc_ub[0], combine(S.vld(acc_ub[0]), S.vld(blk_ub[0])))
                    S.vsts(blk_ub[0], S.vdup(init_scalar, T.float32))
                T.ascend_pipe_barrier('PIPE_V')
                cnt = T.int64(0)
        T.ascend_pipe_barrier('PIPE_V')
        with T.SimdVF():
            S.vsts(acc_ub[0], combine(S.vld(acc_ub[0]), S.vld(blk_ub[0])))
        T.ascend_pipe_barrier('PIPE_V')

    return run_1core_tiles


@tilelang.jit(out_idx=None, pass_configs=_FULL_SIMD_PASS_CONFIGS)
def get_full_tensor_1core_kernel(op: str, in_dtype: str, out_dtype: str):
    n_dyn = T.dynamic('n', dtype='int64')
    tile_n = 8192 if in_dtype == 'float32' else 16384
    is_max = op == 'max'
    run_tiles = _full_1core_loop_macro(in_dtype, is_max, tile_n)
    collapse = rc.collapse_vec_macro(is_max)
    scale_vec = rc.scale_vec_macro(op == 'mean', False)
    store_vec = rc.store_vec64_macro(out_dtype)

    @T.prim_func
    def full_tensor_1core_simd(
        x_in: T.Tensor((n_dyn,), in_dtype),
        y_out: T.Tensor((1,), out_dtype),
        super_k: T.int64,
        n_f32: T.float32,
    ):
        with T.Kernel(1) as _core:
            x_ub = T.alloc_shared((tile_n + 128,), in_dtype)
            acc_ub = T.alloc_shared((64,), 'float32')
            blk_ub = T.alloc_shared((64,), 'float32')
            res_ub = T.alloc_shared((64,), out_dtype)
            T.annotate_buffer_versions({x_ub: 2})
            init_scalar = -T.infinity('float32') if is_max else T.float32(0.0)
            with T.SimdVF():
                ident = S.vdup(init_scalar, T.float32)
                S.vsts(acc_ub[0], ident)
                S.vsts(blk_ub[0], ident)
            T.ascend_pipe_barrier('PIPE_V')
            run_tiles(x_in, x_ub, acc_ub, blk_ub, n_dyn, super_k, init_scalar)
            with T.SimdVF():
                sv = scale_vec(collapse(S.vld(acc_ub[0])), S.vdup(n_f32, T.float32))
                store_vec(res_ub, T.int64(0), sv)
            T.copy(res_ub[:1], y_out[:1])

    return full_tensor_1core_simd


def _ors_simt_lane_macro(is_max: bool, is_mean: bool, out_dtype: str):
    if is_max:

        @T.macro
        def reduce_ors_max(x_in, y_out, out_idx, out_len, r_dyn, s_dyn, r_blk, n_blks, r_f32):
            if out_idx < out_len:
                o_idx = out_idx // s_dyn
                s_idx = out_idx % s_dyn
                acc = T.alloc_var('float32', init=-T.infinity('float32'))
                for r_idx in T.serial(r_dyn):
                    acc = rc.scalar_nan_max(acc, T.cast(x_in[o_idx, r_idx, s_idx], 'float32'))
                y_out[o_idx, s_idx] = T.cast(acc, out_dtype)

        return reduce_ors_max

    @T.macro
    def reduce_ors_sum(x_in, y_out, out_idx, out_len, r_dyn, s_dyn, r_blk, n_blks, r_f32):
        if out_idx < out_len:
            o_idx = out_idx // s_dyn
            s_idx = out_idx % s_dyn
            acc = T.alloc_var('float32', init=T.float32(0.0))
            for b0 in T.serial(n_blks):
                blk = T.alloc_var('float32', init=T.float32(0.0))
                r_start = b0 * r_blk
                cnt = T.min(r_blk, r_dyn - r_start)
                for dr in T.serial(cnt):
                    blk = blk + T.cast(x_in[o_idx, r_start + dr, s_idx], 'float32')
                acc = acc + blk
            if is_mean:
                acc = rc.scalar_safe_div(acc, r_f32)
            y_out[o_idx, s_idx] = T.cast(acc, out_dtype)

    return reduce_ors_sum


@tilelang.jit(out_idx=None, pass_configs=_FULL_SIMT_PASS_CONFIGS)
def get_ors_simt_kernel(op: str, in_dtype: str, out_dtype: str, cores: int):
    o_dyn = T.dynamic('o', dtype='int64')
    r_dyn = T.dynamic('r', dtype='int64')
    s_dyn = T.dynamic('s', dtype='int64')
    threads = 256
    run_lane = _ors_simt_lane_macro(op == 'max', op == 'mean', out_dtype)

    @T.prim_func
    def reduce_ors_simt(
        x_in: T.Tensor((o_dyn, r_dyn, s_dyn), in_dtype),
        y_out: T.Tensor((o_dyn, s_dyn), out_dtype),
        r_blk: T.int64,
        n_blks: T.int64,
        r_f32: T.float32,
    ):
        with T.Kernel(cores) as core, T.SimtVF(threads=threads):
            out_len = o_dyn * s_dyn
            for wave in T.serial(T.ceildiv(out_len, cores * threads)):
                for lane in T.Parallel(threads):
                    out_idx = (wave * cores + core) * threads + lane
                    run_lane(x_in, y_out, out_idx, out_len, r_dyn, s_dyn, r_blk, n_blks, r_f32)

    return reduce_ors_simt


def _scale_exact_chunk_macro(out_dtype: str):
    store_vec = rc.store_vec64_macro(out_dtype)

    @T.macro
    def run_scale_chunk(src_ub, dst_ub, valid, i_hi, i_mid):
        with T.SimdVF():
            mask_abs = T.reinterpret(S.vdup(T.uint32(0x7FFFFFFF), T.uint32), 'uint16x128')
            mask_hi = T.reinterpret(S.vdup(T.uint32(0xFFFFF000), T.uint32), 'uint16x128')
            thresh_up = S.vdup(T.float32(1.0842021724855044e-19), T.float32)
            up_v = S.vdup(T.float32(18446744073709551616.0), T.float32)
            dn_v = S.vdup(T.float32(5.421010862427522e-20), T.float32)
            zero_v = S.vdup(T.float32(0.0), T.float32)
            inf_v = S.vdup(T.infinity('float32'), T.float32)
            i_hi_v = S.vdup(i_hi, T.float32)
            i_mid_v = S.vdup(i_mid, T.float32)
            for idx in T.serial(T.ceildiv(valid, 64)):
                off = idx * 64
                a = S.vld(src_ub[off])
                a_abs = T.reinterpret(S.vand(T.reinterpret(a, 'uint16x128'), mask_abs), 'float32x64')
                need_up = S.vcmp(a_abs, thresh_up, op='lt')
                a_w = S.vsel(S.vmul(a, up_v), a, need_up)
                a_hi = T.reinterpret(S.vand(T.reinterpret(a_w, 'uint16x128'), mask_hi), 'float32x64')
                a_lo = S.vsub(a_w, a_hi)
                res_w = S.vadd(S.vmul(a_hi, i_hi_v), S.vadd(S.vmul(a_lo, i_hi_v), S.vmul(a_w, i_mid_v)))
                res = S.vsel(S.vmul(res_w, dn_v), res_w, need_up)
                a_w_abs = T.reinterpret(S.vand(T.reinterpret(a_w, 'uint16x128'), mask_abs), 'float32x64')
                res1 = S.vsel(res, a, S.vcmp(a_w_abs, zero_v, op='gt'))
                final = S.vsel(res1, a, S.vcmp(a_abs, inf_v, op='lt'))
                store_vec(dst_ub, off, final)

    return run_scale_chunk


@tilelang.jit(out_idx=None, pass_configs=_FULL_SIMD_PASS_CONFIGS)
def get_scale_exact_r_kernel(out_dtype: str):
    n_dyn = T.dynamic('n', dtype='int64')
    chunk = 4096
    run_chunk = _scale_exact_chunk_macro(out_dtype)

    @T.prim_func
    def scale_exact_r_simd(
        y_sum: T.Tensor((n_dyn,), 'float32'),
        y_out: T.Tensor((n_dyn,), out_dtype),
        i_hi: T.float32,
        i_mid: T.float32,
    ):
        with T.Kernel(1) as _core:
            src_ub = T.alloc_shared((chunk + 64,), 'float32')
            dst_ub = T.alloc_shared((chunk + 64,), out_dtype)
            for blk in T.serial(T.ceildiv(n_dyn, chunk)):
                off0 = blk * chunk
                valid = T.min(T.int64(chunk), n_dyn - off0)
                T.copy(y_sum[slice(off0, off0 + valid)], src_ub[:valid])
                run_chunk(src_ub, dst_ub, valid, i_hi, i_mid)
                T.copy(dst_ub[:valid], y_out[slice(off0, off0 + valid)])

    return scale_exact_r_simd
