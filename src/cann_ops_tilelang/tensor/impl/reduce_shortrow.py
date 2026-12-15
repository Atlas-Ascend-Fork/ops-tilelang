# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

from . import reduce_common as rc

_SHORTROW_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}


def _pack_r8_batch_macro(is_max: bool, is_mean: bool, out_dtype: str):
    combine = rc.combine_vec_macro(is_max)
    load_pair = rc.load_b16_pair_macro(is_max)
    norm_zero = rc.norm_sum_zero_macro(is_max)
    scale_vec = rc.scale_vec_macro(is_mean, True)
    store_vec = rc.store_vec64_macro(out_dtype)

    @T.macro
    def run_pack_r8_batch(x_ub, y_ub, vm):
        with T.SimdVF():
            inv8 = S.vdup(T.float32(0.125), T.float32)
            zero_v = S.vdup(T.float32(0.0), T.float32)
            m = S.alloc_local((4,), T.float32)
            for grp in T.serial(T.ceildiv(vm, 64)):
                off = grp * 512
                for i in T.unroll(4, explicit=True):
                    m[i] = load_pair(x_ub, off + i * 128)
                for i in T.unroll(2, explicit=True):
                    ei, oi = S.vdintlv(m[2 * i], m[2 * i + 1])
                    m[i] = combine(ei, oi)
                ef, of = S.vdintlv(m[0], m[1])
                store_vec(y_ub, grp * 64, scale_vec(norm_zero(combine(ef, of), zero_v), inv8))

    return run_pack_r8_batch


@tilelang.jit(out_idx=None, pass_configs=_SHORTROW_PASS_CONFIGS)
def get_last_dim_pack_r8_kernel(op: str, in_dtype: str, out_dtype: str, cores: int):
    m_dyn = T.dynamic('m', dtype='int64')
    run_batch = _pack_r8_batch_macro(op == 'max', op == 'mean', out_dtype)

    @T.prim_func
    def last_dim_pack_r8_simd(x_in: T.Tensor((m_dyn, 8), in_dtype), y_out: T.Tensor((m_dyn,), out_dtype)):
        x_flat = T.reshape(x_in, (m_dyn * 8,))
        with T.Kernel(cores) as core:
            x_ub = T.alloc_shared((16384 + 512,), in_dtype)
            y_ub = T.alloc_shared((2048 + 64,), out_dtype)
            T.annotate_buffer_versions({x_ub: 2, y_ub: 2})
            n_g64 = T.ceildiv(m_dyn, 64)
            base_g = n_g64 // cores
            rem_g = n_g64 % cores
            g_start = core * base_g + T.min(core, rem_g)
            g_cnt = base_g + T.Select(core < rem_g, T.int64(1), T.int64(0))
            row_start = g_start * 64
            row_end = T.min(m_dyn, (g_start + g_cnt) * 64)
            row_cnt = T.max(T.int64(0), row_end - row_start)
            for batch in T.Pipelined(T.ceildiv(row_cnt, 2048), num_stages=2):
                m0 = row_start + batch * 2048
                vm = T.min(T.int64(2048), row_end - m0)
                T.copy(x_flat[slice(m0 * 8, (m0 + vm) * 8)], x_ub[: vm * 8])
                run_batch(x_ub, y_ub, vm)
                T.copy(y_ub[:vm], y_out[slice(m0, m0 + vm)])

    return last_dim_pack_r8_simd


def _vcg_load_vec_macro(in_dtype: str, is_max: bool):
    if in_dtype != 'float32':
        return rc.load_b16_pair_macro(is_max)

    @T.macro
    def load_f32_vec(x_ub, off):
        return S.vld(x_ub[off])

    return load_f32_vec


def _vcg_four_rows_macro(in_dtype: str, is_max: bool):
    combine = rc.combine_vec_macro(is_max)
    load_vec = _vcg_load_vec_macro(in_dtype, is_max)
    step = 64 if in_dtype == 'float32' else 128

    @T.macro
    def reduce_four(x_ub, o0, r_dyn, out_slot):
        r = S.alloc_local((4,), T.float32)
        for i in T.unroll(4, explicit=True):
            r[i] = load_vec(x_ub, o0 + i * r_dyn)
        for k in T.serial(1, r_dyn // step):
            koff = k * step
            for i in T.unroll(4, explicit=True):
                r[i] = combine(r[i], load_vec(x_ub, o0 + i * r_dyn + koff))
        for i in T.unroll(2, explicit=True):
            ei, oi = S.vdintlv(r[2 * i], r[2 * i + 1])
            r[i] = combine(ei, oi)
        ec, oc = S.vdintlv(r[0], r[1])
        out_slot[0] = combine(ec, oc)

    return reduce_four


def _vcg_group_collapse_macro(is_max: bool):
    combine = rc.combine_vec_macro(is_max)
    if is_max:

        @T.macro
        def vcg_max_pair(b0, b1):
            eg, og = S.vdintlv(b0, b1)
            return S.vcgmax(combine(eg, og))

        return vcg_max_pair

    @T.macro
    def vcg_add_pair(b0, b1):
        eg, og = S.vdintlv(b0, b1)
        return S.vcgadd(combine(eg, og))

    return vcg_add_pair


def _vcg_stage1_macro(in_dtype: str, is_max: bool):
    reduce_four = _vcg_four_rows_macro(in_dtype, is_max)
    vcg_pair = _vcg_group_collapse_macro(is_max)

    @T.macro
    def run_vcg_stage1(x_ub, tmp_ub, vm, r_dyn):
        with T.SimdVF():
            mask8 = S.update_mask(8, 32)
            slot0 = S.alloc_local((1,), T.float32)
            slot1 = S.alloc_local((1,), T.float32)
            for grp in T.serial(T.ceildiv(vm, 8)):
                base = (grp * 8) * r_dyn
                reduce_four(x_ub, base, r_dyn, slot0)
                reduce_four(x_ub, base + 4 * r_dyn, r_dyn, slot1)
                S.vsts(tmp_ub[grp * 8], vcg_pair(slot0[0], slot1[0]), mask=mask8)

    return run_vcg_stage1


@tilelang.jit(out_idx=None, pass_configs=_SHORTROW_PASS_CONFIGS)
def get_last_dim_vcg_shortrow_kernel(op: str, in_dtype: str, out_dtype: str, cores: int, pow2_mean: bool):
    m_dyn = T.dynamic('m', dtype='int64')
    r_dyn = T.dynamic('r', dtype='int64')
    tile_elems = 16384 if in_dtype == 'float32' else 32768
    run_stage1 = _vcg_stage1_macro(in_dtype, op == 'max')
    finalize_buf = rc.finalize_buf_macro(op == 'mean', pow2_mean, out_dtype, op != 'max')

    @T.prim_func
    def last_dim_vcg_shortrow_simd(
        x_in: T.Tensor((m_dyn, r_dyn), in_dtype),
        y_out: T.Tensor((m_dyn,), out_dtype),
        bm: T.int64,
        scale_f32: T.float32,
    ):
        x_flat = T.reshape(x_in, (m_dyn * r_dyn,))
        with T.Kernel(cores) as core:
            x_ub = T.alloc_shared((tile_elems + 128,), in_dtype)
            tmp_ub = T.alloc_shared((256 + 64,), 'float32')
            y_ub = T.alloc_shared((256 + 64,), out_dtype)
            T.annotate_buffer_versions({x_ub: 2, y_ub: 2})
            n_g8 = T.ceildiv(m_dyn, 8)
            base_g = n_g8 // cores
            rem_g = n_g8 % cores
            g_start = core * base_g + T.min(core, rem_g)
            g_cnt = base_g + T.Select(core < rem_g, T.int64(1), T.int64(0))
            row_start = g_start * 8
            row_end = T.min(m_dyn, (g_start + g_cnt) * 8)
            row_cnt = T.max(T.int64(0), row_end - row_start)
            for batch in T.Pipelined(T.ceildiv(row_cnt, bm), num_stages=2):
                m0 = row_start + batch * bm
                vm = T.min(bm, row_end - m0)
                T.copy(x_flat[slice(m0 * r_dyn, (m0 + vm) * r_dyn)], x_ub[: vm * r_dyn])
                run_stage1(x_ub, tmp_ub, vm, r_dyn)
                T.ascend_pipe_barrier('PIPE_V')
                with T.SimdVF():
                    finalize_buf(tmp_ub, y_ub, vm, scale_f32)
                T.copy(y_ub[:vm], y_out[slice(m0, m0 + vm)])

    return last_dim_vcg_shortrow_simd


def _tiny_scalar_row_macro(is_max: bool, is_mean: bool, out_dtype: str):
    if is_max:

        @T.macro
        def run_row_max(x_ub, y_ub, row_idx, r_dyn, r_f32):
            acc = T.alloc_var('float32', init=-T.infinity('float32'))
            base = row_idx * r_dyn
            for col in T.serial(r_dyn):
                acc = rc.scalar_nan_max(acc, T.cast(x_ub[base + col], 'float32'))
            y_ub[row_idx] = T.cast(acc, out_dtype)

        return run_row_max

    @T.macro
    def run_row_sum(x_ub, y_ub, row_idx, r_dyn, r_f32):
        acc = T.alloc_var('float32', init=T.float32(0.0))
        base = row_idx * r_dyn
        for b0 in T.serial(T.ceildiv(r_dyn, 32)):
            blk = T.alloc_var('float32', init=T.float32(0.0))
            c0 = b0 * 32
            cnt = T.min(T.int64(32), r_dyn - c0)
            for dc in T.serial(cnt):
                blk = blk + T.cast(x_ub[base + c0 + dc], 'float32')
            acc = acc + blk
        if is_mean:
            acc = rc.scalar_safe_div(acc, r_f32)
        y_ub[row_idx] = T.cast(acc, out_dtype)

    return run_row_sum


@tilelang.jit(out_idx=None, pass_configs=_SHORTROW_PASS_CONFIGS)
def get_tiny_last_dim_scalar_kernel(op: str, in_dtype: str, out_dtype: str):
    m_dyn = T.dynamic('m', dtype='int64')
    r_dyn = T.dynamic('r', dtype='int64')
    run_row = _tiny_scalar_row_macro(op == 'max', op == 'mean', out_dtype)

    @T.prim_func
    def tiny_last_dim_scalar_1core(
        x_src: T.Tensor((m_dyn, r_dyn), in_dtype),
        y_dst: T.Tensor((m_dyn,), out_dtype),
        r_f32: T.float32,
    ):
        x_flat = T.reshape(x_src, (m_dyn * r_dyn,))
        with T.Kernel(1) as _core:
            x_ub = T.alloc_shared((1024,), in_dtype)
            y_ub = T.alloc_shared((256,), out_dtype)
            T.copy(x_flat[: m_dyn * r_dyn], x_ub[: m_dyn * r_dyn])
            for rr in T.serial(m_dyn):
                run_row(x_ub, y_ub, rr, r_dyn, r_f32)
            T.copy(y_ub[:m_dyn], y_dst[:m_dyn])

    return tiny_last_dim_scalar_1core


def _multirow_batch_macro(op: str, in_dtype: str, out_dtype: str, pow2_mean: bool):
    is_max = op == 'max'
    reduce_span = rc.reduce_span_macro(in_dtype, is_max)
    collapse = rc.collapse_vec_macro(is_max)
    finalize_buf = rc.finalize_buf_macro(op == 'mean', pow2_mean, out_dtype)

    @T.macro
    def run_multirow_batch(x_ub, tmp_ub, y_ub, vm, r_dyn, scale_f32):
        init_scalar = -T.infinity('float32') if is_max else T.float32(0.0)
        with T.SimdVF():
            ident = S.vdup(init_scalar, T.float32)
            acc_slot = S.alloc_local((1,), T.float32)
            for rr in T.serial(vm):
                acc_slot[0] = ident
                reduce_span(x_ub, rr * r_dyn, r_dyn, ident, acc_slot)
                S.vsts(tmp_ub[rr], collapse(acc_slot[0]), dist='ONEPT_B32')
        T.ascend_pipe_barrier('PIPE_V')
        with T.SimdVF():
            finalize_buf(tmp_ub, y_ub, vm, scale_f32)

    return run_multirow_batch


@tilelang.jit(out_idx=None, pass_configs=_SHORTROW_PASS_CONFIGS)
def get_last_dim_multirow_kernel(op: str, in_dtype: str, out_dtype: str, cores: int, pow2_mean: bool):
    m_dyn = T.dynamic('m', dtype='int64')
    r_dyn = T.dynamic('r', dtype='int64')
    tile_elems = 16384 if in_dtype == 'float32' else 32768
    run_batch = _multirow_batch_macro(op, in_dtype, out_dtype, pow2_mean)

    @T.prim_func
    def last_dim_multirow_simd(
        x_src: T.Tensor((m_dyn, r_dyn), in_dtype),
        y_dst: T.Tensor((m_dyn,), out_dtype),
        batch_m: T.int64,
        scale_val: T.float32,
    ):
        x_flat = T.reshape(x_src, (m_dyn * r_dyn,))
        with T.Kernel(cores) as core:
            x_ub = T.alloc_shared((tile_elems + 128,), in_dtype)
            tmp_ub = T.alloc_shared((256 + 64,), 'float32')
            y_ub = T.alloc_shared((256 + 64,), out_dtype)
            T.annotate_buffer_versions({x_ub: 2, y_ub: 2})
            base_m = m_dyn // cores
            rem_m = m_dyn % cores
            row_start = core * base_m + T.min(core, rem_m)
            row_cnt = base_m + T.Select(core < rem_m, T.int64(1), T.int64(0))
            for batch in T.Pipelined(T.ceildiv(row_cnt, batch_m), num_stages=2):
                m0 = row_start + batch * batch_m
                vm = T.min(batch_m, row_start + row_cnt - m0)
                base_x = m0 * r_dyn
                elems = vm * r_dyn
                T.copy(x_flat[slice(base_x, base_x + elems)], x_ub[:elems])
                run_batch(x_ub, tmp_ub, y_ub, vm, r_dyn, scale_val)
                T.copy(y_ub[:vm], y_dst[slice(m0, m0 + vm)])

    return last_dim_multirow_simd
