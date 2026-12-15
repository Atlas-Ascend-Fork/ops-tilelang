# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

from . import reduce_common as rc

_LONGROW_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}


def _longrow_step_macro(in_dtype: str, is_max: bool):
    reduce_span = rc.reduce_span_macro(in_dtype, is_max)
    collapse = rc.collapse_vec_macro(is_max)

    @T.macro
    def run_longrow_tile(x_ub, acc_ub, out_f32_ub, valid, tile_idx, num_tiles, lr, init_scalar):
        with T.SimdVF():
            ident = S.vdup(init_scalar, T.float32)
            acc_slot = S.alloc_local((1,), T.float32)
            if tile_idx == 0:
                acc_slot[0] = ident
            else:
                acc_slot[0] = S.vld(acc_ub[0])
            reduce_span(x_ub, T.int64(0), valid, ident, acc_slot)
            if tile_idx + 1 < num_tiles:
                S.vsts(acc_ub[0], acc_slot[0])
            else:
                S.vsts(out_f32_ub[lr], collapse(acc_slot[0]), dist='ONEPT_B32')

    return run_longrow_tile


def _longrow_chunk_macro(in_dtype: str, is_max: bool):
    tile_r = 16384 if in_dtype == 'float32' else 32768
    run_tile = _longrow_step_macro(in_dtype, is_max)

    @T.macro
    def run_longrow_chunk(x_in, x_ub, acc_ub, out_f32_ub, ch_start, ch_rows, r_dyn, num_tiles):
        init_scalar = -T.infinity('float32') if is_max else T.float32(0.0)
        for step in T.Pipelined(ch_rows * num_tiles, num_stages=2):
            lr = step // num_tiles
            t_idx = step % num_tiles
            col0 = t_idx * tile_r
            valid = T.min(T.int64(tile_r), r_dyn - col0)
            T.copy(x_in[ch_start + lr, slice(col0, col0 + valid)], x_ub[:valid])
            run_tile(x_ub, acc_ub, out_f32_ub, valid, t_idx, num_tiles, lr, init_scalar)

    return run_longrow_chunk


@tilelang.jit(out_idx=None, pass_configs=_LONGROW_PASS_CONFIGS)
def get_last_dim_longrow_nosplit_kernel(op: str, in_dtype: str, out_dtype: str, cores: int, pow2_mean: bool):
    m_dyn = T.dynamic('m', dtype='int64')
    r_dyn = T.dynamic('r', dtype='int64')
    tile_r = 16384 if in_dtype == 'float32' else 32768
    run_chunk = _longrow_chunk_macro(in_dtype, op == 'max')
    finalize_buf = rc.finalize_buf_macro(op == 'mean', pow2_mean, out_dtype)

    @T.prim_func
    def last_dim_longrow_nosplit_simd(
        x_in: T.Tensor((m_dyn, r_dyn), in_dtype),
        y_out: T.Tensor((m_dyn,), out_dtype),
        num_tiles: T.int64,
        scale_f32: T.float32,
    ):
        with T.Kernel(cores) as core:
            x_ub = T.alloc_shared((tile_r + 128,), in_dtype)
            acc_ub = T.alloc_shared((64,), 'float32')
            out_f32_ub = T.alloc_shared((256 + 64,), 'float32')
            y_ub = T.alloc_shared((256 + 64,), out_dtype)
            T.annotate_buffer_versions({x_ub: 2})
            base_m = m_dyn // cores
            rem_m = m_dyn % cores
            row_start = core * base_m + T.min(core, rem_m)
            row_cnt = base_m + T.Select(core < rem_m, T.int64(1), T.int64(0))
            for ch in T.serial(T.ceildiv(row_cnt, 256)):
                ch_start = row_start + ch * 256
                ch_rows = T.min(T.int64(256), row_start + row_cnt - ch_start)
                run_chunk(x_in, x_ub, acc_ub, out_f32_ub, ch_start, ch_rows, r_dyn, num_tiles)
                T.ascend_pipe_barrier('PIPE_V')
                with T.SimdVF():
                    finalize_buf(out_f32_ub, y_ub, ch_rows, scale_f32)
                T.copy(y_ub[:ch_rows], y_out[slice(ch_start, ch_start + ch_rows)])

    return last_dim_longrow_nosplit_simd


def _longrow_split_phase_macro(in_dtype: str, is_max: bool, split_groups: int):
    tile_r = 16384 if in_dtype == 'float32' else 32768
    reduce_span = rc.reduce_span_macro(in_dtype, is_max)

    @T.macro
    def run_split_phase(x_in, x_ub, acc_ub, core, full_m, rem_m, r_dyn, chunk_r):
        init_scalar = -T.infinity('float32') if is_max else T.float32(0.0)
        active_cores = T.int64(split_groups) * rem_m
        sub_row = core // split_groups
        c_start = (core % split_groups) * chunk_r
        c_end = T.min(r_dyn, c_start + chunk_r)
        c_len = T.Select(core < active_cores, T.max(T.int64(0), c_end - c_start), T.int64(0))
        with T.SimdVF():
            S.vsts(acc_ub[0], S.vdup(init_scalar, T.float32))
        for st in T.Pipelined(T.ceildiv(c_len, tile_r), num_stages=2):
            col0 = c_start + st * tile_r
            valid = T.min(T.int64(tile_r), c_end - col0)
            T.copy(x_in[full_m + sub_row, slice(col0, col0 + valid)], x_ub[:valid])
            with T.SimdVF():
                ident = S.vdup(init_scalar, T.float32)
                acc_slot = S.alloc_local((1,), T.float32)
                acc_slot[0] = S.vld(acc_ub[0])
                reduce_span(x_ub, T.int64(0), valid, ident, acc_slot)
                S.vsts(acc_ub[0], acc_slot[0])

    return run_split_phase


def _longrow_split_combine_macro(op: str, out_dtype: str, pow2_mean: bool, split_groups: int):
    combine = rc.combine_vec_macro(op == 'max')
    collapse = rc.collapse_vec_macro(op == 'max')
    scale_vec = rc.scale_vec_macro(op == 'mean', pow2_mean)
    store_vec = rc.store_vec64_macro(out_dtype)

    @T.macro
    def combine_split_row(scratch, s_ub, y_ub, y_out, core, full_m, scale_f32):
        g0 = core * split_groups
        T.copy(scratch[slice(g0 * 64, (g0 + split_groups) * 64)], s_ub[: split_groups * 64])
        with T.SimdVF():
            acc = S.alloc_var(T.float32)
            acc = S.vld(s_ub[0])
            for grp in T.serial(1, split_groups):
                acc = combine(acc, S.vld(s_ub[grp * 64]))
            sv = scale_vec(collapse(acc), S.vdup(scale_f32, T.float32))
            store_vec(y_ub, T.int64(0), sv)
        T.copy(y_ub[:1], y_out[slice(full_m + core, full_m + core + 1)])

    return combine_split_row


@tilelang.jit(out_idx=None, pass_configs=_LONGROW_PASS_CONFIGS)
def get_last_dim_longrow_split_kernel(
    op: str, in_dtype: str, out_dtype: str, cores: int, pow2_mean: bool, split_groups: int
):
    m_dyn = T.dynamic('m', dtype='int64')
    r_dyn = T.dynamic('r', dtype='int64')
    tile_r = 16384 if in_dtype == 'float32' else 32768
    is_max = op == 'max'
    run_chunk = _longrow_chunk_macro(in_dtype, is_max)
    finalize_buf = rc.finalize_buf_macro(op == 'mean', pow2_mean, out_dtype)
    run_split = _longrow_split_phase_macro(in_dtype, is_max, split_groups)
    combine_split = _longrow_split_combine_macro(op, out_dtype, pow2_mean, split_groups)

    @T.prim_func
    def last_dim_longrow_split_simd(
        x_in: T.Tensor((m_dyn, r_dyn), in_dtype),
        scratch: T.Tensor((cores * 64,), 'float32'),
        y_out: T.Tensor((m_dyn,), out_dtype),
        num_tiles: T.int64,
        scale_f32: T.float32,
        chunk_r: T.int64,
    ):
        with T.Kernel(cores) as core:
            x_ub = T.alloc_shared((tile_r + 128,), in_dtype)
            acc_ub = T.alloc_shared((64,), 'float32')
            out_f32_ub = T.alloc_shared((256 + 64,), 'float32')
            y_ub = T.alloc_shared((256 + 64,), out_dtype)
            s_ub = T.alloc_shared((split_groups * 64,), 'float32')
            T.annotate_buffer_versions({x_ub: 2})
            base_m = m_dyn // cores
            rem_m = m_dyn % cores
            row_start = core * base_m
            for ch in T.serial(T.ceildiv(base_m, 256)):
                ch_start = row_start + ch * 256
                ch_rows = T.min(T.int64(256), row_start + base_m - ch_start)
                run_chunk(x_in, x_ub, acc_ub, out_f32_ub, ch_start, ch_rows, r_dyn, num_tiles)
                T.ascend_pipe_barrier('PIPE_V')
                with T.SimdVF():
                    finalize_buf(out_f32_ub, y_ub, ch_rows, scale_f32)
                T.copy(y_ub[:ch_rows], y_out[slice(ch_start, ch_start + ch_rows)])
            full_m = base_m * cores
            run_split(x_in, x_ub, acc_ub, core, full_m, rem_m, r_dyn, chunk_r)
            T.copy(acc_ub[:64], scratch[slice(core * 64, (core + 1) * 64)])
            T.ascend_pipe_barrier('PIPE_MTE3')
            T.ascend_sync_inter_arrive('PIPE_MTE3', 0)
            T.ascend_sync_inter_wait('PIPE_S', 0)
            if core < rem_m:
                combine_split(scratch, s_ub, y_ub, y_out, core, full_m, scale_f32)

    return last_dim_longrow_split_simd
