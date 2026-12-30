# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import tilelang
import tilelang.ascend.language as T

from .impl.grad_clip_norm_macros import (
    INF_BITS,
    PARTIAL_STRIDE,
    accumulate_partial_chunk_q90,
    collapse_acc_quad_only,
    finalize_merged_state,
    init_idx_64,
    init_merge_state,
    load_ctrl_or_compute_coef,
    make_load_vec_1d,
    make_simd_reduce_var_from_loader,
    make_simd_rescale_var_from_loader,
    make_simd_scale_var_from_io,
    make_store_vec_1d,
    merge_ub_partials_and_finalize,
    scan_partial_chunk_max,
    simd_compute_coef_from_tn,
    sync_and_merge_fused_partials,
    zero_acc_mx_ub,
    zero_acc_ub_quad,
)
from .impl.grad_clip_norm_stage_macros import (
    compute_core_tile_range,
    copy_var_tree,
    init_list_var_meta_macro,
    make_list_stage1_macro,
    make_list_stage2_macro,
    make_single_stage1_macro,
    make_single_stage2_macro,
    pack_stage1_initial,
    partition_dispatch,
    prepare_rescale_factor,
    varlen_grad_args,
    write_core_partial_slot,
)

_SIMD_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}
TINY_MAX_BYTES = 65536


@T.macro
def _tiny_rescale_if_needed(load_v, n, norm_mode, acc_ub, mx_ub, idx_ub, p_ub, scale_bits_ub):
    q_ub = T.alloc_shared((8,), T.int64)
    res_var = make_simd_rescale_var_from_loader(load_v, norm_mode, acc_ub, scale_bits_ub, idx_ub)
    need_rescale = pack_stage1_initial(acc_ub, mx_ub, p_ub, q_ub, norm_mode)
    if norm_mode != 'linf' and need_rescale != 0:
        prepare_rescale_factor(mx_ub[0], p_ub, scale_bits_ub)
        zero_acc_ub_quad(acc_ub)
        res_var(n)
        collapse_acc_quad_only(acc_ub, p_ub, q_ub)


@tilelang.jit(out_idx=None, pass_configs=_SIMD_PASS_CONFIGS)
def get_tiny_single_kernel(dtype: str, norm_mode: str, do_clip: bool):
    elem_bytes = 4 if dtype == 'float32' else 2
    max_elems = TINY_MAX_BYTES // elem_bytes
    n_sym = T.dynamic('n')

    @T.prim_func
    def tiny_single_kernel(
        grad: T.Tensor[(n_sym,), dtype],
        out_norm: T.Tensor[(1,), T.float32],
        max_norm: T.float32,
        eps: T.float32,
    ):
        n = grad.shape[0]
        with T.Kernel(1):
            buf = T.alloc_shared((max_elems,), dtype)
            acc_ub = T.alloc_shared((768,), T.float32)
            mx_ub = T.alloc_shared((64,), T.int32)
            idx_ub = T.alloc_shared((64,), T.int32)
            p_ub = T.alloc_shared((16,), T.int32)
            out_norm_ub = T.alloc_shared((8,), T.float32)
            ctrl_ub = T.alloc_shared((8,), T.float32)
            tmp_f_ub = T.alloc_shared((64,), T.float32)
            state_i = T.alloc_shared((8,), T.int32)
            scale_bits_ub = T.alloc_shared((8,), T.int32)
            load_v = make_load_vec_1d(buf, dtype)
            store_v = make_store_vec_1d(buf, dtype)
            red_var = make_simd_reduce_var_from_loader(load_v, norm_mode, acc_ub, mx_ub, idx_ub)
            sc_var = make_simd_scale_var_from_io(load_v, store_v, ctrl_ub)
            if (n % 64) != 0:
                init_idx_64(idx_ub)
            zero_acc_mx_ub(acc_ub, mx_ub, norm_mode)
            T.copy(grad[:n], buf[:n])
            T.ascend_pipe_barrier('PIPE_ALL')
            red_var(n)
            _tiny_rescale_if_needed(load_v, n, norm_mode, acc_ub, mx_ub, idx_ub, p_ub, scale_bits_ub)
            merge_ub_partials_and_finalize(
                p_ub, 1, norm_mode, do_clip, max_norm, eps, state_i, tmp_f_ub, out_norm_ub, ctrl_ub
            )
            T.ascend_pipe_barrier('PIPE_ALL')
            T.copy(out_norm_ub[:1], out_norm[:1])
            if do_clip and ctrl_ub[1] == T.float32(0.0):
                sc_var(n)
                T.ascend_set_flag('V_MTE3', 0)
                T.ascend_wait_flag('V_MTE3', 0)
                T.copy(buf[:n], grad[:n])

    return tiny_single_kernel


@tilelang.jit(out_idx=None, pass_configs=_SIMD_PASS_CONFIGS)
def get_fused_single_kernel(dtype: str, norm_mode: str, cores: int, do_clip: bool):
    elem_bytes = 4 if dtype == 'float32' else 2
    tile = 65536 // elem_bytes
    n_sym = T.dynamic('n')
    p_sym = T.dynamic('p_tot')
    run_s1 = make_single_stage1_macro(tile, dtype, norm_mode, cores)
    run_s2 = make_single_stage2_macro(tile, dtype, cores)

    @T.prim_func
    def fused_single_kernel(
        grad: T.Tensor[(n_sym,), dtype],
        partial_buf: T.Tensor[(p_sym,), T.int32],
        ws_ctrl: T.Tensor[(8,), T.float32],
        out_norm: T.Tensor[(1,), T.float32],
        max_norm: T.float32,
        eps: T.float32,
    ):
        with T.Kernel(cores) as core:
            buf = T.alloc_shared((3, tile), dtype)
            acc_ub = T.alloc_shared((768,), T.float32)
            mx_ub = T.alloc_shared((64,), T.int32)
            idx_ub = T.alloc_shared((64,), T.int32)
            out_pack_ub = T.alloc_shared((16,), T.int32)
            ctrl_ub = T.alloc_shared((8,), T.float32)
            scale_bits_ub = T.alloc_shared((8,), T.int32)
            run_s1(grad, buf, core, acc_ub, mx_ub, idx_ub, out_pack_ub, scale_bits_ub)
            sync_and_merge_fused_partials(
                out_pack_ub, partial_buf, ws_ctrl, out_norm, core, cores, norm_mode, do_clip, max_norm, eps
            )
            if do_clip:
                T.copy(ws_ctrl[:8], ctrl_ub[:8])
                T.ascend_pipe_barrier('PIPE_ALL')
                if ctrl_ub[1] == T.float32(0.0):
                    run_s2(grad, buf, core, ctrl_ub)

    return fused_single_kernel


@tilelang.jit(out_idx=None, pass_configs=_SIMD_PASS_CONFIGS)
def get_stage1_single_kernel(dtype: str, norm_mode: str, cores: int):
    elem_bytes = 4 if dtype == 'float32' else 2
    tile = 65536 // elem_bytes
    n_sym = T.dynamic('n')
    p_sym = T.dynamic('p_tot')
    run_s1 = make_single_stage1_macro(tile, dtype, norm_mode, cores)

    @T.prim_func
    def stage1_single_kernel(
        grad: T.Tensor[(n_sym,), dtype],
        partial_buf: T.Tensor[(p_sym,), T.int32],
        slot_offset: T.int32,
    ):
        with T.Kernel(cores) as core:
            buf = T.alloc_shared((3, tile), dtype)
            acc_ub = T.alloc_shared((768,), T.float32)
            mx_ub = T.alloc_shared((64,), T.int32)
            idx_ub = T.alloc_shared((64,), T.int32)
            out_pack_ub = T.alloc_shared((16,), T.int32)
            scale_bits_ub = T.alloc_shared((8,), T.int32)
            run_s1(grad, buf, core, acc_ub, mx_ub, idx_ub, out_pack_ub, scale_bits_ub)
            write_core_partial_slot(out_pack_ub, partial_buf, slot_offset + core)

    return stage1_single_kernel


@tilelang.jit(out_idx=None, pass_configs=_SIMD_PASS_CONFIGS)
def get_stage2_single_kernel(dtype: str, cores: int, from_norm_tensor: bool):
    elem_bytes = 4 if dtype == 'float32' else 2
    tile = 65536 // elem_bytes
    n_sym = T.dynamic('n')
    c_sym = T.dynamic('c_len')
    run_s2 = make_single_stage2_macro(tile, dtype, cores)

    @T.prim_func
    def stage2_single_kernel(
        grad: T.Tensor[(n_sym,), dtype],
        ctrl_or_norm: T.Tensor[(c_sym,), T.float32],
        max_norm: T.float32,
        eps: T.float32,
    ):
        with T.Kernel(cores) as core:
            ctrl_ub = T.alloc_shared((8,), T.float32)
            tmp_f_ub = T.alloc_shared((64,), T.float32)
            state_i = T.alloc_shared((8,), T.int32)
            buf = T.alloc_shared((3, tile), dtype)
            load_ctrl_or_compute_coef(ctrl_or_norm, from_norm_tensor, max_norm, eps, ctrl_ub, tmp_f_ub, state_i)
            if ctrl_ub[1] == T.float32(0.0):
                run_s2(grad, buf, core, ctrl_ub)

    return stage2_single_kernel


@tilelang.jit(out_idx=None, pass_configs=_SIMD_PASS_CONFIGS)
def get_list_stage1_var_kernel(cap: int, dtype: str, norm_mode: str, cores: int):
    elem_bytes = 4 if dtype == 'float32' else 2
    tile = 32768 // elem_bytes
    p_sym = T.dynamic('p_tot')
    init_meta = init_list_var_meta_macro(cap, tile)
    load_tile = partition_dispatch(cap, copy_var_tree, False)
    run_ls1 = make_list_stage1_macro(tile, dtype, norm_mode, load_tile)
    meta_cap = max(64, ((cap + 7) // 8) * 8)

    @T.prim_func
    def list_stage1_var_kernel(
        partial_buf: T.Tensor[(p_sym,), T.int32],
        slot_offset: T.int32,
        active_count: T.int32,
    ):
        grads = varlen_grad_args(cap, dtype)
        with T.Kernel(cores) as core:
            buf = T.alloc_shared((3, tile), dtype)
            acc_ub = T.alloc_shared((768,), T.float32)
            mx_ub = T.alloc_shared((64,), T.int32)
            len_arr = T.alloc_shared((meta_cap,), T.int32)
            tiles_arr = T.alloc_shared((meta_cap,), T.int32)
            total_ub = T.alloc_shared((8,), T.int32)
            out_pack_ub = T.alloc_shared((16,), T.int32)
            range_ub = T.alloc_shared((8,), T.int32)
            init_meta(grads, active_count, len_arr, tiles_arr, total_ub)
            compute_core_tile_range(total_ub[0], cores, core, range_ub)
            run_ls1(grads, active_count, len_arr, tiles_arr, range_ub[0], range_ub[1], buf, acc_ub, mx_ub, out_pack_ub)
            write_core_partial_slot(out_pack_ub, partial_buf, slot_offset + core)

    return list_stage1_var_kernel


@tilelang.jit(out_idx=None, pass_configs=_SIMD_PASS_CONFIGS)
def get_list_stage2_var_kernel(cap: int, dtype: str, cores: int, from_norm_tensor: bool = False):
    elem_bytes = 4 if dtype == 'float32' else 2
    tile = 32768 // elem_bytes
    c_sym = T.dynamic('c_len')
    init_meta = init_list_var_meta_macro(cap, tile)
    load_tile = partition_dispatch(cap, copy_var_tree, False)
    store_tile = partition_dispatch(cap, copy_var_tree, True)
    run_ls2 = make_list_stage2_macro(tile, dtype, load_tile, store_tile)
    meta_cap = max(64, ((cap + 7) // 8) * 8)

    @T.prim_func
    def list_stage2_var_kernel(
        ctrl_or_norm: T.Tensor[(c_sym,), T.float32],
        active_count: T.int32,
        max_norm: T.float32,
        eps: T.float32,
    ):
        grads = varlen_grad_args(cap, dtype)
        with T.Kernel(cores) as core:
            ctrl_ub = T.alloc_shared((8,), T.float32)
            tmp_f_ub = T.alloc_shared((64,), T.float32)
            state_i = T.alloc_shared((8,), T.int32)
            buf = T.alloc_shared((3, tile), dtype)
            len_arr = T.alloc_shared((meta_cap,), T.int32)
            tiles_arr = T.alloc_shared((meta_cap,), T.int32)
            total_ub = T.alloc_shared((8,), T.int32)
            range_ub = T.alloc_shared((8,), T.int32)
            load_ctrl_or_compute_coef(ctrl_or_norm, from_norm_tensor, max_norm, eps, ctrl_ub, tmp_f_ub, state_i)
            if ctrl_ub[1] == T.float32(0.0):
                init_meta(grads, active_count, len_arr, tiles_arr, total_ub)
                compute_core_tile_range(total_ub[0], cores, core, range_ub)
                if range_ub[1] > 0:
                    run_ls2(grads, active_count, len_arr, tiles_arr, range_ub[0], range_ub[1], buf, ctrl_ub)

    return list_stage2_var_kernel


@tilelang.jit(out_idx=None, pass_configs=_SIMD_PASS_CONFIGS)
def get_list_fused_var_kernel(cap: int, dtype: str, norm_mode: str, cores: int, do_clip: bool):
    elem_bytes = 4 if dtype == 'float32' else 2
    tile = 32768 // elem_bytes
    p_sym = T.dynamic('p_tot')
    init_meta = init_list_var_meta_macro(cap, tile)
    load_tile = partition_dispatch(cap, copy_var_tree, False)
    store_tile = partition_dispatch(cap, copy_var_tree, True)
    run_ls1 = make_list_stage1_macro(tile, dtype, norm_mode, load_tile)
    run_ls2 = make_list_stage2_macro(tile, dtype, load_tile, store_tile)
    meta_cap = max(64, ((cap + 7) // 8) * 8)

    @T.prim_func
    def list_fused_var_kernel(
        partial_buf: T.Tensor[(p_sym,), T.int32],
        ws_ctrl: T.Tensor[(8,), T.float32],
        out_norm: T.Tensor[(1,), T.float32],
        active_count: T.int32,
        max_norm: T.float32,
        eps: T.float32,
    ):
        grads = varlen_grad_args(cap, dtype)
        with T.Kernel(cores) as core:
            ctrl_ub = T.alloc_shared((8,), T.float32)
            range_ub = T.alloc_shared((8,), T.int32)
            out_pack_ub = T.alloc_shared((16,), T.int32)
            buf = T.alloc_shared((3, tile), dtype)
            acc_ub = T.alloc_shared((768,), T.float32)
            mx_ub = T.alloc_shared((64,), T.int32)
            len_arr = T.alloc_shared((meta_cap,), T.int32)
            tiles_arr = T.alloc_shared((meta_cap,), T.int32)
            total_ub = T.alloc_shared((8,), T.int32)
            init_meta(grads, active_count, len_arr, tiles_arr, total_ub)
            compute_core_tile_range(total_ub[0], cores, core, range_ub)
            run_ls1(grads, active_count, len_arr, tiles_arr, range_ub[0], range_ub[1], buf, acc_ub, mx_ub, out_pack_ub)
            sync_and_merge_fused_partials(
                out_pack_ub, partial_buf, ws_ctrl, out_norm, core, cores, norm_mode, do_clip, max_norm, eps
            )
            if do_clip:
                T.copy(ws_ctrl[:8], ctrl_ub[:8])
                T.ascend_pipe_barrier('PIPE_ALL')
                if ctrl_ub[1] == T.float32(0.0) and range_ub[1] > 0:
                    run_ls2(grads, active_count, len_arr, tiles_arr, range_ub[0], range_ub[1], buf, ctrl_ub)

    return list_fused_var_kernel


@T.macro
def _load_partial_chunk(partial_buf, p_ub, s_base, c_cnt):
    c_ints = c_cnt * PARTIAL_STRIDE
    gm_off = s_base * PARTIAL_STRIDE
    gm_end = gm_off + c_ints
    T.copy(partial_buf[gm_off:gm_end], p_ub[:c_ints])
    T.ascend_pipe_barrier('PIPE_ALL')


@T.macro
def _accumulate_all_partial_chunks(partial_buf, p_ub, n_slots, chunk_slots, n_chunks, norm_mode, q_ub):
    for c_idx in T.serial(n_chunks):
        s_base = c_idx * chunk_slots
        c_cnt = T.min(chunk_slots, n_slots - s_base)
        _load_partial_chunk(partial_buf, p_ub, s_base, c_cnt)
        accumulate_partial_chunk_q90(p_ub, c_cnt, norm_mode, q_ub)


@tilelang.jit(out_idx=None, pass_configs=_SIMD_PASS_CONFIGS)
def get_stage15_merge_kernel(norm_mode: str, compute_coef: bool):
    p_sym = T.dynamic('p_tot')
    chunk_slots = 256

    @T.prim_func
    def stage15_merge_kernel(
        partial_buf: T.Tensor[(p_sym,), T.int32],
        out_norm: T.Tensor[(1,), T.float32],
        out_ctrl: T.Tensor[(8,), T.float32],
        n_slots: T.int32,
        max_norm: T.float32,
        eps: T.float32,
    ):
        with T.Kernel(1):
            p_ub = T.alloc_shared((chunk_slots * PARTIAL_STRIDE,), T.int32)
            out_norm_ub = T.alloc_shared((8,), T.float32)
            ctrl_ub = T.alloc_shared((8,), T.float32)
            tmp_f_ub = T.alloc_shared((64,), T.float32)
            state_i = T.alloc_shared((8,), T.int32)
            q_ub = T.alloc_shared((8,), T.int64)
            init_merge_state(state_i, q_ub)
            n_chunks = (n_slots + chunk_slots - 1) // chunk_slots
            for c_idx in T.serial(n_chunks):
                s_base = c_idx * chunk_slots
                c_cnt = T.min(chunk_slots, n_slots - s_base)
                _load_partial_chunk(partial_buf, p_ub, s_base, c_cnt)
                scan_partial_chunk_max(p_ub, c_cnt, norm_mode, state_i, q_ub)
            if norm_mode != 'linf':
                g_max = state_i[0]
                if g_max > 0 and g_max < INF_BITS and q_ub[5] != T.int64(0):
                    _accumulate_all_partial_chunks(partial_buf, p_ub, n_slots, chunk_slots, n_chunks, norm_mode, q_ub)
            finalize_merged_state(
                n_slots, norm_mode, compute_coef, max_norm, eps, state_i, q_ub, tmp_f_ub, out_norm_ub, ctrl_ub
            )
            T.ascend_pipe_barrier('PIPE_ALL')
            T.copy(out_norm_ub[:1], out_norm[:1])
            if compute_coef:
                T.copy(ctrl_ub[:8], out_ctrl[:8])

    return stage15_merge_kernel


@tilelang.jit(out_idx=None, pass_configs=_SIMD_PASS_CONFIGS)
def get_stage15_from_norm_kernel():
    @T.prim_func
    def stage15_from_norm_kernel(
        in_norm: T.Tensor[(1,), T.float32],
        out_ctrl: T.Tensor[(8,), T.float32],
        max_norm: T.float32,
        eps: T.float32,
    ):
        with T.Kernel(1):
            ctrl_ub = T.alloc_shared((8,), T.float32)
            tmp_f_ub = T.alloc_shared((64,), T.float32)
            state_i = T.alloc_shared((8,), T.int32)
            T.copy(in_norm[:1], tmp_f_ub[:1])
            T.ascend_pipe_barrier('PIPE_ALL')
            tn_val = tmp_f_ub[0]
            simd_compute_coef_from_tn(tn_val, max_norm, eps, ctrl_ub, tmp_f_ub, state_i)
            T.ascend_pipe_barrier('PIPE_ALL')
            T.copy(ctrl_ub[:8], out_ctrl[:8])

    return stage15_from_norm_kernel
