# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import tilelang.ascend.language as T

from .grad_clip_norm_macros import (
    INF_BITS,
    PARTIAL_STRIDE,
    collapse_acc_mx_ub,
    collapse_acc_quad_only,
    compute_rescale_flag,
    init_idx_64,
    make_simd_reduce_tile,
    make_simd_reduce_var,
    make_simd_rescale_tile,
    make_simd_rescale_var,
    make_simd_scale_tile,
    make_simd_scale_var,
    zero_acc_mx_ub,
    zero_acc_ub_quad,
)

DISPATCH_WIDTH = 4


@T.macro
def pack_stage1_initial(acc_ub, mx_ub, out_pack_ub, q_ub, norm_mode):
    collapse_acc_mx_ub(acc_ub, mx_ub, out_pack_ub, q_ub, norm_mode)
    core_max = mx_ub[0]
    out_pack_ub[1] = 0
    out_pack_ub[2] = core_max
    need_rescale = T.alloc_var(T.int32, init=0)
    need_rescale = compute_rescale_flag(core_max, norm_mode)
    if norm_mode != 'linf' and (core_max == 0 or core_max >= INF_BITS):
        out_pack_ub[0] = 0
        out_pack_ub[3] = 0
        need_rescale = 0
    return need_rescale


@T.macro
def prepare_rescale_factor(core_max, out_pack_ub, scale_bits_ub):
    e_clamped = T.max(-126, T.min(126, (core_max // 8388608) - 127))
    out_pack_ub[1] = e_clamped
    scale_bits_ub[0] = (127 - e_clamped) * 8388608
    T.ascend_pipe_barrier('PIPE_ALL')


@T.macro
def _single_pipe_reduce_step(grad, buf, pos, tile, slot, red_0, red_1, red_2):
    end = pos + tile
    if slot == 0:
        T.ascend_wait_flag('V_MTE2', 0)
        T.copy(grad[pos:end], buf[0, :tile])
        T.ascend_set_flag('MTE2_V', 0)
        T.ascend_wait_flag('MTE2_V', 0)
        red_0()
        T.ascend_pipe_barrier('PIPE_V')
        T.ascend_set_flag('V_MTE2', 0)
    elif slot == 1:
        T.ascend_wait_flag('V_MTE2', 1)
        T.copy(grad[pos:end], buf[1, :tile])
        T.ascend_set_flag('MTE2_V', 1)
        T.ascend_wait_flag('MTE2_V', 1)
        red_1()
        T.ascend_pipe_barrier('PIPE_V')
        T.ascend_set_flag('V_MTE2', 1)
    else:
        T.ascend_wait_flag('V_MTE2', 2)
        T.copy(grad[pos:end], buf[2, :tile])
        T.ascend_set_flag('MTE2_V', 2)
        T.ascend_wait_flag('MTE2_V', 2)
        red_2()
        T.ascend_pipe_barrier('PIPE_V')
        T.ascend_set_flag('V_MTE2', 2)


@T.macro
def _single_pipe_scale_step(grad, buf, pos, tile, slot, sc_0, sc_1, sc_2):
    end = pos + tile
    if slot == 0:
        T.ascend_wait_flag('MTE3_MTE2', 0)
        T.copy(grad[pos:end], buf[0, :tile])
        T.ascend_set_flag('MTE2_V', 0)
        T.ascend_wait_flag('MTE2_V', 0)
        sc_0()
        T.ascend_set_flag('V_MTE3', 0)
        T.ascend_wait_flag('V_MTE3', 0)
        T.copy(buf[0, :tile], grad[pos:end])
        T.ascend_set_flag('MTE3_MTE2', 0)
    elif slot == 1:
        T.ascend_wait_flag('MTE3_MTE2', 1)
        T.copy(grad[pos:end], buf[1, :tile])
        T.ascend_set_flag('MTE2_V', 1)
        T.ascend_wait_flag('MTE2_V', 1)
        sc_1()
        T.ascend_set_flag('V_MTE3', 1)
        T.ascend_wait_flag('V_MTE3', 1)
        T.copy(buf[1, :tile], grad[pos:end])
        T.ascend_set_flag('MTE3_MTE2', 1)
    else:
        T.ascend_wait_flag('MTE3_MTE2', 2)
        T.copy(grad[pos:end], buf[2, :tile])
        T.ascend_set_flag('MTE2_V', 2)
        T.ascend_wait_flag('MTE2_V', 2)
        sc_2()
        T.ascend_set_flag('V_MTE3', 2)
        T.ascend_wait_flag('V_MTE3', 2)
        T.copy(buf[2, :tile], grad[pos:end])
        T.ascend_set_flag('MTE3_MTE2', 2)


@T.macro
def _run_single_tail_step(grad, buf, tail_pos, tail_rem, apply_tail):
    end_t = tail_pos + tail_rem
    T.copy(grad[tail_pos:end_t], buf[0, :tail_rem])
    T.ascend_set_flag('MTE2_V', 0)
    T.ascend_wait_flag('MTE2_V', 0)
    apply_tail(tail_rem)
    T.ascend_set_flag('V_MTE2', 0)
    T.ascend_wait_flag('V_MTE2', 0)


def _make_single_rescale_macro(tile: int, dtype: str, norm_mode: str, cores: int):
    @T.macro
    def run_rescale(grad, buf, core, t_cnt, c_cnt, acc_ub, scale_bits_ub, idx_ub, out_pack_ub, q_ub):
        n = grad.shape[0]
        rem_start = (n // tile) * tile
        tail_pos = rem_start + ((n - rem_start) // 64) * 64
        tail_rem = n - tail_pos
        zero_acc_ub_quad(acc_ub)
        res_0 = make_simd_rescale_tile(buf, 0, tile, dtype, norm_mode, acc_ub, scale_bits_ub)
        res_c0 = make_simd_rescale_tile(buf, 0, 64, dtype, norm_mode, acc_ub, scale_bits_ub)
        res_tail0 = make_simd_rescale_var(buf, 0, dtype, norm_mode, acc_ub, scale_bits_ub, idx_ub)
        for step in T.serial(t_cnt):
            pos = (step * cores + core) * tile
            end = pos + tile
            T.copy(grad[pos:end], buf[0, :tile])
            T.ascend_set_flag('MTE2_V', 0)
            T.ascend_wait_flag('MTE2_V', 0)
            res_0()
            T.ascend_pipe_barrier('PIPE_V')
            T.ascend_set_flag('V_MTE2', 0)
            T.ascend_wait_flag('V_MTE2', 0)
        for step in T.serial(c_cnt):
            pos = rem_start + (step * cores + core) * 64
            end = pos + 64
            T.copy(grad[pos:end], buf[0, :64])
            T.ascend_set_flag('MTE2_V', 0)
            T.ascend_wait_flag('MTE2_V', 0)
            res_c0()
            T.ascend_pipe_barrier('PIPE_V')
            T.ascend_set_flag('V_MTE2', 0)
            T.ascend_wait_flag('V_MTE2', 0)
        if core == 0 and tail_rem != 0:
            _run_single_tail_step(grad, buf, tail_pos, tail_rem, res_tail0)
        collapse_acc_quad_only(acc_ub, out_pack_ub, q_ub)

    return run_rescale


def _make_single_pass1_macro(tile: int, dtype: str, norm_mode: str, cores: int):
    @T.macro
    def run_pass1(grad, buf, core, t_cnt, c_cnt, acc_ub, mx_ub, idx_ub):
        n = grad.shape[0]
        rem_start = (n // tile) * tile
        tail_pos = rem_start + ((n - rem_start) // 64) * 64
        tail_rem = n - tail_pos
        if core == 0 and tail_rem != 0:
            init_idx_64(idx_ub)
        zero_acc_mx_ub(acc_ub, mx_ub, norm_mode)
        red_0 = make_simd_reduce_tile(buf, 0, tile, dtype, norm_mode, acc_ub, mx_ub)
        red_1 = make_simd_reduce_tile(buf, 1, tile, dtype, norm_mode, acc_ub, mx_ub)
        red_2 = make_simd_reduce_tile(buf, 2, tile, dtype, norm_mode, acc_ub, mx_ub)
        red_c0 = make_simd_reduce_tile(buf, 0, 64, dtype, norm_mode, acc_ub, mx_ub)
        red_tail0 = make_simd_reduce_var(buf, 0, dtype, norm_mode, acc_ub, mx_ub, idx_ub)
        T.ascend_set_flag('V_MTE2', 0)
        T.ascend_set_flag('V_MTE2', 1)
        T.ascend_set_flag('V_MTE2', 2)
        for step in T.serial(t_cnt):
            pos = (step * cores + core) * tile
            _single_pipe_reduce_step(grad, buf, pos, tile, step % 3, red_0, red_1, red_2)
        T.ascend_wait_flag('V_MTE2', 0)
        T.ascend_wait_flag('V_MTE2', 1)
        T.ascend_wait_flag('V_MTE2', 2)
        for step in T.serial(c_cnt):
            pos = rem_start + (step * cores + core) * 64
            end = pos + 64
            T.copy(grad[pos:end], buf[0, :64])
            T.ascend_set_flag('MTE2_V', 0)
            T.ascend_wait_flag('MTE2_V', 0)
            red_c0()
            T.ascend_pipe_barrier('PIPE_V')
            T.ascend_set_flag('V_MTE2', 0)
            T.ascend_wait_flag('V_MTE2', 0)
        if core == 0 and tail_rem != 0:
            _run_single_tail_step(grad, buf, tail_pos, tail_rem, red_tail0)

    return run_pass1


def make_single_stage1_macro(tile: int, dtype: str, norm_mode: str, cores: int):
    run_pass1 = _make_single_pass1_macro(tile, dtype, norm_mode, cores)
    run_rescale = _make_single_rescale_macro(tile, dtype, norm_mode, cores)

    @T.macro
    def run_single_stage1(grad, buf, core, acc_ub, mx_ub, idx_ub, out_pack_ub, scale_bits_ub):
        q_ub = T.alloc_shared((8,), T.int64)
        n = grad.shape[0]
        full_tiles = n // tile
        rem_chunks = (n - full_tiles * tile) // 64
        t_cnt = T.alloc_var(T.int32, init=0)
        if core < full_tiles:
            t_cnt = (full_tiles - 1 - core) // cores + 1
        c_cnt = T.alloc_var(T.int32, init=0)
        if core < rem_chunks:
            c_cnt = (rem_chunks - 1 - core) // cores + 1
        run_pass1(grad, buf, core, t_cnt, c_cnt, acc_ub, mx_ub, idx_ub)
        need_rescale = pack_stage1_initial(acc_ub, mx_ub, out_pack_ub, q_ub, norm_mode)
        if norm_mode != 'linf' and need_rescale != 0:
            prepare_rescale_factor(mx_ub[0], out_pack_ub, scale_bits_ub)
            run_rescale(grad, buf, core, t_cnt, c_cnt, acc_ub, scale_bits_ub, idx_ub, out_pack_ub, q_ub)

    return run_single_stage1


@T.macro
def _scale_single_short_slice(grad, buf, pos, length, sc_c0):
    end = pos + length
    T.copy(grad[pos:end], buf[0, :length])
    T.ascend_set_flag('MTE2_V', 0)
    T.ascend_wait_flag('MTE2_V', 0)
    sc_c0()
    T.ascend_set_flag('V_MTE3', 0)
    T.ascend_wait_flag('V_MTE3', 0)
    T.copy(buf[0, :length], grad[pos:end])
    T.ascend_set_flag('MTE3_MTE2', 0)
    T.ascend_wait_flag('MTE3_MTE2', 0)


def make_single_stage2_macro(tile: int, dtype: str, cores: int):
    @T.macro
    def run_single_stage2(grad, buf, core, ctrl_ub):
        n = grad.shape[0]
        full_tiles = n // tile
        rem_start = full_tiles * tile
        rem_chunks = (n - rem_start) // 64
        tail_pos = rem_start + rem_chunks * 64
        tail_rem = n - tail_pos
        t_cnt = T.alloc_var(T.int32, init=0)
        if core < full_tiles:
            t_cnt = (full_tiles - 1 - core) // cores + 1
        c_cnt = T.alloc_var(T.int32, init=0)
        if core < rem_chunks:
            c_cnt = (rem_chunks - 1 - core) // cores + 1
        sc_0 = make_simd_scale_tile(buf, 0, tile, dtype, ctrl_ub)
        sc_1 = make_simd_scale_tile(buf, 1, tile, dtype, ctrl_ub)
        sc_2 = make_simd_scale_tile(buf, 2, tile, dtype, ctrl_ub)
        sc_c0 = make_simd_scale_tile(buf, 0, 64, dtype, ctrl_ub)
        if core == 0 and tail_rem != 0:
            _scale_single_short_slice(grad, buf, tail_pos, tail_rem, sc_c0)
        for step in T.serial(c_cnt):
            _scale_single_short_slice(grad, buf, rem_start + (step * cores + core) * 64, 64, sc_c0)
        T.ascend_set_flag('MTE3_MTE2', 0)
        T.ascend_set_flag('MTE3_MTE2', 1)
        T.ascend_set_flag('MTE3_MTE2', 2)
        for step in T.serial(t_cnt):
            pos = ((t_cnt - 1 - step) * cores + core) * tile
            _single_pipe_scale_step(grad, buf, pos, tile, step % 3, sc_0, sc_1, sc_2)
        T.ascend_wait_flag('MTE3_MTE2', 0)
        T.ascend_wait_flag('MTE3_MTE2', 1)
        T.ascend_wait_flag('MTE3_MTE2', 2)

    return run_single_stage2


def varlen_grad_args(cap: int, dtype: str):
    return tuple(T.arg(f'grad_{i}', T.Tensor((T.dynamic(f'n_{i}'),), dtype)) for i in range(cap))


def _init_list_var_meta_range(lo: int, hi: int, tile: int):
    if hi - lo == 1:

        @T.macro
        def leaf(grads, active_count, len_arr, tiles_arr, total_ub):
            if lo < active_count:
                len_arr[lo] = grads[lo].shape[0]
                ti = ((grads[lo].shape[0] - 1) // tile) + 1
                tiles_arr[lo] = ti
                total_ub[0] = total_ub[0] + ti
            else:
                len_arr[lo] = 0
                tiles_arr[lo] = 0

        return leaf
    mid = (lo + hi) // 2
    left = _init_list_var_meta_range(lo, mid, tile)
    right = _init_list_var_meta_range(mid, hi, tile)

    @T.macro
    def node(grads, active_count, len_arr, tiles_arr, total_ub):
        left(grads, active_count, len_arr, tiles_arr, total_ub)
        right(grads, active_count, len_arr, tiles_arr, total_ub)

    return node


def init_list_var_meta_macro(cap: int, tile: int):
    body = _init_list_var_meta_range(0, cap, tile)

    @T.macro
    def init_meta(grads, active_count, len_arr, tiles_arr, total_ub):
        total_ub[0] = 0
        body(grads, active_count, len_arr, tiles_arr, total_ub)

    return init_meta


def copy_var_tree(lo: int, hi: int, store: bool):
    if hi - lo == 1:

        @T.macro
        def leaf(grads, group, start, chunk, buf, slot):
            stop = start + chunk
            if store:
                T.copy(buf[slot, :chunk], grads[lo][start:stop])
            else:
                T.copy(grads[lo][start:stop], buf[slot, :chunk])

        return leaf
    mid = (lo + hi) // 2
    left = copy_var_tree(lo, mid, store)
    right = copy_var_tree(mid, hi, store)

    @T.macro
    def branch(grads, group, start, chunk, buf, slot):
        if group < mid:
            left(grads, group, start, chunk, buf, slot)
        else:
            right(grads, group, start, chunk, buf, slot)

    return branch


def _partition_dispatch_range(lo: int, hi: int, tree, params):
    if hi - lo <= DISPATCH_WIDTH:
        branch = tree(lo, hi, *params)
        chunk_id = lo // DISPATCH_WIDTH

        @T.macro
        def chunk(grads, group, *arguments):
            if group // DISPATCH_WIDTH == chunk_id:
                branch(grads, group, *arguments)

        return chunk
    n_chunks = (hi - lo + DISPATCH_WIDTH - 1) // DISPATCH_WIDTH
    mid = lo + (n_chunks // 2) * DISPATCH_WIDTH
    left = _partition_dispatch_range(lo, mid, tree, params)
    right = _partition_dispatch_range(mid, hi, tree, params)

    @T.macro
    def combine(grads, group, *arguments):
        left(grads, group, *arguments)
        right(grads, group, *arguments)

    return combine


def partition_dispatch(cap: int, tree, *params):
    if cap <= DISPATCH_WIDTH:
        return tree(0, cap, *params)
    return _partition_dispatch_range(0, cap, tree, params)


@T.macro
def locate_list_tile(tiles_arr, len_arr, active_count, target_tile, loc_ub):
    rem = T.alloc_var(T.int32, init=target_tile)
    found = T.alloc_var(T.int32, init=0)
    loc_ub[0] = 0
    loc_ub[1] = 0
    loc_ub[2] = 0
    loc_ub[3] = 0
    for k in T.serial(active_count):
        if found == 0:
            tk = tiles_arr[k]
            if rem < tk:
                loc_ub[0] = k
                loc_ub[1] = rem
                loc_ub[2] = tk
                loc_ub[3] = len_arr[k]
                found = 1
            else:
                rem = rem - tk


def _make_list_pipe_reduce_macro(load_tile):
    @T.macro
    def pipe_reduce(grads, g_cur, s_cur, chunk, buf, slot, red_0, red_1, red_2):
        if slot == 0:
            T.ascend_wait_flag('V_MTE2', 0)
        elif slot == 1:
            T.ascend_wait_flag('V_MTE2', 1)
        else:
            T.ascend_wait_flag('V_MTE2', 2)
        load_tile(grads, g_cur, s_cur, chunk, buf, slot)
        if slot == 0:
            T.ascend_set_flag('MTE2_V', 0)
            T.ascend_wait_flag('MTE2_V', 0)
            red_0(chunk)
            T.ascend_pipe_barrier('PIPE_V')
            T.ascend_set_flag('V_MTE2', 0)
        elif slot == 1:
            T.ascend_set_flag('MTE2_V', 1)
            T.ascend_wait_flag('MTE2_V', 1)
            red_1(chunk)
            T.ascend_pipe_barrier('PIPE_V')
            T.ascend_set_flag('V_MTE2', 1)
        else:
            T.ascend_set_flag('MTE2_V', 2)
            T.ascend_wait_flag('MTE2_V', 2)
            red_2(chunk)
            T.ascend_pipe_barrier('PIPE_V')
            T.ascend_set_flag('V_MTE2', 2)

    return pipe_reduce


def _make_list_pipe_scale_macro(load_tile, store_tile):
    @T.macro
    def pipe_scale(grads, g_b, s_cur, chunk, buf, slot, sc_0, sc_1, sc_2):
        if slot == 0:
            T.ascend_wait_flag('MTE3_MTE2', 0)
        elif slot == 1:
            T.ascend_wait_flag('MTE3_MTE2', 1)
        else:
            T.ascend_wait_flag('MTE3_MTE2', 2)
        load_tile(grads, g_b, s_cur, chunk, buf, slot)
        if slot == 0:
            T.ascend_set_flag('MTE2_V', 0)
            T.ascend_wait_flag('MTE2_V', 0)
            sc_0(chunk)
            T.ascend_set_flag('V_MTE3', 0)
            T.ascend_wait_flag('V_MTE3', 0)
        elif slot == 1:
            T.ascend_set_flag('MTE2_V', 1)
            T.ascend_wait_flag('MTE2_V', 1)
            sc_1(chunk)
            T.ascend_set_flag('V_MTE3', 1)
            T.ascend_wait_flag('V_MTE3', 1)
        else:
            T.ascend_set_flag('MTE2_V', 2)
            T.ascend_wait_flag('MTE2_V', 2)
            sc_2(chunk)
            T.ascend_set_flag('V_MTE3', 2)
            T.ascend_wait_flag('V_MTE3', 2)
        store_tile(grads, g_b, s_cur, chunk, buf, slot)
        if slot == 0:
            T.ascend_set_flag('MTE3_MTE2', 0)
        elif slot == 1:
            T.ascend_set_flag('MTE3_MTE2', 1)
        else:
            T.ascend_set_flag('MTE3_MTE2', 2)

    return pipe_scale


def _make_list_pass1_macro(tile: int, dtype: str, norm_mode: str, load_tile):
    pipe_reduce = _make_list_pipe_reduce_macro(load_tile)

    @T.macro
    def run_pass1_tiles(grads, active_count, len_arr, tiles_arr, t_begin, t_cnt, buf, acc_ub, mx_ub, idx_ub):
        loc_ub = T.alloc_shared((8,), T.int32)
        red_0 = make_simd_reduce_var(buf, 0, dtype, norm_mode, acc_ub, mx_ub, idx_ub)
        red_1 = make_simd_reduce_var(buf, 1, dtype, norm_mode, acc_ub, mx_ub, idx_ub)
        red_2 = make_simd_reduce_var(buf, 2, dtype, norm_mode, acc_ub, mx_ub, idx_ub)
        locate_list_tile(tiles_arr, len_arr, active_count, t_begin, loc_ub)
        g_cur = T.alloc_var(T.int32, init=loc_ub[0])
        lt_cur = T.alloc_var(T.int32, init=loc_ub[1])
        tk_cur = T.alloc_var(T.int32, init=loc_ub[2])
        n_cur = T.alloc_var(T.int32, init=loc_ub[3])
        T.ascend_set_flag('V_MTE2', 0)
        T.ascend_set_flag('V_MTE2', 1)
        T.ascend_set_flag('V_MTE2', 2)
        for step in T.serial(t_cnt):
            s_cur = lt_cur * tile
            chunk = T.min(tile, n_cur - s_cur)
            pipe_reduce(grads, g_cur, s_cur, chunk, buf, step % 3, red_0, red_1, red_2)
            lt_cur = lt_cur + 1
            if lt_cur == tk_cur:
                lt_cur = 0
                g_cur = g_cur + 1
                if g_cur < active_count:
                    tk_cur = tiles_arr[g_cur]
                    n_cur = len_arr[g_cur]
        T.ascend_wait_flag('V_MTE2', 0)
        T.ascend_wait_flag('V_MTE2', 1)
        T.ascend_wait_flag('V_MTE2', 2)

    return run_pass1_tiles


def _make_list_rescale_macro(tile: int, dtype: str, norm_mode: str, load_tile):
    @T.macro
    def run_rescale_tiles(grads, active_count, len_arr, tiles_arr, t_begin, t_cnt, buf, acc_ub, scale_bits_ub, idx_ub):
        loc_ub = T.alloc_shared((8,), T.int32)
        zero_acc_ub_quad(acc_ub)
        res_0 = make_simd_rescale_var(buf, 0, dtype, norm_mode, acc_ub, scale_bits_ub, idx_ub)
        locate_list_tile(tiles_arr, len_arr, active_count, t_begin, loc_ub)
        g2 = T.alloc_var(T.int32, init=loc_ub[0])
        lt2 = T.alloc_var(T.int32, init=loc_ub[1])
        tk2 = T.alloc_var(T.int32, init=loc_ub[2])
        n2 = T.alloc_var(T.int32, init=loc_ub[3])
        for _step in T.serial(t_cnt):
            s2 = lt2 * tile
            ch2 = T.min(tile, n2 - s2)
            load_tile(grads, g2, s2, ch2, buf, 0)
            T.ascend_set_flag('MTE2_V', 0)
            T.ascend_wait_flag('MTE2_V', 0)
            res_0(ch2)
            T.ascend_pipe_barrier('PIPE_V')
            T.ascend_set_flag('V_MTE2', 0)
            T.ascend_wait_flag('V_MTE2', 0)
            lt2 = lt2 + 1
            if lt2 == tk2:
                lt2 = 0
                g2 = g2 + 1
                if g2 < active_count:
                    tk2 = tiles_arr[g2]
                    n2 = len_arr[g2]

    return run_rescale_tiles


def make_list_stage1_macro(tile: int, dtype: str, norm_mode: str, load_tile):
    run_pass1_tiles = _make_list_pass1_macro(tile, dtype, norm_mode, load_tile)
    run_rescale_tiles = _make_list_rescale_macro(tile, dtype, norm_mode, load_tile)

    @T.macro
    def run_list_stage1(grads, active_count, len_arr, tiles_arr, t_begin, t_cnt, buf, acc_ub, mx_ub, out_pack_ub):
        idx_ub = T.alloc_shared((64,), T.int32)
        scale_bits_ub = T.alloc_shared((8,), T.int32)
        q_ub = T.alloc_shared((8,), T.int64)
        init_idx_64(idx_ub)
        zero_acc_mx_ub(acc_ub, mx_ub, norm_mode)
        if t_cnt > 0:
            run_pass1_tiles(grads, active_count, len_arr, tiles_arr, t_begin, t_cnt, buf, acc_ub, mx_ub, idx_ub)
        need_rescale = pack_stage1_initial(acc_ub, mx_ub, out_pack_ub, q_ub, norm_mode)
        if norm_mode != 'linf' and need_rescale != 0:
            prepare_rescale_factor(mx_ub[0], out_pack_ub, scale_bits_ub)
            run_rescale_tiles(
                grads, active_count, len_arr, tiles_arr, t_begin, t_cnt, buf, acc_ub, scale_bits_ub, idx_ub
            )
            collapse_acc_quad_only(acc_ub, out_pack_ub, q_ub)

    return run_list_stage1


def make_list_stage2_macro(tile: int, dtype: str, load_tile, store_tile):
    pipe_scale = _make_list_pipe_scale_macro(load_tile, store_tile)

    @T.macro
    def run_list_stage2(grads, active_count, len_arr, tiles_arr, t_begin, t_cnt, buf, ctrl_ub):
        loc_ub = T.alloc_shared((8,), T.int32)
        sc_0 = make_simd_scale_var(buf, 0, dtype, ctrl_ub)
        sc_1 = make_simd_scale_var(buf, 1, dtype, ctrl_ub)
        sc_2 = make_simd_scale_var(buf, 2, dtype, ctrl_ub)
        locate_list_tile(tiles_arr, len_arr, active_count, t_begin + t_cnt - 1, loc_ub)
        g_b = T.alloc_var(T.int32, init=loc_ub[0])
        lt_b = T.alloc_var(T.int32, init=loc_ub[1])
        n_b = T.alloc_var(T.int32, init=loc_ub[3])
        T.ascend_set_flag('MTE3_MTE2', 0)
        T.ascend_set_flag('MTE3_MTE2', 1)
        T.ascend_set_flag('MTE3_MTE2', 2)
        for step in T.serial(t_cnt):
            s_cur = lt_b * tile
            chunk = T.min(tile, n_b - s_cur)
            pipe_scale(grads, g_b, s_cur, chunk, buf, step % 3, sc_0, sc_1, sc_2)
            if lt_b > 0:
                lt_b = lt_b - 1
            elif g_b > 0:
                g_b = g_b - 1
                lt_b = tiles_arr[g_b] - 1
                n_b = len_arr[g_b]
        T.ascend_wait_flag('MTE3_MTE2', 0)
        T.ascend_wait_flag('MTE3_MTE2', 1)
        T.ascend_wait_flag('MTE3_MTE2', 2)

    return run_list_stage2


@T.macro
def compute_core_tile_range(total_tiles, cores, core, out_range):
    base_t = total_tiles // cores
    extra_t = total_tiles % cores
    out_range[0] = core * base_t + T.min(core, extra_t)
    cnt = T.alloc_var(T.int32, init=base_t)
    if core < extra_t:
        cnt = base_t + 1
    out_range[1] = cnt


@T.macro
def write_core_partial_slot(out_pack_ub, partial_buf, slot_idx):
    T.ascend_pipe_barrier('PIPE_ALL')
    dst = slot_idx * PARTIAL_STRIDE
    dst_end = dst + 8
    T.copy(out_pack_ub[:8], partial_buf[dst:dst_end])
