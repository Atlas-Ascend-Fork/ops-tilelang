# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import tilelang
import tilelang.ascend.language as T

_PASS_CONFIGS = {
    tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
    tilelang.PassConfigKey.TL_DISABLE_THREAD_STORAGE_SYNC: True,
}


def _make_hist_macros(n_sub: int, n_vec: int, full_steps: int, ilp: int):
    @T.macro
    def zero_hist(hist_ub):
        with T.SimdVF():
            mask = T.simd.pset(32)
            zeros = T.simd.vdup(T.float32(-0.0), 'float32', mask)
            for s in T.serial(n_sub):
                for v in T.serial(n_vec):
                    T.simd.vsts(hist_ub[s, v * 64], zeros, mask)

    @T.macro
    def accum_full_chunk(hist_ub, idx_ub, src_ub):
        with T.SimtVF(threads=n_sub):
            tid = T.get_thread_binding()
            pos_r = T.alloc_local((ilp,), 'int32')
            val_r = T.alloc_local((ilp,), 'float32')
            for step in T.serial(full_steps):
                base = step * (n_sub * ilp) + tid
                for u in T.unroll(ilp):
                    pos_r[u] = T.cast(idx_ub[base + u * n_sub], 'int32')
                    val_r[u] = src_ub[base + u * n_sub]
                for u in T.unroll(ilp):
                    pos = T.cast(pos_r[u], 'int64')
                    hist_ub[tid, pos] = hist_ub[tid, pos] + val_r[u]

    @T.macro
    def accum_tail_chunk(hist_ub, idx_ub, src_ub, tail_len):
        with T.SimtVF(threads=n_sub):
            tid = T.get_thread_binding()
            t_iters = (tail_len + T.int64(n_sub - 1)) // T.int64(n_sub)
            for step in T.serial(t_iters):
                k = step * T.int64(n_sub) + T.int64(tid)
                if k < tail_len:
                    pos = T.cast(idx_ub[k], 'int64')
                    hist_ub[tid, pos] = hist_ub[tid, pos] + src_ub[k]

    return zero_hist, accum_full_chunk, accum_tail_chunk


def _make_hist_reduce_macros(n_sub: int, n_vec: int):
    @T.macro
    def sum8_vec(hist_ub, row0, vec_idx, mask, h):
        for i in T.unroll(8, explicit=True):
            h[i] = T.simd.vld(hist_ub[row0 + i, vec_idx * 64])
        for i in T.unroll(4, explicit=True):
            h[i] = T.simd.vadd(h[2 * i], h[2 * i + 1], mask)
        for i in T.unroll(2, explicit=True):
            h[i] = T.simd.vadd(h[2 * i], h[2 * i + 1], mask)
        return T.simd.vadd(h[0], h[1], mask)

    @T.macro
    def reduce_hist(hist_ub):
        with T.SimdVF():
            mask = T.simd.pset(32)
            h = T.simd.alloc_local((8,), 'float32')
            for v in T.serial(n_vec):
                sm = sum8_vec(hist_ub, 0, v, mask, h)
                T.simd.vsts(hist_ub[0, v * 64], sm, mask)
            for g in T.serial(1, n_sub // 8):
                row0 = g * 8
                for v in T.serial(n_vec):
                    sm = sum8_vec(hist_ub, row0, v, mask, h)
                    cur = T.simd.vld(hist_ub[0, v * 64])
                    T.simd.vsts(hist_ub[0, v * 64], T.simd.vadd(cur, sm, mask), mask)

    @T.macro
    def flush_one_bin(out, hist_ub, row, bin_idx):
        val = T.alloc_var('float32')
        val = hist_ub[0, bin_idx]
        if T.reinterpret(val, 'uint32') != T.uint32(0x80000000):
            T.atomic_add(out[row, bin_idx], val)

    @T.macro
    def flush_hist_atomic(out, hist_ub, row, dst_axis):
        with T.SimtVF(threads=256):
            tid = T.get_thread_binding()
            iters = (dst_axis + T.int64(255)) // T.int64(256)
            for step in T.serial(iters):
                bin_idx = step * T.int64(256) + T.int64(tid)
                if bin_idx < dst_axis:
                    flush_one_bin(out, hist_ub, row, bin_idx)

    return reduce_hist, flush_hist_atomic


def _make_hist_pingpong_macro(chunk: int, n_sub: int, n_vec: int, full_steps: int, ilp: int):
    zero_hist, accum_full_chunk, accum_tail_chunk = _make_hist_macros(n_sub, n_vec, full_steps, ilp)
    reduce_hist, flush_hist_atomic = _make_hist_reduce_macros(n_sub, n_vec)
    c64 = T.int64(chunk)

    @T.macro
    def run_pairs_loop(index, src, hist_ub, slot0, slot1, row, k_start, pairs):
        idx_ub0, src_ub0 = slot0
        idx_ub1, src_ub1 = slot1
        T.copy(index[row, slice(k_start, k_start + c64)], idx_ub0[:chunk])
        T.copy(src[row, slice(k_start, k_start + c64)], src_ub0[:chunk])
        for pi in T.serial(pairs):
            c1 = k_start + (pi * T.int64(2) + T.int64(1)) * c64
            T.copy(index[row, slice(c1, c1 + c64)], idx_ub1[:chunk])
            T.copy(src[row, slice(c1, c1 + c64)], src_ub1[:chunk])
            accum_full_chunk(hist_ub, idx_ub0, src_ub0)
            if pi + T.int64(1) < pairs:
                c2 = k_start + (pi * T.int64(2) + T.int64(2)) * c64
                T.copy(index[row, slice(c2, c2 + c64)], idx_ub0[:chunk])
                T.copy(src[row, slice(c2, c2 + c64)], src_ub0[:chunk])
            accum_full_chunk(hist_ub, idx_ub1, src_ub1)

    @T.macro
    def run_row_split(tensors, hist_ub, slot0, slot1, row, k_bounds, dst_axis):
        out, index, src = tensors
        k_start, k_end = k_bounds
        my_len = T.max(T.int64(0), k_end - k_start)
        full_chunks = my_len // c64
        pairs = full_chunks // T.int64(2)
        rem_full = full_chunks - pairs * T.int64(2)
        tail_start = k_start + full_chunks * c64
        tail_len = T.max(T.int64(0), k_end - tail_start)

        zero_hist(hist_ub)
        if pairs > T.int64(0):
            run_pairs_loop(index, src, hist_ub, slot0, slot1, row, k_start, pairs)
        if rem_full > T.int64(0):
            cs = k_start + (pairs * T.int64(2)) * c64
            T.copy(index[row, slice(cs, cs + c64)], slot0[0][:chunk])
            T.copy(src[row, slice(cs, cs + c64)], slot0[1][:chunk])
            accum_full_chunk(hist_ub, slot0[0], slot0[1])
        if tail_len > T.int64(0):
            T.copy(index[row, slice(tail_start, tail_start + tail_len)], slot0[0][:tail_len])
            T.copy(src[row, slice(tail_start, tail_start + tail_len)], slot0[1][:tail_len])
            accum_tail_chunk(hist_ub, slot0[0], slot0[1], tail_len)
        reduce_hist(hist_ub)
        flush_hist_atomic(out, hist_ub, row, dst_axis)

    return run_row_split


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS)
def get_scatter_add_2d_ub_hist_kernel(index_dtype: str, splits_per_row: int, max_rows: int):
    outer = T.dynamic('outer', dtype='int64')
    dst_axis = T.dynamic('dst_axis', dtype='int64')
    idx_axis = T.dynamic('idx_axis', dtype='int64')
    cores = max_rows * splits_per_row
    n_sub = 48
    pad_bins = 1032
    ilp = 8
    chunk = 1152 if index_dtype == 'int32' else 768
    full_steps = chunk // (n_sub * ilp)
    n_vec = 1024 // 64
    run_row_split = _make_hist_pingpong_macro(chunk, n_sub, n_vec, full_steps, ilp)

    @T.prim_func
    def scatter_add_2d_ub_hist_kernel(
        out: T.Tensor((outer, dst_axis), 'float32'),
        index: T.Tensor((outer, idx_axis), index_dtype),
        src: T.Tensor((outer, idx_axis), 'float32'),
    ):
        with T.Kernel(cores) as core_id:
            row = T.int64(core_id) // T.int64(splits_per_row)
            sp = T.int64(core_id) - row * T.int64(splits_per_row)
            hist_ub = T.alloc_shared((n_sub, pad_bins), 'float32')
            slot0 = (T.alloc_shared((chunk,), index_dtype), T.alloc_shared((chunk,), 'float32'))
            slot1 = (T.alloc_shared((chunk,), index_dtype), T.alloc_shared((chunk,), 'float32'))
            if row < outer:
                per_sp = (
                    ((idx_axis + T.int64(splits_per_row - 1)) // T.int64(splits_per_row) + T.int64(7)) // T.int64(8)
                ) * T.int64(8)
                k_start = sp * per_sp
                k_end = T.min(idx_axis, k_start + per_sp)
                run_row_split((out, index, src), hist_ub, slot0, slot1, row, (k_start, k_end), dst_axis)

    return scatter_add_2d_ub_hist_kernel
