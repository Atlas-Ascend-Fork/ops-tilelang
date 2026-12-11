# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import tilelang
import tilelang.ascend.language as T

_PASS_CONFIGS = {
    tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}


def _make_scatter_slot_macros(raw_dtype: str, cols: int, batch_rows: int, threads: int):
    per_t = (batch_rows * cols) // threads
    per_row_it = cols // threads

    @T.macro
    def scatter_full_slot(row_ub, idx_ub, src_ub):
        with T.SimtVF(threads=threads):
            tid = T.get_thread_binding()
            pos_r = T.alloc_local((per_t,), 'int32')
            val_r = T.alloc_local((per_t,), raw_dtype)
            for u in T.unroll(per_t):
                flat = T.int64(u * threads) + T.int64(tid)
                b = flat // T.int64(cols)
                k = flat - b * T.int64(cols)
                pos_r[u] = T.cast(idx_ub[b, k], 'int32')
                val_r[u] = src_ub[b, k]
            for u in T.unroll(per_t):
                flat = T.int64(u * threads) + T.int64(tid)
                b = flat // T.int64(cols)
                row_ub[b, T.cast(pos_r[u], 'int64')] = val_r[u]

    @T.macro
    def scatter_tail_rows(row_ub, idx_ub, src_ub, tail_rows):
        with T.SimtVF(threads=threads):
            tid = T.get_thread_binding()
            pos_t = T.alloc_local((per_row_it,), 'int32')
            val_t = T.alloc_local((per_row_it,), raw_dtype)
            for b in T.serial(tail_rows):
                for u in T.unroll(per_row_it):
                    k = T.int64(u * threads) + T.int64(tid)
                    pos_t[u] = T.cast(idx_ub[b, k], 'int32')
                    val_t[u] = src_ub[b, k]
                for u in T.unroll(per_row_it):
                    row_ub[b, T.cast(pos_t[u], 'int64')] = val_t[u]

    return scatter_full_slot, scatter_tail_rows


def _make_pingpong_body_macro(spec: tuple[str, str, int, int, int, int, int]):
    raw_dtype, index_dtype, row_cap, batch_rows, exact_idx, _, threads = spec
    scatter_full_slot, scatter_tail_rows = _make_scatter_slot_macros(raw_dtype, exact_idx, batch_rows, threads)
    b64 = T.int64(batch_rows)

    @T.macro
    def load_full(dst, idx, vals, row_ub, idx_ub, src_ub, rb, dst_axis):
        T.copy(dst[slice(rb, rb + b64), :dst_axis], row_ub[:batch_rows, :dst_axis])
        T.copy(idx[slice(rb, rb + b64), :exact_idx], idx_ub[:batch_rows, :exact_idx])
        T.copy(vals[slice(rb, rb + b64), :exact_idx], src_ub[:batch_rows, :exact_idx])

    @T.macro
    def run_pingpong(dst, idx, vals, r_start, my_rows, dst_axis, idx_axis):
        _ = idx_axis
        n_full = my_rows // b64
        n_pairs = n_full // T.int64(2)
        rem_full = n_full - n_pairs * T.int64(2)
        tail_rows = my_rows - n_full * b64
        row0 = T.alloc_shared((batch_rows, row_cap), raw_dtype)
        idx0 = T.alloc_shared((batch_rows, exact_idx), index_dtype)
        src0 = T.alloc_shared((batch_rows, exact_idx), raw_dtype)
        row1 = T.alloc_shared((batch_rows, row_cap), raw_dtype)
        idx1 = T.alloc_shared((batch_rows, exact_idx), index_dtype)
        src1 = T.alloc_shared((batch_rows, exact_idx), raw_dtype)
        for pi in T.serial(n_pairs):
            rb0 = r_start + (pi * T.int64(2)) * b64
            rb1 = rb0 + b64
            load_full(dst, idx, vals, row0, idx0, src0, rb0, dst_axis)
            load_full(dst, idx, vals, row1, idx1, src1, rb1, dst_axis)
            scatter_full_slot(row0, idx0, src0)
            T.copy(row0[:batch_rows, :dst_axis], dst[slice(rb0, rb0 + b64), :dst_axis])
            scatter_full_slot(row1, idx1, src1)
            T.copy(row1[:batch_rows, :dst_axis], dst[slice(rb1, rb1 + b64), :dst_axis])
        if rem_full > T.int64(0):
            rb = r_start + (n_pairs * T.int64(2)) * b64
            load_full(dst, idx, vals, row0, idx0, src0, rb, dst_axis)
            scatter_full_slot(row0, idx0, src0)
            T.copy(row0[:batch_rows, :dst_axis], dst[slice(rb, rb + b64), :dst_axis])
        if tail_rows > T.int64(0):
            rb = r_start + n_full * b64
            T.copy(dst[slice(rb, rb + tail_rows), :dst_axis], row0[:tail_rows, :dst_axis])
            T.copy(idx[slice(rb, rb + tail_rows), :exact_idx], idx0[:tail_rows, :exact_idx])
            T.copy(vals[slice(rb, rb + tail_rows), :exact_idx], src0[:tail_rows, :exact_idx])
            scatter_tail_rows(row0, idx0, src0, tail_rows)
            T.copy(row0[:tail_rows, :dst_axis], dst[slice(rb, rb + tail_rows), :dst_axis])

    return run_pingpong


def _make_chunk_helpers(raw_dtype: str, batch_rows: int, idx_chunk: int, threads: int):
    scatter_full_slot, scatter_tail_rows = _make_scatter_slot_macros(raw_dtype, idx_chunk, batch_rows, threads)
    b64 = T.int64(batch_rows)
    c64 = T.int64(idx_chunk)

    @T.macro
    def scatter_scalar_tail(row_ub, idx_ub, src_ub, num_rows, tail_idx):
        for b in T.serial(num_rows):
            for k in T.serial(tail_idx):
                pos = T.cast(idx_ub[b, k], 'int64')
                row_ub[b, pos] = src_ub[b, k]

    @T.macro
    def run_full_one(dst, idx, vals, row_ub, idx_ub, src_ub, rb, dst_axis, n_chunks, tail_idx):
        T.copy(dst[slice(rb, rb + b64), :dst_axis], row_ub[:batch_rows, :dst_axis])
        for ci in T.serial(n_chunks):
            cs = ci * c64
            T.copy(idx[slice(rb, rb + b64), slice(cs, cs + c64)], idx_ub[:batch_rows, :idx_chunk])
            T.copy(vals[slice(rb, rb + b64), slice(cs, cs + c64)], src_ub[:batch_rows, :idx_chunk])
            scatter_full_slot(row_ub, idx_ub, src_ub)
        if tail_idx > T.int64(0):
            cs = n_chunks * c64
            T.copy(idx[slice(rb, rb + b64), slice(cs, cs + tail_idx)], idx_ub[:batch_rows, :tail_idx])
            T.copy(vals[slice(rb, rb + b64), slice(cs, cs + tail_idx)], src_ub[:batch_rows, :tail_idx])
            scatter_scalar_tail(row_ub, idx_ub, src_ub, batch_rows, tail_idx)
        T.copy(row_ub[:batch_rows, :dst_axis], dst[slice(rb, rb + b64), :dst_axis])

    @T.macro
    def run_tail_one(dst, idx, vals, row_ub, idx_ub, src_ub, rb, dst_axis, tail_rows, tail_idx):
        n_chunks = (idx.shape[1] - tail_idx) // c64
        T.copy(dst[slice(rb, rb + tail_rows), :dst_axis], row_ub[:tail_rows, :dst_axis])
        for ci in T.serial(n_chunks):
            cs = ci * c64
            T.copy(idx[slice(rb, rb + tail_rows), slice(cs, cs + c64)], idx_ub[:tail_rows, :idx_chunk])
            T.copy(vals[slice(rb, rb + tail_rows), slice(cs, cs + c64)], src_ub[:tail_rows, :idx_chunk])
            scatter_tail_rows(row_ub, idx_ub, src_ub, tail_rows)
        if tail_idx > T.int64(0):
            cs = n_chunks * c64
            T.copy(idx[slice(rb, rb + tail_rows), slice(cs, cs + tail_idx)], idx_ub[:tail_rows, :tail_idx])
            T.copy(vals[slice(rb, rb + tail_rows), slice(cs, cs + tail_idx)], src_ub[:tail_rows, :tail_idx])
            scatter_scalar_tail(row_ub, idx_ub, src_ub, tail_rows, tail_idx)
        T.copy(row_ub[:tail_rows, :dst_axis], dst[slice(rb, rb + tail_rows), :dst_axis])

    return run_full_one, run_tail_one


def _make_chunk_body_macro(spec: tuple[str, str, int, int, int, int, int]):
    raw_dtype, index_dtype, row_cap, batch_rows, idx_chunk, _, threads = spec
    run_full_one, run_tail_one = _make_chunk_helpers(raw_dtype, batch_rows, idx_chunk, threads)
    b64 = T.int64(batch_rows)
    c64 = T.int64(idx_chunk)

    @T.macro
    def run_chunk(dst, idx, vals, r_start, my_rows, dst_axis, idx_axis):
        n_full = my_rows // b64
        tail_rows = my_rows - n_full * b64
        n_chunks = idx_axis // c64
        tail_idx = idx_axis - n_chunks * c64
        row_ub = T.alloc_shared((batch_rows, row_cap), raw_dtype)
        idx_ub = T.alloc_shared((batch_rows, idx_chunk), index_dtype)
        src_ub = T.alloc_shared((batch_rows, idx_chunk), raw_dtype)
        for bi in T.serial(n_full):
            rb = r_start + bi * b64
            run_full_one(dst, idx, vals, row_ub, idx_ub, src_ub, rb, dst_axis, n_chunks, tail_idx)
        if tail_rows > T.int64(0):
            rb = r_start + n_full * b64
            run_tail_one(dst, idx, vals, row_ub, idx_ub, src_ub, rb, dst_axis, tail_rows, tail_idx)

    return run_chunk


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS)
def get_scatter_2d_ub_kernel(
    mode: str,
    raw_dtype: str,
    index_dtype: str,
    row_cap: int,
    batch_rows: int,
    idx_param: int,
    cores: int,
    threads: int,
):
    spec = (raw_dtype, index_dtype, row_cap, batch_rows, idx_param, cores, threads)
    outer = T.dynamic('outer', dtype='int64')
    dst_axis = T.dynamic('dst_axis', dtype='int64')
    idx_axis = T.dynamic('idx_axis', dtype='int64')
    run_body = _make_pingpong_body_macro(spec) if mode == 'pingpong' else _make_chunk_body_macro(spec)

    @T.prim_func
    def scatter_2d_ub_kernel(
        dst: T.Tensor((outer, dst_axis), raw_dtype),
        idx: T.Tensor((outer, idx_axis), index_dtype),
        vals: T.Tensor((outer, idx_axis), raw_dtype),
    ):
        with T.Kernel(cores) as core_id:
            per_core = (outer + T.int64(cores - 1)) // T.int64(cores)
            r_start = T.int64(core_id) * per_core
            my_rows = T.max(T.int64(0), T.min(outer, r_start + per_core) - r_start)
            run_body(dst, idx, vals, r_start, my_rows, dst_axis, idx_axis)

    return scatter_2d_ub_kernel
