# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import math

import tilelang
import tilelang.ascend.language as T

_PASS_CONFIGS_BASE = {
    tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
}

DMA_MAX_BLOCK_BYTES = 16384
DMA_MIN_BYTES = 32
NARROW_MAX_BYTES = 64
SIMT_THREADS = 256
MAX_INDEX_CHUNK = 512

_PASS_CONFIGS_AUTO = {
    tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True,
}


def _choose_batched_tile(row_bytes: int, is_large_m: bool) -> tuple[int, int]:
    if row_bytes <= 512:
        return 32, 4
    if row_bytes <= 1024:
        return 8, 4
    if row_bytes <= 4096:
        return 8, 2
    if row_bytes <= 8192:
        return (8, 2) if is_large_m else (4, 2)
    return 4, 2


def _make_batched_gather_macro(cols: int, block_rows: int):
    @T.macro
    def gather_tile(x, index_ub, values_ub, local_r0, copy_rows):
        for r in T.serial(block_rows):
            if r < copy_rows:
                src_idx = T.cast(index_ub[local_r0 + r], 'int64')
                T.copy(x[src_idx, :cols], values_ub[r, :cols])

    return gather_tile


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS_AUTO)
def get_index_select_dma_batched_kernel(
    cols: int,
    elem_bytes: int,
    data_dtype: str,
    index_dtype: str,
    cores: int,
    is_large_m: bool,
):
    row_bytes = cols * elem_bytes
    block_rows, stages = _choose_batched_tile(row_bytes, is_large_m)
    idx_bytes = 4 if index_dtype == 'int32' else 8
    align_rows = 32 // idx_bytes
    step_align = math.lcm(block_rows, align_rows)
    index_chunk = max(step_align, (MAX_INDEX_CHUNK // step_align) * step_align)
    gather_tile = _make_batched_gather_macro(cols, block_rows)

    num_rows = T.dynamic('num_rows', dtype='int64')
    num_indices = T.dynamic('num_indices', dtype='int64')

    @T.prim_func
    def index_select_dma_batched_kernel(
        x: T.Tensor((num_rows, cols), data_dtype),
        index: T.Tensor((num_indices,), index_dtype),
        output: T.Tensor((num_indices, cols), data_dtype),
    ):
        with T.Kernel(cores) as core_id:
            values_ub = T.alloc_shared((block_rows, cols), data_dtype)
            index_ub = T.alloc_shared((index_chunk,), index_dtype)
            T.annotate_buffer_versions({values_ub: stages})

            c64 = T.int64(cores)
            a64 = T.int64(align_rows)
            rows_per_core = (((num_indices + c64 - T.int64(1)) // c64 + a64 - T.int64(1)) // a64) * a64
            core_start = T.int64(core_id) * rows_per_core
            rem_total = num_indices - core_start
            my_rows = T.if_then_else(rem_total > T.int64(0), T.min(rows_per_core, rem_total), T.int64(0))
            chunk64 = T.int64(index_chunk)
            blk64 = T.int64(block_rows)
            num_chunks = (my_rows + chunk64 - T.int64(1)) // chunk64

            for chunk in T.serial(num_chunks):
                chunk_off = chunk * chunk64
                chunk_r0 = core_start + chunk_off
                chunk_rows = T.min(chunk64, my_rows - chunk_off)
                T.copy(index[slice(chunk_r0, chunk_r0 + chunk_rows)], index_ub[:chunk_rows])
                chunk_tiles = (chunk_rows + blk64 - T.int64(1)) // blk64

                for tile in T.Pipelined(chunk_tiles, num_stages=stages):
                    local_r0 = tile * blk64
                    r0 = chunk_r0 + local_r0
                    copy_rows = T.min(blk64, chunk_rows - local_r0)
                    gather_tile(x, index_ub, values_ub, local_r0, copy_rows)
                    T.copy(values_ub[:copy_rows, :cols], output[slice(r0, r0 + copy_rows), :cols])

    return index_select_dma_batched_kernel


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS_BASE)
def get_index_select_dma_wide_kernel(
    cols: int,
    elem_bytes: int,
    data_dtype: str,
    index_dtype: str,
    cores: int,
):
    block_cols = min(cols, DMA_MAX_BLOCK_BYTES // elem_bytes)
    num_dim_blocks = (cols + block_cols - 1) // block_cols
    num_rows = T.dynamic('num_rows', dtype='int64')
    num_indices = T.dynamic('num_indices', dtype='int64')

    @T.prim_func
    def index_select_dma_wide_kernel(
        x: T.Tensor((num_rows, cols), data_dtype),
        index: T.Tensor((num_indices,), index_dtype),
        output: T.Tensor((num_indices, cols), data_dtype),
    ):
        with T.Kernel(cores) as core_id:
            values_ub = T.alloc_shared((block_cols,), data_dtype)
            T.annotate_buffer_versions({values_ub: 2})
            nb64 = T.int64(num_dim_blocks)
            total_tasks = num_indices * nb64
            core_start = (T.int64(core_id) * total_tasks) // T.int64(cores)
            core_end = (T.int64(core_id + 1) * total_tasks) // T.int64(cores)
            for t in T.Pipelined(core_end - core_start, num_stages=2):
                task = core_start + t
                row_idx = task // nb64
                dim_block = task - row_idx * nb64
                dim_start = dim_block * T.int64(block_cols)
                copy_len = T.min(T.int64(block_cols), T.int64(cols) - dim_start)
                src_idx = T.cast(index[row_idx], 'int64')
                T.copy(x[src_idx, slice(dim_start, dim_start + copy_len)], values_ub[:copy_len])
                T.copy(values_ub[:copy_len], output[row_idx, slice(dim_start, dim_start + copy_len)])

    return index_select_dma_wide_kernel


def _make_narrow_macros(cols: int, threads: int, serial_iters: int, out_align_rows: int):
    @T.macro
    def narrow_read(x, index_ub, values_ub, copy_elems):
        with T.SimtVF(threads=threads):
            tid = T.get_thread_binding()
            for it in T.serial(serial_iters):
                elem = it * threads + tid
                if elem < copy_elems:
                    r = elem // cols
                    c = elem % cols
                    src_idx = T.cast(index_ub[r], 'int64')
                    values_ub[r, c] = x[src_idx, c]

    @T.macro
    def narrow_simt_store(values_ub, output, r0, copy_elems):
        with T.SimtVF(threads=threads):
            tid = T.get_thread_binding()
            for it in T.serial(serial_iters):
                elem = it * threads + tid
                if elem < copy_elems:
                    r = elem // cols
                    c = elem % cols
                    output[r0 + r, c] = values_ub[r, c]

    @T.macro
    def narrow_write(values_ub, output, r0, copy_rows, copy_elems):
        if (copy_rows % out_align_rows) == 0:
            T.copy(values_ub[:copy_rows, :cols], output[slice(r0, r0 + copy_rows), :cols])
        else:
            narrow_simt_store(values_ub, output, r0, copy_elems)

    return narrow_read, narrow_write


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS_BASE)
def get_index_select_narrow_native_kernel(
    cols: int,
    elem_bytes: int,
    data_dtype: str,
    index_dtype: str,
    cores: int,
):
    row_bytes = cols * elem_bytes
    idx_bytes = 4 if index_dtype == 'int32' else 8
    out_align_rows = math.lcm(32, row_bytes) // row_bytes
    row_align = math.lcm(out_align_rows, 32 // idx_bytes)
    target_rows = max(row_align, min(128, 768 // max(cols, 1)))
    block_rows = max(row_align, (target_rows // row_align) * row_align)
    tile_elems = block_rows * cols
    threads = min(1024, ((tile_elems + 31) // 32) * 32)
    serial_iters = (tile_elems + threads - 1) // threads
    narrow_read, narrow_write = _make_narrow_macros(cols, threads, serial_iters, out_align_rows)

    num_rows = T.dynamic('num_rows', dtype='int64')
    num_indices = T.dynamic('num_indices')

    @T.prim_func
    def index_select_narrow_kernel(
        x: T.Tensor((num_rows, cols), data_dtype),
        index: T.Tensor((num_indices,), index_dtype),
        output: T.Tensor((num_indices, cols), data_dtype),
    ):
        with T.Kernel(cores) as core_id:
            values_ub = T.alloc_shared((block_rows, cols), data_dtype)
            index_ub = T.alloc_shared((block_rows,), index_dtype)
            rows_per_core = T.ceildiv(T.ceildiv(num_indices, cores), row_align) * row_align
            core_start = core_id * rows_per_core
            rem_total = num_indices - core_start
            my_rows = T.if_then_else(rem_total > 0, T.min(rows_per_core, rem_total), 0)
            num_tiles = T.ceildiv(my_rows, block_rows)

            for tile in T.serial(num_tiles):
                r0 = core_start + tile * block_rows
                copy_rows = T.min(block_rows, my_rows - tile * block_rows)
                copy_elems = copy_rows * cols
                T.copy(index[slice(r0, r0 + copy_rows)], index_ub[:copy_rows])
                narrow_read(x, index_ub, values_ub, copy_elems)
                narrow_write(values_ub, output, r0, copy_rows, copy_elems)

    return index_select_narrow_kernel


def _make_simt_general_macro(cores: int, threads: int):
    @T.macro
    def copy_byte(x, index, output, row_flat, col, num_indices, inner_bytes):
        if col < inner_bytes:
            outer_idx = row_flat // num_indices
            m_idx = row_flat - outer_idx * num_indices
            src_idx = T.cast(index[m_idx], 'int64')
            output[outer_idx, m_idx, col] = x[outer_idx, src_idx, col]

    @T.macro
    def run_simt(x, index, output, core_id, outer, num_indices, inner_bytes):
        with T.SimtVF(threads=threads):
            tid = T.get_thread_binding()
            t64 = T.int64(threads)
            c64 = T.int64(cores)
            col_chunks = (inner_bytes + t64 - T.int64(1)) // t64
            total_tasks = outer * num_indices * col_chunks
            iters = (total_tasks + c64 - T.int64(1)) // c64
            for step in T.serial(iters):
                task = step * c64 + T.int64(core_id)
                if task < total_tasks:
                    row_flat = task // col_chunks
                    col = (task - row_flat * col_chunks) * t64 + T.int64(tid)
                    copy_byte(x, index, output, row_flat, col, num_indices, inner_bytes)

    return run_simt


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS_BASE)
def get_index_select_simt_general_kernel(index_dtype: str, cores: int):
    outer = T.dynamic('outer', dtype='int64')
    axis_len = T.dynamic('axis_len', dtype='int64')
    num_indices = T.dynamic('num_indices', dtype='int64')
    inner_bytes = T.dynamic('inner_bytes', dtype='int64')
    run_simt = _make_simt_general_macro(cores, SIMT_THREADS)

    @T.prim_func
    def index_select_simt_general_kernel(
        x: T.Tensor((outer, axis_len, inner_bytes), 'int8'),
        index: T.Tensor((num_indices,), index_dtype),
        output: T.Tensor((outer, num_indices, inner_bytes), 'int8'),
    ):
        with T.Kernel(cores) as core_id:
            run_simt(x, index, output, core_id, outer, num_indices, inner_bytes)

    return index_select_simt_general_kernel
