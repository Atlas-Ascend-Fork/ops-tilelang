# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import tilelang
import tilelang.ascend.language as T

_PASS_CONFIGS_BASE = {
    tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
}
_PASS_CONFIGS_AUTO = {
    tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True,
}
_PASS_CONFIGS_NOSAFE = {
    tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}

DMA_MAX_BLOCK_BYTES = 16384
DMA_MIN_BYTES = 32
_ATOMIC_INDEX_CHUNK = 256
_SIMT_THREADS = 256


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS_AUTO)
def get_index_add_atomic_1blk_kernel(cols: int, data_dtype: str, index_dtype: str, cores: int):
    idx_bytes = 4 if index_dtype == 'int32' else 8
    align_rows = 32 // idx_bytes
    chunk_cap = _ATOMIC_INDEX_CHUNK
    ub_idx_cap = chunk_cap + align_rows
    num_rows = T.dynamic('num_rows', dtype='int64')
    num_indices = T.dynamic('num_indices', dtype='int64')

    @T.prim_func
    def index_add_atomic_prefetch_1blk_kernel(
        source: T.Tensor((num_indices, cols), data_dtype),
        index: T.Tensor((num_indices,), index_dtype),
        out: T.Tensor((num_rows, cols), data_dtype),
    ):
        with T.Kernel(cores) as core_id:
            values_ub = T.alloc_shared((cols,), data_dtype)
            index_ub = T.alloc_shared((ub_idx_cap,), index_dtype)
            T.annotate_buffer_versions({values_ub: 2})

            c64 = T.int64(cores)
            ch64 = T.int64(chunk_cap)
            al64 = T.int64(align_rows)
            core_start = (T.int64(core_id) * num_indices) // c64
            core_end = (T.int64(core_id + 1) * num_indices) // c64
            my_rows = core_end - core_start
            num_chunks = (my_rows + ch64 - T.int64(1)) // ch64

            T.set_atomic('add', data_dtype)
            for chunk in T.serial(num_chunks):
                c_off = chunk * ch64
                r0 = core_start + c_off
                c_rows = T.min(ch64, my_rows - c_off)
                aligned_start = (r0 // al64) * al64
                ub_off = r0 - aligned_start
                load_len = c_rows + ub_off
                T.copy(index[slice(aligned_start, aligned_start + load_len)], index_ub[:load_len])

                for r in T.Pipelined(c_rows, num_stages=2):
                    dst_idx = T.cast(index_ub[ub_off + r], 'int64')
                    T.copy(source[r0 + r, :cols], values_ub[:cols])
                    T.copy(values_ub[:cols], out[dst_idx, :cols])
            T.set_atomic_none()

    return index_add_atomic_prefetch_1blk_kernel


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS_BASE)
def get_index_add_atomic_mblk_kernel(cols: int, block_cols: int, data_dtype: str, index_dtype: str, cores: int):
    num_blocks = (cols + block_cols - 1) // block_cols
    num_rows = T.dynamic('num_rows', dtype='int64')
    num_indices = T.dynamic('num_indices', dtype='int64')

    @T.prim_func
    def index_add_atomic_prefetch_mblk_kernel(
        source: T.Tensor((num_indices, cols), data_dtype),
        index: T.Tensor((num_indices,), index_dtype),
        out: T.Tensor((num_rows, cols), data_dtype),
    ):
        with T.Kernel(cores) as core_id:
            tile_ub = T.alloc_shared((block_cols,), data_dtype)
            T.annotate_buffer_versions({tile_ub: 2})
            n_blk = T.int64(num_blocks)
            n_tasks = num_indices * n_blk
            t_start = (T.int64(core_id) * n_tasks) // T.int64(cores)
            t_end = (T.int64(core_id + 1) * n_tasks) // T.int64(cores)
            T.set_atomic('add', data_dtype)
            for step in T.Pipelined(t_end - t_start, num_stages=2):
                tid_task = t_start + step
                src_r = tid_task // n_blk
                blk_id = tid_task - src_r * n_blk
                col0 = blk_id * T.int64(block_cols)
                add_len = T.min(T.int64(block_cols), T.int64(cols) - col0)
                dst_r = T.cast(index[src_r], 'int64')
                T.copy(source[src_r, slice(col0, col0 + add_len)], tile_ub[:add_len])
                T.copy(tile_ub[:add_len], out[dst_r, slice(col0, col0 + add_len)])
            T.set_atomic_none()

    return index_add_atomic_prefetch_mblk_kernel


def _make_grouped_general_macro(data_dtype: str, acc_dtype: str, cores: int, threads: int):
    @T.macro
    def scan_std_run(source, sorted_idx, perm, target, alpha_val, coords, num_indices):
        outer_idx, pos, dst_pos, col = coords
        acc = T.alloc_var(acc_dtype)
        acc = T.cast(target[outer_idx, dst_pos, col], acc_dtype)
        k = T.alloc_var('int64')
        cont = T.alloc_var('int32')
        k = pos
        cont = T.int32(1)
        while cont == T.int32(1):
            acc = acc + alpha_val * T.cast(source[outer_idx, perm[k], col], acc_dtype)
            k = k + T.int64(1)
            k_safe = T.min(k, num_indices - T.int64(1))
            cont = T.if_then_else((k < num_indices) and (sorted_idx[k_safe] == dst_pos), T.int32(1), T.int32(0))
        target[outer_idx, dst_pos, col] = T.cast(acc, data_dtype)

    @T.macro
    def accum_run_col(source, sorted_idx, perm, target, alpha_val, row_flat, col, dims):
        num_indices, inner = dims
        if col < inner:
            outer_idx = row_flat // num_indices
            pos = row_flat - outer_idx * num_indices
            dst_pos = sorted_idx[pos]
            prev_pos = T.max(pos - T.int64(1), T.int64(0))
            is_start = (pos == T.int64(0)) or (sorted_idx[prev_pos] != dst_pos)
            if is_start:
                scan_std_run(source, sorted_idx, perm, target, alpha_val, (outer_idx, pos, dst_pos, col), num_indices)

    @T.macro
    def run_grouped(source, sorted_idx, perm, target, alpha_val, core_id, outer, num_indices, inner):
        with T.SimtVF(threads=threads):
            tid = T.get_thread_binding()
            t64 = T.int64(threads)
            c64 = T.int64(cores)
            col_chunks = (inner + t64 - T.int64(1)) // t64
            total_tasks = outer * num_indices * col_chunks
            iters = (total_tasks + c64 - T.int64(1)) // c64
            for step in T.serial(iters):
                task = step * c64 + T.int64(core_id)
                if task < total_tasks:
                    row_flat = task // col_chunks
                    col = (task - row_flat * col_chunks) * t64 + T.int64(tid)
                    accum_run_col(source, sorted_idx, perm, target, alpha_val, row_flat, col, (num_indices, inner))

    return run_grouped


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS_NOSAFE)
def get_index_add_grouped_general_kernel(data_dtype: str, acc_dtype: str, cores: int):
    outer = T.dynamic('outer', dtype='int64')
    axis_len = T.dynamic('axis_len', dtype='int64')
    num_indices = T.dynamic('num_indices', dtype='int64')
    inner = T.dynamic('inner', dtype='int64')
    alpha_ty = T.float32 if acc_dtype == 'float32' else (T.int32 if acc_dtype == 'int32' else T.int64)
    run_grouped = _make_grouped_general_macro(data_dtype, acc_dtype, cores, _SIMT_THREADS)

    @T.prim_func
    def index_add_grouped_general_kernel(
        source: T.Tensor((outer, num_indices, inner), data_dtype),
        sorted_idx: T.Tensor((num_indices,), 'int64'),
        perm: T.Tensor((num_indices,), 'int64'),
        target: T.Tensor((outer, axis_len, inner), data_dtype),
        alpha_val: alpha_ty,
    ):
        with T.Kernel(cores) as core_id:
            run_grouped(source, sorted_idx, perm, target, alpha_val, core_id, outer, num_indices, inner)

    return index_add_grouped_general_kernel
