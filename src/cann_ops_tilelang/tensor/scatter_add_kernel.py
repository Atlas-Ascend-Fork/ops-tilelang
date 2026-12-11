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


def _make_coreseq_ilp4_macro(data_dtype: str, threads: int, div_shift: int):
    ilp = 4

    @T.macro
    def run_ilp4(out, index, src, c_start, c_end, my_len, div_mul):
        with T.SimtVF(threads=threads):
            tid = T.get_thread_binding()
            stride = T.int64(threads * ilp)
            full_iters = my_len // stride
            row_r = T.alloc_local((ilp,), 'int32')
            pos_r = T.alloc_local((ilp,), 'int32')
            val_r = T.alloc_local((ilp,), data_dtype)
            for step in T.serial(full_iters):
                base = c_start + step * stride + T.int64(tid)
                for u in T.unroll(ilp):
                    flat = base + T.int64(u * threads)
                    row_r[u] = T.cast((flat * div_mul) >> T.int64(div_shift), 'int32')
                    pos_r[u] = T.cast(index[flat], 'int32')
                    val_r[u] = src[flat]
                for u in T.unroll(ilp):
                    T.atomic_add(out[T.cast(row_r[u], 'int64'), T.cast(pos_r[u], 'int64')], val_r[u])
            tbase = c_start + full_iters * stride + T.int64(tid)
            for u in T.unroll(ilp):
                flat = tbase + T.int64(u * threads)
                if flat < c_end:
                    row_t = (flat * div_mul) >> T.int64(div_shift)
                    pos_t = T.cast(index[flat], 'int64')
                    T.atomic_add(out[row_t, pos_t], src[flat])

    return run_ilp4


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS)
def get_scatter_add_2d_coreseq_ilp4_kernel(
    data_dtype: str,
    index_dtype: str,
    cores: int,
    threads: int,
    div_shift: int,
):
    outer = T.dynamic('outer', dtype='int64')
    dst_axis = T.dynamic('dst_axis', dtype='int64')
    total = T.dynamic('total', dtype='int64')
    run_ilp4 = _make_coreseq_ilp4_macro(data_dtype, threads, div_shift)

    @T.prim_func
    def scatter_add_2d_coreseq_ilp4_kernel(
        out: T.Tensor((outer, dst_axis), data_dtype),
        index: T.Tensor((total,), index_dtype),
        src: T.Tensor((total,), data_dtype),
        magic_mul: T.int64,
    ):
        with T.Kernel(cores) as core_id:
            per_core = (((total + T.int64(cores - 1)) // T.int64(cores) + T.int64(31)) // T.int64(32)) * T.int64(32)
            seg_start = T.int64(core_id) * per_core
            seg_end = T.min(total, seg_start + per_core)
            seg_len = T.max(T.int64(0), seg_end - seg_start)
            run_ilp4(out, index, src, seg_start, seg_end, seg_len, magic_mul)

    return scatter_add_2d_coreseq_ilp4_kernel


def _make_row_noatomic_macro(threads: int):
    @T.macro
    def accum_one_row(out, index, src, row, idx_axis):
        for k in T.serial(idx_axis):
            pos = T.cast(index[row, k], 'int64')
            out[row, pos] = out[row, pos] + src[row, k]

    @T.macro
    def run_row_noatomic(out, index, src, r_start, r_end, my_rows, idx_axis):
        with T.SimtVF(threads=threads):
            tid = T.get_thread_binding()
            iters = (my_rows + T.int64(threads - 1)) // T.int64(threads)
            for step in T.serial(iters):
                row = r_start + step * T.int64(threads) + T.int64(tid)
                if row < r_end:
                    accum_one_row(out, index, src, row, idx_axis)

    return run_row_noatomic


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS)
def get_scatter_add_2d_row_noatomic_kernel(data_dtype: str, index_dtype: str, cores: int, threads: int):
    outer = T.dynamic('outer', dtype='int64')
    dst_axis = T.dynamic('dst_axis', dtype='int64')
    idx_axis = T.dynamic('idx_axis', dtype='int64')
    run_row_noatomic = _make_row_noatomic_macro(threads)

    @T.prim_func
    def scatter_add_2d_row_noatomic_kernel(
        out: T.Tensor((outer, dst_axis), data_dtype),
        index: T.Tensor((outer, idx_axis), index_dtype),
        src: T.Tensor((outer, idx_axis), data_dtype),
    ):
        with T.Kernel(cores) as core_id:
            per_core = (((outer + T.int64(cores - 1)) // T.int64(cores) + T.int64(31)) // T.int64(32)) * T.int64(32)
            r_start = T.int64(core_id) * per_core
            r_end = T.min(outer, r_start + per_core)
            my_rows = T.max(T.int64(0), r_end - r_start)
            run_row_noatomic(out, index, src, r_start, r_end, my_rows, idx_axis)

    return scatter_add_2d_row_noatomic_kernel


def _make_det_fiber_macro(cores: int, threads: int):
    total_threads = cores * threads

    @T.macro
    def accum_fiber(out, index, src, out_base, idx_base, idx_axis, inner):
        for k in T.serial(idx_axis):
            src_off = idx_base + k * inner
            dst_pos = T.cast(index[src_off], 'int64')
            dst_off = out_base + dst_pos * inner
            out[dst_off] = out[dst_off] + src[src_off]

    @T.macro
    def run_det_fiber(out, index, src, core_id, total_fibers, dst_axis, idx_axis, inner):
        with T.SimtVF(threads=threads):
            tid = T.get_thread_binding()
            iters = (total_fibers + T.int64(total_threads - 1)) // T.int64(total_threads)
            for step in T.serial(iters):
                fiber = step * T.int64(total_threads) + T.int64(core_id) * T.int64(threads) + T.int64(tid)
                if fiber < total_fibers:
                    outer_idx = fiber // inner
                    inner_idx = fiber - outer_idx * inner
                    out_base = outer_idx * dst_axis * inner + inner_idx
                    idx_base = outer_idx * idx_axis * inner + inner_idx
                    accum_fiber(out, index, src, out_base, idx_base, idx_axis, inner)

    return run_det_fiber


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS)
def get_scatter_add_det_fiber_3d_kernel(data_dtype: str, index_dtype: str, cores: int):
    out_len = T.dynamic('out_len', dtype='int64')
    idx_len = T.dynamic('idx_len', dtype='int64')
    run_det_fiber = _make_det_fiber_macro(cores, 256)

    @T.prim_func
    def scatter_add_det_fiber_3d_kernel(
        out: T.Tensor((out_len,), data_dtype),
        index: T.Tensor((idx_len,), index_dtype),
        src: T.Tensor((idx_len,), data_dtype),
        outer: T.int64,
        dst_axis: T.int64,
        idx_axis: T.int64,
        inner: T.int64,
    ):
        with T.Kernel(cores) as core_id:
            total_fibers = outer * inner
            run_det_fiber(out, index, src, core_id, total_fibers, dst_axis, idx_axis, inner)

    return scatter_add_det_fiber_3d_kernel
