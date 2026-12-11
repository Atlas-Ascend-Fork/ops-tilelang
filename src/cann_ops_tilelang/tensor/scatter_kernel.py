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


def _make_row_simt_macro(threads: int):
    @T.macro
    def scatter_one_row(out, index, src, row, tid, idx_axis, iters):
        for step in T.serial(iters):
            k = step * T.int64(threads) + T.int64(tid)
            if k < idx_axis:
                pos = T.cast(index[row, k], 'int64')
                out[row, pos] = src[row, k]

    @T.macro
    def run_row_simt(out, index, src, r_start, my_rows, idx_axis):
        with T.SimtVF(threads=threads):
            tid = T.get_thread_binding()
            iters = (idx_axis + T.int64(threads - 1)) // T.int64(threads)
            for ri in T.serial(my_rows):
                scatter_one_row(out, index, src, r_start + ri, tid, idx_axis, iters)

    return run_row_simt


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS)
def get_scatter_2d_row_simt_kernel(raw_dtype: str, index_dtype: str, cores: int, threads: int):
    outer = T.dynamic('outer', dtype='int64')
    dst_axis = T.dynamic('dst_axis', dtype='int64')
    idx_axis = T.dynamic('idx_axis', dtype='int64')
    run_row_simt = _make_row_simt_macro(threads)

    @T.prim_func
    def scatter_2d_row_simt_kernel(
        out: T.Tensor((outer, dst_axis), raw_dtype),
        index: T.Tensor((outer, idx_axis), index_dtype),
        src: T.Tensor((outer, idx_axis), raw_dtype),
    ):
        with T.Kernel(cores) as core_id:
            per_core = (outer + T.int64(cores - 1)) // T.int64(cores)
            r_start = T.int64(core_id) * per_core
            my_rows = T.max(T.int64(0), T.min(outer, r_start + per_core) - r_start)
            run_row_simt(out, index, src, r_start, my_rows, idx_axis)

    return scatter_2d_row_simt_kernel
