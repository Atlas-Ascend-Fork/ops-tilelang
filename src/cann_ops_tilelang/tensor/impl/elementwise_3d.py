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


def _make_op_macro(mode: str):
    if mode == 'gather':

        @T.macro
        def apply_op(primary, secondary, off, flat):
            secondary[flat] = primary[off]

        return apply_op
    if mode == 'scatter':

        @T.macro
        def apply_op(primary, secondary, off, flat):
            primary[off] = secondary[flat]

        return apply_op

    @T.macro
    def apply_op(primary, secondary, off, flat):
        T.atomic_add(primary[off], secondary[flat])

    return apply_op


def _make_flat_3d_macro(mode: str, cores: int, threads: int):
    total_threads = cores * threads
    apply_op = _make_op_macro(mode)

    @T.macro
    def run_flat_3d(primary, index, secondary, core_id, idx_len, axis_len, stride_o, inner):
        with T.SimtVF(threads=threads):
            tid = T.get_thread_binding()
            iters = (idx_len + T.int64(total_threads - 1)) // T.int64(total_threads)
            for step in T.serial(iters):
                flat = step * T.int64(total_threads) + T.int64(core_id) * T.int64(threads) + T.int64(tid)
                if flat < idx_len:
                    outer_idx = T.truncdiv(flat, stride_o)
                    inner_idx = T.truncmod(flat, inner)
                    pos = T.cast(index[flat], 'int64')
                    off = T.alloc_var('int64')
                    off = (outer_idx * axis_len + pos) * inner + inner_idx
                    apply_op(primary, secondary, off, flat)

    return run_flat_3d


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS)
def get_elementwise_3d_flat_kernel(mode: str, data_dtype: str, index_dtype: str, cores: int):
    primary_len = T.dynamic('primary_len', dtype='int64')
    idx_len = T.dynamic('idx_len', dtype='int64')
    run_flat_3d = _make_flat_3d_macro(mode, cores, 256)

    @T.prim_func
    def elementwise_3d_flat_kernel(
        primary: T.Tensor((primary_len,), data_dtype),
        index: T.Tensor((idx_len,), index_dtype),
        secondary: T.Tensor((idx_len,), data_dtype),
        axis_len: T.int64,
        idx_axis: T.int64,
        inner: T.int64,
    ):
        with T.Kernel(cores) as core_id:
            stride_o = idx_axis * inner
            run_flat_3d(primary, index, secondary, core_id, idx_len, axis_len, stride_o, inner)

    return elementwise_3d_flat_kernel
