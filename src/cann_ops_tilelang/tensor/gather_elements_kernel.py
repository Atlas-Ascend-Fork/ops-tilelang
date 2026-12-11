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


def _make_k1_body_macro(cores: int, threads: int):
    total_threads = cores * threads

    @T.macro
    def run_k1(x, index, output, core_id, outer):
        with T.SimtVF(threads=threads):
            tid = T.get_thread_binding()
            iters = (outer + T.int64(total_threads - 1)) // T.int64(total_threads)
            for step in T.serial(iters):
                o_var = step * T.int64(total_threads) + T.int64(core_id) * T.int64(threads) + T.int64(tid)
                if o_var < outer:
                    src_pos = T.cast(index[o_var, 0], 'int64')
                    output[o_var, 0] = x[o_var, src_pos]

    return run_k1


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS)
def get_gather_elements_2d_k1_kernel(data_dtype: str, index_dtype: str, cores: int, threads: int):
    outer = T.dynamic('outer', dtype='int64')
    x_axis = T.dynamic('x_axis', dtype='int64')
    run_k1 = _make_k1_body_macro(cores, threads)

    @T.prim_func
    def gather_elements_2d_k1_kernel(
        x: T.Tensor((outer, x_axis), data_dtype),
        index: T.Tensor((outer, 1), index_dtype),
        output: T.Tensor((outer, 1), data_dtype),
    ):
        with T.Kernel(cores) as core_id:
            run_k1(x, index, output, core_id, outer)

    return gather_elements_2d_k1_kernel


def _make_k1_ilp4_macro(data_dtype: str, threads: int):
    ilp = 4

    @T.macro
    def run_k1_ilp4(x, index, output, c_start, c_end, my_len):
        with T.SimtVF(threads=threads):
            tid = T.get_thread_binding()
            stride = T.int64(threads * ilp)
            full_iters = my_len // stride
            idx_regs = T.alloc_local((ilp,), 'int32')
            val_regs = T.alloc_local((ilp,), data_dtype)
            for step in T.serial(full_iters):
                base = c_start + step * stride + T.int64(tid)
                for u in T.unroll(ilp):
                    row = base + T.int64(u * threads)
                    idx_regs[u] = T.cast(index[row, 0], 'int32')
                for u in T.unroll(ilp):
                    row = base + T.int64(u * threads)
                    val_regs[u] = x[row, T.cast(idx_regs[u], 'int64')]
                for u in T.unroll(ilp):
                    row = base + T.int64(u * threads)
                    output[row, 0] = val_regs[u]
            tail_base = c_start + full_iters * stride + T.int64(tid)
            for u in T.unroll(ilp):
                row = tail_base + T.int64(u * threads)
                if row < c_end:
                    src_pos = T.cast(index[row, 0], 'int64')
                    output[row, 0] = x[row, src_pos]

    return run_k1_ilp4


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS)
def get_gather_elements_2d_k1_ilp4_kernel(data_dtype: str, index_dtype: str, cores: int, threads: int):
    outer = T.dynamic('outer', dtype='int64')
    x_axis = T.dynamic('x_axis', dtype='int64')
    run_k1_ilp4 = _make_k1_ilp4_macro(data_dtype, threads)

    @T.prim_func
    def gather_elements_2d_k1_ilp4_kernel(
        x: T.Tensor((outer, x_axis), data_dtype),
        index: T.Tensor((outer, 1), index_dtype),
        output: T.Tensor((outer, 1), data_dtype),
    ):
        with T.Kernel(cores) as core_id:
            per_core = (((outer + T.int64(cores - 1)) // T.int64(cores) + T.int64(31)) // T.int64(32)) * T.int64(32)
            c_start = T.int64(core_id) * per_core
            c_end = T.min(outer, c_start + per_core)
            my_len = T.max(T.int64(0), c_end - c_start)
            run_k1_ilp4(x, index, output, c_start, c_end, my_len)

    return gather_elements_2d_k1_ilp4_kernel


def _make_coreseq_macro(threads: int, div_shift: int):
    @T.macro
    def run_coreseq(x, index, output, c_start, c_end, my_len, div_mul):
        with T.SimtVF(threads=threads):
            tid = T.get_thread_binding()
            iters = (my_len + T.int64(threads - 1)) // T.int64(threads)
            for step in T.serial(iters):
                flat = c_start + step * T.int64(threads) + T.int64(tid)
                if flat < c_end:
                    row = (flat * div_mul) >> T.int64(div_shift)
                    src_pos = T.cast(index[flat], 'int64')
                    output[flat] = x[row, src_pos]

    return run_coreseq


def _make_coreseq_ilp4_macro(data_dtype: str, threads: int, div_shift: int):
    ilp = 4

    @T.macro
    def run_coreseq_ilp4(x, index, output, c_start, c_end, my_len, div_mul):
        with T.SimtVF(threads=threads):
            tid = T.get_thread_binding()
            stride = T.int64(threads * ilp)
            full_iters = my_len // stride
            idx_regs = T.alloc_local((ilp,), 'int32')
            row_regs = T.alloc_local((ilp,), 'int32')
            val_regs = T.alloc_local((ilp,), data_dtype)
            for step in T.serial(full_iters):
                base = c_start + step * stride + T.int64(tid)
                for u in T.unroll(ilp):
                    flat = base + T.int64(u * threads)
                    row_regs[u] = T.cast((flat * div_mul) >> T.int64(div_shift), 'int32')
                    idx_regs[u] = T.cast(index[flat], 'int32')
                for u in T.unroll(ilp):
                    val_regs[u] = x[T.cast(row_regs[u], 'int64'), T.cast(idx_regs[u], 'int64')]
                for u in T.unroll(ilp):
                    flat = base + T.int64(u * threads)
                    output[flat] = val_regs[u]
            tail_base = c_start + full_iters * stride + T.int64(tid)
            for u in T.unroll(ilp):
                flat = tail_base + T.int64(u * threads)
                if flat < c_end:
                    row = (flat * div_mul) >> T.int64(div_shift)
                    src_pos = T.cast(index[flat], 'int64')
                    output[flat] = x[row, src_pos]

    return run_coreseq_ilp4


def _make_ub_io_macro(data_dtype: str, index_dtype: str, threads: int, div_shift: int):
    chunk = 2048
    c64 = T.int64(chunk)

    @T.macro
    def run_ub_gather(x, idx_ub, out_ub, ch_off, ch_len, div_mul):
        with T.SimtVF(threads=threads):
            tid = T.get_thread_binding()
            iters = (ch_len + T.int64(threads - 1)) // T.int64(threads)
            for step in T.serial(iters):
                loc = step * T.int64(threads) + T.int64(tid)
                if loc < ch_len:
                    flat = ch_off + loc
                    row = (flat * div_mul) >> T.int64(div_shift)
                    out_ub[loc] = x[row, T.cast(idx_ub[loc], 'int64')]

    @T.macro
    def run_ub_io(x, index, output, c_start, c_end, my_len, div_mul):
        idx_ub = T.alloc_shared((chunk,), index_dtype)
        out_ub = T.alloc_shared((chunk,), data_dtype)
        n_chunks = (my_len + c64 - T.int64(1)) // c64
        for ch in T.serial(n_chunks):
            ch_off = c_start + ch * c64
            ch_len = T.min(c64, c_end - ch_off)
            T.copy(index[slice(ch_off, ch_off + ch_len)], idx_ub[:ch_len])
            run_ub_gather(x, idx_ub, out_ub, ch_off, ch_len, div_mul)
            T.copy(out_ub[:ch_len], output[slice(ch_off, ch_off + ch_len)])

    return run_ub_io


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS)
def get_gather_elements_2d_coreseq_kernel(
    mode: str,
    data_dtype: str,
    index_dtype: str,
    cores: int,
    threads: int,
    div_shift: int,
):
    outer = T.dynamic('outer', dtype='int64')
    x_axis = T.dynamic('x_axis', dtype='int64')
    total = T.dynamic('total', dtype='int64')
    if mode == 'ub_io':
        run_body = _make_ub_io_macro(data_dtype, index_dtype, threads, div_shift)
    elif mode == 'ilp4':
        run_body = _make_coreseq_ilp4_macro(data_dtype, threads, div_shift)
    else:
        run_body = _make_coreseq_macro(threads, div_shift)

    @T.prim_func
    def gather_elements_2d_coreseq_kernel(
        x: T.Tensor((outer, x_axis), data_dtype),
        index: T.Tensor((total,), index_dtype),
        output: T.Tensor((total,), data_dtype),
        div_mul: T.int64,
    ):
        with T.Kernel(cores) as core_id:
            per_core = (((total + T.int64(cores - 1)) // T.int64(cores) + T.int64(31)) // T.int64(32)) * T.int64(32)
            c_start = T.int64(core_id) * per_core
            c_end = T.min(total, c_start + per_core)
            my_len = T.max(T.int64(0), c_end - c_start)
            run_body(x, index, output, c_start, c_end, my_len, div_mul)

    return gather_elements_2d_coreseq_kernel
