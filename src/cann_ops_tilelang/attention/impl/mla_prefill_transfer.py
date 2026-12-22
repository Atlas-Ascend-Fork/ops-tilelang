# Copyright (c) 2026 ops-tilelang contributors.
# SPDX-License-Identifier: MIT

"""Copy valid rows and pack shared KV and rotary keys into aligned storage."""

import tilelang
import tilelang.ascend.language as T

from .mla_prefill_common import tile_slice


@tilelang.jit(out_idx=[])
def get_mla_prefill_copy_kernel(width, vector_cores):
    """Copy the valid rows of a BF16 view between compact and block-aligned storage."""
    src_rows = T.dynamic('src_rows')
    dst_rows = T.dynamic('dst_rows')
    spans = T.dynamic('spans')

    @T.macro
    def copy_span(job, source, dest, plan, row_buffer):
        start = plan[job, 0]
        output = plan[job, 1]
        count = plan[job, 2]
        if count == 16:
            T.copy(source[tile_slice(start, 16), :], row_buffer)
            T.copy(row_buffer, dest[tile_slice(output, 16), :])
        else:
            for row in T.serial(count):
                T.copy(source[start + row, :], row_buffer[0, :])
                T.copy(row_buffer[0, :], dest[output + row, :])

    @T.prim_func
    def mla_prefill_kernel(
        source: T.Buffer((src_rows, width), 'bfloat16'),
        plan: T.Buffer((spans, 3), 'int32'),
        dest: T.Buffer((dst_rows, width), 'bfloat16'),
    ):
        with T.Kernel(T.min(spans, vector_cores)) as worker:
            row_buffer = T.alloc_shared((16, width), 'bfloat16')
            for step in T.serial(T.ceildiv(spans - worker, vector_cores)):
                job = worker + step * vector_cores
                copy_span(job, source, dest, plan, row_buffer)

    return mla_prefill_kernel.with_attr('global_symbol', f'mla_prefill_kernel_copy_rows_{width}_{vector_cores}')


@tilelang.jit(out_idx=[])
def get_mla_prefill_pack_kv_kernel(vector_cores):
    total = T.dynamic('total')
    padded = T.dynamic('padded')
    blocks = T.dynamic('blocks')

    @T.macro
    def copy_key_span(i, key_gm, rope_gm, packed_key_gm, packed_rope_gm, plan_gm, kbuf, rbuf):
        src = plan_gm[i, 0]
        dst = plan_gm[i, 1]
        n = plan_gm[i, 2]
        if n == 16:
            T.copy(key_gm[tile_slice(src, 16), :], kbuf)
            T.copy(rope_gm[tile_slice(src, 16), :], rbuf)
            T.copy(kbuf, packed_key_gm[tile_slice(dst, 16), :])
            T.copy(rbuf, packed_rope_gm[tile_slice(dst, 16), :])
        else:
            for j in T.serial(n):
                T.copy(key_gm[src + j, :], kbuf[0, :])
                T.copy(rope_gm[src + j, :], rbuf[0, :])
                T.copy(kbuf[0, :], packed_key_gm[dst + j, :])
                T.copy(rbuf[0, :], packed_rope_gm[dst + j, :])

    @T.prim_func
    def mla_prefill_kernel(
        key_gm: T.Buffer((total, 512), 'bfloat16'),
        rope_gm: T.Buffer((total, 64), 'bfloat16'),
        plan_gm: T.Buffer((blocks, 3), 'int32'),
        packed_key_gm: T.Buffer((padded, 512), 'bfloat16'),
        packed_rope_gm: T.Buffer((padded, 64), 'bfloat16'),
    ):
        with T.Kernel(T.min(blocks, vector_cores)) as worker:
            kbuf = T.alloc_shared((16, 512), 'bfloat16')
            rbuf = T.alloc_shared((16, 64), 'bfloat16')
            for step in T.serial(T.ceildiv(blocks - worker, vector_cores)):
                i = worker + step * vector_cores
                copy_key_span(i, key_gm, rope_gm, packed_key_gm, packed_rope_gm, plan_gm, kbuf, rbuf)

    name = f'mla_prefill_kernel_ragged_keys_{vector_cores}'
    return mla_prefill_kernel.with_attr('global_symbol', name)
