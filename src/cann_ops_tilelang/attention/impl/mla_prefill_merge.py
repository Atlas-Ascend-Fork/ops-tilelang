# Copyright (c) 2026 ops-tilelang contributors.
# SPDX-License-Identifier: MIT

"""Merge split KV fragments using FP32 softmax statistics."""

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

from .mla_prefill_common import store_merged_bf16, tile_slice


@T.macro
def add_weighted_fragment(j, w, tmp, acc, h, full):
    for c in T.serial(8):
        x = S.vmul(w, S.vld(tmp[h, c * 64], 'NORM'), full)
        if j > 0:
            S.vsts(acc[h, c * 64], S.vadd(S.vld(acc[h, c * 64], 'NORM'), x, full), full, 'NORM_B32')
        else:
            S.vsts(
                acc[h, c * 64],
                S.vadd(S.vdup(T.float32(0), 'float32', full), x, full),
                full,
                'NORM_B32',
            )


@T.macro
def accumulate_normalized_fragment(j, mx, peak, sm, total, tmp, acc):
    with T.SimdVF():
        full = S.pset(32, 'PAT_ALL')
        one = S.vdup(T.float32(1), 'float32', full)
        for h in T.serial(32):
            delta = S.vsub(S.vld(mx[h], 'BRC_B32'), S.vld(peak[h], 'BRC_B32'), full)
            w = S.vmul(S.vexp(delta, full), S.vld(sm[h], 'BRC_B32'), full)
            divisor = S.vld(total[h], 'BRC_B32')
            divisor = S.vsel(one, divisor, S.vcmps(divisor, T.float32(0), full, 'eq'))
            w = S.vdiv(w, divisor, full, precision='ftz_true')
            add_weighted_fragment(j, w, tmp, acc, h, full)


@T.macro
def reduce_fragments(partial_gm, peaks_gm, sums_gm, indptr, row, sid, out):
    mx = T.alloc_shared((32,), 'float32')
    sm = T.alloc_shared((32,), 'float32')
    peak = T.alloc_shared((32,), 'float32')
    total = T.alloc_shared((32,), 'float32')
    tmp = T.alloc_shared((32, 512), 'float32')
    acc = T.alloc_shared((32, 512), 'float32')
    start = indptr[row]
    count = indptr[row + 1] - start
    T.copy(peaks_gm[start, tile_slice(sid * 32, 32)], peak)
    T.fill(total, 0.0)
    for j in T.serial(1, count):
        T.copy(peaks_gm[start + j, tile_slice(sid * 32, 32)], mx)
        with T.SimdVF():
            active = S.pset(32, 'PAT_VL32')
            S.vsts(peak[0], S.vmax(S.vld(peak[0], 'NORM'), S.vld(mx[0], 'NORM'), active), active, 'NORM_B32')
    for j in T.serial(count):
        T.copy(peaks_gm[start + j, tile_slice(sid * 32, 32)], mx)
        T.copy(sums_gm[start + j, tile_slice(sid * 32, 32)], sm)
        with T.SimdVF():
            active = S.pset(32, 'PAT_VL32')
            delta = S.vsub(S.vld(mx[0], 'NORM'), S.vld(peak[0], 'NORM'), active)
            w = S.vmul(S.vexp(delta, active), S.vld(sm[0], 'NORM'), active)
            S.vsts(total[0], S.vadd(S.vld(total[0], 'NORM'), w, active), active, 'NORM_B32')
    for j in T.serial(count):
        T.copy(peaks_gm[start + j, tile_slice(sid * 32, 32)], mx)
        T.copy(sums_gm[start + j, tile_slice(sid * 32, 32)], sm)
        T.copy(partial_gm[start + j, tile_slice(sid * 32, 32), :], tmp)
        accumulate_normalized_fragment(j, mx, peak, sm, total, tmp, acc)
    store_merged_bf16(acc, out)


@tilelang.jit(out_idx=[])
def get_mla_prefill_merge_kernel(vector_cores):
    jobs = T.dynamic('parts')
    output_shape = (T.dynamic('physical_rows'), 512)
    index_size = T.dynamic('index_size')

    @T.prim_func
    def mla_prefill_kernel(
        partial_gm: T.Buffer((jobs, 64, 512), 'float32'),
        peaks_gm: T.Buffer((jobs, 64), 'float32'),
        sums_gm: T.Buffer((jobs, 64), 'float32'),
        indptr: T.Buffer((index_size,), 'int32'),
        output_gm: T.Buffer(output_shape, 'bfloat16'),
    ):
        # This kernel is vector-only. Launch both 32-head slices as independent
        # blocks; a standalone vector block has no paired Cube sub-block domain.
        slices = ((index_size - 1) // 3) * 2
        with T.Kernel(T.min(slices, vector_cores)) as worker:
            out = T.alloc_shared((32, 512), 'bfloat16')
            for step in T.serial(T.ceildiv(slices - worker, vector_cores)):
                index = worker + step * vector_cores
                row, sid = index // 2, index % 2
                rows = (index_size - 1) // 3
                reduce_fragments(partial_gm, peaks_gm, sums_gm, indptr, row, sid, out)
                dst = indptr[rows + 1 + row]
                live = indptr[2 * rows + 1 + row]
                valid = T.min(32, live - sid * 32)
                if valid > 0:
                    T.copy(out[:valid, :], output_gm[tile_slice(dst + sid * 32, valid), :])

    return mla_prefill_kernel.with_attr(
        'global_symbol',
        f'mla_prefill_kernel_m64_ordered_reduce_{vector_cores}',
    )
