# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""SIMD packing of adjacent FP4 codes on Ascend 950."""

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S


def select_schedule(pairs: int, cores: int) -> tuple[int, int]:
    """Return the number of pairs per tile and the UB buffer depth."""
    # Use one slot up to 16,384 pairs per core, with smaller tiles for short inputs.
    if pairs <= cores * 1536:
        return 4096, 1
    if pairs <= cores * 6144:
        return 6144, 1
    if pairs <= cores * 12288:
        return 12288, 1
    if pairs <= cores * 16384:
        return 16384, 1
    # Above that threshold, use four slots even if the larger tile fits in one wave.
    # Each slot uses 38 KiB for input and 19 KiB for output, or 228 KiB in total.
    return 19456, 4


@tilelang.jit(out_idx=None)
def get_quant_fp4_pack_kernel(num_cores: int, tile: int, stages: int):
    if tile <= 0 or tile % 256:
        raise ValueError('FP4 pack tile size must be a positive multiple of 256')
    if stages <= 0 or tile * stages * 3 > 240 * 1024:
        raise ValueError('FP4 pack requires a positive stage count that fits in 240 KiB of UB')
    pairs = T.dynamic('pairs', dtype='int64')

    @T.macro
    def pack(src, dst):
        with T.SimdVF():
            mask = S.vdup(T.uint8(15), T.uint8)
            for group in T.serial(tile // 256):
                i = group * 256
                even, odd = S.vld2(src[2 * i], dist='DINTLV_B8')
                # In uint8 lanes the shift itself discards the upper nibble.
                S.vsts(dst[i], S.vor(S.vand(even, mask), S.vshls(odd, 4)), dist='NORM_B8')

    @T.macro
    def process(xf, yf, src, dst, task):
        pos = T.int64(task) * tile
        size = T.cast(T.min(tile, pairs - pos), T.int32)
        end = pos + size
        src_start, src_end = 2 * pos, 2 * end
        # Only complete pairs cross the DMA boundary. Extra SIMD lanes
        # cannot affect valid output bytes because each pair is independent.
        T.copy(xf[src_start:src_end], src[: 2 * size], l2_cache_ctrl='NOTALLOC_KEEP')
        pack(src, dst)
        T.copy(dst[:size], yf[pos:end], l2_cache_ctrl='NOTALLOC_CI')

    @T.prim_func
    def quant_fp4_pack(x: T.Tensor[[pairs, 2], T.uint8], y: T.Tensor[[pairs, 1], T.uint8]):
        xf = T.reshape(x, (pairs * 2,))
        yf = T.reshape(y, (pairs,))
        tasks = T.ceildiv(pairs, tile)
        with T.Kernel(T.min(tasks, num_cores)) as core:
            src = T.alloc_shared((tile * 2,), T.uint8)
            dst = T.alloc_shared((tile,), T.uint8)
            T.annotate_buffer_versions({src: stages, dst: stages})
            if stages == 1:
                process(xf, yf, src, dst, core)
            else:
                for task in T.Persistent([tasks], num_cores, core, group_size=1, num_stages=stages):
                    process(xf, yf, src, dst, task)

    return quant_fp4_pack
