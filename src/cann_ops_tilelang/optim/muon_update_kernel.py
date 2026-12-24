# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


@tilelang.jit
def get_muon_update_kernel(dtype, cores, block):
    size = T.dynamic('size', dtype='int64')
    bf16 = dtype == 'bfloat16'
    stages = 3
    lanes = 64
    store_dist = 'PK_B32' if bf16 else 'NORM_B32'

    @T.macro
    def pad_last_vector(p, u, tile_elems):
        # VLD reads a full vector. Clear only the lanes left unwritten by the DMA.
        if tile_elems % lanes != 0:
            start = tile_elems // lanes * lanes
            padding = S.vcmps(S.vci(0, T.int32), tile_elems % lanes, op='ge')
            zero = S.vdup(0.0, dtype)
            S.vsts(p[start], zero, padding, store_dist)
            S.vsts(u[start], zero, padding, store_dist)
            S.mem_bar('VST_VLD')

    @T.macro
    def update_tile(p, u, lr, retain, tile_elems):
        with T.SimdVF():
            pad_last_vector(p, u, tile_elems)
            for v in T.serial(T.ceildiv(tile_elems, lanes)):
                i = v * lanes
                acc = S.alloc_var(T.float32)
                if bf16:
                    x = S.vcvt(S.vld(p[i], dist='UNPK_B16'), T.float32, part=0)
                    y = S.vcvt(S.vld(u[i], dist='UNPK_B16'), T.float32, part=0)
                    # Round the decay result just like the first in-place foreach operation.
                    decayed = S.vcvt(S.vmuls(x, retain), T.bfloat16, sat=False)
                    acc = S.vcvt(decayed, T.float32, part=0)
                    S.vaxpy(acc, y, -lr)
                    S.vsts(p[i], S.vcvt(acc, T.bfloat16, sat=False), dist='PK_B32')
                else:
                    acc = S.vmuls(S.vld(p[i]), retain)
                    S.vaxpy(acc, S.vld(u[i]), -lr)
                    S.vsts(p[i], acc)

    @T.prim_func
    def muon_update_kernel(
        var: T.Tensor((size,), dtype),
        update: T.Tensor((size,), dtype),
        lr: T.float32,
        retain: T.float32,
    ):
        with T.Kernel(cores) as core:
            p = T.alloc_shared((block,), dtype)
            u = T.alloc_shared((block,), dtype)
            T.annotate_buffer_versions({p: stages, u: stages})
            for wave in T.Pipelined(T.ceildiv(size, cores * block), num_stages=stages):
                offset = (wave * cores + core) * block
                if offset < size:
                    valid = T.min(T.int64(block), size - offset)
                    # Stream the two single-use inputs and let the updated parameter allocate in L2.
                    T.copy(var[offset], p[:valid], l2_cache_ctrl='NOTALLOC_KEEP')
                    T.copy(update[offset], u[:valid], l2_cache_ctrl='NOTALLOC_KEEP')
                    update_tile(p, u, lr, retain, T.int32(valid))
                    T.copy(p[:valid], var[offset], l2_cache_ctrl='WBH_FV')

    return muon_update_kernel
