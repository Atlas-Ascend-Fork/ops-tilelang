# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""TileLang kernels for the four HISA indexing stages."""

from math import gcd

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

FP8_MAX = 448.0
_FP32_MAX = 3.4028234663852886e38


EPS = 1e-10


def _pool_tile_rows(row_width, block_rows):
    # One FP8 tile, its FP32 row scales and the requantized FP8 output share UB.
    width = (row_width + 63) // 64 * 64
    budget = 184 * 1024
    if block_rows * width + (block_rows + 7) // 8 * 32 + width <= budget:
        return block_rows
    # Stream long blocks and carry a full-width FP32 partial sum between transfers.
    rows = (budget - 5 * width) // (width + 4) // 8 * 8
    if rows < 8:
        # Even one FP32 scale occupies a 32-byte UB allocation.
        rows = (budget - 5 * width - 32) // width
    if rows < 1:
        raise ValueError('pooling row and FP32 accumulator exceed shared-memory capacity')
    return rows


def _grid_waves(tasks, grid, core):
    # A one-iteration loop folds away for the usual one-task-per-block launch.
    return 1 if tasks == grid else 1 + (tasks - 1 - core) // grid


@tilelang.jit
def get_fp8_block_mean_pooling_kernel(num_tokens: int, head_dim: int, kb: int, grid: int):
    row_width = (head_dim + 31) // 32 * 32
    tile_rows = _pool_tile_rows(row_width, kb)
    tail = num_tokens % kb
    num_blocks = (num_tokens + kb - 1) // kb
    # Powers of two leave room for a full block of FP8 values (abs(key) <= 448)
    # without rounding normal FP32 values when shifting their exponent.
    row_bound = 1 << (kb - 1).bit_length()
    key_bound = 512.0
    scale_down = 1.0 / (row_bound * key_bound)
    full_factor = row_bound / kb
    tail_factor = row_bound / tail if tail else full_factor
    chunks = (row_width + 63) // 64
    padded_d = chunks * 64

    @T.macro
    def clear_tail_lanes(k8):
        with T.SimdVF():
            zero = S.vcvt(S.vdup(T.float32(0), 'float32'), T.float8_e4m3fn)
            for pad_row in T.serial(tile_rows):
                S.vsts(k8[pad_row, padded_d - 64], zero, dist='PK4_B32')

    @T.macro
    def add_rows(sums, k8, s_ub, valid_rows, full):
        with T.serial(valid_rows) as row:
            scale = S.vmuls(S.vld(s_ub[row], dist='BRC_B32'), scale_down, full)
            for chunk in T.unroll(chunks, explicit=True):
                values = S.vcvt(S.vld(k8[row, chunk * 64], dist='UNPK4_B8'), T.float32)
                sums[chunk] = S.vadd(sums[chunk], S.vmul(values, scale, full), full)

    @T.macro
    def write_mean(sums, s_ub, q8, mean_factor, full):
        one = S.pset(32, 'PAT_VL1')
        maximum = S.alloc_local(1, 'float32')
        maximum[0] = S.vdup(T.float32(0), 'float32', full)
        for chunk in T.unroll(chunks, explicit=True):
            # This is the mean in units of key_bound. Keep those units through
            # requantization and restore the original units on the output scale.
            sums[chunk] = S.vmuls(sums[chunk], mean_factor, full)
            if head_dim % 64 and chunk == chunks - 1:
                # A padded zero times infinite scale yields NaN. Exclude only non-logical lanes.
                padding = S.vcmps(S.vci(0, T.int32), head_dim % 64, op='ge')
                sums[chunk] = S.vsel(S.vdup(T.float32(0), 'float32', full), sums[chunk], padding)
            maximum[0] = S.vmax(maximum[0], S.vabs(sums[chunk], full), full)
        max_value = S.vdupv(S.vcmax(maximum[0], full), full)
        sf = S.vmax(
            S.vdiv(max_value, S.vdup(T.float32(FP8_MAX), 'float32', full), full),
            S.vdup(T.float32(EPS / key_bound), 'float32', full),
            full,
        )
        for chunk in T.unroll(chunks, explicit=True):
            q = S.vcvt(S.vdiv(sums[chunk], sf, full), T.float8_e4m3fn)
            S.vsts(q8[chunk * 64], q, dist='PK4_B32')
        # A finite scale can round up at the FP32 limit. Keep genuine Inf and NaN.
        restored = S.vmuls(sf, key_bound, full)
        finite = S.vcmps(sf, T.float32(float('inf')), full, 'lt')
        bounded = S.vmin(restored, S.vdup(T.float32(_FP32_MAX), 'float32', full), full)
        S.vsts(s_ub[0], S.vsel(bounded, restored, finite), one, 'ONEPT_B32')

    @T.macro
    def pool_block(k8, s_ub, q8, valid_rows, mean_factor):
        with T.SimdVF():
            full = S.pset(32, 'PAT_ALL')
            sums = S.alloc_local(chunks, 'float32')
            for chunk in T.unroll(chunks, explicit=True):
                sums[chunk] = S.vdup(T.float32(0), 'float32', full)
            add_rows(sums, k8, s_ub, valid_rows, full)
            write_mean(sums, s_ub, q8, mean_factor, full)

    @T.macro
    def add_batch(partial, k8, s_ub, count):
        with T.SimdVF():
            full = S.pset(32, 'PAT_ALL')
            sums = S.alloc_local(chunks, 'float32')
            for chunk in T.unroll(chunks, explicit=True):
                sums[chunk] = S.vld(partial[chunk * 64], 'NORM')
            add_rows(sums, k8, s_ub, count, full)
            for chunk in T.unroll(chunks, explicit=True):
                S.vsts(partial[chunk * 64], sums[chunk], full, 'NORM_B32')

    @T.macro
    def finish_batches(partial, s_ub, q8, mean_factor):
        with T.SimdVF():
            full = S.pset(32, 'PAT_ALL')
            sums = S.alloc_local(chunks, 'float32')
            for chunk in T.unroll(chunks, explicit=True):
                sums[chunk] = S.vld(partial[chunk * 64], 'NORM')
            write_mean(sums, s_ub, q8, mean_factor, full)

    @T.macro
    def accumulate_batches(input_keys, key_scales, block_start, valid_rows, k8, s_ub, partial):
        for batch in T.serial(T.ceildiv(valid_rows, tile_rows)):
            begin = T.meta_var(block_start + batch * tile_rows)
            count = T.meta_var(T.min(tile_rows, valid_rows - batch * tile_rows))
            end = T.meta_var(begin + count)
            T.copy(input_keys[begin:end, 0:row_width], k8[0:count, 0:row_width])
            T.copy(key_scales[begin:end], s_ub[0:count])
            add_batch(partial, k8, s_ub, count)

    @T.prim_func
    def fp8_block_mean_pooling_kernel(
        input_keys: T.Tensor((num_tokens, row_width), T.float8_e4m3fn),
        key_scales: T.Tensor((num_tokens,), 'float32'),
        pooled_keys: T.Tensor((num_blocks, row_width), T.float8_e4m3fn),
        pooled_scales: T.Tensor((num_blocks,), 'float32'),
    ):
        with T.Kernel(grid) as core:
            for wave in T.serial(_grid_waves(num_blocks, grid, core)):
                bx = core + wave * grid
                k8 = T.alloc_shared((tile_rows, padded_d), T.float8_e4m3fn)
                s_ub = T.alloc_shared((tile_rows,), 'float32')
                q8 = T.alloc_shared((padded_d,), T.float8_e4m3fn)

                if padded_d != row_width:
                    clear_tail_lanes(k8)
                next_block = T.meta_var(bx + 1)
                block_start = T.meta_var(bx * kb)
                valid_rows = T.min(kb, num_tokens - block_start) if tail else kb
                mean_factor = (
                    T.if_then_else(bx == num_blocks - 1, T.float32(tail_factor), T.float32(full_factor))
                    if tail
                    else T.float32(full_factor)
                )
                if tile_rows == kb:
                    block_end = T.meta_var(block_start + valid_rows)
                    T.copy(input_keys[block_start:block_end, 0:row_width], k8[0:valid_rows, 0:row_width])
                    T.copy(key_scales[block_start:block_end], s_ub[0:valid_rows])
                    pool_block(k8, s_ub, q8, valid_rows, mean_factor)
                else:
                    partial = T.alloc_shared((padded_d,), 'float32')
                    T.clear(partial)
                    accumulate_batches(input_keys, key_scales, block_start, valid_rows, k8, s_ub, partial)
                    finish_batches(partial, s_ub, q8, mean_factor)
                T.copy(s_ub[0:1], pooled_scales[bx:next_block])
                T.copy(q8[0:row_width], pooled_keys[bx, 0:row_width])

    return fp8_block_mean_pooling_kernel


def _lcm(a: int, b: int) -> int:
    return a // gcd(a, b) * b


def fused_block_q(num_heads: int) -> int:
    return _lcm(16 // gcd(num_heads, 16), 2)


def _can_fuse_block_score(num_rows: int, num_heads: int, head_dim: int, num_blocks: int, bq: int | None = None) -> bool:
    bq = fused_block_q(num_heads) if bq is None else bq
    # Fused reduction consumes complete 64-score vectors. The separate scorer also handles tails.
    if num_heads <= 0 or head_dim % 16 != 0 or num_blocks % 64 != 0:
        return False
    if (bq * num_heads) % 16 != 0 or bq % 2 != 0:
        return False
    if num_rows % bq != 0:
        return False
    if bq * num_heads < num_blocks:
        return False

    if bq * num_heads * head_dim + num_blocks * head_dim > 256 * 1024:
        return False

    return bq * num_heads * num_blocks * 4 <= 64 * 1024


def _block_score_reduction(half_queries, num_heads, num_blocks):
    @T.macro
    def accumulate_head(row, head, s_ub, qs_ub, ks_ub, w_ub, acc, zero, full):
        q_scale = S.vld(qs_ub[row, head], 'BRC_B32')
        weight = S.vld(w_ub[row, head], 'BRC_B32')
        for col in T.unroll(num_blocks // 64, explicit=True):
            k_scale = S.vld(ks_ub[col * 64], 'NORM')
            score = S.vld(s_ub[row * num_heads + head, col * 64], 'NORM')
            scaled = S.vmul(score, S.vmul(q_scale, k_scale, full), full)
            weighted = S.vmul(S.vmax(scaled, zero, full), weight, full)
            acc[col] = S.vadd(acc[col], weighted, full)

    @T.macro
    def reduce_scores(s_ub, qs_ub, ks_ub, w_ub, o_ub):
        with T.SimdVF():
            full = S.pset(32, 'PAT_ALL')
            zero = S.vdup(T.float32(0), 'float32', full)
            acc = S.alloc_local(num_blocks // 64, 'float32')
            for row in T.serial(half_queries):
                for col in T.unroll(num_blocks // 64, explicit=True):
                    acc[col] = S.vdup(T.float32(0), 'float32', full)
                for head in T.serial(num_heads):
                    accumulate_head(row, head, s_ub, qs_ub, ks_ub, w_ub, acc, zero, full)
                for col in T.unroll(num_blocks // 64, explicit=True):
                    S.vsts(o_ub[row, col * 64], acc[col], full, 'NORM_B32')

    return reduce_scores


def _alloc_pooled_gemm_tiles(tile_rows, head_dim, num_blocks):
    return (
        T.alloc_l1((tile_rows, head_dim), T.float8_e4m3fn),
        T.alloc_l1((num_blocks, head_dim), T.float8_e4m3fn),
        T.alloc_l0c((tile_rows, num_blocks), 'float32'),
    )


@tilelang.jit
def get_pool_mqa_fp8_kernel(
    num_rows: int, num_heads: int, head_dim: int, total_blocks: int, tile_blocks: int, grid: int
):
    bq = fused_block_q(num_heads)
    query_groups = num_rows // bq
    tile_rows = bq * num_heads
    half_rows = tile_rows // 2
    half_queries = bq // 2
    reduce_scores = _block_score_reduction(half_queries, num_heads, tile_blocks)

    @T.macro
    def load_block_tile(first, pooled_keys, pooled_scales, kp_l1, ks_ub):
        if total_blocks < tile_blocks:
            # Only valid columns come from GM. Initialize unused Cube lanes on chip.
            T.clear(kp_l1)
            T.clear(ks_ub)
            T.copy(pooled_keys, kp_l1[0:total_blocks, 0:head_dim])
            T.copy(pooled_scales, ks_ub[0:total_blocks])
        else:
            last = T.meta_var(first + tile_blocks)
            T.copy(pooled_keys[first:last, 0:head_dim], kp_l1)
            T.copy(pooled_scales[first:last], ks_ub)

    @T.macro
    def store_block_scores(o_ub, logits, m0, first):
        m_end = T.meta_var(m0 + bq)
        if total_blocks >= tile_blocks:
            last = T.meta_var(first + tile_blocks)
            T.dual_copy(o_ub, logits[m0:m_end, first:last])
        else:
            T.dual_copy(o_ub[0:half_queries, 0:total_blocks], logits[m0:m_end, 0:total_blocks])

    @T.prim_func
    def pool_mqa_fp8_kernel(
        query: T.Tensor((num_rows * num_heads, head_dim), T.float8_e4m3fn),
        query_scales: T.Tensor((num_rows, num_heads), 'float32'),
        pooled_keys: T.Tensor((total_blocks, head_dim), T.float8_e4m3fn),
        pooled_scales: T.Tensor((total_blocks,), 'float32'),
        head_weights: T.Tensor((num_rows, num_heads), 'float32'),
        logits: T.Tensor((num_rows, total_blocks), 'float32'),
    ):
        with T.Kernel(grid) as core:
            for wave in T.serial(_grid_waves(query_groups, grid, core)):
                bx = core + wave * grid
                m0 = bx * bq
                q_l1, kp_l1, res = _alloc_pooled_gemm_tiles(tile_rows, head_dim, tile_blocks)
                s_ub = T.alloc_shared((half_rows, tile_blocks), 'float32')
                qs_ub = T.alloc_shared((half_queries, num_heads), 'float32')
                w_ub = T.alloc_shared((half_queries, num_heads), 'float32')
                ks_ub = T.alloc_shared((tile_blocks,), 'float32')
                o_ub = T.alloc_shared((half_queries, tile_blocks), 'float32')

                m_end = T.meta_var(m0 + bq)
                head_start = T.meta_var(m0 * num_heads)
                head_end = T.meta_var(m_end * num_heads)
                T.copy(query[head_start:head_end, :], q_l1)
                T.dual_copy(query_scales[m0:m_end, 0:num_heads], qs_ub)
                T.dual_copy(head_weights[m0:m_end, 0:num_heads], w_ub)

                for tile in T.serial(T.ceildiv(total_blocks, tile_blocks)):
                    # Keep the last full tile in bounds. Its overlap writes identical scores within this query group.
                    first = T.meta_var(T.min(tile * tile_blocks, max(0, total_blocks - tile_blocks)))
                    load_block_tile(first, pooled_keys, pooled_scales, kp_l1, ks_ub)
                    T.gemm(q_l1, kp_l1, res, transpose_B=True, clear_accum=True)
                    T.dual_copy(res, s_ub)

                    reduce_scores(s_ub, qs_ub, ks_ub, w_ub, o_ub)

                    store_block_scores(o_ub, logits, m0, first)

    return pool_mqa_fp8_kernel


@T.macro
def _sum_pooled_head_scores(num_heads, num_blocks, s_ub, qs_ub, ks_ub, w_ub, o_ub):
    T.clear(o_ub)
    for h in T.serial(num_heads):
        for n in T.Parallel(num_blocks):
            scaled = s_ub[h, n] * (qs_ub[h] * ks_ub[n])
            # A NaN does not satisfy the comparison and must propagate through ReLU.
            o_ub[n] = o_ub[n] + T.if_then_else(scaled < 0, T.float32(0), scaled) * w_ub[h]


def _pool_vector_columns(heads, dim):
    stride = max(64, dim)
    fixed_bytes = heads * (5 * stride + 8)
    column_bytes = 5 * stride + 4 * heads + 8
    return min(64, (184 * 1024 - fixed_bytes) // column_bytes)


@tilelang.jit
def get_pool_mqa_fp8_vector_kernel(
    num_rows: int, num_heads: int, head_dim: int, total_blocks: int, num_blocks: int, num_cores: int
):
    threads = num_blocks
    # Keep full rows resident when they fit. Otherwise accumulate the same dot product in column order.
    step = head_dim if num_blocks <= _pool_vector_columns(num_heads, head_dim) else gcd(head_dim, 256)
    stride = max(64, step)
    vectors = (step + 63) // 64

    @T.macro
    def clear_padded_rows(q8, kp8):
        with T.SimdVF():
            zero = S.vcvt(S.vdup(T.float32(0), 'float32'), T.float8_e4m3fn)
            for row in T.serial(num_heads):
                S.vsts(q8[row, 0], zero, dist='PK4_B32')
            for row in T.serial(num_blocks):
                S.vsts(kp8[row, 0], zero, dist='PK4_B32')

    @T.macro
    def dot_pooled_keys(s_ub, qf, kf):
        for d in T.serial(step):
            for h, n in T.Parallel(num_heads, num_blocks):
                s_ub[h, n] = s_ub[h, n] + qf[h, d] * kf[n, d]

    @T.macro
    def expand(rows, low, high):
        with T.SimdVF():
            for row in T.serial(rows):
                for chunk in T.serial(vectors):
                    # The final load overlaps the preceding one for a 32-column tail.
                    start = T.min(chunk * 64, stride - 64)
                    values = S.vcvt(S.vld(low[row, start], dist='UNPK4_B8'), T.float32)
                    S.vsts(high[row, start], values)

    @T.macro
    def load_query_part(query, row, lo, hi, q8, qf):
        # A full-width query is already resident across all key tiles.
        if step != head_dim:
            T.copy(query[row, 0:num_heads, lo:hi], q8[0:num_heads, 0:step])
            expand(num_heads, q8, qf)

    @T.macro
    def accumulate_part(part, qf, kf, s_ub, qs, ks, w_ub, o_ub):
        with T.SimtVF(threads=threads):
            if part == 0:
                T.clear(s_ub)
            dot_pooled_keys(s_ub, qf, kf)
            if part == head_dim // step - 1:
                _sum_pooled_head_scores(num_heads, num_blocks, s_ub, qs, ks, w_ub, o_ub)

    @T.macro
    def score_row(row, query, query_scales, pooled_keys, pooled_scales, head_weights, logits):
        q8 = T.alloc_shared((num_heads, stride), T.float8_e4m3fn)
        kp8 = T.alloc_shared((num_blocks, stride), T.float8_e4m3fn)
        qf = T.alloc_shared((num_heads, stride), 'float32')
        kf = T.alloc_shared((num_blocks, stride), 'float32')
        qs = T.alloc_shared((num_heads,), 'float32')
        ks = T.alloc_shared((num_blocks,), 'float32')
        w_ub = T.alloc_shared((num_heads,), 'float32')
        s_ub = T.alloc_shared((num_heads, num_blocks), 'float32')
        o_ub = T.alloc_shared((num_blocks,), 'float32')

        if step < 64:
            clear_padded_rows(q8, kp8)
        if step == head_dim:
            T.copy(query[row, 0:num_heads, 0:head_dim], q8[0:num_heads, 0:head_dim])
            expand(num_heads, q8, qf)
        T.copy(query_scales[row, 0:num_heads], qs)
        T.copy(head_weights[row, 0:num_heads], w_ub)
        for tile in T.serial(T.ceildiv(total_blocks, num_blocks)):
            first = T.meta_var(T.min(tile * num_blocks, total_blocks - num_blocks))
            last = T.meta_var(first + num_blocks)
            T.copy(pooled_scales[first:last], ks)
            for part in T.serial(head_dim // step):
                lo = T.meta_var(part * step)
                hi = T.meta_var(lo + step)
                load_query_part(query, row, lo, hi, q8, qf)
                T.copy(pooled_keys[first:last, lo:hi], kp8[0:num_blocks, 0:step])
                expand(num_blocks, kp8, kf)
                accumulate_part(part, qf, kf, s_ub, qs, ks, w_ub, o_ub)
            T.copy(o_ub, logits[row, first:last])

    @T.prim_func
    def pool_mqa_fp8_vector_kernel(
        query: T.Tensor((num_rows, num_heads, head_dim), T.float8_e4m3fn),
        query_scales: T.Tensor((num_rows, num_heads), 'float32'),
        pooled_keys: T.Tensor((total_blocks, head_dim), T.float8_e4m3fn),
        pooled_scales: T.Tensor((total_blocks,), 'float32'),
        head_weights: T.Tensor((num_rows, num_heads), 'float32'),
        logits: T.Tensor((num_rows, total_blocks), 'float32'),
    ):
        with T.Kernel(num_cores) as core:
            for i in T.serial(_grid_waves(num_rows, num_cores, core)):
                row = core + i * num_cores
                score_row(row, query, query_scales, pooled_keys, pooled_scales, head_weights, logits)

    return pool_mqa_fp8_vector_kernel


@T.macro
def _mask_block_scores(scores, offset, width, threads, start, end):
    with T.SimtVF(threads=threads):
        for lane in T.Parallel(width):
            col = offset + lane
            scores[lane] = T.if_then_else(
                (col < start) or (col >= end),
                -T.infinity(T.float32),
                T.if_then_else((col == start) or (col == end - 1), T.infinity(T.float32), scores[lane]),
            )


@tilelang.jit
def get_clean_and_maintain_logits_kernel(rows: int, cols: int, grid: int):
    width = min(cols, 256)
    full_tiles, tail = divmod(cols, width)
    threads = min(width, 128)

    @T.prim_func
    def clean_and_maintain_logits_kernel(
        logits: T.Tensor((rows, cols), 'float32'),
        window_start: T.Tensor((rows,), 'int32'),
        window_end: T.Tensor((rows,), 'int32'),
    ):
        with T.Kernel(grid) as core:
            for wave in T.serial(_grid_waves(rows, grid, core)):
                row = core + wave * grid
                scores = T.alloc_shared((width,), 'float32')
                start = window_start[row]
                end = window_end[row]
                for tile in T.serial(full_tiles):
                    offset = tile * width
                    tile_end = offset + width
                    T.copy(logits[row, offset:tile_end], scores)
                    _mask_block_scores(scores, offset, width, threads, start, end)
                    T.copy(scores, logits[row, offset:tile_end])
                if tail:
                    tail_start = full_tiles * width
                    T.copy(logits[row, tail_start:cols], scores[0:tail])
                    _mask_block_scores(scores, tail_start, tail, min(tail, threads), start, end)
                    T.copy(scores[0:tail], logits[row, tail_start:cols])

    return clean_and_maintain_logits_kernel


NEG_INF = float('-inf')


L0C_BUDGET = 64 * 1024


def _score_tile_fits(rows, cols, head_dim):
    return rows * cols * 4 <= L0C_BUDGET and (rows + cols) * head_dim <= 256 * 1024


def _token_score_tile(num_heads, head_dim, kb, block_topk):
    # Copy the complete, zero-origin score tile; its row extent must cover its width.
    rows = (num_heads + 15) // 16 * 16
    width = gcd(kb, 128)
    if num_heads >= 32 and width >= 64 and block_topk % 2 == 0:
        pair_width = min(width, 64)
        pair_rows = max(rows, 2 * pair_width)
        if _score_tile_fits(pair_rows, 2 * pair_width, head_dim):
            return pair_rows, pair_width, 2
    return max(rows, width), width, 1


def _can_fuse_token_score(num_heads: int, head_dim: int, kb: int, block_topk: int) -> bool:
    if num_heads <= 0 or head_dim % 16 != 0 or kb % 32 != 0:
        return False
    rows, width, tiles = _token_score_tile(num_heads, head_dim, kb, block_topk)
    return _score_tile_fits(rows, width * tiles, head_dim)


def _physical_block_id(index, num_blocks):
    # Check the public int64 ID before narrowing it for device address arithmetic.
    return T.Cast('int32', T.if_then_else((index >= 0) & (index < num_blocks), index, T.int64(-1)))


def _token_group_io(ntile, kb, half_block, half_group_tokens, head_dim, num_tokens, tile_kb):
    """Build transfers between packed half-blocks and their original token slots."""

    def block_begin(blk, offset):
        return blk * kb + offset

    def block_end(blk, offset):
        return blk * kb + offset + tile_kb

    # Seed unused Cube lanes from valid storage. Even an input shorter than half
    # a tile is safe; for ordinary lengths one contiguous transfer is sufficient.
    seed_rows = min(half_block, num_tokens)
    num_blocks = (num_tokens + kb - 1) // kb

    @T.macro
    def mark_invalid_positions(pas_ub, first):
        # Each half contains a multiple of 16 int32 positions.
        with T.SimdVF():
            lanes = S.pset(32, 'PAT_VL16')
            invalid = S.vdup(T.int32(-1), 'int32', lanes)
            for group in T.serial(half_block // 16):
                S.vsts(pas_ub[first + group * 16], invalid, lanes, 'NORM_B32')

    @T.macro
    def load_partial_half(keys, kp_l1, src, dst):
        for part in T.serial((half_block + seed_rows - 1) // seed_rows):
            begin = part * seed_rows
            size = T.min(seed_rows, half_block - begin)
            dst_start = T.meta_var(dst + begin)
            dst_end = T.meta_var(dst_start + size)
            T.copy(keys[0:size, :], kp_l1[dst_start:dst_end, :])
        if src < num_tokens:
            dst_end = T.meta_var(dst + num_tokens - src)
            T.copy(keys[src:num_tokens, :], kp_l1[dst:dst_end, :])

    @T.macro
    def load_key_group(keys, block_indices, kp_l1, bx, first, offset):
        for hf in range(2):
            for ti in range(ntile):
                # Invalid candidates use a safe dummy K tile and are masked in load_key_metadata.
                blk = T.max(_physical_block_id(block_indices[bx, first + ti], num_blocks), 0)
                key_half_start = T.meta_var(block_begin(blk, offset) + hf * half_block)
                key_half_end = T.meta_var(block_begin(blk, offset) + (hf + 1) * half_block)
                packed_half_start = T.meta_var(hf * half_group_tokens + ti * half_block)
                packed_half_end = T.meta_var(hf * half_group_tokens + (ti + 1) * half_block)
                if num_tokens % kb != 0 and key_half_end > num_tokens:
                    load_partial_half(keys, kp_l1, key_half_start, packed_half_start)
                else:
                    T.copy(
                        keys[key_half_start:key_half_end, 0:head_dim],
                        kp_l1[packed_half_start:packed_half_end, 0:head_dim],
                    )

    @T.macro
    def load_key_metadata(key_scales, positions, block_indices, ks_ub, pas_ub, bx, first, offset):
        # Each AIV reads half of the GM slice. Set the direction explicitly because
        # for a short table the padded UB allocation can be larger than all of GM.
        for ti in range(ntile):
            blk = _physical_block_id(block_indices[bx, first + ti], num_blocks)
            key_block_start = T.meta_var(block_begin(blk, offset))
            key_block_end = T.meta_var(block_end(blk, offset))
            half_tile_start = T.meta_var(ti * half_block)
            half_tile_end = T.meta_var((ti + 1) * half_block)
            if blk < 0:
                T.fill(ks_ub[half_tile_start:half_tile_end], 0.0)
                mark_invalid_positions(pas_ub, half_tile_start)
            elif num_tokens % kb != 0 and key_block_end > num_tokens:
                # dual_copy gives each AIV its own half. Clip the scale DMA using
                # that half's first absolute position, preserving the lane mapping.
                T.copy(
                    positions[key_block_start:key_block_end],
                    pas_ub[half_tile_start:half_tile_end],
                    annotations={'dual_dst_ctl': 2},
                )
                start = pas_ub[half_tile_start]
                T.fill(ks_ub[half_tile_start:half_tile_end], 0.0)
                if start < num_tokens:
                    count = T.min(half_block, num_tokens - start)
                    scale_end = T.meta_var(start + count)
                    valid_tile_end = T.meta_var(half_tile_start + count)
                    T.copy(key_scales[start:scale_end], ks_ub[half_tile_start:valid_tile_end])
            else:
                T.copy(
                    key_scales[key_block_start:key_block_end],
                    ks_ub[half_tile_start:half_tile_end],
                    annotations={'dual_dst_ctl': 2},
                )
                T.copy(
                    positions[key_block_start:key_block_end],
                    pas_ub[half_tile_start:half_tile_end],
                    annotations={'dual_dst_ctl': 2},
                )

    @T.macro
    def store_score_group(o_ub, output, bx, first, offset):
        for ti in range(ntile):
            half_tile_start = T.meta_var(ti * half_block)
            half_tile_end = T.meta_var((ti + 1) * half_block)
            row_end = T.meta_var(bx + 1)
            output_block_start = T.meta_var(block_begin(first + ti, offset))
            output_block_end = T.meta_var(block_end(first + ti, offset))
            T.dual_copy(
                o_ub[0:1, half_tile_start:half_tile_end], output[bx:row_end, output_block_start:output_block_end]
            )

    return load_key_group, load_key_metadata, store_score_group


@tilelang.jit
def get_block_sparse_mqa_fp8_kernel(
    num_rows: int, num_heads: int, head_dim: int, num_tokens: int, kb: int, block_topk: int, grid: int
):
    if not _can_fuse_token_score(num_heads, head_dim, kb, block_topk):
        raise AssertionError(f'token scoring tile does not fit: H={num_heads} D={head_dim} kb={kb}')
    padded_heads, tile_kb, ntile = _token_score_tile(num_heads, head_dim, kb, block_topk)
    tile_tokens = ntile * tile_kb
    half_tile_tokens = tile_tokens // 2
    half_block = tile_kb // 2
    half_group_tokens = ntile * half_block
    chunks = kb // tile_kb
    scored_tokens = block_topk * kb
    num_groups = scored_tokens // tile_tokens
    num_blocks = (num_tokens + kb - 1) // kb
    ng = (half_tile_tokens + 63) // 64
    vector_lanes = ng * 64
    stride = max(tile_tokens, vector_lanes)

    load_key_group, load_key_metadata, store_score_group = _token_group_io(
        ntile, kb, half_block, half_group_tokens, head_dim, num_tokens, tile_kb
    )

    @T.macro
    def reduce_token_scores(s_ub, qs_ub, ks_ub, w_ub, pas_ub, o_ub, ks_m, ke_m):
        with T.SimdVF():
            acc = S.alloc_local(ng, 'float32')
            full = S.pset(32, 'PAT_ALL')
            zero = S.vdup(T.float32(0), 'float32', full)
            ninf = S.vdup(-T.infinity(T.float32), 'float32', full)
            ksm = S.vdup(ks_m, 'int32', full)
            kem = S.vdup(ke_m, 'int32', full)
            for gi in T.unroll(ng, explicit=True):
                acc[gi] = S.vdup(T.float32(0), 'float32', full)
            with T.serial(num_heads) as h:
                qsv = S.vld(qs_ub[h], 'BRC_B32')
                wv = S.vld(w_ub[h], 'BRC_B32')
                for gj in T.unroll(ng, explicit=True):
                    kv = S.vld(ks_ub[gj * 64], 'NORM')
                    sv = S.vld(s_ub[h, gj * 64], 'NORM')
                    p = S.vmul(sv, S.vmul(qsv, kv, full), full)
                    r = S.vmax(p, zero, full)
                    acc[gj] = S.vadd(acc[gj], S.vmul(r, wv, full), full)
            for gk in T.unroll(ng, explicit=True):
                pv = S.vld(pas_ub[gk * 64], 'NORM')
                bad = S.por(S.vcmp(pv, ksm, full, 'lt'), S.vcmp(pv, kem, full, 'ge'), full)
                S.vsts(o_ub[0, gk * 64], S.vsel(ninf, acc[gk], bad), full, 'NORM_B32')

    @T.macro
    def fill_masked_tile(o_ub):
        with T.SimdVF():
            empty_mask = S.pset(32, 'PAT_ALL')
            empty_score = S.vdup(-T.infinity(T.float32), 'float32', empty_mask)
            for empty_chunk in T.unroll(ng, explicit=True):
                S.vsts(o_ub[0, empty_chunk * 64], empty_score, empty_mask, 'NORM_B32')

    @T.macro
    def copy_score_tile(res, s_ub):
        if stride == 2 * tile_tokens:
            # Split the actual L0C tile between the two AIVs. UB's vector padding
            # makes its allocation wider than the source, even though its slice is half-width.
            T.copy(
                res[0:padded_heads, 0:tile_tokens],
                s_ub[0:padded_heads, 0:half_tile_tokens],
                annotations={'dual_dst_ctl': 2},
            )
        else:
            T.dual_copy(res, s_ub[0:padded_heads, 0:half_tile_tokens])

    @T.macro
    def score_query(bx, query, query_scales, keys, key_scales, head_weights, block_indices, windows, positions, output):
        window_start, window_end = windows
        q_l1 = T.alloc_l1((padded_heads, head_dim), T.float8_e4m3fn)
        kp_l1 = T.alloc_l1((tile_tokens, head_dim), T.float8_e4m3fn)
        res = T.alloc_l0c((padded_heads, tile_tokens), 'float32')
        s_ub = T.alloc_shared((padded_heads, stride), 'float32')
        qs_ub = T.alloc_shared((num_heads,), 'float32')
        w_ub = T.alloc_shared((num_heads,), 'float32')
        ks_ub = T.alloc_shared((vector_lanes,), 'float32')
        pas_ub = T.alloc_shared((vector_lanes,), 'int32')
        o_ub = T.alloc_shared((1, vector_lanes), 'float32')

        T.copy(query[bx, 0:num_heads, 0:head_dim], q_l1[0:num_heads, 0:head_dim])
        T.copy(query_scales[bx, 0:num_heads], qs_ub)
        T.copy(head_weights[bx, 0:num_heads], w_ub)
        ks_m = window_start[bx]
        ke_m = T.min(window_end[bx], num_tokens) if num_tokens % kb else window_end[bx]

        for g in range(num_groups):
            # Both Cube and Vector take the same row/block visibility branch.
            # Candidate order and FP32 arithmetic of visible blocks are unchanged.
            first = (g // chunks) * ntile
            offset = (g % chunks) * tile_kb
            b0 = _physical_block_id(block_indices[bx, first], num_blocks) * kb + offset
            b1 = _physical_block_id(block_indices[bx, first + ntile - 1], num_blocks) * kb + offset
            first_visible = T.meta_var((b0 < window_end[bx]) and (b0 + tile_kb > window_start[bx]))
            last_visible = T.meta_var((b1 < window_end[bx]) and (b1 + tile_kb > window_start[bx]))
            if first_visible or last_visible:
                load_key_group(keys, block_indices, kp_l1, bx, first, offset)
                load_key_metadata(key_scales, positions, block_indices, ks_ub, pas_ub, bx, first, offset)

                T.gemm(q_l1, kp_l1, res, transpose_B=True, clear_accum=True)
                copy_score_tile(res, s_ub)

                reduce_token_scores(s_ub, qs_ub, ks_ub, w_ub, pas_ub, o_ub, ks_m, ke_m)

            else:
                fill_masked_tile(o_ub)

            store_score_group(o_ub, output, bx, first, offset)

    position_count = (num_tokens + kb - 1) // kb * kb

    @T.prim_func
    def block_sparse_mqa_fp8_kernel(
        query: T.Tensor((num_rows, num_heads, head_dim), T.float8_e4m3fn),
        query_scales: T.Tensor((num_rows, num_heads), 'float32'),
        keys: T.Tensor((num_tokens, head_dim), T.float8_e4m3fn),
        key_scales: T.Tensor((num_tokens,), 'float32'),
        head_weights: T.Tensor((num_rows, num_heads), 'float32'),
        block_indices: T.Tensor((num_rows, block_topk), 'int64'),
        window_start: T.Tensor((num_rows,), 'int32'),
        window_end: T.Tensor((num_rows,), 'int32'),
        positions: T.Tensor((position_count,), 'int32'),
        output: T.Tensor((num_rows, scored_tokens), 'float32'),
    ):
        with T.Kernel(grid) as core:
            for wave in T.serial(_grid_waves(num_rows, grid, core)):
                bx = core + wave * grid
                score_query(
                    bx,
                    query,
                    query_scales,
                    keys,
                    key_scales,
                    head_weights,
                    block_indices,
                    (window_start, window_end),
                    positions,
                    output,
                )

    return block_sparse_mqa_fp8_kernel
