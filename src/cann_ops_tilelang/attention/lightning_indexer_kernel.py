# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""TileLang Ascend kernels for the FP8 lightning indexer.

The operator computes, for every query row ``q`` and every KV position ``n``::

    logits[q, n] = k_scale[n] * sum_h max(dot(q[q, h, :], k[n, :]), 0) * w[q, h]

and then replaces every position outside ``[cu_seqlen_ks[q], cu_seqlen_ke[q])``
with ``-inf``.  It is the scoring stage of DeepSeek-V3.2 sparse attention
(the "lightning indexer"), operating on FP8 E4M3 quantized Q/K.

Two kernels are used:

``build_logits``
    Fused FP8 cube GEMM + ReLU + head-weighted reduction, over the union of the
    per-query KV ranges in a query tile.  A query tile holds ``block_Q`` queries;
    the two AIVs of a mixed block each own one query.  The GEMM is laid out as
    ``A = Q_tile [block_Q * H, D]``, ``B = K_tile [block_N, D]`` with
    ``transpose_B=True``, producing ``acc [block_Q * H, block_N]``.  The L0C ->
    UB copy uses ``dual_copy``'s M-split mode, so each AIV receives exactly its
    own query's ``[H, block_N]`` score tile (head-major).

    The head reduction walks 128 KV positions per ``vld2 DINTLV_B32``: the
    dual-destination load deinterleaves one 512-byte segment into an
    even-column and an odd-column 2048-bit register, and ``vintlv`` plus two
    vector stores re-interleave them on store::

        for each 128-KV chunk:
            acc_even = acc_odd = 0
            for h in 0..H:                        # 4 interleaved chains each
                even, odd = vld2(s_ub[h, chunk])  # 128 fp32 in one load
                wv = vld(w_ub[h], BRC_B32)        # one weight in all 64 lanes
                acc_even[h % 4] += relu(even) * wv   # vmula, fused multiply-add
                acc_odd[h % 4]  += relu(odd) * wv
            store ((acc_even sum) * k_scale, (acc_odd sum) * k_scale) via vintlv + vsts

    Each head costs one ``vld2`` + two ``vrelu`` + two ``vmula`` plus one
    broadcast-weighted ``vld`` for 128 outputs, versus six instructions per 64
    outputs with single-register loads.  The four round-robin accumulators per
    parity break the accumulator dependency chain.  A microbenchmark measured
    ``vld2 DINTLV_B32`` at 10.1 cycles per 512 B versus 12.1 cycles for two
    256-byte ``vld``s (50.8 vs 42.4 B/cycle), and the broadcast+``vmula`` form
    at 10.5 versus 16.3 cycles/query-head for scalar-operand ``vaxpy``.

``build_clean``
    Writes ``-inf`` outside each query's ``[ks, ke)`` window.  Entire blocks
    outside the window are filled from a pre-broadcast UB buffer; the two
    boundary blocks are patched element-wise.

Splitting the mask out of the hot loop matters: a conditional inside the SIMD
region prevents TileLang from lowering the reduction, and computing the exact
per-query mask in the fused kernel would force every query tile to scan the
full KV range instead of the union window.
"""

from typing import Any, NamedTuple

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as SA

# ---------------------------------------------------------------------------
# Tunables (defaults chosen by measurement on Ascend 950DT; see docs/lightning_indexer/README.md).
# ---------------------------------------------------------------------------

DEFAULT_BLOCK_Q = 2
DEFAULT_BLOCK_N = 128
DEFAULT_NUM_BLOCKS = 32
DEFAULT_NUM_STAGES = 3

# The SIMD head reduction consumes 64 fp32 lanes, i.e. exactly one 2048-bit
# vector register.
_SIMD_HEAD_LANES = 64

# UB budget used to sanity-check the per-AIV score tile.
_UB_BUDGET_BYTES = 208 * 1024
# Matches GetL1MemoryLimit in the Ascend scheduler.
_L1_BUDGET_BYTES = 512 * 1024

# L0 capacities used by the optional manual_l0 schedule.
_L0A_BUDGET_BYTES = 64 * 1024
_L0B_BUDGET_BYTES = 64 * 1024


class LogitsKernelConfig(NamedTuple):
    """Compile-time shape and schedule for the fused logits kernel."""

    seq_len: int
    kv_len: int
    num_heads: int
    head_dim: int
    block_q: int = DEFAULT_BLOCK_Q
    block_n: int = DEFAULT_BLOCK_N
    num_blocks: int = DEFAULT_NUM_BLOCKS
    num_stages: int = DEFAULT_NUM_STAGES
    kv_split: int = 1
    has_ks: bool = True
    has_ke: bool = True
    split_vf: bool = False
    manual_l0: bool = False


class _LogitsDims(NamedTuple):
    """Runtime values derived from a :class:`LogitsKernelConfig`."""

    seq_len: int
    kv_len: int
    num_heads: int
    head_dim: int
    block_q: int
    block_n: int
    num_blocks: int
    num_stages: int
    kv_split: int
    has_ks: bool
    has_ke: bool
    split_vf: bool
    manual_l0: bool
    nq: int
    qpp: int
    total_tiles: int
    static_full: bool
    tiles_per_split: int
    n_acc: int
    h_group: int


def _check_tiling(
    seq_len: int,
    kv_len: int,
    num_heads: int,
    head_dim: int,
    block_q: int,
    block_n: int,
) -> None:
    if min(seq_len, kv_len, num_heads, head_dim) <= 0:
        raise ValueError(
            f'shapes must be positive, got seq_len={seq_len} kv_len={kv_len} num_heads={num_heads} head_dim={head_dim}'
        )
    if block_q <= 0 or block_q % 2:
        raise ValueError(f'block_Q must be a positive even number, got {block_q}')
    if block_n <= 0 or block_n % (2 * _SIMD_HEAD_LANES):
        raise ValueError(
            f'block_N must be a positive multiple of {2 * _SIMD_HEAD_LANES} (the vld2 reduction chunk), got {block_n}'
        )
    if kv_len % block_n:
        raise ValueError(f'SKV={kv_len} must be divisible by block_N={block_n}')
    if (block_q * num_heads) % 16:
        raise ValueError(f'block_Q * H must be a multiple of 16 for the cube GEMM, got {block_q * num_heads}')
    if head_dim % 32:
        raise ValueError(f'D={head_dim} must be a multiple of 32 bytes for the GM->L1 nd2nz copy, got {head_dim}')
    # Both schedules keep the FP8 query tile and at least one key tile in L1.
    l1_bytes = (block_q * num_heads + block_n) * head_dim
    if l1_bytes > _L1_BUDGET_BYTES:
        raise ValueError(f'Q and K tiles need at least {l1_bytes} bytes of L1, over the {_L1_BUDGET_BYTES}-byte budget')
    tile_rows = block_q // 2
    if 2 * tile_rows * num_heads * block_n * 4 > _UB_BUDGET_BYTES:
        raise ValueError(
            f'score tile [rows={tile_rows}, H={num_heads}, block_N={block_n}] needs '
            f'{2 * tile_rows * num_heads * block_n * 4} bytes of UB, over the {_UB_BUDGET_BYTES}-byte budget'
        )


def _manual_l0_fits(block_q: int, block_n: int, num_heads: int, head_dim: int) -> bool:
    """Whether the L0-resident schedule fits the L0A and L0B budgets."""
    if block_q != 4:
        return False
    # The manual schedule splits q into two (2H, D) L0A tiles; each tile's
    # leading dimension must stay 16-row aligned for the cube GEMM.
    if (2 * num_heads) % 16:
        return False
    # Two (2H, D) FP8 q tiles in L0A; one (block_N, D) FP8 k tile in L0B.
    q_l0_bytes = 2 * (2 * num_heads * head_dim)
    k_l0_bytes = block_n * head_dim
    return q_l0_bytes <= _L0A_BUDGET_BYTES and k_l0_bytes <= _L0B_BUDGET_BYTES


def _resolve_dims(config: LogitsKernelConfig) -> _LogitsDims:
    """Validate a config and derive the loop bounds used by the builder."""
    (
        seq_len,
        kv_len,
        num_heads,
        head_dim,
        block_q,
        block_n,
        num_blocks,
        num_stages,
        kv_split,
        has_ks,
        has_ke,
        split_vf,
        manual_l0,
    ) = config
    _check_tiling(seq_len, kv_len, num_heads, head_dim, block_q, block_n)
    if manual_l0:
        if block_q != 4:
            raise ValueError(f'manual_l0 currently supports block_Q=4 only, got {block_q}')
        if (2 * num_heads) % 16:
            raise ValueError(f'manual_l0 requires the (2*H, D) L0A tile rows to be 16-aligned, got 2*H={2 * num_heads}')
        q_l0_bytes = 4 * num_heads * head_dim
        k_l0_bytes = block_n * head_dim
        if q_l0_bytes > _L0A_BUDGET_BYTES:
            raise ValueError(
                f'manual_l0 needs {q_l0_bytes} bytes of L0A for two (2*H, D) q tiles, '
                f'over the {_L0A_BUDGET_BYTES}-byte budget'
            )
        if k_l0_bytes > _L0B_BUDGET_BYTES:
            raise ValueError(
                f'manual_l0 needs {k_l0_bytes} bytes of L0B for the (block_N, D) k tile, '
                f'over the {_L0B_BUDGET_BYTES}-byte budget'
            )
    if num_blocks <= 0 or kv_split <= 0:
        raise ValueError('num_blocks and kv_split must be positive')
    nq = (seq_len + block_q - 1) // block_q
    qpp = block_q // 2  # queries per AIV
    total_tiles = kv_len // block_n
    # A static trip count needs every KV split to own the same number of tiles.
    static_full = not has_ks and not has_ke and total_tiles % kv_split == 0
    tiles_per_split = total_tiles // kv_split
    # Round-robin accumulator chains for the head loop.  The fused
    # multiply-accumulate has an ~8-cycle latency; 4 chains expose enough ILP
    # to reach its throughput limit.
    n_acc = 4 if (num_heads % 4 == 0 and num_heads >= 8) else (2 if num_heads % 2 == 0 else 1)
    h_group = num_heads // n_acc
    return _LogitsDims(*config, nq, qpp, total_tiles, static_full, tiles_per_split, n_acc, h_group)


def _build_logits_prim_func(config: LogitsKernelConfig):
    """Build the fused GEMM + head-reduction kernel."""
    dims = _resolve_dims(config)
    # K, scale and logits share the true KV length within a tile bucket.
    output_cols = T.dynamic('output_cols')

    @T.macro
    def reduce_four(s_ub, w_ub, ks_ub, out_ub, j, s_row, w_row, out_row):
        """Reduce one query with four round-robin accumulator chains."""
        full = SA.pset(32, 'PAT_ALL')
        for n0 in range(0, dims.block_n, 2 * _SIMD_HEAD_LANES):
            e0 = SA.alloc_var('float32')
            e1 = SA.alloc_var('float32')
            e2 = SA.alloc_var('float32')
            e3 = SA.alloc_var('float32')
            o0 = SA.alloc_var('float32')
            o1 = SA.alloc_var('float32')
            o2 = SA.alloc_var('float32')
            o3 = SA.alloc_var('float32')
            # First head of each chain initializes the accumulator with vmul
            # instead of zero + vaxpy, saving eight vdup and eight dependent
            # first-step vaxpy per tile.
            ve, vo = SA.vld2(s_ub[s_row + j * dims.num_heads, n0], 'DINTLV_B32')
            e0 = SA.vmuls(SA.vrelu(ve, full), w_ub[w_row + j, 0], full)
            o0 = SA.vmuls(SA.vrelu(vo, full), w_ub[w_row + j, 0], full)
            ve, vo = SA.vld2(s_ub[s_row + j * dims.num_heads + dims.h_group, n0], 'DINTLV_B32')
            e1 = SA.vmuls(SA.vrelu(ve, full), w_ub[w_row + j, dims.h_group], full)
            o1 = SA.vmuls(SA.vrelu(vo, full), w_ub[w_row + j, dims.h_group], full)
            ve, vo = SA.vld2(s_ub[s_row + j * dims.num_heads + 2 * dims.h_group, n0], 'DINTLV_B32')
            e2 = SA.vmuls(SA.vrelu(ve, full), w_ub[w_row + j, 2 * dims.h_group], full)
            o2 = SA.vmuls(SA.vrelu(vo, full), w_ub[w_row + j, 2 * dims.h_group], full)
            ve, vo = SA.vld2(s_ub[s_row + j * dims.num_heads + 3 * dims.h_group, n0], 'DINTLV_B32')
            e3 = SA.vmuls(SA.vrelu(ve, full), w_ub[w_row + j, 3 * dims.h_group], full)
            o3 = SA.vmuls(SA.vrelu(vo, full), w_ub[w_row + j, 3 * dims.h_group], full)
            for h in range(1, dims.h_group):
                wv0 = SA.vld(w_ub[w_row + j, h], 'BRC_B32')
                ve, vo = SA.vld2(s_ub[s_row + j * dims.num_heads + h, n0], 'DINTLV_B32')
                SA.vmula(e0, SA.vrelu(ve, full), wv0, full)
                SA.vmula(o0, SA.vrelu(vo, full), wv0, full)
                wv1 = SA.vld(w_ub[w_row + j, dims.h_group + h], 'BRC_B32')
                ve, vo = SA.vld2(s_ub[s_row + j * dims.num_heads + dims.h_group + h, n0], 'DINTLV_B32')
                SA.vmula(e1, SA.vrelu(ve, full), wv1, full)
                SA.vmula(o1, SA.vrelu(vo, full), wv1, full)
                wv2 = SA.vld(w_ub[w_row + j, 2 * dims.h_group + h], 'BRC_B32')
                ve, vo = SA.vld2(s_ub[s_row + j * dims.num_heads + 2 * dims.h_group + h, n0], 'DINTLV_B32')
                SA.vmula(e2, SA.vrelu(ve, full), wv2, full)
                SA.vmula(o2, SA.vrelu(vo, full), wv2, full)
                wv3 = SA.vld(w_ub[w_row + j, 3 * dims.h_group + h], 'BRC_B32')
                ve, vo = SA.vld2(s_ub[s_row + j * dims.num_heads + 3 * dims.h_group + h, n0], 'DINTLV_B32')
                SA.vmula(e3, SA.vrelu(ve, full), wv3, full)
                SA.vmula(o3, SA.vrelu(vo, full), wv3, full)
            vsum_e = SA.vadd(SA.vadd(e0, e1, full), SA.vadd(e2, e3, full), full)
            vsum_o = SA.vadd(SA.vadd(o0, o1, full), SA.vadd(o2, o3, full), full)
            ke, ko = SA.vld2(ks_ub[n0], 'DINTLV_B32')
            vsum_e = SA.vmul(vsum_e, ke, full)
            vsum_o = SA.vmul(vsum_o, ko, full)
            vsum_lo, vsum_hi = SA.vintlv(vsum_e, vsum_o)
            SA.vsts(out_ub[out_row + j, n0], vsum_lo, full, 'NORM_B32')
            SA.vsts(out_ub[out_row + j, n0 + _SIMD_HEAD_LANES], vsum_hi, full, 'NORM_B32')

    @T.macro
    def reduce_two(s_ub, w_ub, ks_ub, out_ub, j, s_row, w_row, out_row):
        """Reduce one query with two round-robin accumulator chains."""
        full = SA.pset(32, 'PAT_ALL')
        for n0 in range(0, dims.block_n, 2 * _SIMD_HEAD_LANES):
            e0 = SA.alloc_var('float32')
            e1 = SA.alloc_var('float32')
            o0 = SA.alloc_var('float32')
            o1 = SA.alloc_var('float32')
            ve, vo = SA.vld2(s_ub[s_row + j * dims.num_heads, n0], 'DINTLV_B32')
            e0 = SA.vmuls(SA.vrelu(ve, full), w_ub[w_row + j, 0], full)
            o0 = SA.vmuls(SA.vrelu(vo, full), w_ub[w_row + j, 0], full)
            ve, vo = SA.vld2(s_ub[s_row + j * dims.num_heads + dims.h_group, n0], 'DINTLV_B32')
            e1 = SA.vmuls(SA.vrelu(ve, full), w_ub[w_row + j, dims.h_group], full)
            o1 = SA.vmuls(SA.vrelu(vo, full), w_ub[w_row + j, dims.h_group], full)
            for h in range(1, dims.h_group):
                wv0 = SA.vld(w_ub[w_row + j, h], 'BRC_B32')
                ve, vo = SA.vld2(s_ub[s_row + j * dims.num_heads + h, n0], 'DINTLV_B32')
                SA.vmula(e0, SA.vrelu(ve, full), wv0, full)
                SA.vmula(o0, SA.vrelu(vo, full), wv0, full)
                wv1 = SA.vld(w_ub[w_row + j, dims.h_group + h], 'BRC_B32')
                ve, vo = SA.vld2(s_ub[s_row + j * dims.num_heads + dims.h_group + h, n0], 'DINTLV_B32')
                SA.vmula(e1, SA.vrelu(ve, full), wv1, full)
                SA.vmula(o1, SA.vrelu(vo, full), wv1, full)
            vsum_e = SA.vadd(e0, e1, full)
            vsum_o = SA.vadd(o0, o1, full)
            ke, ko = SA.vld2(ks_ub[n0], 'DINTLV_B32')
            vsum_e = SA.vmul(vsum_e, ke, full)
            vsum_o = SA.vmul(vsum_o, ko, full)
            vsum_lo, vsum_hi = SA.vintlv(vsum_e, vsum_o)
            SA.vsts(out_ub[out_row + j, n0], vsum_lo, full, 'NORM_B32')
            SA.vsts(out_ub[out_row + j, n0 + _SIMD_HEAD_LANES], vsum_hi, full, 'NORM_B32')

    @T.macro
    def reduce_single(s_ub, w_ub, ks_ub, out_ub, j, s_row, w_row, out_row):
        """Reduce one query with a single accumulator chain."""
        full = SA.pset(32, 'PAT_ALL')
        for n0 in range(0, dims.block_n, 2 * _SIMD_HEAD_LANES):
            e0 = SA.alloc_var('float32')
            o0 = SA.alloc_var('float32')
            ve, vo = SA.vld2(s_ub[s_row + j * dims.num_heads, n0], 'DINTLV_B32')
            e0 = SA.vmuls(SA.vrelu(ve, full), w_ub[w_row + j, 0], full)
            o0 = SA.vmuls(SA.vrelu(vo, full), w_ub[w_row + j, 0], full)
            for h in range(1, dims.num_heads):
                wv = SA.vld(w_ub[w_row + j, h], 'BRC_B32')
                ve, vo = SA.vld2(s_ub[s_row + j * dims.num_heads + h, n0], 'DINTLV_B32')
                SA.vmula(e0, SA.vrelu(ve, full), wv, full)
                SA.vmula(o0, SA.vrelu(vo, full), wv, full)
            ke, ko = SA.vld2(ks_ub[n0], 'DINTLV_B32')
            vsum_e = SA.vmul(e0, ke, full)
            vsum_o = SA.vmul(o0, ko, full)
            vsum_lo, vsum_hi = SA.vintlv(vsum_e, vsum_o)
            SA.vsts(out_ub[out_row + j, n0], vsum_lo, full, 'NORM_B32')
            SA.vsts(out_ub[out_row + j, n0 + _SIMD_HEAD_LANES], vsum_hi, full, 'NORM_B32')

    @T.macro
    def reduce_one(s_ub, w_ub, ks_ub, out_ub, j, s_row, w_row, out_row):
        """Reduce ``[H, block_N]`` head scores of one query into ``out_ub``."""
        if dims.n_acc == 4:
            reduce_four(s_ub, w_ub, ks_ub, out_ub, j, s_row, w_row, out_row)
        elif dims.n_acc == 2:
            reduce_two(s_ub, w_ub, ks_ub, out_ub, j, s_row, w_row, out_row)
        else:
            reduce_single(s_ub, w_ub, ks_ub, out_ub, j, s_row, w_row, out_row)

    @T.macro
    def reduce_scores(s_ub, w_ub, ks_ub, out_ub, j, s_row, w_row, out_row):
        """Reduce one query in its own Vector task."""
        with T.SimdVF():
            reduce_one(s_ub, w_ub, ks_ub, out_ub, j, s_row, w_row, out_row)

    @T.macro
    def reduce_scores_group(s_ub, w_ub, ks_ub, out_ub, s_row, w_row):
        """Reduce all queries of a score tile in one Vector task."""
        with T.SimdVF():
            for j in range(dims.qpp):
                reduce_one(s_ub, w_ub, ks_ub, out_ub, j, s_row, w_row, 0)

    @T.macro
    def reduce_scores_two(s_ub0, s_ub1, w_ub, ks_ub, out_ub):
        """Reduce the two half-height score buffers in one Vector task."""
        with T.SimdVF():
            for j in range(dims.qpp // 2):
                reduce_one(s_ub0, w_ub, ks_ub, out_ub, j, 0, j, j)
            for j in range(dims.qpp // 2):
                reduce_one(s_ub1, w_ub, ks_ub, out_ub, j, 0, dims.qpp // 2 + j, dims.qpp // 2 + j)

    @T.macro
    def compute_window(cu_seqlen_ks, cu_seqlen_ke, qb, sp):
        """Block-align the per-query window union and split it across cores."""
        if dims.static_full:
            return 0, sp * dims.tiles_per_split, dims.tiles_per_split
        if not dims.has_ks and not dims.has_ke:
            chunk = (dims.total_tiles + dims.kv_split - 1) // dims.kv_split
            first = T.min(sp * chunk, dims.total_tiles)
            return 0, first, T.min((sp + 1) * chunk, dims.total_tiles) - first
        ks_min = T.alloc_var('int32')
        ke_max = T.alloc_var('int32')
        ks_min = dims.kv_len
        ke_max = 0
        for j in T.serial(dims.block_q):
            row = qb * dims.block_q + j
            if row < dims.seq_len:
                start = T.max(cu_seqlen_ks[row], 0) if dims.has_ks else 0
                end = T.min(cu_seqlen_ke[row], output_cols) if dims.has_ke else output_cols
                if start < end:
                    ks_min = T.min(ks_min, start)
                    ke_max = T.max(ke_max, end)
        kv_lo = (ks_min // dims.block_n) * dims.block_n
        kv_hi = T.min(((ke_max + (dims.block_n - 1)) // dims.block_n) * dims.block_n, dims.kv_len)
        # An all-empty query tile gives kv_lo == kv_len and kv_hi == 0; clamp
        # so the block range stays empty instead of inverted.
        kv_hi = T.max(kv_hi, kv_lo)
        # The union window is block-aligned by construction; state it so the
        # lowering can drop per-iteration tail guards from the dynamic loop.
        T.assume(kv_lo >= 0)
        T.assume(kv_hi >= kv_lo)
        T.assume(kv_hi <= dims.kv_len)
        split_tiles = (kv_hi - kv_lo) // dims.block_n
        if dims.kv_split == 1:
            return kv_lo, 0, split_tiles
        per_split = T.ceildiv(split_tiles, dims.kv_split)
        kb_begin = T.min(sp * per_split, split_tiles)
        trip = T.min((sp + 1) * per_split, split_tiles) - kb_begin
        return kv_lo, kb_begin, trip

    @T.macro
    def load_q_default(q, weights, q_l1, w_ub, qb, sid):
        """Stage the query tile in L1 and this AIV's weight rows in UB."""
        row_lo = qb * dims.block_q * dims.num_heads
        rows = T.min(dims.block_q, dims.seq_len - qb * dims.block_q) * dims.num_heads
        row_hi = row_lo + rows
        head_count = dims.num_heads
        T.copy(q[row_lo:row_hi, :], q_l1[:rows, :])
        for j in range(dims.qpp):
            wq = qb * dims.block_q + sid * dims.qpp + j
            T.copy(weights[T.min(wq, dims.seq_len - 1), :], w_ub[j, 0:head_count])

    @T.macro
    def load_q_manual(q, weights, q_l1, q_l0_0, q_l0_1, w_ub, qb, sid):
        """Stage Q in L1, split it into the two L0A halves, and load weights."""
        row_lo = qb * dims.block_q * dims.num_heads
        rows = T.min(dims.block_q, dims.seq_len - qb * dims.block_q) * dims.num_heads
        row_hi = row_lo + rows
        head_count = dims.num_heads
        T.copy(q[row_lo:row_hi, :], q_l1[:rows, :])
        for j in range(dims.qpp):
            wq = qb * dims.block_q + 2 * j + sid
            T.copy(weights[T.min(wq, dims.seq_len - 1), :], w_ub[j, 0:head_count])
        split = 2 * dims.num_heads
        split_end = split + split
        T.copy(q_l1[0:split, :], q_l0_0)
        T.copy(q_l1[split:split_end, :], q_l0_1)

    @T.macro
    def run_default_tile(q_l1, k_l1, acc, s_ub, w_ub, ks_ub, out_ub):
        """GEMM one K tile, split it to the AIVs, and reduce the heads."""
        T.gemm(q_l1, k_l1, acc, transpose_B=True, clear_accum=True)
        T.dual_copy(acc, s_ub)
        if dims.split_vf:
            for j in range(dims.qpp):
                reduce_scores(s_ub, w_ub, ks_ub, out_ub, j, 0, 0, 0)
        else:
            reduce_scores_group(s_ub, w_ub, ks_ub, out_ub, 0, 0)

    @T.macro
    def store_row(out_ub, logits, j, oq, kv_base):
        """Keep full-width stores except for the last partial KV tile."""
        width = T.min(dims.block_n, output_cols - kv_base)
        kv_end = kv_base + width
        if oq < dims.seq_len:
            T.copy(out_ub[j, :width], logits[oq, kv_base:kv_end])

    @T.macro
    def store_default(out_ub, logits, kv_base, qb, sid):
        """Write this AIV's reduced logits back to GM."""
        for j in range(dims.qpp):
            oq = qb * dims.block_q + sid * dims.qpp + j
            store_row(out_ub, logits, j, oq, kv_base)

    @T.macro
    def run_manual_tile(q_l0_0, q_l0_1, k_l0, acc0, acc1, s_ub0, s_ub1, w_ub, ks_ub, out_ub):
        """Run both two-query L0 GEMMs against one L0B K tile, then reduce."""
        T.gemm(q_l0_0, k_l0, acc0, transpose_B=True, clear_accum=True)
        T.dual_copy(acc0, s_ub0)
        T.gemm(q_l0_1, k_l0, acc1, transpose_B=True, clear_accum=True)
        T.dual_copy(acc1, s_ub1)
        reduce_scores_two(s_ub0, s_ub1, w_ub, ks_ub, out_ub)

    @T.macro
    def store_manual(out_ub, logits, kv_base, qb, sid):
        """Write the manual schedule's two reduced rows back to GM."""
        for j in range(dims.qpp):
            oq = qb * dims.block_q + 2 * j + sid
            store_row(out_ub, logits, j, oq, kv_base)

    @T.macro
    def process_default_tasks(q, k, k_scale, weights, logits, cu_seqlen_ks, cu_seqlen_ke, bx, sid):
        """Run the single wide-GEMM schedule over this block's query tasks."""
        q_l1 = T.alloc_l1((dims.block_q * dims.num_heads, dims.head_dim), 'float8_e4m3fn')
        k_l1 = T.alloc_l1((dims.block_n, dims.head_dim), 'float8_e4m3fn')
        acc = T.alloc_l0c((dims.block_q * dims.num_heads, dims.block_n), 'float32')
        s_ub = T.alloc_shared((dims.qpp * dims.num_heads, dims.block_n), 'float32')
        # Pad each weight row to 32 B so the second and later rows keep the
        # alignment required by the vld BRC_B32 broadcast loads.
        w_ub = T.alloc_shared((dims.qpp, ((dims.num_heads + 7) // 8) * 8), 'float32')
        ks_ub = T.alloc_shared((dims.block_n,), 'float32')
        # Pin two k_scale tile versions on the runtime-window path: there the
        # scheduler does not know the trip count and would serialize the load.
        if not dims.static_full or dims.split_vf:
            T.annotate_buffer_versions({ks_ub: 2})
        out_ub = T.alloc_shared((dims.qpp, dims.block_n), 'float32')
        for task in T.Persistent([dims.nq * dims.kv_split], dims.num_blocks, bx):
            qb = task // dims.kv_split
            sp = task % dims.kv_split
            kv_lo, kb_begin, trip = compute_window(cu_seqlen_ks, cu_seqlen_ke, qb, sp)
            load_q_default(q, weights, q_l1, w_ub, qb, sid)
            for kb in T.Pipelined(trip, num_stages=dims.num_stages):
                kv_base = kv_lo + (kb_begin + kb) * dims.block_n
                kv_end = T.min(kv_base + dims.block_n, output_cols)
                width = kv_end - kv_base
                T.copy(k[kv_base:kv_end, :], k_l1[:width, :])
                T.copy(k_scale[kv_base:kv_end], ks_ub[:width])
                run_default_tile(q_l1, k_l1, acc, s_ub, w_ub, ks_ub, out_ub)
                store_default(out_ub, logits, kv_base, qb, sid)

    @T.macro
    def process_manual_tasks(q, k, k_scale, weights, logits, cu_seqlen_ks, cu_seqlen_ke, bx, sid):
        """Run the L0-resident two-GEMM schedule over this block's tasks."""
        q_l1 = T.alloc_l1((dims.block_q * dims.num_heads, dims.head_dim), 'float8_e4m3fn')
        k_l1 = T.alloc_l1((dims.block_n, dims.head_dim), 'float8_e4m3fn')
        q_l0_0 = T.alloc_l0a((2 * dims.num_heads, dims.head_dim), 'float8_e4m3fn')
        q_l0_1 = T.alloc_l0a((2 * dims.num_heads, dims.head_dim), 'float8_e4m3fn')
        k_l0 = T.alloc_l0b((dims.block_n, dims.head_dim), 'float8_e4m3fn')
        acc0 = T.alloc_l0c((2 * dims.num_heads, dims.block_n), 'float32')
        acc1 = T.alloc_l0c((2 * dims.num_heads, dims.block_n), 'float32')
        s_ub0 = T.alloc_shared((dims.num_heads, dims.block_n), 'float32')
        s_ub1 = T.alloc_shared((dims.num_heads, dims.block_n), 'float32')
        # Pad each weight row to 32 B so the second and later rows keep the
        # alignment required by the vld BRC_B32 broadcast loads.
        w_ub = T.alloc_shared((dims.qpp, ((dims.num_heads + 7) // 8) * 8), 'float32')
        ks_ub = T.alloc_shared((dims.block_n,), 'float32')
        if not dims.static_full:
            T.annotate_buffer_versions({ks_ub: 2})
        out_ub = T.alloc_shared((dims.qpp, dims.block_n), 'float32')
        for task in T.Persistent([dims.nq * dims.kv_split], dims.num_blocks, bx):
            qb = task // dims.kv_split
            sp = task % dims.kv_split
            kv_lo, kb_begin, trip = compute_window(cu_seqlen_ks, cu_seqlen_ke, qb, sp)
            load_q_manual(q, weights, q_l1, q_l0_0, q_l0_1, w_ub, qb, sid)
            for kb in T.Pipelined(trip, num_stages=dims.num_stages):
                kv_base = kv_lo + (kb_begin + kb) * dims.block_n
                kv_end = T.min(kv_base + dims.block_n, output_cols)
                width = kv_end - kv_base
                T.copy(k[kv_base:kv_end, :], k_l1[:width, :])
                T.copy(k_scale[kv_base:kv_end], ks_ub[:width])
                T.copy(k_l1, k_l0)
                run_manual_tile(q_l0_0, q_l0_1, k_l0, acc0, acc1, s_ub0, s_ub1, w_ub, ks_ub, out_ub)
                store_manual(out_ub, logits, kv_base, qb, sid)

    @T.macro
    def process_tasks(q, k, k_scale, weights, logits, cu_seqlen_ks, cu_seqlen_ke, bx, sid):
        """Dispatch to the schedule selected for this configuration."""
        if dims.manual_l0:
            process_manual_tasks(q, k, k_scale, weights, logits, cu_seqlen_ks, cu_seqlen_ke, bx, sid)
        else:
            process_default_tasks(q, k, k_scale, weights, logits, cu_seqlen_ks, cu_seqlen_ke, bx, sid)

    if not dims.has_ks and not dims.has_ke:

        @T.prim_func
        def lightning_indexer_full(
            q: T.Tensor((dims.seq_len * dims.num_heads, dims.head_dim), 'float8_e4m3fn'),
            k: T.Tensor((output_cols, dims.head_dim), 'float8_e4m3fn'),
            k_scale: T.Tensor((output_cols,), 'float32'),
            weights: T.Tensor((dims.seq_len, dims.num_heads), 'float32'),
            logits: T.Tensor((dims.seq_len, output_cols), 'float32'),
        ):
            with T.MixedKernel(dims.num_blocks) as (bx, sid):
                process_tasks(q, k, k_scale, weights, logits, None, None, bx, sid)

        return lightning_indexer_full

    @T.prim_func
    def lightning_indexer_main(
        q: T.Tensor((dims.seq_len * dims.num_heads, dims.head_dim), 'float8_e4m3fn'),
        k: T.Tensor((output_cols, dims.head_dim), 'float8_e4m3fn'),
        k_scale: T.Tensor((output_cols,), 'float32'),
        weights: T.Tensor((dims.seq_len, dims.num_heads), 'float32'),
        cu_seqlen_ks: T.Tensor((dims.seq_len,), 'int32'),
        cu_seqlen_ke: T.Tensor((dims.seq_len,), 'int32'),
        logits: T.Tensor((dims.seq_len, output_cols), 'float32'),
    ):
        with T.MixedKernel(dims.num_blocks) as (bx, sid):
            process_tasks(q, k, k_scale, weights, logits, cu_seqlen_ks, cu_seqlen_ke, bx, sid)

    return lightning_indexer_main


def _build_clean_prim_func(seq_len: int, kv_len: int, num_blocks: int, block_k: int, has_ks: bool, has_ke: bool):
    """Build the -inf mask kernel (vector-only, one AIV grid)."""
    if min(seq_len, kv_len, num_blocks, block_k) <= 0:
        raise ValueError('clean kernel parameters must be positive')
    output_cols = T.dynamic('output_cols')

    @T.macro
    def fill_neg(neg_ub):
        """Broadcast -inf into the staging buffer once per block."""
        with T.SimdVF():
            fill_mask = SA.pset(32, 'PAT_ALL')
            neg_inf = SA.vdup(-T.infinity('float32'), 'float32', fill_mask)
            for c in range(0, block_k, _SIMD_HEAD_LANES):
                SA.vsts(neg_ub[c], neg_inf, fill_mask, 'NORM_B32')

    @T.macro
    def fill_left(logits, q, base, limit):
        """Mask ``[base, base + limit)`` at the left partial block."""
        with T.SimtVF(threads=128):
            for i in T.Parallel(block_k):
                if i < limit:
                    logits[q, base + i] = -T.infinity('float32')

    @T.macro
    def fill_right(logits, q, base, start):
        """Mask ``[base + start, base + block_k)`` at the right partial block."""
        with T.SimtVF(threads=128):
            for i in T.Parallel(block_k):
                if i >= start and base + i < output_cols:
                    logits[q, base + i] = -T.infinity('float32')

    @T.macro
    def mask_row(logits, neg_ub, cu_seqlen_ks, cu_seqlen_ke, q):
        """Mask every position outside ``[ks, ke)`` for one query row."""
        full_end = (output_cols // block_k) * block_k
        ks = T.min(T.max(cu_seqlen_ks[q], 0), output_cols) if has_ks else 0
        ke = T.min(T.max(cu_seqlen_ke[q], ks), output_cols) if has_ke else output_cols
        # A row that sees the whole KV range needs no writes at all; skipping
        # it avoids one predicated pass over the padded KV range.
        if ks > 0 or ke < output_cols:
            # Visit only the blocks outside [ks, ke): full prefix blocks, full
            # suffix blocks, then at most two partial boundary blocks.
            for kb in T.serial(ks // block_k):
                block_lo = kb * block_k
                block_hi = block_lo + block_k
                T.copy(neg_ub, logits[q, block_lo:block_hi])
            suffix = T.min((ke + block_k - 1) // block_k, output_cols // block_k)
            for kb in T.serial(suffix, output_cols // block_k):
                block_lo = kb * block_k
                block_hi = block_lo + block_k
                T.copy(neg_ub, logits[q, block_lo:block_hi])
            if ks % block_k != 0:
                left_base = (ks // block_k) * block_k
                fill_left(logits, q, left_base, ks - left_base)
            # A partial final block beyond the right boundary is outside the DMA loop.
            if full_end < output_cols and ke <= full_end:
                fill_right(logits, q, full_end, 0)
            if ke % block_k != 0:
                right_base = (ke // block_k) * block_k
                fill_right(logits, q, right_base, ke - right_base)

    @T.prim_func
    def lightning_indexer_clean(
        logits: T.Tensor((seq_len, output_cols), 'float32'),
        cu_seqlen_ks: T.Tensor((seq_len,), 'int32'),
        cu_seqlen_ke: T.Tensor((seq_len,), 'int32'),
    ):
        with T.Kernel(num_blocks) as bx:
            neg_ub = T.alloc_shared((block_k,), 'float32')
            fill_neg(neg_ub)
            for qi in T.serial(T.ceildiv(seq_len, num_blocks)):
                q = bx + qi * num_blocks
                if q < seq_len:
                    mask_row(logits, neg_ub, cu_seqlen_ks, cu_seqlen_ke, q)

    return lightning_indexer_clean


def _clean_block_k(skv: int) -> int:
    """Prefer exact divisors, falling back to bounded 128-column tail stores."""
    for block_k in (1024, 512, 256, 128):
        if skv % block_k == 0:
            return block_k
    return 128


@tilelang.jit(out_idx=None, target='ascend')
def get_lightning_indexer_kernel(config: LogitsKernelConfig) -> Any:
    """Compile the fused logits kernel for one padded KV bucket and tiling."""
    return _build_logits_prim_func(config)


@tilelang.jit(out_idx=None, target='ascend')
def get_lightning_indexer_clean_kernel(seq_len: int, kv_len: int, num_blocks: int, has_ks: bool, has_ke: bool) -> Any:
    """Compile the mask kernel for one padded KV bucket."""
    return _build_clean_prim_func(seq_len, kv_len, num_blocks, _clean_block_k(kv_len), has_ks, has_ke)
