# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.
"""TileLang Ascend implementation of the sparse MLA forward kernel."""

from typing import NamedTuple

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout

from cann_ops_tilelang.attention._simd import is_pto_target
from cann_ops_tilelang.config import get_num_ai_cores

BLOCK_I = 64  # KV rows per sparse block; must divide topk (CUDA ref constraint)
D_V = 512  # output / value head dim (DeepSeek MLA d_nope)
D_TAIL = 64  # decoupled-RoPE tail (d_rope) of the qk head dim; D_QK = d_nope + d_rope
D_QK = D_V + D_TAIL  # 576
LANES = 64  # fp32 lanes of one 2048-bit SIMD vector register
CHUNK_K = 128  # K-chunk width of the L1 staging buffers
CHUNK_K2 = 2 * CHUNK_K  # cumulative chunk boundary offsets; simple names keep
CHUNK_K3 = 3 * CHUNK_K  # slice bounds format-stable across ruff versions
NUM_CHUNKS = D_V // CHUNK_K

# Online-softmax over pre-scaled scores uses IEEE infinities instead of a
# finite running-max floor: m starts at -inf, so no legitimate finite score is
# ever clipped (a finite floor like -1e6 silently swallows extreme-but-valid
# scores, e.g. constant q=-256/kv=256 rows scale to about -1.57e6, and turns
# the row into 0/0). Masked lanes sink to -inf inside the stored score tile,
# so the later exponential difference underflows to exact 0 for them (a 0
# filler would overflow to +inf against an extreme negative running max) and
# are still re-selected to exact zero after the exponential for the
# fully-masked-row -inf-minus-(-inf) NaN; while a row is still fully masked
# the alpha rescale factor is selected to 1.0, keeping the empty-sum
# state (l == 0) NaN-free until real scores arrive.


class _SparseMlaL1Tiles(NamedTuple):
    """L1 staging buffers of one persistent core, in allocation order."""

    q_l1: list
    qt_l1: object
    kv_l1: list
    kvt_l1: object
    p_l1: object


class _SparseMlaL0Tiles(NamedTuple):
    """Explicit L0A/L0B operands and L0C accumulators, in allocation order."""

    s_a_l0: object
    s_b_l0: object
    st_a_l0: object
    st_b_l0: object
    pv_a_l0: object
    pv_b_l0: object
    s_l0c: object
    o_l0c: list


class _SparseMlaUbTiles(NamedTuple):
    """UB buffers of one persistent core, in allocation order."""

    s_ub: object
    p_nz_ub: object
    o_ub: object
    o_tmp_ub: object
    idx_ub: object
    lse_ub: object
    lse_out_ub: object
    m_ub: object
    m_prev_ub: object
    alpha_ub: object
    l_ub: object
    rs_ub: object


class _SparseMlaGm(NamedTuple):
    """The GM kernel arguments, bundled to keep macro parameter lists small."""

    q: object
    kv: object
    indices: object
    output: object
    lse: object


def _next_power_of_2(x: int) -> int:
    return 1 << (x - 1).bit_length()


def _check_backend_support() -> None:
    """Reject the PTO backend at build time with an actionable error."""
    if is_pto_target():
        raise RuntimeError(
            'sparse_mla_fwd requires the AscendC backend (set TILELANG_DEFAULT_TARGET=ascend, '
            'or leave it unset for auto selection on NPU hosts). The PTO backend rejects this '
            "kernel's L0C->UB tiles: its MTE lowering requires n_size <= ceil of M over 16 "
            'times 16, but the S tile is heads_per_block by 64 and the O tile is '
            'heads_per_block by 128 with heads_per_block among 16, 32 and 64.'
        )


def pick_num_blocks(num_tiles: int, preferred: int) -> int:
    """Persistent grid extent, the minimum of preferred and half of num_tiles."""
    cap = num_tiles // 2 if num_tiles >= 2 else num_tiles
    return max(1, min(preferred, num_tiles, cap))


def _validate_sparse_mla_args(heads: int, kv_group: int, topk: int, sm_scale: float | None) -> float:
    if kv_group < 1:
        raise ValueError(f'kv_group ({kv_group}) must be positive.')
    if heads % kv_group != 0:
        raise ValueError(f'heads ({heads}) must be divisible by kv_group ({kv_group}).')
    if topk < BLOCK_I or topk % BLOCK_I != 0:
        raise ValueError(f'topk ({topk}) must be a positive multiple of BLOCK_I ({BLOCK_I}).')
    if sm_scale is None:
        sm_scale = (1.0 / D_QK) ** 0.5
    return sm_scale


def _derive_head_block(heads: int, kv_group: int) -> tuple[int, int, int]:
    head_kv = heads // kv_group
    padded_heads = max(_next_power_of_2(head_kv), 16)
    if padded_heads != head_kv and head_kv % 64 != 0:
        raise ValueError(
            f'unsupported head_kv={head_kv} (heads={heads}, kv_group={kv_group}): '
            'for head_kv<=64 use one of 16/32/64; larger values must be multiples of 64. '
            'The H-padding path of the CUDA reference accesses GM out of bounds and '
            'is intentionally not ported.'
        )
    replicate_h = head_kv // 64 if head_kv > 64 else 1
    heads_per_block = padded_heads if replicate_h == 1 else 64
    return head_kv, replicate_h, heads_per_block


def derive_num_blocks(heads: int, kv_group: int, batch: int, seq_len: int) -> int:
    """Resolve the default persistent grid extent outside the tilelang JIT cache.

    Must run before the JIT factory is entered: the JIT caches kernels by the
    factory's call arguments only, so reading the configured core count inside
    the factory would freeze the first-seen count into the cache key and
    silently reuse the stale grid after ``set_num_ai_cores`` retunes it.
    """
    _, replicate_h, _ = _derive_head_block(heads, kv_group)
    num_tiles = batch * seq_len * kv_group * replicate_h
    return pick_num_blocks(num_tiles, get_num_ai_cores())


def _derive_persistent_grid(
    batch: int,
    seq_len: int,
    kv_group: int,
    replicate_h: int,
    topk: int,
    num_blocks: int,
) -> tuple[int, int, int, int, int]:
    """Derive (num_index_blocks, num_blocks, tpc, rem, serial_len) of the tail grid."""
    num_index_blocks = topk // BLOCK_I
    num_tiles = batch * seq_len * kv_group * replicate_h
    tpc = num_tiles // num_blocks
    rem = num_tiles % num_blocks
    if num_blocks > num_tiles:
        raise ValueError(f'num_blocks ({num_blocks}) exceeds num_tiles ({num_tiles}).')
    if num_tiles != 1 and tpc < 2:
        raise ValueError(
            f'tiles_per_core ({tpc}) < 2 trips an auto-schedule defect (PV output corruption, '
            'Lse unaffected; DT-verified 2026-10-26). Use fewer blocks (pick_num_blocks '
            'already caps at num_tiles // 2).'
        )
    # Boundary premise of the num_tiles == 1 exemption above: the defect was
    # observed on multi-tile grids where some core owns exactly one of several
    # tiles. The single-tile grid itself (b=1, s=1, kv_group=1, replicate_h=1
    # -> num_tiles == num_blocks == tpc == 1) is verified clean on
    # Ascend950DT hardware (L2 regression param b=1,s=1,skv=64,h=16,hkv=1).
    serial_len = tpc + (1 if rem else 0)
    return num_index_blocks, num_blocks, tpc, rem, serial_len


def _decompose_tile(t, replicate_h, kv_group, seq_len, head_kv, heads_per_block):
    """Map the flat persistent-tile index onto its coordinate decomposition."""
    h_blk = t % replicate_h
    tg = t // replicate_h
    g_i = tg % kv_group
    tb = tg // kv_group
    s_i = tb % seq_len
    b_i = tb // seq_len
    head_base = g_i * head_kv + h_blk * heads_per_block
    head_end = head_base + heads_per_block
    return g_i, s_i, b_i, head_base, head_end


def _tile_index(bx, tpc, rem, local_t):
    """Tail-grid tile index of one serial iteration; remainder cores run one extra tile."""
    return bx * tpc + T.if_then_else(bx < rem, bx, rem) + local_t


def _row_start(b_i, s_i, seq_len, heads, head_base):
    """Flat GM row of the first head of this tile."""
    return (b_i * seq_len + s_i) * heads + head_base


def _make_pack_ptr(p_nz_ub, rows, block_i):
    """NZ-order strided-store pointer for the P-tile packing (object only)."""
    return S.make_ubuf_ptr(T.access_ptr(p_nz_ub[0, 0], 'w', rows + 1, block_i), 'bfloat16')


def _lse_row_pattern(rows: int) -> str:
    """Mask pattern name of the exact-size lse staging store (object only)."""
    return f'PAT_VL{rows}'


def _alloc_sparse_mla_l1(dtype, heads_per_block, block_i) -> _SparseMlaL1Tiles:
    """Allocate the L1 staging buffers of one persistent core, in emit order."""
    q_l1 = [T.alloc_l1((heads_per_block, CHUNK_K), dtype) for _ in range(NUM_CHUNKS)]
    qt_l1 = T.alloc_l1((heads_per_block, D_TAIL), dtype)
    kv_l1 = [T.alloc_l1((block_i, CHUNK_K), dtype) for _ in range(NUM_CHUNKS)]
    kvt_l1 = T.alloc_l1((block_i, D_TAIL), dtype)
    # P tile staged in NZ layout for the PV GEMM A-operand.
    p_l1 = T.alloc_l1((heads_per_block, block_i), dtype)
    return _SparseMlaL1Tiles(q_l1=q_l1, qt_l1=qt_l1, kv_l1=kv_l1, kvt_l1=kvt_l1, p_l1=p_l1)


def _alloc_sparse_mla_l0(dtype, accum_dtype, heads_per_block, block_i) -> _SparseMlaL0Tiles:
    """Allocate the explicit L0 operands and L0C accumulators, in emit order."""
    s_a_l0 = T.alloc_l0a((heads_per_block, CHUNK_K), dtype)
    s_b_l0 = T.alloc_l0b((block_i, CHUNK_K), dtype)
    st_a_l0 = T.alloc_l0a((heads_per_block, D_TAIL), dtype)
    st_b_l0 = T.alloc_l0b((block_i, D_TAIL), dtype)
    pv_a_l0 = T.alloc_l0a((heads_per_block, block_i), dtype)
    pv_b_l0 = T.alloc_l0b((CHUNK_K, block_i), dtype)
    s_l0c = T.alloc_l0c((heads_per_block, block_i), accum_dtype)
    o_l0c = [T.alloc_l0c((heads_per_block, CHUNK_K), accum_dtype) for _ in range(NUM_CHUNKS)]
    return _SparseMlaL0Tiles(
        s_a_l0=s_a_l0,
        s_b_l0=s_b_l0,
        st_a_l0=st_a_l0,
        st_b_l0=st_b_l0,
        pv_a_l0=pv_a_l0,
        pv_b_l0=pv_b_l0,
        s_l0c=s_l0c,
        o_l0c=o_l0c,
    )


def _alloc_sparse_mla_ub(dtype, accum_dtype, block_i, rows) -> _SparseMlaUbTiles:
    """Allocate the UB buffers of one persistent core, in emit order."""
    s_ub = T.alloc_shared((rows, block_i), accum_dtype)
    # The +1 first dim is padding: the packed NZ rows are stored with the odd
    # (rows + 1) row stride of the vsstb below, which keeps successive P rows
    # off the same UB bank (an even stride would alias rows onto one bank
    # group and serialize the interleaved store).
    p_nz_ub = T.alloc_shared((rows + 1, block_i), dtype)
    T.annotate_layout({p_nz_ub: make_ascend_compact_nz_layout(p_nz_ub)})
    o_ub = T.alloc_shared((rows, D_V), accum_dtype)
    o_tmp_ub = T.alloc_shared((rows, D_V), accum_dtype)
    idx_ub = T.alloc_shared((block_i,), 'int32')
    lse_ub = T.alloc_shared((LANES,), accum_dtype)
    lse_out_ub = T.alloc_shared((rows,), accum_dtype)
    m_ub = T.alloc_shared((LANES,), accum_dtype)
    m_prev_ub = T.alloc_shared((LANES,), accum_dtype)
    alpha_ub = T.alloc_shared((LANES,), accum_dtype)
    l_ub = T.alloc_shared((LANES,), accum_dtype)
    rs_ub = T.alloc_shared((LANES,), accum_dtype)
    return _SparseMlaUbTiles(
        s_ub=s_ub,
        p_nz_ub=p_nz_ub,
        o_ub=o_ub,
        o_tmp_ub=o_tmp_ub,
        idx_ub=idx_ub,
        lse_ub=lse_ub,
        lse_out_ub=lse_out_ub,
        m_ub=m_ub,
        m_prev_ub=m_prev_ub,
        alpha_ub=alpha_ub,
        l_ub=l_ub,
        rs_ub=rs_ub,
    )


def _annotate_sparse_mla_buffers(l1: _SparseMlaL1Tiles, ub: _SparseMlaUbTiles) -> None:
    """Mark the double-buffered tiles across the Pipelined index-block loop.

    The kv chunks' L1-to-L0 copy consumers are not RAW-tracked across
    Pipelined iterations, so single buffering lets the next iteration's gather
    clobber the current tile before the PV transposing copy reads it.
    """
    T.annotate_buffer_versions(
        {
            l1.kv_l1[0]: 2,
            l1.kv_l1[1]: 2,
            l1.kv_l1[2]: 2,
            l1.kv_l1[3]: 2,
            l1.kvt_l1: 2,
            ub.s_ub: 2,
            ub.p_nz_ub: 2,
            ub.o_tmp_ub: 2,
        }
    )


@tilelang.jit(pass_configs={tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True})
def get_sparse_mla_fwd_kernel(
    batch: int,
    seq_len: int,
    seq_len_kv: int,
    heads: int,
    topk: int,
    *,
    kv_group: int = 1,
    sm_scale: float | None = None,
    num_blocks: int,
    num_stages: int = 1,
):
    """Build (and lazily compile/cache) the sparse MLA forward Ascend kernel.

    ``num_blocks`` must be resolved before this JIT entry (see
    :func:`derive_num_blocks`): tilelang keys its kernel cache on the factory
    arguments, so the default core count must never be read inside the
    factory -- a ``None`` default here would freeze the first-seen count and
    return a stale grid after ``set_num_ai_cores``.
    """
    _check_backend_support()
    sm_scale = _validate_sparse_mla_args(heads, kv_group, topk, sm_scale)
    block_i = BLOCK_I
    dtype, accum_dtype = 'bfloat16', 'float32'
    scale = float(sm_scale)
    head_kv, replicate_h, heads_per_block = _derive_head_block(heads, kv_group)
    num_index_blocks, num_blocks, tpc, rem, serial_len = _derive_persistent_grid(
        batch, seq_len, kv_group, replicate_h, topk, num_blocks
    )
    rows = heads_per_block // 2  # per-AIV rows after the L0C-to-UB M-split

    @T.macro
    def _load_q_tile(gm, l1, b_i, s_i, head_base, head_end):
        T.copy(gm.q[b_i, s_i, head_base:head_end, 0:CHUNK_K], l1.q_l1[0][0:heads_per_block, 0:CHUNK_K])
        T.copy(gm.q[b_i, s_i, head_base:head_end, CHUNK_K:CHUNK_K2], l1.q_l1[1][0:heads_per_block, 0:CHUNK_K])
        T.copy(gm.q[b_i, s_i, head_base:head_end, CHUNK_K2:CHUNK_K3], l1.q_l1[2][0:heads_per_block, 0:CHUNK_K])
        T.copy(gm.q[b_i, s_i, head_base:head_end, CHUNK_K3:D_V], l1.q_l1[3][0:heads_per_block, 0:CHUNK_K])
        T.copy(gm.q[b_i, s_i, head_base:head_end, D_V:D_QK], l1.qt_l1[0:heads_per_block, 0:D_TAIL])

    @T.macro
    def _init_softmax_state(ub):
        with T.SimdVF():
            init_mask = S.pset(32, 'PAT_ALL')
            zero = S.vdup(T.float32(0.0), accum_dtype, init_mask)
            init_m = S.vdup(T.float32(float('-inf')), accum_dtype, init_mask)
            S.vsts(ub.l_ub[0], zero, init_mask, 'NORM_B32')
            S.vsts(ub.m_ub[0], init_m, init_mask, 'NORM_B32')
            S.vsts(ub.rs_ub[0], zero, init_mask, 'NORM_B32')
            for r in T.serial(rows):
                for c in T.serial(0, D_V, LANES):
                    S.vsts(ub.o_ub[r, c], zero, init_mask, 'NORM_B32')

    @T.macro
    def _gather_index_block(gm, l1, ub, b_i, s_i, g_i, i_i):
        idx_lo = i_i * block_i
        idx_hi = idx_lo + block_i
        T.copy(gm.indices[b_i, s_i, g_i, idx_lo:idx_hi], ub.idx_ub[0:block_i])
        # One bi loop gathers the whole 576-wide row: the index scalar read
        # and clamp run once per slot (not once per chunk) and the five chunk
        # copies walk consecutive GM addresses of the same KV row, keeping
        # the HBM/L2 access pattern contiguous.
        for bi in T.serial(block_i):
            row = T.min(T.max(gm.indices[b_i, s_i, g_i, idx_lo + bi], 0), seq_len_kv - 1)
            T.copy(gm.kv[b_i, row, g_i, 0:CHUNK_K], l1.kv_l1[0][bi, 0:CHUNK_K])
            T.copy(gm.kv[b_i, row, g_i, CHUNK_K:CHUNK_K2], l1.kv_l1[1][bi, 0:CHUNK_K])
            T.copy(gm.kv[b_i, row, g_i, CHUNK_K2:CHUNK_K3], l1.kv_l1[2][bi, 0:CHUNK_K])
            T.copy(gm.kv[b_i, row, g_i, CHUNK_K3:D_V], l1.kv_l1[3][bi, 0:CHUNK_K])
            T.copy(gm.kv[b_i, row, g_i, D_V:D_QK], l1.kvt_l1[bi, 0:D_TAIL])

    @T.macro
    def _compute_score_tile(l1, l0, ub):
        T.copy(l1.q_l1[0][0:heads_per_block, 0:CHUNK_K], l0.s_a_l0[0:heads_per_block, 0:CHUNK_K])
        T.copy(l1.kv_l1[0][0:block_i, 0:CHUNK_K], l0.s_b_l0[0:block_i, 0:CHUNK_K])
        T.gemm(l0.s_a_l0, l0.s_b_l0, l0.s_l0c, transpose_B=True, clear_accum=True)
        T.copy(l1.q_l1[1][0:heads_per_block, 0:CHUNK_K], l0.s_a_l0[0:heads_per_block, 0:CHUNK_K])
        T.copy(l1.kv_l1[1][0:block_i, 0:CHUNK_K], l0.s_b_l0[0:block_i, 0:CHUNK_K])
        T.gemm(l0.s_a_l0, l0.s_b_l0, l0.s_l0c, transpose_B=True, clear_accum=False)
        T.copy(l1.q_l1[2][0:heads_per_block, 0:CHUNK_K], l0.s_a_l0[0:heads_per_block, 0:CHUNK_K])
        T.copy(l1.kv_l1[2][0:block_i, 0:CHUNK_K], l0.s_b_l0[0:block_i, 0:CHUNK_K])
        T.gemm(l0.s_a_l0, l0.s_b_l0, l0.s_l0c, transpose_B=True, clear_accum=False)
        T.copy(l1.q_l1[3][0:heads_per_block, 0:CHUNK_K], l0.s_a_l0[0:heads_per_block, 0:CHUNK_K])
        T.copy(l1.kv_l1[3][0:block_i, 0:CHUNK_K], l0.s_b_l0[0:block_i, 0:CHUNK_K])
        T.gemm(l0.s_a_l0, l0.s_b_l0, l0.s_l0c, transpose_B=True, clear_accum=False)
        T.copy(l1.qt_l1[0:heads_per_block, 0:D_TAIL], l0.st_a_l0[0:heads_per_block, 0:D_TAIL])
        T.copy(l1.kvt_l1[0:block_i, 0:D_TAIL], l0.st_b_l0[0:block_i, 0:D_TAIL])
        T.gemm(l0.st_a_l0, l0.st_b_l0, l0.s_l0c, transpose_B=True, clear_accum=False)
        T.dual_copy(l0.s_l0c, ub.s_ub)

    @T.macro
    def _softmax_scale_pack(ub, s_i):
        with T.SimdVF():
            full = S.pset(32, 'PAT_ALL')
            one_pt = S.pset(32, 'PAT_VL1')
            idxv = S.vld(ub.idx_ub[0], 'NORM')
            # A slot is valid iff its index is inside both bounds: not below
            # the first KV row and within the causal prefix capped at the last
            # KV row. Checking only idx <= s_i lets padding slots (e.g. a
            # seq_len_kv filler from query seq_len_kv on) pass as valid and
            # pull the clamp-gathered last KV row into the softmax.
            causal_hi = T.min(s_i, seq_len_kv - 1)
            in_causal = S.vcmps(idxv, causal_hi, full, 'le')
            non_negative = S.vcmps(idxv, 0, full, 'ge')
            valid = S.pand(in_causal, non_negative, full)
            one = S.vdup(T.float32(1.0), accum_dtype, full)
            zero = S.vdup(T.float32(0.0), accum_dtype, full)
            neg_inf = S.vdup(T.float32(float('-inf')), accum_dtype, full)
            S.vsts(ub.m_prev_ub[0], S.vld(ub.m_ub[0], 'NORM'), full, 'NORM_B32')
            for r in T.serial(rows):
                sv = S.vld(ub.s_ub[r, 0], 'NORM')
                # No w/ws mask multiply: scale raw scores directly and sink
                # masked lanes to -inf in the stored tile. That spares the
                # select+mul+mul chain and makes the later vexpdif see
                # exp(-inf - m), which underflows to exact 0, instead of
                # exp(0 - m) overflowing to +inf against an extreme
                # negative running max. A finite floor here would instead
                # clip legitimate extreme scores and poison the softmax.
                sv_scaled = S.vmuls(sv, T.float32(scale), full)
                max_in = S.vsel(sv_scaled, neg_inf, valid)
                S.vsts(ub.s_ub[r, 0], max_in, full, 'NORM_B32')
                S.vsts(ub.m_ub[r], S.vcmax(max_in, full), one_pt, 'ONEPT_B32')
            S.mem_bar('VST_VLD')
            merged = S.vmax(S.vld(ub.m_ub[0], 'NORM'), S.vld(ub.m_prev_ub[0], 'NORM'), full)
            S.vsts(ub.m_ub[0], merged, full, 'NORM_B32')
            S.mem_bar('VST_VLD')
            p16 = S.pset(16, 'PAT_VL64')
            p_ptr = _make_pack_ptr(ub.p_nz_ub, rows, block_i)
            for r in T.serial(rows):
                m_brc = S.vld(ub.m_ub[r], 'BRC_B32')
                # Masked lanes hold -inf in s_ub, so exp(s - m) underflows to
                # exact 0 for a finite m; the select only guards the
                # fully-masked-row -inf-minus-(-inf) NaN from reaching the
                # empty-sum state.
                e = S.vsel(S.vexpdif(S.vld(ub.s_ub[r, 0], 'NORM'), m_brc, full), zero, valid)
                S.vsts(ub.rs_ub[r], S.vcadd(e, full), one_pt, 'ONEPT_B32')
                c0 = S.vcvt(e, dtype, full, part=0)
                d0, _ = S.vdintlv(c0, c0)
                # Stride word packs the row repeat stride (rows + 1, the odd
                # bank-conflict-avoiding row pitch of p_nz_ub) and element
                # stride 1 for the interleaved bf16 NZ store.
                p_ptr = S.vsstb(d0, p_ptr, T.int32(((rows + 1) << 16) | 1), p16, update=True)
            S.mem_bar('VST_VLD')
            # alpha = exp(m_prev - m). While m_prev is still -inf (no valid
            # score in this row yet, l == 0), fast-math exp of the -inf
            # difference yields garbage -- select 1.0 via the exact
            # m_prev != -inf lane test; m never decreases, so an empty
            # previous state rescales by identity either way.
            prev_not_empty = S.vcmps(S.vld(ub.m_prev_ub[0], 'NORM'), T.float32(float('-inf')), full, 'ne')
            alpha_raw = S.vexpdif(S.vld(ub.m_prev_ub[0], 'NORM'), S.vld(ub.m_ub[0], 'NORM'), full)
            alpha_reg = S.vsel(alpha_raw, one, prev_not_empty)
            S.vsts(ub.alpha_ub[0], alpha_reg, full, 'NORM_B32')
            l_updated = S.vadd(
                S.vmul(S.vld(ub.l_ub[0], 'NORM'), alpha_reg, full),
                S.vld(ub.rs_ub[0], 'NORM'),
                full,
            )
            S.vsts(ub.l_ub[0], l_updated, full, 'NORM_B32')

    @T.macro
    def _accumulate_output_tile(ub, l1, l0):
        T.dual_copy(ub.p_nz_ub[0:rows, 0:block_i], l1.p_l1[0:heads_per_block, 0:block_i])
        T.copy(l1.p_l1[0:heads_per_block, 0:block_i], l0.pv_a_l0)
        T.copy(
            l1.kv_l1[0][0:block_i, 0:CHUNK_K],
            l0.pv_b_l0[0:CHUNK_K, 0:block_i],
            transpose=True,
        )
        T.gemm(l0.pv_a_l0, l0.pv_b_l0, l0.o_l0c[0], transpose_B=True, clear_accum=True)
        T.dual_copy(l0.o_l0c[0], ub.o_tmp_ub[0:rows, 0:CHUNK_K])
        T.copy(
            l1.kv_l1[1][0:block_i, 0:CHUNK_K],
            l0.pv_b_l0[0:CHUNK_K, 0:block_i],
            transpose=True,
        )
        T.gemm(l0.pv_a_l0, l0.pv_b_l0, l0.o_l0c[1], transpose_B=True, clear_accum=True)
        T.dual_copy(l0.o_l0c[1], ub.o_tmp_ub[0:rows, CHUNK_K:CHUNK_K2])
        T.copy(
            l1.kv_l1[2][0:block_i, 0:CHUNK_K],
            l0.pv_b_l0[0:CHUNK_K, 0:block_i],
            transpose=True,
        )
        T.gemm(l0.pv_a_l0, l0.pv_b_l0, l0.o_l0c[2], transpose_B=True, clear_accum=True)
        T.dual_copy(l0.o_l0c[2], ub.o_tmp_ub[0:rows, CHUNK_K2:CHUNK_K3])
        T.copy(
            l1.kv_l1[3][0:block_i, 0:CHUNK_K],
            l0.pv_b_l0[0:CHUNK_K, 0:block_i],
            transpose=True,
        )
        T.gemm(l0.pv_a_l0, l0.pv_b_l0, l0.o_l0c[3], transpose_B=True, clear_accum=True)
        T.dual_copy(l0.o_l0c[3], ub.o_tmp_ub[0:rows, CHUNK_K3:D_V])
        with T.SimdVF():
            acc_mask = S.pset(32, 'PAT_ALL')
            for r in T.serial(rows):
                alpha = S.vld(ub.alpha_ub[r], 'BRC_B32')
                for c in T.serial(0, D_V, LANES):
                    prev = S.vld(ub.o_ub[r, c], 'NORM')
                    cur = S.vld(ub.o_tmp_ub[r, c], 'NORM')
                    updated = S.vadd(S.vmul(alpha, prev, acc_mask), cur, acc_mask)
                    S.vsts(ub.o_ub[r, c], updated, acc_mask, 'NORM_B32')

    @T.macro
    def _finalize_tile(ub, gm, b_i, s_i, head_base):
        with T.SimdVF():
            norm_mask = S.pset(32, 'PAT_ALL')
            for r in T.serial(rows):
                denom = S.vld(ub.l_ub[r], 'BRC_B32')
                for c in T.serial(0, D_V, LANES):
                    normalized = S.vdiv(S.vld(ub.o_ub[r, c], 'NORM'), denom, norm_mask)
                    S.vsts(ub.o_ub[r, c], normalized, norm_mask, 'NORM_B32')
            lse_val = S.vadd(
                S.vln(S.vld(ub.l_ub[0], 'NORM'), norm_mask),
                S.vld(ub.m_ub[0], 'NORM'),
                norm_mask,
            )
            S.vsts(ub.lse_ub[0], lse_val, norm_mask, 'NORM_B32')
        with T.SimdVF():
            row_mask = S.pset(32, _lse_row_pattern(rows))
            S.vsts(ub.lse_out_ub[0], S.vld(ub.lse_ub[0], 'NORM'), row_mask, 'NORM_B32', extent=rows)

        # Cast into o_tmp_ub (free once the pipelined PV accumulation is
        # done) instead of narrowing o_ub in place: an unrecognized T.view
        # alias on o_ub lets compiler reordering overwrite fp32 lanes that
        # later chunks have not read yet. Same size, zero extra UB.
        o_cast_ub = T.view(ub.o_tmp_ub, (rows * 2, D_V), dtype=dtype)
        with T.SimdVF():
            cast_full = S.pset(32, 'PAT_ALL')
            for r in T.serial(rows):
                for c in T.serial(0, D_V, LANES):
                    ob = S.vcvt(S.vld(ub.o_ub[r, c], 'NORM'), dtype, cast_full)
                    S.vsts(o_cast_ub[r, c], ob, cast_full, 'PK_B32')
        row_start = _row_start(b_i, s_i, seq_len, heads, head_base)
        T.dual_copy(o_cast_ub[0:rows, 0:D_V], gm.output[slice(row_start, row_start + heads_per_block), 0:D_V])
        T.dual_copy(ub.lse_out_ub, gm.lse[slice(row_start, row_start + heads_per_block)])

    @T.macro
    def _process_tile(bx, local_t, gm, l1, l0, ub):
        t = _tile_index(bx, tpc, rem, local_t)
        with T.If(local_t < T.if_then_else(bx < rem, tpc + 1, tpc)):  # noqa: SIM117
            with T.Then():
                g_i, s_i, b_i, head_base, head_end = _decompose_tile(
                    t, replicate_h, kv_group, seq_len, head_kv, heads_per_block
                )
                _load_q_tile(gm, l1, b_i, s_i, head_base, head_end)
                _init_softmax_state(ub)
                for i_i in T.Pipelined(num_index_blocks, num_stages=num_stages, annotations={'enable_offset': True}):
                    _gather_index_block(gm, l1, ub, b_i, s_i, g_i, i_i)
                    _compute_score_tile(l1, l0, ub)
                    _softmax_scale_pack(ub, s_i)
                    _accumulate_output_tile(ub, l1, l0)
                _finalize_tile(ub, gm, b_i, s_i, head_base)

    @T.prim_func
    def sparse_mla_fwd_kernel(
        q: T.Tensor((batch, seq_len, heads, D_QK), dtype),
        kv: T.Tensor((batch, seq_len_kv, kv_group, D_QK), dtype),
        indices: T.Tensor((batch, seq_len, kv_group, topk), 'int32'),
        output: T.Tensor((batch * seq_len * heads, D_V), dtype),
        lse: T.Tensor((batch * seq_len * heads,), accum_dtype),
    ):
        with T.Kernel(num_blocks) as bx:
            l1 = _alloc_sparse_mla_l1(dtype, heads_per_block, block_i)
            l0 = _alloc_sparse_mla_l0(dtype, accum_dtype, heads_per_block, block_i)
            ub = _alloc_sparse_mla_ub(dtype, accum_dtype, block_i, rows)
            _annotate_sparse_mla_buffers(l1, ub)
            for local_t in T.serial(serial_len):
                _process_tile(bx, local_t, _SparseMlaGm(q, kv, indices, output, lse), l1, l0, ub)

    return sparse_mla_fwd_kernel
