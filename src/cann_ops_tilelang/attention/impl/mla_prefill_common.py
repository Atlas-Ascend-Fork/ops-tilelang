# Copyright (c) 2026 ops-tilelang contributors.
# SPDX-License-Identifier: MIT

"""Shared TileLang operands, D512 math and online softmax for MLA prefill."""

from collections import namedtuple
from dataclasses import dataclass
from functools import partial

import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang.layout import make_ascend_compact_nz_layout, make_ascend_major_k_layout, make_ascend_major_mn_layout

# A neutral maximum for every finite FP32 score. Empty tiles keep a finite
# peak so exp(peak - peak) is defined; their masked probabilities sum to zero.
FP32_LOWEST = -3.4028234663852886e38


# The following records group operands during TileLang macro expansion.
KeyBanks = namedtuple('KeyBanks', 'k0 k1 k2 k3')
ScoreOperands = namedtuple('ScoreOperands', 'ar bq alternate_a alternate_b score')
ScoreTile = namedtuple('ScoreTile', 'ar bq score')
RotaryTiles = namedtuple('RotaryTiles', 'qr kr')
FragmentBuffers = namedtuple('FragmentBuffers', 'values peaks sums')
KeyInputs = namedtuple('KeyInputs', 'kv_gm key_rope_gm')
SoftmaxBuffers = namedtuple('SoftmaxBuffers', 'score_tile_ub mx den alpha pnz p')
ValueOperands = namedtuple('ValueOperands', 'ap bv val')
ValueState = namedtuple('ValueState', 'tmp alpha accum den out')


@dataclass(frozen=True)
class TileBuffers:
    query: T.Buffer
    rotary: RotaryTiles
    keys: KeyBanks
    score: ScoreOperands | ScoreTile
    softmax: SoftmaxBuffers
    value_cube: ValueOperands
    values: ValueState
    probabilities: T.Buffer


def attention_layout(keys, rotary, query, probabilities, cube, value_cube, pnz, tile_rotary):
    k_major = make_ascend_major_k_layout
    buffers = (*keys, rotary.qr, rotary.kr) if tile_rotary else keys
    return {
        **{buf: k_major(buf) for buf in buffers},
        query: k_major(query),
        probabilities: k_major(probabilities),
        value_cube.ap: k_major(value_cube.ap),
        cube.bq: k_major(cube.bq),
        value_cube.bv: make_ascend_major_mn_layout(value_cube.bv),
        pnz: make_ascend_compact_nz_layout(pnz),
    }


@T.macro
def allocate_attention_tiles(block_m, vec_rows, cube_width, reuse_accumulator, tile_rotary, alternate_score):
    k0 = T.alloc_l1((2, 128, 128), 'bfloat16')
    k1 = T.alloc_l1((2, 128, 128), 'bfloat16')
    k2 = T.alloc_l1((2, 128, 128), 'bfloat16')
    k3 = T.alloc_l1((2, 128, 128), 'bfloat16')
    q = T.alloc_l1((4, block_m, 128), 'bfloat16')
    qr = T.alloc_l1((block_m, 64), 'bfloat16')
    kr = T.alloc_l1((128, 64), 'bfloat16')
    p = T.alloc_l1((1, block_m, 128), 'bfloat16')
    a = T.alloc_l0a((block_m, 128), 'bfloat16')
    ar = T.alloc_l0a((block_m, 128), 'bfloat16')
    bq = T.alloc_l0b((cube_width, 128), 'bfloat16')
    bv = T.alloc_l0b((128, cube_width), 'bfloat16')
    sc = T.alloc_l0c((block_m, cube_width), 'float32')
    val = T.alloc_l0c((block_m, cube_width), 'float32')
    score_tile_ub = T.alloc_shared((2, vec_rows, 128), 'float32')
    pnz = T.alloc_shared((vec_rows + 1, 128), 'bfloat16')
    mx = T.alloc_shared((vec_rows,), 'float32')
    den = T.alloc_shared((vec_rows,), 'float32')
    alpha = T.alloc_shared((1, vec_rows), 'float32')
    tmp = T.alloc_shared((vec_rows, 128), 'float32')
    accum = T.alloc_shared((vec_rows, 512), 'float32')
    # Aliased output has twice the BF16 pitch of the FP32 accumulator.
    out = (
        T.view(accum, shape=(vec_rows, 1024), dtype='bfloat16')
        if reuse_accumulator
        else T.alloc_shared((vec_rows, 512), 'bfloat16')
    )
    keys = KeyBanks(k0, k1, k2, k3)
    rotary = RotaryTiles(qr, kr)
    cube = ScoreOperands(ar, bq, a, bv, sc) if alternate_score else ScoreTile(ar, bq, sc)
    value_cube = ValueOperands(a, bv, val)
    T.annotate_layout(attention_layout(keys, rotary, q, p, cube, value_cube, pnz, tile_rotary))
    return TileBuffers(
        q,
        rotary,
        keys,
        cube,
        SoftmaxBuffers(score_tile_ub, mx, den, alpha, pnz, p[0, :, :]),
        value_cube,
        ValueState(tmp, alpha, accum, den, out),
        p,
    )


@T.macro
def reset_online_softmax(buffers, vec_rows):
    with T.SimdVF():
        one = S.pset(32, 'PAT_VL1')
        initial = S.vdup(T.float32(FP32_LOWEST), 'float32', one)
        zero = S.vdup(T.float32(0), 'float32', one)
        for row in T.serial(vec_rows):
            S.vsts(buffers.softmax.mx[row], initial, one, 'ONEPT_B32')
            S.vsts(buffers.softmax.den[row], zero, one, 'ONEPT_B32')
        T.fill(buffers.values.accum, 0.0)


@T.macro
def load_grouped_queries(flat_q, flat_qr, buffers, first_row, valid_rows):
    for chunk in T.serial(4):
        load_slot(flat_q, first_row, chunk * 128, valid_rows, buffers.query, chunk, 128, 128)
    load_rows(flat_qr, first_row, 0, valid_rows, buffers.rotary.qr, 128, 64)


@T.macro
def store_grouped_output(out, flat_out, first_row, valid_rows, sid):
    live = T.min(64, valid_rows - sid * 64)
    if live > 0:
        T.copy(out[:live, :512], flat_out[tile_slice(first_row + sid * 64, live), :])


def bind_softmax(compute, buffers, query_base, query_end, sid, valid_end, position=()):
    return partial(
        compute,
        query_base=query_base,
        query_end=query_end,
        sid=sid,
        state=buffers.softmax,
        valid_end=valid_end,
        position=position,
    )


@T.macro
def store_merged_bf16(acc, out):
    with T.SimdVF():
        full = S.pset(32, 'PAT_ALL')
        pm = S.pset(16, 'PAT_VL128')
        for h in T.serial(32):
            for col in T.serial(4):
                even, odd = S.vld2(acc[h, col * 128], 'DINTLV_B32')
                lo = S.vcvt(even, 'bfloat16', full, round='ROUND_R', sat=True, part=0)
                hi = S.vcvt(odd, 'bfloat16', full, round='ROUND_R', sat=True, part=1)
                bits = S.vor(T.reinterpret(lo, 'uint16x128'), T.reinterpret(hi, 'uint16x128'), pm)
                S.vsts(out[h, col * 128], T.reinterpret(bits, 'bfloat16x128'), pm, 'NORM_B16')


@T.macro
def stream_staged_tiles(first_tile, count, score_tile, softmax_tile, update_tile):
    for step in T.serial(count):
        tile = first_tile + step
        score_tile(tile, 0)
        if step == 0:
            softmax_tile(tile, 0, first=True)
        else:
            softmax_tile(tile, 0, first=False)
        update_tile(0, first=step == 0, last=False)


@T.macro
def finish_causal_edge(update_tile, probabilities, count, query_end):
    # All later keys in the causal edge tile have zero probability.
    # Cube consumes the visible prefix rounded up to 16 BF16 elements.
    tail_width = (query_end % 128 // 16 + 1) * 16
    finish = partial(update_tile, p=probabilities[0, :, :tail_width], width=tail_width, last=True)
    if count == 1:
        finish((count - 1) % 2, first=True)
    else:
        finish((count - 1) % 2, first=False)


@T.macro
def segment_bounds(plan_gm, global_token, search_steps, segments, tokens):
    if segments == 1:
        origin = 0
        valid_end = tokens
    else:
        sequence = T.alloc_var(T.int32, init=0)
        for bit in T.unroll(search_steps):
            probe = T.min(sequence + (1 << (search_steps - bit - 1)), segments - 1)
            if plan_gm[probe] <= global_token:
                sequence = probe
        origin = plan_gm[sequence]
        valid_end = plan_gm[sequence + 1] - origin
    return origin, valid_end


def scaled_score(state, slot, row, column, scale, full):
    return S.vmuls(S.vld(state.score_tile_ub[slot, row, column], 'NORM'), T.float32(scale), full)


@T.macro
def pack_bf16_lanes(even, odd, full, pm, rounding):
    c0 = S.vcvt(even, 'bfloat16', full, round=rounding, sat=True, part=0)
    c1 = S.vcvt(odd, 'bfloat16', full, round=rounding, sat=True, part=1)
    bits = S.vor(T.reinterpret(c0, 'uint16x128'), T.reinterpret(c1, 'uint16x128'), pm)
    return bits


@T.macro
def past_query(token, pos0, pos1, full):
    hi = S.vdup(T.int32(token), 'int32', full)
    bad0 = S.vcmp(pos0, hi, full, 'gt')
    bad1 = S.vcmp(pos1, hi, full, 'gt')
    return bad0, bad1


@T.macro
def masked_lanes(token, valid_end, pos0, pos1, full):
    lo = S.vdup(T.int32(0), 'int32', full)
    hi = S.vdup(T.int32(token), 'int32', full)
    pad = S.vcmps(hi, valid_end, full, 'ge')
    bad0 = S.por(pad, S.por(S.vcmp(pos0, lo, full, 'lt'), S.vcmp(pos0, hi, full, 'gt'), full), full)
    bad1 = S.por(pad, S.por(S.vcmp(pos1, lo, full, 'lt'), S.vcmp(pos1, hi, full, 'gt'), full), full)
    return bad0, bad1


@T.macro
def softmax_coordinates(t, full):
    zero = S.vdup(T.float32(0), 'float32', full)
    floor = S.vdup(T.float32(FP32_LOWEST), 'float32', full)
    pos0 = S.vci(T.int32(t * 128), 'int32')
    pos1 = S.vci(T.int32(t * 128 + 64), 'int32')
    return zero, floor, pos0, pos1


def make_value_update(vec_rows, slots, store_final, staged_rows=False):
    @T.macro
    def update_row(slot, col, offset, values, row, first, last, full, pm):
        v0 = S.vld(values.tmp[row, offset], 'NORM')
        v1 = S.vld(values.tmp[row, offset + 64], 'NORM')
        if staged_rows:
            if first:
                S.vsts(values.accum[row, col], v0, full, 'NORM_B32')
                S.vsts(values.accum[row, col + 64], v1, full, 'NORM_B32')
            else:
                factor = S.vld(values.alpha[0, row], 'BRC_B32')
                left = S.vadd(S.vmul(S.vld(values.accum[row, col], 'NORM'), factor, full), v0, full)
                right = S.vadd(S.vmul(S.vld(values.accum[row, col + 64], 'NORM'), factor, full), v1, full)
                S.vsts(values.accum[row, col], left, full, 'NORM_B32')
                S.vsts(values.accum[row, col + 64], right, full, 'NORM_B32')
        else:
            if not first:
                factor = S.vld(values.alpha[slot % slots, row], 'BRC_B32')
                v0 = S.vadd(S.vmul(S.vld(values.accum[row, col], 'NORM'), factor, full), v0, full)
                v1 = S.vadd(S.vmul(S.vld(values.accum[row, col + 64], 'NORM'), factor, full), v1, full)
            if last:
                store_final(v0, v1, values, row, col, full, pm)
            else:
                S.vsts(values.accum[row, col], v0, full, 'NORM_B32')
                S.vsts(values.accum[row, col + 64], v1, full, 'NORM_B32')

    @T.macro
    def update(slot, col, offset, values, first, last):
        with T.SimdVF():
            full = S.pset(32, 'PAT_ALL')
            pm = S.pset(16, 'PAT_VL128')
            for row in T.serial(vec_rows):
                update_row(slot, col, offset, values, row, first, last, full, pm)

    return update


@T.macro
def store_checkpoint_result(h, sid, records_gm, fragments_gm, buffers, output_gm, cast_output):
    if records_gm[h, 0] >= 0 and records_gm[h, 2] == sid:
        dest = records_gm[h, 0] + 1
        T.copy(buffers.values.accum, fragments_gm.values[dest, :, :])
        T.copy(buffers.softmax.mx, fragments_gm.peaks[dest, :])
        T.copy(buffers.softmax.den, fragments_gm.sums[dest, :])
    else:
        cast_output(buffers.values.accum, buffers.values.out)
        T.copy(buffers.values.out[:, :512], output_gm[h, block_slice(sid, 64), :])


def bind_score(compute, buffers, inputs, origin, valid_end=None):
    bound = partial(
        compute,
        origin=origin,
        inputs=inputs,
        rotary=buffers.rotary,
        keys=buffers.keys,
        q=buffers.query,
        cube=buffers.score,
        score_tile_ub=buffers.softmax.score_tile_ub,
    )
    return bound if valid_end is None else partial(bound, valid_end=valid_end)


def bind_values(compute, buffers, transposed):
    bound = partial(
        compute, keys=buffers.keys, p=buffers.softmax.p, value_cube=buffers.value_cube, values=buffers.values
    )
    return partial(bound, bq=buffers.score.bq) if transposed else bound


@T.macro
def stream_query_tiles(first_tile, count, score_tile, softmax_tile, update_tile):
    """Overlap each score with the preceding PV using alternating score slots."""
    score_tile(first_tile, 0)
    softmax_tile(first_tile, 0, first=True)
    for tile in T.serial(1, count):
        slot = tile % 2
        prev = (tile - 1) % 2
        score_tile(first_tile + tile, slot)
        if tile == 1:
            update_tile(prev, first=True, last=False)
        else:
            update_tile(prev, first=False, last=False)
        softmax_tile(first_tile + tile, slot, first=False)
    if count == 1:
        update_tile(0, first=True, last=True)
    else:
        update_tile((count - 1) % 2, first=False, last=True)


@T.macro
def finish_full_pv(update_tile, count):
    if count == 1:
        update_tile((count - 1) % 2, first=True, last=True)
    else:
        update_tile((count - 1) % 2, first=False, last=True)


@T.macro
def stream_partial_tiles(first_tile, count, score_tile, softmax_tile, update_tile, checkpoint=None):
    """Retire the first PV separately, then optionally save state at each KV cut."""
    score_tile(first_tile, 0)
    softmax_tile(first_tile, 0, first=True)
    if count > 1:
        score_tile(first_tile + 1, 1)
        update_tile(0, first=True, last=False)
        if checkpoint is not None:
            checkpoint(1)
        softmax_tile(first_tile + 1, 1, first=False)
    for tile in T.serial(2, T.max(count, 2)):
        slot = tile % 2
        prev = (tile - 1) % 2
        score_tile(first_tile + tile, slot)
        update_tile(prev, first=False, last=False)
        if checkpoint is not None:
            checkpoint(tile)
        softmax_tile(first_tile + tile, slot, first=False)


def tile_slice(start, extent):
    """Keep the transfer extent visible to TileLang when constructing a buffer region."""
    return slice(start, start + extent)


def block_slice(index, width):
    """Select one fixed-width block without introducing device-side scalar bindings."""
    return slice(index * width, (index + 1) * width)


@T.macro
def load_rows(source, offset, column, valid, dest, height, width):
    # Keep the original packed GM stride. Initialize only the unused L1 rows
    # before the fixed-size Cube tile consumes them.
    if valid < height:
        T.fill(dest[valid:height, :width], 0)
    T.copy(source[tile_slice(offset, valid), tile_slice(column, width)], dest[:valid, :width])


@T.macro
def load_slot(source, offset, column, valid, dest, slot, height, width):
    if valid < height:
        T.fill(dest[slot, valid:height, :width], 0)
    T.copy(source[tile_slice(offset, valid), tile_slice(column, width)], dest[slot, :valid, :width])


@T.macro
def score_content(q, keys, slot, cube):
    T.copy(q[0, :, :], cube.ar)
    T.copy(keys.k0[slot, :, :], cube.bq)
    T.copy(q[1, :, :], cube.alternate_a)
    # The second L0B slot is also used by the following PV. Form K.T
    # explicitly in that MN-major slot before multiplying without a transpose.
    T.copy(keys.k1[slot, :, :], cube.alternate_b, transpose=True)
    T.gemm(cube.ar, cube.bq, cube.score, transpose_B=True, clear_accum=True, unit_flag_ctrl=2)
    T.copy(q[2, :, :], cube.ar)
    T.copy(keys.k2[slot, :, :], cube.bq)
    T.gemm(cube.alternate_a, cube.alternate_b, cube.score, clear_accum=False, unit_flag_ctrl=2)
    T.copy(q[3, :, :], cube.alternate_a)
    T.copy(keys.k3[slot, :, :], cube.alternate_b, transpose=True)
    T.gemm(cube.ar, cube.bq, cube.score, transpose_B=True, clear_accum=False, unit_flag_ctrl=2)


@T.macro
def finish_score(rotary, slot, cube, score_tile_ub):
    T.copy(rotary.qr, cube.ar[:, :64])
    T.copy(rotary.kr, cube.bq[:, :64])
    T.gemm(cube.alternate_a, cube.alternate_b, cube.score, clear_accum=False, unit_flag_ctrl=2)
    T.gemm(cube.ar[:, :64], cube.bq[:, :64], cube.score, transpose_B=True, clear_accum=False, unit_flag_ctrl=3)
    T.dual_copy(cube.score, score_tile_ub[slot, :, :], unit_flag_ctrl=3)


@T.macro
def compute_d512_scores(t, slot, origin, inputs, rotary, keys, q, cube, score_tile_ub):
    base = origin + t * 128
    T.copy(inputs.kv_gm[tile_slice(base, 128), :128], keys.k0[slot, :, :])
    T.copy(inputs.kv_gm[tile_slice(base, 128), 128:256], keys.k1[slot, :, :])
    T.copy(inputs.kv_gm[tile_slice(base, 128), 256:384], keys.k2[slot, :, :])
    T.copy(inputs.kv_gm[tile_slice(base, 128), 384:512], keys.k3[slot, :, :])
    score_content(q, keys, slot, cube)
    T.copy(inputs.key_rope_gm[tile_slice(base, 128), :], rotary.kr)
    finish_score(rotary, slot, cube, score_tile_ub)


def make_d512_pv_accumulator(update):
    """Bind the PV pipeline to the schedule's accumulation and rounding macro."""

    @T.macro
    def accumulate_pv_tile(slot, keys, p, value_cube, bq, values, first, last, width=128):
        T.copy(p, value_cube.ap[:, :width])
        T.copy(keys.k0[slot, :width, :], value_cube.bv[:width, :])
        T.copy(keys.k1[slot, :width, :], bq[:, :width], transpose=True)
        T.gemm(value_cube.ap[:, :width], value_cube.bv[:width, :], value_cube.val, clear_accum=True, unit_flag_ctrl=3)
        T.dual_copy(value_cube.val, values.tmp, unit_flag_ctrl=3)
        update(slot, 0, 0, values, first, last)
        T.copy(keys.k2[slot, :width, :], value_cube.bv[:width, :])
        T.gemm(
            value_cube.ap[:, :width],
            bq[:, :width],
            value_cube.val,
            transpose_B=True,
            clear_accum=True,
            unit_flag_ctrl=3,
        )
        T.dual_copy(value_cube.val, values.tmp, unit_flag_ctrl=3)
        update(slot, 128, 0, values, first, last)
        T.copy(keys.k3[slot, :width, :], bq[:, :width], transpose=True)
        T.gemm(value_cube.ap[:, :width], value_cube.bv[:width, :], value_cube.val, clear_accum=True, unit_flag_ctrl=3)
        T.dual_copy(value_cube.val, values.tmp, unit_flag_ctrl=3)
        update(slot, 256, 0, values, first, last)
        T.gemm(
            value_cube.ap[:, :width],
            bq[:, :width],
            value_cube.val,
            transpose_B=True,
            clear_accum=True,
            unit_flag_ctrl=3,
        )
        T.dual_copy(value_cube.val, values.tmp, unit_flag_ctrl=3)
        update(slot, 384, 0, values, first, last)

    return accumulate_pv_tile


def make_row_softmax(vec_rows, slots, scale, prob_conversion, query_position):
    """Share row-wise softmax while letting each schedule supply its causal token index."""
    prob_stride = vec_rows + 1

    @T.macro
    def soft(t, slot, query_base, sid, state, valid_end, first, visible, position):
        with T.SimdVF():
            full = S.pset(32, 'PAT_ALL')
            one = S.pset(32, 'PAT_VL1')
            pm = S.pset(16, 'PAT_VL128')
            ptr = S.make_ubuf_ptr(T.access_ptr(state.pnz[0, 0], 'w', prob_stride, 128), 'bfloat16')
            zero, floor, pos0, pos1 = softmax_coordinates(t, full)
            for row in T.serial(vec_rows):
                if visible:
                    x = scaled_score(state, slot, row, 0, scale, full)
                    y = scaled_score(state, slot, row, 64, scale, full)
                else:
                    token = query_position(query_base, sid, row, position)
                    bad0, bad1 = masked_lanes(token, valid_end, pos0, pos1, full)
                    x = S.vsel(floor, scaled_score(state, slot, row, 0, scale, full), bad0)
                    y = S.vsel(floor, scaled_score(state, slot, row, 64, scale, full), bad1)
                local_max = S.vdupv(S.vcmax(S.vmax(x, y, full), full))
                old = S.vld(state.mx[row], 'BRC_B32')
                row_max = local_max if first else S.vmax(old, local_max, full)
                factor = S.vexpdif(old, row_max, full)
                if visible:
                    p0 = S.vexpdif(x, row_max, full)
                    p1 = S.vexpdif(y, row_max, full)
                else:
                    p0 = S.vsel(zero, S.vexpdif(x, row_max, full), bad0)
                    p1 = S.vsel(zero, S.vexpdif(y, row_max, full), bad1)
                # FIA's BF16 softmax loads alternating lanes (DINTLV_B32) before its sum.
                even, odd = S.vdintlv(p0, p1)
                part = S.vcadd(S.vadd(even, odd, full), full)
                carry = S.vmul(S.vld(state.den[row], 'BRC_B32'), factor, full)
                S.vsts(state.den[row], part if first else S.vadd(carry, part, one), one, 'ONEPT_B32')
                S.vsts(state.mx[row], row_max, one, 'ONEPT_B32')
                S.vsts(state.alpha[slot % slots, row], factor, one, 'ONEPT_B32')
                bits = pack_bf16_lanes(even, odd, full, pm, prob_conversion)
                ptr = S.vsstb(
                    T.reinterpret(bits, 'bfloat16x128'), ptr, T.int32((prob_stride << 16) | 1), pm, update=True
                )
        T.dual_copy(state.pnz[:vec_rows, :], state.p)

    @T.macro
    def apply_tile_softmax(t, slot, query_base, query_end, sid, state, valid_end, first, position=()):
        if (t + 1) * 128 <= query_base + 1 and query_end < valid_end:
            soft(t, slot, query_base, sid, state, valid_end, first, True, position)
        else:
            soft(t, slot, query_base, sid, state, valid_end, first, False, position)

    return apply_tile_softmax


def make_segment_softmax(heads, vec_rows, slots, scale, prob_conversion, grouped=False):
    """Build the causal softmax for a vector lane group of packed query heads."""
    group = vec_rows // heads

    def query_position(base, sid, row, position):
        return base + sid * group + row // heads if grouped else base + sid

    return make_row_softmax(vec_rows, slots, scale, prob_conversion, query_position)


def make_checkpoint_update(vec_rows, slots, div_precision):
    """Rescale partial values as each KV tile advances the online softmax."""

    @T.macro
    def store_final(v0, v1, values, row, col, full, pm):
        floor = S.vdup(T.float32(1e-30), 'float32', full)
        divisor = S.vmax(floor, S.vld(values.den[row], 'BRC_B32'), full)
        S.vsts(values.accum[row, col], S.vdiv(v0, divisor, full, precision=div_precision), full, 'NORM_B32')
        S.vsts(
            values.accum[row, col + 64],
            S.vdiv(v1, divisor, full, precision=div_precision),
            full,
            'NORM_B32',
        )

    update = make_value_update(vec_rows, slots, store_final)

    return update


def make_checkpoint_cast(vec_rows, conversion):
    """Convert the normalized accumulator once before writing the final BF16 output."""

    @T.macro
    def cast_output(accum, out):
        with T.SimdVF():
            full = S.pset(32, 'PAT_ALL')
            active = S.pset(16, 'PAT_VL128')
            for row in T.serial(vec_rows):
                for col in T.serial(4):
                    even, odd = S.vld2(accum[row, col * 128], 'DINTLV_B32')
                    lo = S.vcvt(even, 'bfloat16', full, round=conversion, sat=True, part=0)
                    hi = S.vcvt(odd, 'bfloat16', full, round=conversion, sat=True, part=1)
                    bits = S.vor(T.reinterpret(lo, 'uint16x128'), T.reinterpret(hi, 'uint16x128'), active)
                    S.vsts(out[row, col * 128], T.reinterpret(bits, 'bfloat16x128'), active, 'NORM_B16')

    return cast_output


def make_grouped_row_stages(heads, vec_rows):
    softmax = make_segment_softmax(heads, vec_rows, slots=1, scale=192**-0.5, prob_conversion='ROUND_A', grouped=True)
    update = make_checkpoint_update(vec_rows, slots=1, div_precision='ftz_true')
    return softmax, make_d512_pv_accumulator(update), make_checkpoint_cast(vec_rows, 'ROUND_A')
