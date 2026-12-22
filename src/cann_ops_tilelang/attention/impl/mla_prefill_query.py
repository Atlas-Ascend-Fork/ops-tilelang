# Copyright (c) 2026 ops-tilelang contributors.
# SPDX-License-Identifier: MIT

"""Compute attention for M64 and M128 query tiles."""

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

from .mla_prefill_common import (
    FragmentBuffers,
    KeyInputs,
    allocate_attention_tiles,
    bind_score,
    bind_softmax,
    bind_values,
    block_slice,
    finish_score,
    load_rows,
    load_slot,
    make_checkpoint_cast,
    make_d512_pv_accumulator,
    make_row_softmax,
    make_value_update,
    masked_lanes,
    pack_bf16_lanes,
    past_query,
    reset_online_softmax,
    scaled_score,
    score_content,
    segment_bounds,
    softmax_coordinates,
    stream_query_tiles,
    stream_staged_tiles,
    tile_slice,
)


@tilelang.jit(out_idx=[])
def get_mla_prefill_query_m64_kernel(cores, split_output, staged_rows=False, native_tnd=False):
    if native_tnd and (staged_rows or split_output):
        raise ValueError('Native TND inputs require direct M64 output without staging')
    block_m, vec_rows = 64, 32
    cube_width = 64 if staged_rows else 128
    slots = 1
    scale = 192**-0.5
    div_precision, conversion, prob_conversion = 'ftz_true', 'ROUND_A', 'ROUND_A'
    rows = T.dynamic('rows')
    tokens = T.dynamic('tokens')
    heads = T.dynamic('heads')
    q_shape = (tokens, heads, 512) if native_tnd else (rows, 512)
    rope_shape = (tokens, heads, 64) if native_tnd else (rows, 64)
    jobs = T.dynamic('jobs')
    parts = T.dynamic('parts')

    @T.macro
    def compute_tile_scores(tile, slot, origin, valid_end, inputs, rotary, keys, q, cube, score_tile_ub):
        offset = origin + tile * 128
        valid = 128 if staged_rows else T.min(128, valid_end - tile * 128)
        load_slot(inputs.kv_gm, offset, 0, valid, keys.k0, slot, 128, 128)
        load_slot(inputs.kv_gm, offset, 128, valid, keys.k1, slot, 128, 128)
        load_slot(inputs.kv_gm, offset, 256, valid, keys.k2, slot, 128, 128)
        load_slot(inputs.kv_gm, offset, 384, valid, keys.k3, slot, 128, 128)
        load_rows(inputs.key_rope_gm, offset, 0, valid, rotary.kr, 128, 64)
        for half in T.unroll(128 // cube_width):
            start = half * cube_width
            T.copy(q[0, :, :], cube.ar)
            T.copy(keys.k0[slot, tile_slice(start, cube_width), :], cube.bq)
            T.gemm(cube.ar, cube.bq, cube.score, transpose_B=True, clear_accum=True)
            T.copy(q[1, :, :], cube.ar)
            T.copy(keys.k1[slot, tile_slice(start, cube_width), :], cube.bq)
            T.gemm(cube.ar, cube.bq, cube.score, transpose_B=True, clear_accum=False)
            T.copy(q[2, :, :], cube.ar)
            T.copy(keys.k2[slot, tile_slice(start, cube_width), :], cube.bq)
            T.gemm(cube.ar, cube.bq, cube.score, transpose_B=True, clear_accum=False)
            T.copy(q[3, :, :], cube.ar)
            T.copy(keys.k3[slot, tile_slice(start, cube_width), :], cube.bq)
            T.gemm(cube.ar, cube.bq, cube.score, transpose_B=True, clear_accum=False)
            T.copy(rotary.qr, cube.ar[:, :64])
            T.copy(rotary.kr[tile_slice(start, cube_width), :], cube.bq[:, :64])
            T.gemm(cube.ar[:, :64], cube.bq[:, :64], cube.score, transpose_B=True, clear_accum=False)
            T.dual_copy(cube.score, score_tile_ub[slot, :, tile_slice(start, cube_width)])

    def query_position(base, sid, row, position):
        return base + (((position[0] + sid * vec_rows + row) * position[1]) >> 16)

    apply_tile_softmax = make_row_softmax(vec_rows, slots, scale, prob_conversion, query_position)

    @T.macro
    def store_final(v0, v1, values, row, col, full, pm):
        floor = S.vdup(T.float32(1e-30), 'float32', full)
        divisor = S.vmax(floor, S.vld(values.den[row], 'BRC_B32'), full)
        left = S.vdiv(v0, divisor, full, precision=div_precision)
        right = S.vdiv(v1, divisor, full, precision=div_precision)
        if split_output:
            S.vsts(values.accum[row, col], left, full, 'NORM_B32')
            S.vsts(values.accum[row, col + 64], right, full, 'NORM_B32')
        else:
            even, odd = S.vdintlv(left, right)
            bits = pack_bf16_lanes(even, odd, full, pm, conversion)
            S.vsts(values.out[row, col], T.reinterpret(bits, 'bfloat16x128'), pm, 'NORM_B16')

    update = make_value_update(vec_rows, slots, store_final, staged_rows)

    @T.macro
    def normalize_rows(accum, den):
        with T.SimdVF():
            full = S.pset(32, 'PAT_ALL')
            for row in T.serial(vec_rows):
                floor = S.vdup(T.float32(1e-30), 'float32', full)
                divisor = S.vmax(floor, S.vld(den[row], 'BRC_B32'), full)
                for col in T.serial(8):
                    value = S.vdiv(S.vld(accum[row, col * 64], 'NORM'), divisor, full, precision=div_precision)
                    S.vsts(accum[row, col * 64], value, full, 'NORM_B32')

    @T.macro
    def pv_part(slot, col, key, value_cube, values, first, last):
        for half in T.unroll(128 // cube_width):
            start = half * cube_width
            T.copy(key[slot, :, tile_slice(start, cube_width)], value_cube.bv)
            T.gemm(value_cube.ap, value_cube.bv, value_cube.val, clear_accum=True)
            T.dual_copy(value_cube.val, values.tmp[:, tile_slice(start, cube_width)])
        update(slot, col, 0, values, first, last)

    @T.macro
    def accumulate_pv_tile(slot, keys, p, value_cube, values, first, last):
        T.copy(p, value_cube.ap)
        pv_part(slot, 0, keys.k0, value_cube, values, first, last)
        pv_part(slot, 128, keys.k1, value_cube, values, first, last)
        pv_part(slot, 256, keys.k2, value_cube, values, first, last)
        pv_part(slot, 384, keys.k3, value_cube, values, first, last)

    cast_output = make_checkpoint_cast(vec_rows, conversion)

    @T.macro
    def store_query_tile(buffers, fragments, output_gm, dest, sid, live, offset):
        if split_output:
            if staged_rows or dest >= 0:
                T.copy(buffers.values.accum, fragments.values[dest, block_slice(sid, vec_rows), :])
                T.copy(buffers.softmax.mx, fragments.peaks[dest, block_slice(sid, vec_rows)])
                T.copy(buffers.softmax.den, fragments.sums[dest, block_slice(sid, vec_rows)])
            elif live > 0:
                cast_output(buffers.values.accum, buffers.values.out)
                T.copy(buffers.values.out[:live, :], output_gm[tile_slice(offset + sid * vec_rows, live), :])
        elif live > 0:
            T.copy(buffers.values.out[:live, :], output_gm[tile_slice(offset + sid * vec_rows, live), :])

    @T.macro
    def compute_query_partition(first_tile, count, score_tile, softmax_tile, update_tile, buffers):
        if staged_rows:
            # Finish each KV tile before reusing either half of the square L0C result.
            stream_staged_tiles(first_tile, count, score_tile, softmax_tile, update_tile)
            normalize_rows(buffers.values.accum, buffers.softmax.den)
            if not split_output:
                cast_output(buffers.values.accum, buffers.values.out)
        else:
            stream_query_tiles(first_tile, count, score_tile, softmax_tile, update_tile)

    @T.macro
    def attention(
        public_q, kv_gm, public_rope, key_rope_gm, plan_gm, public_out, multiplier, partial_gm, peaks_gm, sums_gm
    ):
        with T.MixedKernel(cores) as (worker, sid):
            # The plan addresses contiguous TND rows. Keep the caller's three tensors intact at launch.
            query_gm = T.view(public_q, shape=(tokens * heads, 512)) if native_tnd else public_q
            query_rope_gm = T.view(public_rope, shape=(tokens * heads, 64)) if native_tnd else public_rope
            output_gm = T.view(public_out, shape=(tokens * heads, 512)) if native_tnd else public_out
            buffers = allocate_attention_tiles(
                block_m, vec_rows, cube_width, reuse_accumulator=False, tile_rotary=True, alternate_score=False
            )
            key_inputs = KeyInputs(kv_gm, key_rope_gm)
            for job_i in T.serial(T.ceildiv(jobs - worker, cores)):
                job = worker + job_i * cores
                address = plan_gm[job, 0]
                query_base = plan_gm[job, 1]
                phase = plan_gm[job, 2]
                count_rows = 64 if staged_rows else plan_gm[job, 3]
                origin = plan_gm[job, 4]
                valid_end = plan_gm[job, 5]
                first_tile = plan_gm[job, 6]
                stop = plan_gm[job, 7]
                dest = plan_gm[job, 8]
                query_end = query_base + (((phase + count_rows - 1) * multiplier) >> 16)
                for chunk in T.serial(4):
                    load_slot(query_gm, address, chunk * 128, count_rows, buffers.query, chunk, 64, 128)
                load_rows(query_rope_gm, address, 0, count_rows, buffers.rotary.qr, 64, 64)
                reset_online_softmax(buffers, vec_rows)
                count = stop - first_tile
                score_tile = bind_score(compute_tile_scores, buffers, key_inputs, origin, valid_end)
                softmax_tile = bind_softmax(
                    apply_tile_softmax, buffers, query_base, query_end, sid, valid_end, (phase, multiplier)
                )
                update_tile = bind_values(accumulate_pv_tile, buffers, transposed=False)
                compute_query_partition(first_tile, count, score_tile, softmax_tile, update_tile, buffers)
                live = T.min(vec_rows, count_rows - sid * vec_rows)
                fragments = FragmentBuffers(partial_gm, peaks_gm, sums_gm)
                store_query_tile(buffers, fragments, output_gm, dest, sid, live, address)

    if split_output:

        @T.prim_func
        def mla_prefill_kernel(
            query_gm: T.Buffer(q_shape, 'bfloat16'),
            kv_gm: T.Buffer((tokens, 512), 'bfloat16'),
            query_rope_gm: T.Buffer(rope_shape, 'bfloat16'),
            key_rope_gm: T.Buffer((tokens, 64), 'bfloat16'),
            plan_gm: T.Buffer((jobs, 9), 'int32'),
            output_gm: T.Buffer(q_shape, 'bfloat16'),
            multiplier: T.int32,
            partial_gm: T.Buffer((parts, 64, 512), 'float32'),
            peaks_gm: T.Buffer((parts, 64), 'float32'),
            sums_gm: T.Buffer((parts, 64), 'float32'),
        ):
            attention(
                query_gm,
                kv_gm,
                query_rope_gm,
                key_rope_gm,
                plan_gm,
                output_gm,
                multiplier,
                partial_gm,
                peaks_gm,
                sums_gm,
            )
    else:

        @T.prim_func
        def mla_prefill_kernel(
            query_gm: T.Buffer(q_shape, 'bfloat16'),
            kv_gm: T.Buffer((tokens, 512), 'bfloat16'),
            query_rope_gm: T.Buffer(rope_shape, 'bfloat16'),
            key_rope_gm: T.Buffer((tokens, 64), 'bfloat16'),
            plan_gm: T.Buffer((jobs, 9), 'int32'),
            output_gm: T.Buffer(q_shape, 'bfloat16'),
            multiplier: T.int32,
        ):
            attention(
                query_gm,
                kv_gm,
                query_rope_gm,
                key_rope_gm,
                plan_gm,
                output_gm,
                multiplier,
                output_gm,
                output_gm,
                output_gm,
            )

    schedule = 'staged_' if staged_rows else ''
    name = f'mla_prefill_kernel_{schedule}m64_{"ordered" if split_output else "dense"}'
    if native_tnd:
        name += '_tnd'
    return mla_prefill_kernel.with_attr('global_symbol', f'{name}_{cores}')


@tilelang.jit(out_idx=[])
def get_mla_prefill_query_m128_kernel(cores, mask_mode='row', native_tnd=False, segments=0, queries_per_tile=1):
    block_m, vec_rows, prob_stride = 128, 64, 65
    slots = 1
    scale = 192**-0.5
    div_precision, conversion, prob_conversion = 'ftz_true', 'ROUND_A', 'ROUND_A'
    rows = T.dynamic('rows')
    tokens = T.dynamic('tokens')
    heads = block_m // queries_per_tile if segments else T.dynamic('heads')
    q_shape = (tokens, heads, 512) if native_tnd else (rows, 512)
    rope_shape = (tokens, heads, 64) if native_tnd else (rows, 64)
    jobs = tokens // queries_per_tile if segments else T.dynamic('jobs')
    plan_shape = (segments + 1,) if segments else (jobs, 9)
    search_steps = max(0, segments - 1).bit_length()

    @T.macro
    def compute_tile_scores(tile, slot, origin, valid_end, inputs, rotary, keys, q, cube, score_tile_ub):
        offset = origin + tile * 128
        valid = T.min(128, valid_end - tile * 128)
        load_slot(inputs.kv_gm, offset, 0, valid, keys.k0, slot, 128, 128)
        load_slot(inputs.kv_gm, offset, 128, valid, keys.k1, slot, 128, 128)
        load_slot(inputs.kv_gm, offset, 256, valid, keys.k2, slot, 128, 128)
        load_slot(inputs.kv_gm, offset, 384, valid, keys.k3, slot, 128, 128)
        score_content(q, keys, slot, cube)
        load_rows(inputs.key_rope_gm, offset, 0, valid, rotary.kr, 128, 64)
        finish_score(rotary, slot, cube, score_tile_ub)

    @T.macro
    def soft(t, slot, query_base, sid, state, phase, multiplier, valid_end, first, visible):
        with T.SimdVF():
            full = S.pset(32, 'PAT_ALL')
            one = S.pset(32, 'PAT_VL1')
            pm = S.pset(16, 'PAT_VL128')
            ptr = S.make_ubuf_ptr(T.access_ptr(state.pnz[0, 0], 'w', prob_stride, 128), 'bfloat16')
            zero, floor, pos0, pos1 = softmax_coordinates(t, full)
            if mask_mode == 'common' and not visible:
                hi = S.vdup(T.int32(query_base), 'int32', full)
                bad0 = S.vcmp(pos0, hi, full, 'gt')
                bad1 = S.vcmp(pos1, hi, full, 'gt')
            elif mask_mode == 'half' and not visible:
                token = query_base + (((phase + sid * vec_rows) * multiplier) >> 16)
                bad0, bad1 = past_query(token, pos0, pos1, full)
            for row in T.serial(vec_rows):
                if mask_mode == 'row' and not visible:
                    token = query_base + (((phase + sid * vec_rows + row) * multiplier) >> 16)
                    bad0, bad1 = masked_lanes(token, valid_end, pos0, pos1, full)
                if visible:
                    x = scaled_score(state, slot, row, 0, scale, full)
                    y = scaled_score(state, slot, row, 64, scale, full)
                else:
                    x = S.vsel(floor, scaled_score(state, slot, row, 0, scale, full), bad0)
                    y = S.vsel(floor, scaled_score(state, slot, row, 64, scale, full), bad1)
                local_max = S.vdupv(S.vcmax(S.vmax(x, y, full), full))
                row_max = local_max
                if not first:
                    old = S.vld(state.mx[row], 'BRC_B32')
                    row_max = S.vmax(old, local_max, full)
                    factor = S.vexpdif(old, row_max, full)
                    S.vsts(state.alpha[slot % slots, row], factor, one, 'ONEPT_B32')
                if visible:
                    p0 = S.vexpdif(x, row_max, full)
                    p1 = S.vexpdif(y, row_max, full)
                else:
                    p0 = S.vsel(zero, S.vexpdif(x, row_max, full), bad0)
                    p1 = S.vsel(zero, S.vexpdif(y, row_max, full), bad1)
                # FIA's BF16 softmax loads alternating lanes (DINTLV_B32) before its sum.
                even, odd = S.vdintlv(p0, p1)
                part = S.vcadd(S.vadd(even, odd, full), full)
                if not first:
                    carry = S.vmul(S.vld(state.den[row], 'BRC_B32'), factor, full)
                    part = S.vadd(carry, part, one)
                S.vsts(state.den[row], part, one, 'ONEPT_B32')
                S.vsts(state.mx[row], row_max, one, 'ONEPT_B32')
                bits = pack_bf16_lanes(even, odd, full, pm, prob_conversion)
                ptr = S.vsstb(
                    T.reinterpret(bits, 'bfloat16x128'), ptr, T.int32((prob_stride << 16) | 1), pm, update=True
                )
        T.dual_copy(state.pnz[:vec_rows, :], state.p)

    @T.macro
    def apply_tile_softmax(t, slot, query_base, query_end, sid, state, valid_end, first, position):
        if (t + 1) * 128 <= query_base + 1 and query_end < valid_end:
            soft(t, slot, query_base, sid, state, position[0], position[1], valid_end, first, True)
        else:
            soft(t, slot, query_base, sid, state, position[0], position[1], valid_end, first, False)

    @T.macro
    def store_final(v0, v1, values, row, col, full, pm):
        floor = S.vdup(T.float32(1e-30), 'float32', full)
        divisor = S.vmax(floor, S.vld(values.den[row], 'BRC_B32'), full)
        left = S.vdiv(v0, divisor, full, precision=div_precision)
        right = S.vdiv(v1, divisor, full, precision=div_precision)
        even, odd = S.vdintlv(left, right)
        c0 = S.vcvt(even, 'bfloat16', full, round=conversion, sat=True, part=0)
        c1 = S.vcvt(odd, 'bfloat16', full, round=conversion, sat=True, part=1)
        bits = S.vor(T.reinterpret(c0, 'uint16x128'), T.reinterpret(c1, 'uint16x128'), pm)
        S.vsts(values.out[row, col], T.reinterpret(bits, 'bfloat16x128'), pm, 'NORM_B16')

    update = make_value_update(vec_rows, slots, store_final)

    accumulate_pv_tile = make_d512_pv_accumulator(update)

    @T.macro
    def attention(public_q, kv_gm, public_rope, key_rope_gm, plan_gm, public_out, multiplier):
        with T.MixedKernel(cores) as (worker, sid):
            query_gm = T.view(public_q, shape=(tokens * heads, 512)) if native_tnd else public_q
            query_rope_gm = T.view(public_rope, shape=(tokens * heads, 64)) if native_tnd else public_rope
            output_gm = T.view(public_out, shape=(tokens * heads, 512)) if native_tnd else public_out
            buffers = allocate_attention_tiles(
                block_m, vec_rows, 128, reuse_accumulator=True, tile_rotary=True, alternate_score=True
            )
            key_inputs = KeyInputs(kv_gm, key_rope_gm)
            for job_i in T.serial(T.ceildiv(jobs - worker, cores)):
                job = worker + job_i * cores
                if segments:
                    address = job * block_m
                    global_token = job * queries_per_tile
                    origin, valid_end = segment_bounds(plan_gm, global_token, search_steps, segments, tokens)
                    query_base = global_token - origin
                    phase = 0
                    count_rows = block_m
                    query_end = query_base + queries_per_tile - 1
                    first_tile = 0
                    stop = query_end // 128 + 1
                else:
                    address = plan_gm[job, 0]
                    query_base = plan_gm[job, 1]
                    phase = plan_gm[job, 2]
                    count_rows = plan_gm[job, 3]
                    origin = plan_gm[job, 4]
                    valid_end = plan_gm[job, 5]
                    first_tile = plan_gm[job, 6]
                    stop = plan_gm[job, 7]
                    query_end = query_base + (((phase + count_rows - 1) * multiplier) >> 16)
                for chunk in T.serial(4):
                    load_slot(query_gm, address, chunk * 128, count_rows, buffers.query, chunk, block_m, 128)
                load_rows(query_rope_gm, address, 0, count_rows, buffers.rotary.qr, block_m, 64)
                # The first softmax and PV tile initialize every live row.
                count = stop - first_tile
                score_tile = bind_score(compute_tile_scores, buffers, key_inputs, origin, valid_end)
                softmax_tile = bind_softmax(
                    apply_tile_softmax, buffers, query_base, query_end, sid, valid_end, (phase, multiplier)
                )
                update_tile = bind_values(accumulate_pv_tile, buffers, transposed=True)
                stream_query_tiles(first_tile, count, score_tile, softmax_tile, update_tile)
                live = T.min(vec_rows, count_rows - sid * vec_rows)
                if live > 0:
                    T.copy(buffers.values.out[:live, :512], output_gm[tile_slice(address + sid * vec_rows, live), :])

    @T.prim_func
    def mla_prefill_kernel(
        query_gm: T.Buffer(q_shape, 'bfloat16'),
        kv_gm: T.Buffer((tokens, 512), 'bfloat16'),
        query_rope_gm: T.Buffer(rope_shape, 'bfloat16'),
        key_rope_gm: T.Buffer((tokens, 64), 'bfloat16'),
        plan_gm: T.Buffer(plan_shape, 'int32'),
        output_gm: T.Buffer(q_shape, 'bfloat16'),
        multiplier: T.int32,
    ):
        attention(query_gm, kv_gm, query_rope_gm, key_rope_gm, plan_gm, output_gm, multiplier)

    mask_name = {'row': '', 'common': 'common_mask_', 'half': 'half_mask_'}[mask_mode]
    name = f'mla_prefill_kernel_m128_dense_{mask_name}alternate_l0'
    if segments:
        name += f'_offsets_{segments}_group_{queries_per_tile}'
    return mla_prefill_kernel.with_attr('global_symbol', f'{name}_{cores}')
