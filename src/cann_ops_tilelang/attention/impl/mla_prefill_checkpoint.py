# Copyright (c) 2026 ops-tilelang contributors.
# SPDX-License-Identifier: MIT

"""Save partial attention results at KV boundaries for regular and grouped query rows."""

from functools import partial

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

from . import mla_prefill_common as common
from .mla_prefill_common import (
    FP32_LOWEST,
    FragmentBuffers,
    KeyInputs,
    allocate_attention_tiles,
    bind_score,
    bind_softmax,
    bind_values,
    block_slice,
    compute_d512_scores,
    finish_causal_edge,
    make_checkpoint_cast,
    make_checkpoint_update,
    make_d512_pv_accumulator,
    make_segment_softmax,
    reset_online_softmax,
    store_checkpoint_result,
    stream_partial_tiles,
)


@tilelang.jit(out_idx=[])
def get_mla_prefill_tile_checkpoint_kernel(length, sequences, fragments, cores, heads=64, packed_tokens=0):
    """Use direct query addresses and capture CANN's current partial at the KV cut."""
    if min(length, heads, sequences, fragments, cores) < 1 or 128 % heads or length * heads % 128:
        raise ValueError('Expected complete rectangular query tiles and nonempty KV fragments')
    total = length * sequences
    padded_step = (length + 127) // 128 * 128
    padded = packed_tokens or padded_step * sequences
    record_cols = 6 if packed_tokens else 3
    jobs = total * heads // 128
    block_m, vec_rows = 128, 64
    slots = 1
    div_precision = 'ftz_true'
    conversion = prob_conversion = 'ROUND_A'
    scale = 192**-0.5
    workers = min(cores, jobs)
    outer, inner = (jobs, block_m)

    apply_tile_softmax = make_segment_softmax(heads, vec_rows, slots, scale, prob_conversion, grouped=heads != vec_rows)

    update = make_checkpoint_update(vec_rows, slots, div_precision)

    accumulate_pv_tile = make_d512_pv_accumulator(update)

    cast_output = make_checkpoint_cast(vec_rows, conversion)

    @T.macro
    def normalize(accum, den):
        with T.SimdVF():
            full = S.pset(32, 'PAT_ALL')
            one = S.vdup(T.float32(1), 'float32', full)
            for row in T.serial(vec_rows):
                total = S.vld(den[row], 'BRC_B32')
                total = S.vsel(one, total, S.vcmps(total, T.float32(0), full, 'eq'))
                for col in T.serial(8):
                    z = S.vdiv(S.vld(accum[row, col * 64], 'NORM'), total, full, precision=div_precision)
                    S.vsts(accum[row, col * 64], z, full, 'NORM_B32')

    @T.macro
    def reset_checkpoint(buffers):
        with T.SimdVF():
            full = S.pset(32, 'PAT_ALL')
            zero = S.vdup(T.float32(0), 'float32', full)
            floor = S.vdup(T.float32(FP32_LOWEST), 'float32', full)
            S.vsts(buffers.softmax.mx[0], floor, full, 'NORM_B32')
            S.vsts(buffers.softmax.den[0], zero, full, 'NORM_B32')
            for row in T.serial(vec_rows):
                for chunk in T.serial(8):
                    S.vsts(buffers.values.accum[row, chunk * 64], zero, full, 'NORM_B32')

    @T.macro
    def checkpoint(t, h, sid, records_gm, fragments_gm, buffers):
        if t == records_gm[h, 1] and sid == records_gm[h, 2]:
            f = records_gm[h, 0]
            normalize(buffers.values.accum, buffers.softmax.den)
            T.copy(buffers.values.accum, fragments_gm.values[f, :, :])
            T.copy(buffers.softmax.mx, fragments_gm.peaks[f, :])
            T.copy(buffers.softmax.den, fragments_gm.sums[f, :])
            reset_checkpoint(buffers)

    @T.prim_func
    def mla_prefill_kernel(
        query_gm: T.Buffer((outer, inner, 512), 'bfloat16'),
        kv_gm: T.Buffer((padded, 512), 'bfloat16'),
        query_rope_gm: T.Buffer((outer, inner, 64), 'bfloat16'),
        key_rope_gm: T.Buffer((padded, 64), 'bfloat16'),
        records_gm: T.Buffer((jobs, record_cols), 'int32'),
        output_gm: T.Buffer((outer, inner, 512), 'bfloat16'),
        partial_gm: T.Buffer((fragments, 64, 512), 'float32'),
        peaks_gm: T.Buffer((fragments, 64), 'float32'),
        sums_gm: T.Buffer((fragments, 64), 'float32'),
    ):
        with T.MixedKernel(workers) as (worker, sid):
            buffers = allocate_attention_tiles(
                block_m, vec_rows, 128, reuse_accumulator=True, tile_rotary=False, alternate_score=True
            )
            key_inputs = KeyInputs(kv_gm, key_rope_gm)
            fragments_gm = FragmentBuffers(partial_gm, peaks_gm, sums_gm)
            for iteration in T.serial((jobs - 1 - worker) // workers + 1):
                pair = worker + iteration * workers
                address = pair * (block_m // heads)
                if packed_tokens:
                    origin = records_gm[pair, 3]
                    query_base = records_gm[pair, 4]
                    valid_end = records_gm[pair, 5]
                else:
                    query_base = address % length
                    origin = (address // length) * padded_step
                    valid_end = length
                query_end = query_base + block_m // heads - 1
                for chunk in T.serial(4):
                    T.copy(query_gm[pair, :, block_slice(chunk, 128)], buffers.query[chunk, :, :])
                T.copy(query_rope_gm[pair, :, :], buffers.rotary.qr)
                reset_online_softmax(buffers, vec_rows)
                first_tile = 0
                count = query_base // 128 + 1
                score_tile = bind_score(compute_d512_scores, buffers, key_inputs, origin)
                softmax_tile = bind_softmax(apply_tile_softmax, buffers, query_base, query_end, sid, valid_end)
                update_tile = bind_values(accumulate_pv_tile, buffers, transposed=True)
                save = partial(
                    checkpoint, h=pair, sid=sid, records_gm=records_gm, fragments_gm=fragments_gm, buffers=buffers
                )
                stream_partial_tiles(first_tile, count, score_tile, softmax_tile, update_tile, save)
                finish_causal_edge(update_tile, buffers.probabilities, count, query_end)

                store_checkpoint_result(pair, sid, records_gm, fragments_gm, buffers, output_gm, cast_output)

    name = (
        f'mla_prefill_kernel_dense_checkpoint_tnd_h{heads}_{sequences}_{length}_{fragments}_{workers}_{packed_tokens}'
    )
    return mla_prefill_kernel.with_attr('global_symbol', name)


@tilelang.jit(out_idx=[])
def get_mla_prefill_row_checkpoint_kernel(total, padded, jobs, fragments, cores, heads):
    if heads <= 0 or 64 % heads:
        raise ValueError('query head count must be a positive divisor of 64')
    group = 64 // heads
    block_m, vec_rows = 128, 64
    workers = min(cores, jobs)
    rows = total * heads
    apply_tile_softmax, accumulate_pv_tile, cast_output = common.make_grouped_row_stages(heads, vec_rows)

    @T.prim_func
    def mla_prefill_kernel(
        flat_q: T.Buffer((rows, 512), 'bfloat16'),
        kv_gm: T.Buffer((padded, 512), 'bfloat16'),
        flat_qr: T.Buffer((rows, 64), 'bfloat16'),
        key_rope_gm: T.Buffer((padded, 64), 'bfloat16'),
        plan_gm: T.Buffer((jobs, 8), 'int32'),
        flat_out: T.Buffer((rows, 512), 'bfloat16'),
        partial_gm: T.Buffer((fragments, 64, 512), 'float32'),
        peaks_gm: T.Buffer((fragments, 64), 'float32'),
        sums_gm: T.Buffer((fragments, 64), 'float32'),
    ):
        with T.MixedKernel(workers) as (worker, sid):
            buffers = common.allocate_attention_tiles(
                block_m, vec_rows, 128, reuse_accumulator=True, tile_rotary=False, alternate_score=True
            )
            key_inputs = common.KeyInputs(kv_gm, key_rope_gm)
            for iteration in T.serial((jobs - 1 - worker) // workers + 1):
                pair = worker + iteration * workers
                address = plan_gm[pair, 0]
                query_base = plan_gm[pair, 1]
                origin = plan_gm[pair, 2]
                valid_end = plan_gm[pair, 3]
                query_end = query_base + 2 * group - 1
                first_row = address * heads
                valid_rows = T.min(block_m, (valid_end - query_base) * heads)
                common.load_grouped_queries(flat_q, flat_qr, buffers, first_row, valid_rows)
                common.reset_online_softmax(buffers, vec_rows)
                first_tile = plan_gm[pair, 4]
                count = plan_gm[pair, 5] - first_tile
                score_tile = common.bind_score(common.compute_d512_scores, buffers, key_inputs, origin)
                softmax_tile = common.bind_softmax(apply_tile_softmax, buffers, query_base, query_end, sid, valid_end)
                update_tile = common.bind_values(accumulate_pv_tile, buffers, transposed=True)
                common.stream_partial_tiles(first_tile, count, score_tile, softmax_tile, update_tile)
                common.finish_full_pv(update_tile, count)

                # Both halves participate in every mixed-core operation, including odd tails.
                dest = plan_gm[pair, 6 + sid]
                if dest >= 0:
                    T.copy(buffers.values.accum, partial_gm[dest, :, :])
                    T.copy(buffers.softmax.mx, peaks_gm[dest, :])
                    T.copy(buffers.softmax.den, sums_gm[dest, :])
                elif dest == -1:
                    cast_output(buffers.values.accum, buffers.values.out)
                    common.store_grouped_output(buffers.values.out, flat_out, first_row, valid_rows, sid)

    name = f'mla_prefill_kernel_packed_row_spans_qk_vec_trim_tnd_{heads}_{total}_{jobs}_{fragments}_{padded}_{workers}'
    return mla_prefill_kernel.with_attr('global_symbol', name)
