# Copyright (c) 2026 ops-tilelang contributors.
# SPDX-License-Identifier: MIT

import math
from importlib import import_module
from itertools import accumulate

import pytest
import torch

import cann_ops_tilelang as ops
from cann_ops_tilelang import config
from cann_ops_tilelang.config import get_device

# DeepSeek-V3.2 has 128 MLA query heads before tensor-parallel sharding.
# The lengths are regression workloads for the dense operator.
CASES = (
    (128, (257,)),
    (128, (127, 129)),
    (128, (8192,)),
)
# At 28 cores these exercise general, hybrid and short M64 dispatch respectively.
ROUTE_CASES = ((65, (17,)), (96, (127, 129)), (16, (128,)))
# Exercise nonuniform checkpoint records, hybrid split KV and staged tail copies.
SPLIT_CASES = ((128, (128, 8192)), (64, (129, 8192)), (96, (8192,)), (65, (8193,)))


def case_id(case):
    heads, lengths = case
    return f'h{heads}-t{sum(lengths)}-s{len(lengths)}'


def inputs(case):
    heads, lengths = case
    tokens = sum(lengths)
    device = get_device()
    q, k, qr, kr = (
        torch.randn(s, dtype=torch.float32).to(torch.bfloat16).to(device)
        for s in ((tokens, heads, 512), (tokens, 512), (tokens, heads, 64), (tokens, 64))
    )
    return q * 0.5, k, qr, kr, [0, *accumulate(lengths)]


def selected_rows(q, k, qr, kr, cu, *, all_rows=False):
    """Calculate the CPU FP32 reference one query at a time."""
    q, k, qr, kr = (t.detach().cpu().float() for t in (q, k, qr, kr))
    indices, rows = [], []
    for start, end in zip(cu[:-1], cu[1:], strict=True):
        queries = range(start, end) if all_rows else sorted({start, (start + end) // 2, end - 1})
        for row in queries:
            visible_stop = row + 1
            keys = k[start:visible_stop]
            scores = q[row] @ keys.T + qr[row] @ kr[start:visible_stop].T
            rows.append((scores * (192**-0.5)).softmax(-1) @ keys)
            indices.append(row)
    return indices, torch.stack(rows)


def cann_reference(q, k, qr, kr, cu):
    import torch_npu

    mask = torch.ones((2048, 2048), dtype=torch.bool).triu(1).to(k.device)
    keys = k.unsqueeze(1)
    return torch_npu.npu_fused_infer_attention_score(
        q,
        keys,
        keys,
        query_rope=qr,
        key_rope=kr.unsqueeze(1),
        num_heads=q.shape[1],
        num_key_value_heads=1,
        actual_seq_lengths=cu[1:],
        actual_seq_lengths_kv=cu[1:],
        input_layout='TND',
        sparse_mode=3,
        atten_mask=mask,
        scale=192**-0.5,
        softmax_lse_flag=False,
    )[0]


def test_registered_api():
    from cann_ops_tilelang import attention

    assert ops.mla_prefill is attention.mla_prefill
    assert not hasattr(torch.ops.cann_ops_tilelang, 'mla_prefill_out')

    def call(q, k, qr, kr):
        return ops.mla_prefill(q, k, qr, kr, [0, 1], 'TND')

    graph = torch.fx.symbolic_trace(call).graph
    targets = [node.target for node in graph.nodes if node.op == 'call_function']
    assert targets == [torch.ops.cann_ops_tilelang.mla_prefill.default]


def test_mla_prefill_requires_npu():
    q = torch.zeros((1, 1, 512), dtype=torch.bfloat16)
    qr = q[..., :64]
    with pytest.raises(ValueError, match='Ascend NPU'):
        ops.mla_prefill(q, q[0], qr, qr[0], [0, 1], 'TND')
    for index in range(4):
        tensors = [q, q[0], qr, qr[0]]
        tensors[index] = None
        with pytest.raises((TypeError, RuntimeError), match='(?i)tensor'):
            ops.mla_prefill(*tensors, [0, 1], 'TND')


@pytest.mark.npu
@pytest.mark.parametrize('case', (*CASES, (64, (129,)), *ROUTE_CASES, *SPLIT_CASES), ids=case_id)
def test_mla_prefill(case):
    import torch_npu

    args = inputs(case)
    assert all(torch_npu.get_npu_format(t) == torch_npu.Format.ND for t in args[:4])
    expected = cann_reference(*args).cpu()
    device = get_device()
    out = ops.mla_prefill(*args, 'TND')
    assert get_device() == device == args[0].device
    assert out.shape == args[0].shape and out.dtype == torch.bfloat16 and out.is_contiguous()
    assert torch_npu.get_npu_format(out) == torch_npu.Format.ND
    assert out.device == args[0].device and out.data_ptr() != args[0].data_ptr()
    actual = out.cpu()
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))
    rows, reference = selected_rows(*args, all_rows=case in ROUTE_CASES)
    torch.testing.assert_close(actual[rows].float(), reference, atol=0.035, rtol=0.007)


@pytest.mark.npu
def test_mla_prefill_last_tile_rescale_across_calls():
    # Two full KV tiles and one tail token exercise the running softmax rescale.
    tokens, heads = 257, 4
    device = get_device()
    q = torch.zeros((tokens, heads, 512), dtype=torch.bfloat16, device=device)
    qr = torch.zeros((tokens, heads, 64), dtype=q.dtype, device=device)
    kr = torch.zeros((tokens, 64), dtype=q.dtype, device=device)
    qr[:, 0, 0] = 16
    kr[-1, 0] = 5
    k = torch.ones((tokens, 512), dtype=q.dtype, device=device)
    other_k = k.clone()

    # Only head 0 sees a higher logit in the last tile. The other heads remain uniform.
    tail_weight = math.exp(16 * 5 / math.sqrt(192))
    prefix = tokens - 1
    for kv, value in ((k, 3.0), (other_k, -3.0), (other_k, 3.0)):
        kv[-1].fill_(value)
        actual = ops.mla_prefill(q, kv, qr, kr, [0, tokens], 'TND').cpu().float()
        expected = torch.ones_like(actual)
        expected[-1, 0] = (prefix + tail_weight * value) / (prefix + tail_weight)
        expected[-1, 1:] = (prefix + value) / tokens
        torch.testing.assert_close(actual, expected, rtol=0.007, atol=0.005)


@pytest.mark.npu
def test_mla_prefill_extreme_finite_logits():
    device = get_device()
    q = torch.zeros((3, 4, 512), dtype=torch.bfloat16, device=device)
    k = torch.zeros((3, 512), dtype=q.dtype, device=device)
    q[..., 0] = -(2**54)
    k[:, 0] = 2**54
    k[:, 1] = torch.tensor([0, 4, 8], dtype=q.dtype, device=device)
    qr = torch.zeros((3, 4, 64), dtype=q.dtype, device=device)
    kr = torch.zeros((3, 64), dtype=q.dtype, device=device)
    args = (q, k, qr, kr, [0, 3])
    # All visible scores are equal and strictly below -1e30. The three
    # causal outputs therefore contain the prefix means 0, 2 and 4.
    _, expected = selected_rows(*args)
    actual = ops.mla_prefill(*args, 'TND').cpu()
    torch.testing.assert_close(actual, expected.bfloat16(), rtol=0, atol=0)


@pytest.mark.npu
def test_mla_prefill_empty_split_fragment():
    from cann_ops_tilelang.attention.mla_prefill_kernel import get_mla_prefill_query_m64_kernel

    # The input has two complete KV tiles. Both backends can exercise the staged kernel.
    score = get_mla_prefill_query_m64_kernel(config.get_num_ai_cores(), True, staged_rows=True)
    check_empty_split_fragment(score)


@pytest.mark.npu
def test_mla_prefill_large_copy_plan():
    from cann_ops_tilelang.attention.mla_prefill_kernel import get_mla_prefill_copy_kernel

    # More jobs than the largest logical launch grid; each job writes a distinct row.
    rows, width = 65537, 64
    indices = torch.arange(rows, dtype=torch.int32)
    plan = torch.stack((indices, indices.flip(0), torch.ones_like(indices)), dim=1).to(get_device())
    source = (indices % 251).bfloat16().unsqueeze(1).expand(rows, width).contiguous().to(plan.device)
    output = torch.full_like(source, -1)
    get_mla_prefill_copy_kernel(width, config.get_num_vector_cores())(source, plan, output)
    assert torch.equal(output.cpu(), source.cpu().flip(0))


@pytest.mark.npu
def test_mla_prefill_dynamic_pack():
    from cann_ops_tilelang.attention.mla_prefill import _key_copy_table, _kv_geometry
    from cann_ops_tilelang.attention.mla_prefill_kernel import get_mla_prefill_pack_kv_kernel

    pack = get_mla_prefill_pack_kv_kernel(config.get_num_vector_cores())
    # Reuse a single compiled kernel across different row counts, padding and copy grids.
    for lengths in ((17,), (127, 129), (129, 8192)):
        sizes, starts, offsets = _kv_geometry(lengths)
        plan = torch.from_numpy(_key_copy_table(sizes, starts, offsets)).to(get_device())
        k, kr = (torch.randn(sum(lengths), width).bfloat16().to(plan.device) for width in (512, 64))
        keys, rope = (t.new_zeros((int(offsets[-1]), t.shape[1])) for t in (k, kr))
        pack(k, kr, plan, keys, rope)
        for src, dst in ((k, keys), (kr, rope)):
            expected = torch.zeros_like(dst)
            for start, offset, size in zip(starts[:-1], offsets[:-1], lengths, strict=True):
                expected.narrow(0, int(offset), size).copy_(src.narrow(0, int(start), size))
            assert torch.equal(dst.cpu(), expected.cpu())


@pytest.mark.npu
def test_mla_prefill_specialization_symbols():
    from cann_ops_tilelang.attention.mla_prefill_kernel import (
        get_mla_prefill_row_checkpoint_kernel,
        get_mla_prefill_tile_checkpoint_kernel,
    )

    cores = config.get_num_ai_cores()
    for factory, variants in (
        (get_mla_prefill_tile_checkpoint_kernel, [(384, 1, 2, cores, 64), (384, 1, 2, cores, 64, 512)]),
        (
            get_mla_prefill_row_checkpoint_kernel,
            [(129, 256, 32, 2, 1, 64), (129, 256, 32, 2, 2, 64), (129, 384, 32, 2, 2, 64)],
        ),
    ):
        symbols = {str(factory.get_tir(*args).attrs['global_symbol']) for args in variants}
        assert len(symbols) == len(variants)


@pytest.mark.npu
def test_mla_prefill_native_empty_split_fragment(native_cores):
    from cann_ops_tilelang.attention.mla_prefill_kernel import get_mla_prefill_query_m64_kernel

    check_empty_split_fragment(get_mla_prefill_query_m64_kernel(native_cores, True))


def check_empty_split_fragment(score):
    from cann_ops_tilelang.attention.mla_prefill_kernel import get_mla_prefill_merge_kernel

    device = get_device()
    q = torch.zeros((64, 512), dtype=torch.bfloat16, device=device)
    k = torch.zeros((256, 512), dtype=q.dtype, device=device)
    q[:, 0] = -(2**54)
    k[:, 0] = 2**54
    k[128, 1] = 128
    qr = torch.zeros((64, 64), dtype=q.dtype, device=device)
    kr = torch.zeros((256, 64), dtype=q.dtype, device=device)
    # For 32 heads, these 64 rows represent query positions 127 and 128.
    # The second KV tile is empty for the first query and has one key for the second.
    jobs = torch.tensor(
        [[0, 127, 0, 64, 0, 256, 0, 1, 0], [0, 127, 0, 64, 0, 256, 1, 2, 1]], dtype=torch.int32, device=device
    )
    part = torch.empty((2, 64, 512), dtype=torch.float32, device=device)
    peaks = torch.empty((2, 64), dtype=torch.float32, device=device)
    sums = torch.empty_like(peaks)
    out = torch.empty_like(q)
    score(q, k, qr, kr, jobs, out, 65536 // 32, part, peaks, sums)
    torch.testing.assert_close(sums[1, :32].cpu(), torch.zeros(32), rtol=0, atol=0)
    torch.testing.assert_close(part[1, :32].cpu(), torch.zeros((32, 512)), rtol=0, atol=0)

    merge = get_mla_prefill_merge_kernel(config.get_num_vector_cores())
    # Compare the complete merge with dense attention over physically visible keys.
    index = torch.tensor([0, 2, 0, 64], dtype=torch.int32, device=device)
    merge(part, peaks, sums, index, out)
    keys = k.cpu().float()
    queries = q.cpu().float()
    expected = torch.cat(
        [
            ((queries.narrow(0, i, 32) @ keys[:stop].T) * (192**-0.5)).softmax(-1) @ keys[:stop]
            for i, stop in ((0, 128), (32, 129))
        ]
    )
    torch.testing.assert_close(out.cpu(), expected.bfloat16(), rtol=0, atol=0)

    # Make the empty fragment the only contributor. Check all lanes, including
    # the ones that a public tail write would otherwise discard.
    index = torch.tensor([0, 1, 0, 64], dtype=torch.int32, device=device)
    merge(part[1:], peaks[1:], sums[1:], index, out)
    expected = torch.zeros_like(queries)
    expected[32:] = keys[128]
    torch.testing.assert_close(out.cpu(), expected.bfloat16(), rtol=0, atol=0)


@pytest.fixture
def native_cores():
    from cann_ops_tilelang.attention._simd import is_pto_target

    if is_pto_target():
        pytest.skip('The active schedule stages rows and does not use the native kernels')
    return config.get_num_ai_cores()


def extreme_tail_inputs(tokens, heads):
    # Equal logits below -1e30. Only key 128 has a nonzero value in column 1.
    device = get_device()
    q = torch.zeros((tokens, heads, 512), dtype=torch.bfloat16, device=device)
    k = torch.zeros((tokens, 512), dtype=q.dtype, device=device)
    q[..., 0] = -(2**54)
    k[:, 0] = 2**54
    k[128, 1] = 128
    qr = torch.zeros((tokens, heads, 64), dtype=q.dtype, device=device)
    kr = torch.zeros((tokens, 64), dtype=q.dtype, device=device)
    # Uniform softmax gives the causal prefix mean for every head.
    expected = k.cpu().float().cumsum(0) / torch.arange(1, tokens + 1).unsqueeze(1)
    return q, k, qr, kr, expected.bfloat16()[:, None, :].expand(-1, heads, -1)


@pytest.mark.parametrize('heads', [64, 128])
def test_mla_prefill_checkpoint_in_second_segment(heads):
    from cann_ops_tilelang.attention.mla_prefill import _checkpoint_table

    # The first segment has 130 tokens and occupies 256 rows after packing K.
    lengths = (130, 256)
    split_row = 128 * heads // 64 + 1
    cuts = {(1, split_row): [(0, 1), (1, 2)]}
    records, merge_index, fragments = _checkpoint_table(lengths, cuts, heads)

    first_row = lengths[0] * heads // 64
    tile = (first_row + split_row) // 2
    assert records[tile].tolist() == [0, 1, 1, 256, 128, 256]
    assert (records[:, 0] >= 0).sum() == 1
    assert merge_index == [0, 2, (first_row + split_row) * 64, 64]
    assert fragments == 2


@pytest.mark.npu
def test_mla_prefill_grouped_merge_partial_tail():
    from cann_ops_tilelang.attention.mla_prefill import _build_fragment_jobs, _kv_geometry, _paired_query_table
    from cann_ops_tilelang.attention.mla_prefill_kernel import get_mla_prefill_merge_kernel

    lengths, heads = (3, 131), 16
    group = 64 // heads
    sizes, starts, keys = _kv_geometry(lengths)
    table = _paired_query_table(sizes, starts, keys, group)
    cuts = {(1, 128 // group): [(0, 1), (1, 2)]}
    _, index, fragments = _build_fragment_jobs(lengths, starts, table, cuts, group)
    # Only the final three tokens of segment 1 own output rows in this tile.
    assert index == [0, 2, (3 + 128) * heads, 3 * heads]
    assert fragments == 2
    device = get_device()
    partials = torch.arange(128, device=device, dtype=torch.float32).view(2, 64, 1).expand(-1, -1, 512).contiguous()
    peaks = torch.zeros((2, 64), device=device)
    output = torch.full(((sum(lengths) + 1) * heads, 512), -7, dtype=torch.bfloat16, device=device)
    expected = output.cpu()
    start, count = index[2:4]
    end = start + count
    expected[start:end] = torch.arange(32, 32 + count)[:, None]
    get_mla_prefill_merge_kernel(config.get_num_vector_cores())(
        partials, peaks, torch.ones_like(peaks), torch.tensor(index, dtype=torch.int32, device=device), output
    )
    assert torch.equal(output.cpu(), expected)


@pytest.mark.npu
def test_mla_prefill_rectangular_checkpoints(native_cores):
    from cann_ops_tilelang.attention.mla_prefill import _checkpoint_table
    from cann_ops_tilelang.attention.mla_prefill_kernel import (
        get_mla_prefill_merge_kernel,
        get_mla_prefill_tile_checkpoint_kernel,
    )

    q, k, qr, kr, expected = extreme_tail_inputs(130, 64)
    # For query 128, checkpoint the 128-key prefix and start a fresh one-key suffix.
    records, index, fragments = _checkpoint_table((130,), {(0, 128): [(0, 1), (1, 2)]})
    table = torch.as_tensor(records, device=q.device)
    cuts = torch.tensor(index, dtype=torch.int32, device=q.device)
    pad = 256 - len(k)
    keys = torch.nn.functional.pad(k, (0, 0, 0, pad), value=32)
    rope = torch.nn.functional.pad(kr, (0, 0, 0, pad), value=32)
    out = torch.full_like(q, float('nan'))
    part = torch.full((fragments, 64, 512), float('nan'), dtype=torch.float32, device=q.device)
    peaks = torch.full_like(part[:, :, 0], float('nan'), memory_format=torch.contiguous_format)
    sums = torch.full_like(peaks, float('nan'))
    kernel = get_mla_prefill_tile_checkpoint_kernel(130, 1, fragments, native_cores)
    kernel(q.view(-1, 128, 512), keys, qr.view(-1, 128, 64), rope, table, out.view(-1, 128, 512), part, peaks, sums)

    torch.testing.assert_close(sums.cpu(), torch.tensor([128.0, 1.0])[:, None].expand(-1, 64), rtol=0, atol=0)
    peak = -(2.0**108) * (192**-0.5)
    torch.testing.assert_close(peaks.cpu(), torch.full((2, 64), peak), rtol=1e-6, atol=0)
    ref_parts = torch.stack((k[0], k[128])).cpu().float()[:, None, :].expand(-1, 64, -1)
    torch.testing.assert_close(part.cpu(), ref_parts, rtol=0, atol=0)
    get_mla_prefill_merge_kernel(config.get_num_vector_cores())(part, peaks, sums, cuts, out.view(-1, 512))
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.npu
@pytest.mark.parametrize(('path', 'heads'), [('narrow', 4), ('wide', 4), ('narrow', 64)])
def test_mla_prefill_native_tail(path, heads, native_cores):
    from cann_ops_tilelang.attention.mla_prefill import _combine_query_tiles, _physical_query_plan
    from cann_ops_tilelang.attention.mla_prefill_kernel import (
        get_mla_prefill_query_m64_kernel,
        get_mla_prefill_query_m128_kernel,
    )

    tokens = 129
    q, k, qr, kr, expected = extreme_tail_inputs(tokens, heads)
    # Only one query is live in the last group. Check the write boundary as well as its value.
    storage = q.new_full((tokens + 32, heads, 512), -7)
    out = storage[:tokens]
    jobs, _, _, _, multiplier = _physical_query_plan((tokens,), heads, {})
    if path == 'narrow':
        kernel = get_mla_prefill_query_m64_kernel(native_cores, False)
    else:
        jobs, leftover = _combine_query_tiles(jobs, heads, 1)
        assert not leftover and len(jobs) == 5
        k = torch.nn.functional.pad(k, (0, 0, 0, 127), value=32)
        kr = torch.nn.functional.pad(kr, (0, 0, 0, 127), value=32)
        kernel = get_mla_prefill_query_m128_kernel(native_cores)
    table = torch.tensor(jobs, dtype=torch.int32, device=q.device)
    kernel(q.view(-1, 512), k, qr.view(-1, 64), kr, table, out.view(-1, 512), multiplier)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)
    assert torch.all(storage[tokens:].cpu() == -7)


@pytest.mark.npu
@pytest.mark.parametrize('heads', [4, 64])
def test_mla_prefill_native_tail_fragments(heads, native_cores):
    from cann_ops_tilelang.attention.mla_prefill_kernel import get_mla_prefill_row_checkpoint_kernel

    q, k, qr, kr, _ = extreme_tail_inputs(129, heads)
    keys = torch.nn.functional.pad(k, (0, 0, 0, 127), value=32)
    rope = torch.nn.functional.pad(kr, (0, 0, 0, 127), value=32)
    # Observe both halves in partial buffers, including the inactive half normally discarded by the scheduler.
    table = torch.tensor([[128, 128, 0, 129, 1, 2, 0, 1]], dtype=torch.int32, device=q.device)
    part = torch.full((2, 64, 512), float('nan'), dtype=torch.float32, device=q.device)
    peaks = torch.full((2, 64), float('nan'), dtype=part.dtype, device=q.device)
    sums = torch.full_like(peaks, float('nan'))
    kernel = get_mla_prefill_row_checkpoint_kernel(129, 256, 1, 2, native_cores, heads)
    out = torch.empty_like(q).view(-1, 512)
    kernel(q.view(-1, 512), keys, qr.view(-1, 64), rope, table, out, part, peaks, sums)
    expected = torch.zeros((2, 64, 512))
    expected[0, :heads] = k[128].cpu().float()
    torch.testing.assert_close(part.cpu(), expected, rtol=0, atol=0)
    visible = torch.zeros((2, 64), dtype=torch.bool)
    visible[0, :heads] = True
    torch.testing.assert_close(sums.cpu(), visible.float(), rtol=0, atol=0)
    peak = torch.full((2, 64), torch.finfo(torch.float32).min)
    peak[visible] = -(2.0**108) * (192**-0.5)
    torch.testing.assert_close(peaks.cpu(), peak, rtol=1e-6, atol=0)


@pytest.mark.npu
def test_mla_prefill_wide_empty_tile(native_cores):
    from cann_ops_tilelang.attention.mla_prefill_kernel import get_mla_prefill_query_m128_kernel

    q, k, qr, kr, _ = extreme_tail_inputs(129, 64)
    # Score only the last KV tile. Query 127 sees no keys, query 128 sees exactly key 128.
    table = torch.tensor([[0, 127, 0, 128, 0, 129, 1, 2, 0]], dtype=torch.int32, device=q.device)
    out = torch.full_like(q[-2:], float('nan')).view(128, 512)
    get_mla_prefill_query_m128_kernel(native_cores)(
        q[-2:].reshape(128, 512), k, qr[-2:].reshape(128, 64), kr, table, out, 65536 // 64
    )
    expected = torch.zeros_like(out, device='cpu')
    expected[64:] = k[-1].cpu()
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@pytest.mark.npu
@pytest.mark.parametrize('case', (CASES[1], (128, (1537,))), ids=case_id)
def test_mla_prefill_fresh_output_across_streams(monkeypatch, case):
    from cann_ops_tilelang.attention.mla_prefill import _eager_kernel

    args = inputs(case)
    # The 1537-token case also exercises padded KV and split buffers on 28 cores.
    updated = (args[0], -args[1], *args[2:])
    producer, consumer = torch.npu.Stream(), torch.npu.Stream()
    for stream in (producer, consumer):
        stream.wait_stream(torch.npu.current_stream())
    _eager_kernel.cache_clear()
    with torch.npu.stream(producer):
        first = ops.mla_prefill(*args, 'TND')
    # Both consumers must wait on the original table-ready event, even after new producer work.
    waited = []
    wait_event = torch.npu.Stream.wait_event

    def track_wait(stream, event):
        if stream == consumer:
            waited.append(event)
        return wait_event(stream, event)

    with monkeypatch.context() as patch:
        patch.setattr(torch.npu.Stream, 'wait_event', track_wait)
        with torch.npu.stream(consumer):
            second = ops.mla_prefill(*args, 'TND')
        with torch.npu.stream(producer):
            first.clone()
        with torch.npu.stream(consumer):
            third = ops.mla_prefill(*updated, 'TND')
    assert len(waited) == 2 and waited[0] is waited[1]
    assert (_eager_kernel.cache_info().misses, _eager_kernel.cache_info().hits) == (1, 2)
    torch.npu.current_stream().wait_stream(producer)
    torch.npu.current_stream().wait_stream(consumer)
    reference = cann_reference(*args).cpu()
    assert torch.equal(first.cpu(), reference) and torch.equal(second.cpu(), reference)
    assert torch.equal(third.cpu(), cann_reference(*updated).cpu())
    assert first.untyped_storage().data_ptr() != second.untyped_storage().data_ptr()
    for tensor in args[:4]:
        assert first.untyped_storage().data_ptr() != tensor.untyped_storage().data_ptr()
    expected = first.clone()
    second.fill_(float('nan'))
    assert torch.equal(first, expected)


@pytest.mark.npu
def test_mla_prefill_contract():
    q, k, qr, kr, cu = inputs((4, (8,)))
    for heads in (0, 129):
        with pytest.raises(ValueError, match='1 to 128 query heads'):
            ops.mla_prefill(q.new_empty((8, heads, 512)), k, qr.new_empty((8, heads, 64)), kr, cu, 'TND')
    for offsets in ([], [0, 0, 8], [1, 8], [0, 7], [0, True, 8]):
        with pytest.raises((ValueError, TypeError)):
            ops.mla_prefill(q, k, qr, kr, offsets, 'TND')
    with pytest.raises(ValueError):
        ops.mla_prefill(q[:0], k[:0], qr[:0], kr[:0], [0, 0], 'TND')
    with pytest.raises(ValueError):
        ops.mla_prefill(q.float(), k, qr, kr, cu, 'TND')
    with pytest.raises(ValueError, match='TND layout'):
        ops.mla_prefill(q.transpose(0, 1).contiguous(), k, qr.transpose(0, 1).contiguous(), kr, cu, 'NTD')
    with pytest.raises(ValueError, match='contiguous'):
        ops.mla_prefill(q.transpose(0, 1).contiguous().transpose(0, 1), k, qr, kr, cu, 'TND')
    with pytest.raises(ValueError, match='layout'):
        ops.mla_prefill(q, k, qr, kr, cu, 'ND')
    with pytest.raises(ValueError, match='rank 3'):
        ops.mla_prefill(q[0], k, qr, kr, cu, 'TND')
    with pytest.raises(ValueError, match='D512'):
        ops.mla_prefill(q, k[:-1], qr, kr, cu, 'TND')
    with pytest.raises(ValueError, match='RoPE'):
        ops.mla_prefill(q, k, qr, kr[:-1], cu, 'TND')


@pytest.fixture
def set_vector_budget():
    patch = pytest.MonkeyPatch()

    def set_budget(cores):
        patch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', str(cores))
        config.clear_runtime_caches()

    yield set_budget
    patch.undo()
    config.clear_runtime_caches()


@pytest.mark.npu
def test_mla_prefill_vector_budget_split(set_vector_budget):
    # At 28 physical Cube cores the reference splits 15 query blocks for this shape.
    # Five Vector workers must handle their 30 half-blocks over multiple iterations.
    args = inputs((128, (1537,)))
    expected = cann_reference(*args).cpu()
    set_vector_budget(5)
    assert torch.equal(ops.mla_prefill(*args, 'TND').cpu(), expected)
    set_vector_budget(1)
    with pytest.raises(ValueError, match='at least two Vector cores'):
        ops.mla_prefill(*args, 'TND')


@pytest.mark.npu
def test_mla_prefill_print_kernel_source(monkeypatch, caplog):
    args = inputs((4, (9, 8)))
    ops.mla_prefill(*args, 'TND')
    caplog.set_level('WARNING', logger='cann_ops_tilelang.attention.mla_prefill')
    symbols = ('mla_prefill_kernel_m64_dense_', 'mla_prefill_kernel_staged_m64_dense_')
    for setting in ('1', 'off', 'YeS', None):
        if setting is None:
            monkeypatch.delenv('OPS_TILELANG_PRINT_KERNEL_SOURCE')
        else:
            monkeypatch.setenv('OPS_TILELANG_PRINT_KERNEL_SOURCE', setting)
        caplog.clear()
        ops.mla_prefill(*args, 'TND')
        assert any(symbol in caplog.text for symbol in symbols) == config.should_print_kernel_source()


@pytest.mark.npu
def test_mla_prefill_opcheck():
    args = inputs((4, (9, 8)))
    torch.library.opcheck(ops.mla_prefill, (*args, 'TND'), test_utils=('test_schema', 'test_faketensor'))


@pytest.mark.npu
def test_mla_prefill_fake_isolation(monkeypatch):
    import tilelang
    from torch._subclasses.fake_tensor import FakeTensorMode

    def fail_runtime(*args, **kwargs):
        raise AssertionError('Fake MLA prefill must use tensor metadata only')

    module = import_module('cann_ops_tilelang.attention.mla_prefill')
    with FakeTensorMode():
        shapes = ((3, 16, 512), (3, 512), (3, 16, 64), (3, 64))
        tensors = [torch.empty(shape, dtype=torch.bfloat16, device='npu:0') for shape in shapes]
        for name in (
            '_mla_prefill_impl',
            '_launch_mla_prefill',
            'require_ascend',
            'get_num_ai_cores',
            'get_num_vector_cores',
            'get_mla_prefill_kernel',
        ):
            monkeypatch.setattr(module, name, fail_runtime)
        monkeypatch.setattr(tilelang.env, 'get_default_target', fail_runtime)
        monkeypatch.setattr(torch.npu, 'get_device_properties', fail_runtime)
        out = ops.mla_prefill(*tensors, [0, 1, 3], 'TND')
        q = tensors[0]
        assert out.shape == q.shape and out.device == q.device and out.dtype == q.dtype
        assert out.is_contiguous() and out.stride() == q.stride()
        assert out.untyped_storage() is not q.untyped_storage()


@pytest.fixture
def isolated_graph():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph')
def test_mla_prefill_compile_vector_budget(set_vector_budget, monkeypatch, caplog):
    *tensors, cu = inputs((128, (1537,)))
    expected = cann_reference(*tensors, cu).cpu()

    def model(q, k, qr, kr):
        return ops.mla_prefill(q, k, qr, kr, cu, 'TND')

    compiled = torch.compile(model, backend='npugraph_ex', fullgraph=True, dynamic=False)
    caplog.set_level('WARNING', logger='cann_ops_tilelang.attention.mla_prefill')
    monkeypatch.setenv('OPS_TILELANG_PRINT_KERNEL_SOURCE', '1')
    # Both budgets allow two mixed Cube workers. Only the Vector budget changes.
    for budget, recapture in ((5, True), (4, True), (4, False), (5, True)):
        set_vector_budget(budget)
        if recapture:
            assert torch.equal(model(*tensors).cpu(), expected)
        caplog.clear()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
            actual = compiled(*tensors)
            torch.npu.synchronize()
        events = {event.key for event in prof.key_averages()}
        assert ('acl_graph_capture' in events) == recapture
        assert 'acl_graph_replay' in events and 'fx_run_eagerly' not in events
        assert torch.equal(actual.cpu(), expected)
        if recapture:
            symbol = f'mla_prefill_kernel_m64_ordered_reduce_{budget}'
            assert any(symbol + suffix in caplog.text for suffix in ('(', '_kernel('))


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph')
@pytest.mark.parametrize('case', (*CASES[1:], (64, (129,)), *ROUTE_CASES), ids=case_id)
def test_mla_prefill_compile_replay(case):
    *tensors, cu = inputs(case)

    def model(q, k, qr, kr):
        return ops.mla_prefill(q, k, qr, kr, cu, 'TND')

    compiled = torch.compile(model, backend='npugraph_ex', fullgraph=True, dynamic=False)
    # Exercise each argument independently, both updated in place and on new storage.
    for step in range(1 + 2 * len(tensors)):
        if step:
            index = (step - 1) // 2
            if step % 2:
                tensors[index].neg_()
            else:
                tensors[index] = tensors[index].mul(0.5)
        expected = cann_reference(*tensors, cu).cpu()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            actual = compiled(*tensors)
            torch.npu.synchronize()
        events = {e.key: e.count for e in profile.key_averages()}
        assert bool(events.get('acl_graph_capture')) == (step == 0)
        assert events.get('acl_graph_replay', 0) > 0
        assert not events.get('fx_run_eagerly', 0)
        assert torch.equal(actual.cpu().view(torch.int16), expected.view(torch.int16))
        del actual, expected


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph')
def test_mla_prefill_composed_compile():
    args = inputs((4, (9, 8)))
    q, k, qr, kr, cu = args

    def model(q, k, qr, kr):
        return ops.mla_prefill(q.neg(), k, qr, kr, cu, 'TND').float() + 1

    compiled = torch.compile(model, backend='npugraph_ex', fullgraph=True, dynamic=False)
    for key in (k, -k):
        expected = cann_reference(-q, key, qr, kr, cu).float() + 1
        assert torch.equal(compiled(q, key, qr, kr), expected)


@pytest.mark.npu
@pytest.mark.benchmark
@pytest.mark.parametrize('case', CASES, ids=case_id)
def test_mla_prefill_benchmark(case, benchmark_timer, benchmark_record):
    args = inputs(case)
    heads, lengths = case
    time_us = benchmark_timer(lambda: ops.mla_prefill(*args, 'TND'))
    benchmark_record(
        kernel='mla_prefill',
        operation='fwd',
        params={'heads': heads, 'lengths': '-'.join(map(str, lengths)), 'layout': 'TND', 'dtype': 'bf16'},
        time_us=time_us,
    )
