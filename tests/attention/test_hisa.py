# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Correctness, graph replay, and performance tests for the four HISA stages."""

import hashlib
from functools import partial
from typing import NamedTuple
from unittest.mock import patch

import numpy as np
import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from cann_ops_tilelang import (
    block_sparse_mqa_fp8,
    clean_and_maintain_logits,
    fp8_block_mean_pooling,
    pool_mqa_fp8,
)
from tests.attention.compile_utils import assert_capture_and_replay, profiled_call

pytestmark = pytest.mark.npu


def _select_tokens(scores, blocks, start, end, kb, k):
    # Canonicalize the NaN sign so both encodings outrank +inf on Ascend.
    scores = torch.where(torch.isnan(scores), torch.nan, scores)
    slots = torch.topk(scores, min(k, scores.shape[1]), dim=1).indices

    # Block IDs and slots are int64. Mask before narrowing the relative position.
    relative = blocks.gather(1, slots // kb) * kb + slots % kb - start[:, None]
    span = (end - start)[:, None]
    return relative.masked_fill((relative < 0) | (relative >= span), -1).int()


def _run_hisa(q, k, k_scale, weights, start, end, *, k_block_size, block_topk, topk_tokens):
    """Compose the four public stages and return window-relative token indices."""
    if block_topk == 0 or topk_tokens == 0 or k.shape[0] == 0:
        return start.new_empty((q.shape[0], 0))
    pooled, scale = fp8_block_mean_pooling(k, k_scale, k_block_size)
    block_start, block_end = start // k_block_size, (end - 1) // k_block_size + 1
    logits = pool_mqa_fp8(q, pooled, scale, weights, block_start, block_end)
    clean_and_maintain_logits(logits, block_start, block_end)
    blocks = logits.bfloat16().topk(min(block_topk, logits.shape[1]), dim=1, sorted=False).indices
    scores = block_sparse_mqa_fp8(q, k, k_scale, blocks, k_block_size, weights, start, end)
    return _select_tokens(scores, blocks, start, end, k_block_size, topk_tokens)


def test_fp8_block_mean_pooling():
    _, k, scale, _, _, _ = make_inputs(8, 1024, 32, 1)
    check_operator(fp8_block_mean_pooling, (k.npu(), scale.npu(), 128), pool_ref(k, scale, 128))


def test_fp8_pooling_rejects_fractal_nz():
    import torch_npu

    # Opposite signs in each row expose blocked storage read as contiguous FP8 rows.
    k = torch.arange(1, 9, dtype=torch.float32).repeat_interleave(128)[:, None].repeat(1, 128)
    k[:, 64:] *= -1
    k = k.to(torch.float8_e4m3fn)
    scale = torch.ones(1024)
    nd, scales = k.npu(), scale.npu()
    check_operator(fp8_block_mean_pooling, (nd, scales, 128), pool_ref(k, scale, 128))

    nz = torch_npu.npu_format_cast(nd, torch_npu.Format.FRACTAL_NZ)
    assert torch_npu.get_npu_format(nz) == torch_npu.Format.FRACTAL_NZ
    assert nz.shape == nd.shape and nz.stride() == nd.stride() and nz.is_contiguous()
    with pytest.raises(ValueError, match='k must use the ND'):
        fp8_block_mean_pooling(nz, scales, 128)
    nz_scale = torch_npu.npu_format_cast(scales.view(32, 32), torch_npu.Format.FRACTAL_NZ).view(-1)
    assert torch_npu.get_npu_format(nz_scale) == torch_npu.Format.FRACTAL_NZ
    with pytest.raises(ValueError, match='k_scale must use the ND'):
        fp8_block_mean_pooling(nd, nz_scale, 128)


@pytest.mark.parametrize(
    'stage,index,name',
    [
        ('coarse', 0, 'q_fp8'),
        ('coarse', 1, 'blocked_kv_fp8'),
        ('coarse', 2, 'blocked_kv_scale'),
        ('coarse', 3, 'weights_f32'),
        ('mask', 0, 'logits'),
        ('fine', 0, 'q'),
        ('fine', 1, 'k'),
        ('fine', 2, 'k_scale'),
        ('fine', 5, 'weights'),
    ],
)
def test_hisa_rejects_fractal_nz(stage, index, name):
    import torch_npu

    q, k, scale, weights, start, end = (t.npu() for t in make_inputs(32, 64, 32, 0))
    blocks = torch.zeros(32, 2, device=q.device, dtype=torch.int64)
    op, args = {
        'coarse': (pool_mqa_fp8, [q, k, scale, weights, start, end]),
        'mask': (clean_and_maintain_logits, [weights, start, end]),
        'fine': (block_sparse_mqa_fp8, [q, k, scale, blocks, 32, weights, start, end]),
    }[stage]
    x = args[index]
    matrix = x.view(2, -1) if x.ndim == 1 else x
    nz = torch_npu.npu_format_cast(matrix, torch_npu.Format.FRACTAL_NZ).view(x.shape)
    assert nz.is_contiguous() and torch_npu.get_npu_format(nz) == torch_npu.Format.FRACTAL_NZ
    args[index] = nz
    with pytest.raises(ValueError, match=f'{name} must use the ND'):
        op(*args)


def test_hisa_fake_skips_npu_format():
    import torch_npu

    q, k, scale, weights, start, end = (t.npu() for t in make_inputs(2, 64, 32, 0))
    blocks = torch.zeros(2, 2, device=q.device, dtype=torch.int64)
    with patch.object(torch_npu, 'get_npu_format', side_effect=AssertionError('fake queried the device')):
        pooled, _ = _fake_call(fp8_block_mean_pooling, k, scale, 32)
        assert pooled.shape == (2, 128)
        assert _fake_call(pool_mqa_fp8, q, k, scale, weights, start, end).shape == (2, 64)
        assert _fake_call(clean_and_maintain_logits, weights, start, end) is None
        scores = _fake_call(block_sparse_mqa_fp8, q, k, scale, blocks, 32, weights, start, end)
        assert scores.shape == (2, 64)


@pytest.mark.parametrize('stage', ['pooling', 'fine'])
@pytest.mark.parametrize('mode', ['eager', 'fake', 'npugraph_ex'])
def test_hisa_block_size_requires_positive_integer(stage, mode):
    q, k, scale, weights, start, end = (t.npu() for t in make_inputs(1, 3, 2, 0))
    if stage == 'pooling':
        op, before, after = fp8_block_mean_pooling, (k, scale), ()
    else:
        blocks = torch.zeros((1, 1), dtype=torch.int64, device=q.device)
        op, before, after = block_sparse_mqa_fp8, (q, k, scale, blocks), (weights, start, end)

    invoke = partial(_fake_call, op) if mode == 'fake' else op

    def call(kb):
        return invoke(*before, kb, *after)

    run = torch.compile(call, backend=mode, fullgraph=True, dynamic=False) if mode == 'npugraph_ex' else call
    result = run(1)
    if stage == 'pooling':
        assert result[0].shape == (3, 128)
    else:
        assert result.shape == (1, 1)
    for invalid in (True, False, 1.0):
        with pytest.raises((ValueError, RuntimeError), match='must be a positive integer'):
            run(invalid)


@pytest.mark.parametrize('stage', ['pooling', 'coarse', 'mask', 'fine'])
@pytest.mark.parametrize(
    'invalid,exception,message',
    [
        (lambda x: None, TypeError, 'Tensor'),
        (lambda x: x.reshape(-1)[0], ValueError, 'D, got 0D'),
        (lambda x: torch.empty_like(x, dtype=torch.int32), TypeError, 'dtype'),
        (lambda x: x.cpu(), ValueError, 'NPU'),
        (lambda x: x[..., :1].expand_as(x), ValueError, 'contiguous'),
    ],
    ids=['none', 'rank', 'dtype', 'device', 'strides'],
)
def test_hisa_invalid_inputs(stage, invalid, exception, message):
    q, k, scale, weights, start, end = (t.npu() for t in make_inputs(2, 64, 1, 0))
    blocks = torch.zeros(2, 2, device=q.device, dtype=torch.int64)
    op, args, index = {
        'pooling': (fp8_block_mean_pooling, [k, scale, 32], 0),
        'coarse': (pool_mqa_fp8, [q, k, scale, weights, start, end], 1),
        'mask': (clean_and_maintain_logits, [weights, start, end], 0),
        'fine': (block_sparse_mqa_fp8, [q, k, scale, blocks, 32, weights, start, end], 3),
    }[stage]
    args[index] = invalid(args[index])
    with pytest.raises(exception, match=message):
        op(*args)


def test_hisa_nonfinite_scales():
    # 65 coarse columns overlap in the last 64-column tile. Zero Q makes 0 * Inf visible.
    q = torch.zeros(8, 64, 128).to(torch.float8_e4m3fn)
    k = torch.ones(65, 128).to(q.dtype)
    scale = torch.ones(65)
    scale[[1, 64]] = torch.inf
    scale[[2, 63]] = torch.nan
    weights = torch.ones(q.shape[:2])
    start = torch.zeros(8, dtype=torch.int32)
    end = torch.full_like(start, 65)
    device_args = tuple(t.npu() for t in (q, k, scale, weights, start, end))
    kb = 32

    pooled, pooled_scale = fp8_block_mean_pooling(device_args[1], device_args[2], kb)
    expected_keys, expected_scale = pool_ref(k, scale, kb)
    torch.testing.assert_close(pooled.cpu().float(), expected_keys.float(), rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(pooled_scale.cpu(), expected_scale, rtol=0, atol=0, equal_nan=True)

    coarse = pool_mqa_fp8(*device_args)
    torch.testing.assert_close(coarse.cpu(), _weighted_scores(q, k, scale, weights), rtol=0, atol=0, equal_nan=True)
    blocks = torch.arange(3).repeat(8, 1)
    fine = block_sparse_mqa_fp8(*device_args[:3], blocks.npu(), kb, *device_args[3:])
    expected = token_scores_ref(q, None, k, scale, weights, blocks, start, end, kb)
    torch.testing.assert_close(fine.cpu(), expected, rtol=0, atol=0, equal_nan=True)

    indices = _run_hisa(*device_args, k_block_size=kb, block_topk=3, topk_tokens=4)
    winners = torch.tensor([1, 2, 63, 64], dtype=torch.int32).expand(8, -1)
    torch.testing.assert_close(indices.cpu().sort(dim=1).values, winners, rtol=0, atol=0)


def test_pool_mqa_fp8_vector_nan():
    q = torch.zeros(1, 64, 128).to(torch.float8_e4m3fn)
    k = torch.ones(3, 128).to(q.dtype)
    scale = torch.tensor([1.0, torch.inf, torch.nan])
    weights = torch.ones(1, 64)
    start, end = torch.tensor([0], dtype=torch.int32), torch.tensor([3], dtype=torch.int32)
    result = pool_mqa_fp8(*(x.npu() for x in (q, k, scale, weights, start, end)))
    torch.testing.assert_close(result.cpu(), _weighted_scores(q, k, scale, weights), equal_nan=True)

    # Only token 32 has a NaN score; its interior block must survive coarse selection.
    k = torch.ones(128, 128).to(q.dtype)
    scale = torch.ones(128)
    scale[32] = torch.nan
    args = tuple(x.npu() for x in (q, k, scale, weights, start, end.new_tensor([128])))
    indices = _run_hisa(*args, k_block_size=32, block_topk=1, topk_tokens=1)
    torch.testing.assert_close(indices.cpu(), torch.tensor([[32]], dtype=torch.int32))


@pytest.mark.parametrize('d', [32, 33, 64, 96, 128])
def test_fp8_pooling_infinite_scale(d):
    k = torch.ones(4, d).to(torch.float8_e4m3fn)
    scale = torch.full((4,), torch.inf)
    # A zero in the second block is real: its NaN must propagate, unlike padding.
    k.view(torch.uint8)[2, -1] = 0
    expected_k, expected_scale = pool_ref(k, scale, 2)
    got_k, got_scale = fp8_block_mean_pooling(k.npu(), scale.npu(), 2)
    torch.testing.assert_close(got_scale.cpu(), expected_scale, equal_nan=True)
    torch.testing.assert_close(got_k.cpu().float(), expected_k.float(), equal_nan=True)


@pytest.mark.parametrize('n,kb', [(2, 2), (5, 3), (1539, 1537)])
def test_fp8_pooling_finite_mean(n, kb):
    keys = torch.ones(n, 128)
    keys[:, 64:] = -1
    # The first two rows still average to -1 in these lanes, but both unscaled
    # FP32 products would overflow. The positive lanes reproduce sum overflow.
    keys[0, 64:] = -4
    keys[1, 64:] = 2
    scales = torch.full((n,), float(2**127))
    pooled, pooled_scale = fp8_block_mean_pooling(keys.to(torch.float8_e4m3fn).npu(), scales.npu(), kb)

    blocks = (n + kb - 1) // kb
    expected = torch.full((blocks, 128), 448.0)
    expected[:, 64:] = -448.0
    torch.testing.assert_close(pooled.float().cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(pooled_scale.cpu(), torch.full((blocks,), 2**127 / 448), rtol=0, atol=0)


@pytest.mark.parametrize('n,kb', [(7, 7), (15, 8)])
def test_fp8_pooling_max_finite_scale(n, kb):
    # Identical rows must preserve both their quantized key and their scale.
    row = torch.full((1, 128), 448.0)
    row[:, 64:] = -448.0
    k = row.expand(n, -1).to(torch.float8_e4m3fn).contiguous().npu()
    scales = torch.full((n,), torch.finfo(torch.float32).max, device=k.device)
    keys, block_scales = fp8_block_mean_pooling(k, scales, kb)
    blocks = (n + kb - 1) // kb
    torch.testing.assert_close(keys.cpu().float(), row.expand(blocks, -1), rtol=0, atol=0)
    torch.testing.assert_close(block_scales, scales[:blocks], rtol=0, atol=0)

    q = torch.zeros((1, 64, 128)).to(k.dtype).npu()
    weights = torch.ones((1, 64), device=k.device)
    start = torch.zeros(1, dtype=torch.int32, device=k.device)
    scores = pool_mqa_fp8(q, keys, block_scales, weights, start, start + blocks)
    torch.testing.assert_close(scores, torch.zeros_like(scores), rtol=0, atol=0)


@pytest.mark.parametrize('n', [16, 32, 64])
def test_block_sparse_mqa_fp8_short_table(n):
    kb = 32
    q = torch.ones(1, 1, 32).to(torch.float8_e4m3fn)
    k = torch.ones(n, 32).to(q.dtype)
    scale = torch.arange(1, n + 1).float()
    blocks = torch.tensor([[0]], dtype=torch.int64)
    start, end = torch.tensor([0], dtype=torch.int32), torch.tensor([n], dtype=torch.int32)
    weights = torch.ones(1, 1)
    expected = token_scores_ref(q, None, k, scale, weights, blocks, start, end, kb)
    actual = block_sparse_mqa_fp8(
        q.npu(), k.npu(), scale.npu(), blocks.npu(), kb, weights.npu(), start.npu(), end.npu()
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize('m', [65535, 65536])
def test_pool_mqa_fp8_vector_grid(m):
    q = torch.ones(m, 1, 32).to(torch.float8_e4m3fn)
    k = torch.ones(1, 32).to(q.dtype)
    # A different expected score for each query exposes skipped or repeated rows.
    weights = torch.arange(1, m + 1).float().view(m, 1)
    start = torch.zeros(m, dtype=torch.int32, device='npu')
    out = pool_mqa_fp8(q.npu(), k.npu(), weights.new_ones(1).npu(), weights.npu(), start, start + 1)
    torch.testing.assert_close(out.cpu(), 32 * weights, rtol=0, atol=0)


@pytest.mark.parametrize('d', [97, 128])
def test_block_sparse_mqa_fp8_flat_key_limit(d):
    limit = torch.iinfo(torch.int32).max // 128
    with FakeTensorMode():
        q = torch.empty(1, 1, d, device='npu', dtype=torch.float8_e4m3fn)
        weights = torch.ones(1, 1, device='npu')
        ids = torch.zeros(1, 1, dtype=torch.int64, device='npu')
        start = torch.zeros(1, dtype=torch.int32, device='npu')
        n = 2**24 + 3
        k, scales = q.new_empty((n, d)), weights.new_empty(n)
        end = start + 32
        assert block_sparse_mqa_fp8(q, k[:limit], scales[:limit], ids, 32, weights, start, end).shape == (1, 32)
        with pytest.raises(ValueError, match='flattened K'):
            block_sparse_mqa_fp8(q, k, scales, ids, 32, weights, start, end)


def test_hisa_fp8_nan_paired_tail():
    n, kb, d = 69, 64, 33
    q = torch.ones(2, 64, d).to(torch.float8_e4m3fn)
    keys = torch.ones(n, d).to(q.dtype)
    # Inject both FP8 NaN encodings before any conversion. The last block has five tokens.
    keys.view(torch.uint8)[[1, n - 1], -1] = torch.tensor([0xFF, 0x7F], dtype=torch.uint8)
    scales = torch.arange(1, n + 1).float()
    weights = torch.ones(q.shape[:2])
    start = torch.tensor([kb, 0], dtype=torch.int32)
    end = torch.tensor([n, kb + 1], dtype=torch.int32)
    args = tuple(t.npu() for t in (q, keys, scales, weights, start, end))

    pooled, scale = fp8_block_mean_pooling(args[1], args[2], kb)
    expected_keys, expected_scale = pool_ref(keys, scales, kb)
    torch.testing.assert_close(pooled.cpu().float(), expected_keys.float(), equal_nan=True)
    torch.testing.assert_close(scale.cpu(), expected_scale, equal_nan=True)
    coarse = pool_mqa_fp8(*args)
    torch.testing.assert_close(coarse.cpu(), _weighted_scores(q, keys, scales, weights), rtol=0, atol=0, equal_nan=True)
    # Mix invalid, repeated and partial candidates in both halves of a two-block group.
    blocks = torch.tensor([[-1, 1, 1, 0], [1, -1, 0, 1]])
    fine = block_sparse_mqa_fp8(*args[:3], blocks.npu(), kb, *args[3:])
    expected = token_scores_ref(q, None, keys, scales, weights, blocks, start, end, kb)
    torch.testing.assert_close(fine.cpu(), expected, rtol=0, atol=0, equal_nan=True)


def test_fp8_pooling_rounding_boundary():
    scales = torch.tensor([0x3F8242BA, 0x3F800000, 0x3F8000AD], dtype=torch.int32).view(torch.float32)
    keys = torch.tensor([[4, 3]], dtype=torch.uint8).view(torch.float8_e4m3fn).repeat(len(scales), 1)
    pooled, scale = fp8_block_mean_pooling(keys.npu(), scales.npu(), 1)
    expected, expected_scale = pool_ref(keys, scales, 1)
    assert torch.equal(pooled.cpu().view(torch.uint8), expected.view(torch.uint8))
    torch.testing.assert_close(scale.cpu(), expected_scale, rtol=1e-6, atol=0)


def test_fp8_block_mean_pooling_streamed():
    # The maximum moves to a different column in the final partial block.
    n, kb, d = 4099, 2048, 128
    half_block = kb // 2
    tail_start = 2 * kb
    k = torch.zeros(n, d)
    k[:kb, 0] = 1
    k[half_block:kb, -1] = 4
    k[kb:tail_start, 0] = -2
    k[tail_start:, d // 2] = 8
    k = k.to(torch.float8_e4m3fn)
    scale = torch.ones(n)
    scale[half_block:kb] = 2
    check_operator(fp8_block_mean_pooling, (k.npu(), scale.npu(), kb), pool_ref(k, scale, kb))


@pytest.mark.parametrize('blocks,tokens', [(0, 16), (4, 0), (0, 0)])
def test_hisa_zero_topk(blocks, tokens):
    inputs = tuple(t.npu() for t in make_inputs(4, 128, 32, 1))
    out = _run_hisa(*inputs, k_block_size=32, block_topk=blocks, topk_tokens=tokens)
    assert out.shape == (4, 0) and out.dtype == torch.int32 and out.device == inputs[0].device


@pytest.mark.parametrize('heads', [1, 64])
def test_hisa_partial_key_block(heads):
    n, kb, d = 1000, 128, 128
    start = torch.tensor([0, 896, 999, 872], dtype=torch.int32)
    end = torch.tensor([n, n, n, 896], dtype=torch.int32)
    q = torch.zeros(len(start), heads, d)
    k = torch.zeros(n, d)
    q[:, 0, 0] = 1
    k[:, 0] = 1
    q, k = q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn)
    scales = torch.arange(1, n + 1, dtype=torch.float32) / 1024
    weights = torch.ones(len(start), heads)
    q_dev, k_dev, scales_dev, weights_dev, ks, ke = (t.npu() for t in (q, k, scales, weights, start, end))

    # The final block contains 104 true rows. Zero-padding its denominator to
    # 128 would change the scale, even though the requantized FP8 key can match.
    pooled, pool_scales = pool_ref(k, scales, kb)
    assert pooled.shape == (8, d)
    torch.testing.assert_close(pool_scales[-1], scales[896:].mean() / 448)
    check_operator(fp8_block_mean_pooling, (k_dev, scales_dev, kb), (pooled, pool_scales))

    # Put the physical tail first in candidate order. Its trailing 24 scores
    # must be -inf, including when the query window reaches the end of K.
    blocks = torch.tensor([7, 0, 6, 1, 5, 2, 4, 3]).repeat(len(start), 1)
    scores = token_scores_ref(q, None, k, scales, weights, blocks, start, end, kb)
    assert scores[:, 104:128].isneginf().all()
    check_operator(block_sparse_mqa_fp8, (q_dev, k_dev, scales_dev, blocks.npu(), kb, weights_dev, ks, ke), scores)

    actual = _run_hisa(q_dev, k_dev, scales_dev, weights_dev, ks, ke, k_block_size=kb, block_topk=8, topk_tokens=128)
    expected = torch.full((len(start), 128), -1, dtype=torch.int32)
    for row, span in enumerate((end - start).tolist()):
        count = min(span, 128)
        first_valid = 128 - count
        expected[row, first_valid:] = torch.arange(span - count, span)
    torch.testing.assert_close(actual.cpu().sort(dim=1).values, expected, rtol=0, atol=0)


def test_pool_mqa_fp8():
    q, k, scale, weights, start, end = make_inputs(8, 1024, 32, 1)
    pooled, pooled_scale = pool_ref(k, scale, 128)
    expected = _weighted_scores(q, pooled, pooled_scale, weights)
    inputs = (q, pooled, pooled_scale, weights, start // 128, (end + 127) // 128)
    check_operator(pool_mqa_fp8, tuple(t.npu() for t in inputs), expected)


@pytest.mark.parametrize('d,kb', [(80, 128), (80, 47), (33, 47), (1, 1)])
def test_hisa_logical_shapes(d, kb):
    n, m, heads = 101, 2, 64
    q = torch.zeros(m, heads, d)
    k = torch.zeros(n, d)
    q[:, 0, -1] = 1
    k[:, -1] = 1
    q, k = q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn)
    scales = torch.arange(1, n + 1, dtype=torch.float32) / 128
    weights = torch.ones(m, heads)
    start = torch.tensor([0, n - 3], dtype=torch.int32)
    end = torch.full_like(start, n)
    device_args = tuple(t.npu() for t in (q, k, scales, weights, start, end))

    pooled, ps = pool_ref(k, scales, kb)
    check_operator(fp8_block_mean_pooling, (device_args[1], device_args[2], kb), (pooled, ps))
    block_count = pooled.shape[0]
    ks, ke = start // kb, (end + kb - 1) // kb
    coarse_inputs = (q, pooled, ps, weights, ks, ke)
    check_operator(pool_mqa_fp8, tuple(t.npu() for t in coarse_inputs), _weighted_scores(q, pooled, ps, weights))

    # Repeated and invalid IDs preserve their original candidate slots.
    ids = torch.arange(block_count - 1, -1, -1).expand(m, -1)
    ids = torch.cat((ids, ids[:, :1], torch.full((m, 1), -1)), dim=1)
    actual = block_sparse_mqa_fp8(*device_args[:3], ids.npu(), kb, *device_args[3:])
    expected = token_scores_ref(q, None, k, scales, weights, ids, start, end, kb)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)

    result = _run_hisa(*device_args, k_block_size=kb, block_topk=block_count, topk_tokens=5)
    torch.testing.assert_close(
        result.cpu().sort(dim=1).values, torch.tensor([[96, 97, 98, 99, 100], [-1, -1, 0, 1, 2]], dtype=torch.int32)
    )


def test_block_sparse_mqa_fp8_empty_keys():
    device = torch.device('npu')
    q = torch.empty((1, 1, 17), dtype=torch.float8_e4m3fn, device=device)
    k = q.new_empty((0, 17))
    scales = torch.empty(0, device=device, dtype=torch.float32)
    weights = scales.new_ones((1, 1))
    ids = torch.zeros((1, 2), dtype=torch.int64, device=device)
    window = torch.zeros(1, dtype=torch.int32, device=device)
    expected = torch.full((1, 14), -torch.inf)
    check_operator(block_sparse_mqa_fp8, (q, k, scales, ids, 7, weights, window, window), expected)


def _fake_call(op, *args):
    mode = FakeTensorMode()
    fake_args = tuple(mode.from_tensor(x) if isinstance(x, torch.Tensor) else x for x in args)
    with mode:
        return op(*fake_args)


def test_pool_mqa_fp8_capacity():
    q = torch.empty(1, 1024, 32, device='npu', dtype=torch.float8_e4m3fn)
    k = q.new_empty((1, 32))
    scale = torch.ones(1, device=q.device)
    weights = scale.new_ones((1, 1024))
    start = torch.zeros(1, dtype=torch.int32, device=q.device)
    for call in (pool_mqa_fp8, lambda *args: _fake_call(pool_mqa_fp8, *args)):
        with pytest.raises(ValueError, match='query head tile exceeds'):
            call(q, k, scale, weights, start, start + 1)
        assert call(q, k[:0], scale[:0], weights, start, start).shape == (1, 0)


def test_pooling_large_grid():
    n = 65537
    k = torch.ones(n, 32).to(torch.float8_e4m3fn)
    scale = torch.arange(n).remainder(97).float() + 1
    result, result_scale = fp8_block_mean_pooling(k.npu(), scale.npu(), 1)
    # Every one-token block quantizes to the FP8 maximum; the scale identifies its input row.
    maximum = torch.finfo(k.dtype).max
    torch.testing.assert_close(result_scale.cpu(), scale / maximum)
    assert (result.cpu().float() == maximum).all()


def test_mask_large_grid():
    rows = 65537
    logits = torch.arange(rows * 4, dtype=torch.float32).view(rows, 4)
    start = torch.arange(rows, dtype=torch.int32) % 2
    end = start + 3
    out = logits.npu()
    clean_and_maintain_logits(out, start.npu(), end.npu())
    torch.testing.assert_close(out.cpu(), mask_ref(logits, start, end), rtol=0, atol=0)


def test_coarse_cube_large_grid():
    # 32 heads put two queries in each Cube group.
    rows, heads, d = 2 * 65537, 32, 32
    q = torch.ones((rows, heads, d), dtype=torch.bfloat16, device='npu').to(torch.float8_e4m3fn)
    k = q[0, :1]
    weights = (torch.arange(rows) % 97 + 1).float().view(-1, 1).expand(-1, heads).contiguous()
    start = torch.zeros(rows, dtype=torch.int32, device=q.device)
    out = pool_mqa_fp8(q, k, torch.ones(1, device=q.device), weights.npu(), start, start + 1)
    torch.testing.assert_close(out.cpu(), d * weights.sum(1, keepdim=True), rtol=0, atol=0)


def test_fine_large_grid():
    rows = 65537
    q = torch.ones(rows, 1, 32).to(torch.float8_e4m3fn)
    k = torch.ones(32, 32).to(q.dtype)
    scale = torch.arange(1, 33, dtype=torch.float32)
    weights = (torch.arange(rows) % 97 + 1).float().view(rows, 1)
    ids = torch.zeros((rows, 1), dtype=torch.int64)
    start = torch.zeros(rows, dtype=torch.int32)
    out = block_sparse_mqa_fp8(
        q.npu(), k.npu(), scale.npu(), ids.npu(), 32, weights.npu(), start.npu(), (start + 32).npu()
    )
    torch.testing.assert_close(out.cpu(), weights * (32 * scale), rtol=0, atol=0)


def test_block_sparse_mqa_fp8_capacity():
    q = torch.empty((1, 64, 4096), device='npu', dtype=torch.float8_e4m3fn)
    k = q.new_empty((32, 4096))
    scale = torch.ones(32, device=q.device)
    ids = torch.zeros(1, 1, dtype=torch.int64, device=q.device)
    weights = scale.new_ones((1, 64))
    start = ids[:, 0].int()
    args = (q, k, scale, ids, 32, weights, start, start + 32)
    with pytest.raises(ValueError, match='token scoring tile exceeds capacity'):
        block_sparse_mqa_fp8(*args)
    with pytest.raises(ValueError, match='token scoring tile exceeds capacity'):
        _fake_call(block_sparse_mqa_fp8, *args)
    empty = (q, k[:0], scale[:0], ids, 32, weights, start, start)
    check_operator(block_sparse_mqa_fp8, empty, torch.full((1, 32), -torch.inf))


@pytest.mark.parametrize(
    'rows,blocks,dim,heads',
    [
        (8, 257, 128, 64),
        (9, 1031, 128, 64),
        (9, 64, 640, 64),
        (1, 3, 640, 64),
        (8, 7, 640, 64),
        (9, 7, 640, 64),
        (8, 8, 128, 64),
        (8, 24, 128, 64),
        (2, 24, 640, 64),
        (1, 24, 2048, 24),
        (2, 5, 2400, 16),
    ],
)
def test_pool_mqa_fp8_block_tiles(rows, blocks, dim, heads):
    # Exact integer-valued dot products expose misplaced or unwritten columns in the last tile.
    g = torch.Generator().manual_seed(20261127)
    q = torch.randint(-2, 3, (rows, heads, dim), generator=g).to(torch.float8_e4m3fn)
    keys = torch.randint(-2, 3, (blocks, dim), generator=g).to(torch.float8_e4m3fn)
    scales = torch.randint(1, 4, (blocks,), generator=g).float()
    weights = torch.randint(-2, 3, (rows, heads), generator=g).float()
    starts = torch.zeros(rows, dtype=torch.int32, device='npu')
    ends = torch.full_like(starts, blocks)
    expected = _weighted_scores(q, keys, scales, weights)
    args = (q.npu(), keys.npu(), scales.npu(), weights.npu(), starts, ends)
    actual = pool_mqa_fp8(*args)
    assert actual.stride() == _fake_call(pool_mqa_fp8, *args).stride() == (blocks, 1)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize('cols', [8, 256, 257, 513])
def test_clean_and_maintain_logits(cols):
    logits = torch.arange(5 * cols, dtype=torch.float32).reshape(5, cols)
    start = torch.tensor([1, cols - 1, cols, 0, min(cols - 1, 255)], dtype=torch.int32)
    end = torch.tensor([cols - 1, cols, cols, cols, min(cols, 257)], dtype=torch.int32)
    expected = mask_ref(logits, start, end)
    args = logits.npu(), start.npu(), end.npu()
    torch.library.opcheck(
        torch.ops.cann_ops_tilelang.clean_and_maintain_logits.default,
        args,
        test_utils=('test_schema', 'test_faketensor'),
    )
    assert clean_and_maintain_logits(*args) is None
    torch.testing.assert_close(args[0].cpu(), expected, atol=0, rtol=0)


def test_clean_and_maintain_logits_window_overlap():
    storage = torch.zeros(12, device='npu')
    logits = storage[8:10].view(1, 2)
    bounds = storage.view(torch.int32)
    start, end = bounds[7:8], bounds[10:11]
    end.fill_(2)
    original = storage.clone()
    for lo, hi in ((bounds[8:9], end), (start, bounds[9:10])):
        with pytest.raises(ValueError, match='overlap'):
            clean_and_maintain_logits(logits, lo, hi)
        with pytest.raises(ValueError, match='overlap'):
            _fake_call(clean_and_maintain_logits, logits, lo, hi)
        assert torch.equal(storage, original)
    assert _fake_call(clean_and_maintain_logits, logits, start, end) is None
    clean_and_maintain_logits(logits, start, end)
    assert logits.isposinf().all() and start.item() == 0 and end.item() == 2


def test_block_sparse_mqa_fp8():
    q, k, scale, weights, start, end = make_inputs(8, 1024, 32, 1)
    pooled, pooled_scale = pool_ref(k, scale, 128)
    coarse = _weighted_scores(q, pooled, pooled_scale, weights)
    masked = mask_ref(coarse, start // 128, (end + 127) // 128)
    blocks = masked.bfloat16().topk(4, sorted=False).indices
    expected = token_scores_ref(q, None, k, scale, weights, blocks, start, end, 128)
    inputs = (q.npu(), k.npu(), scale.npu(), blocks.npu(), 128, weights.npu(), start.npu(), end.npu())
    check_operator(block_sparse_mqa_fp8, inputs, expected)


@pytest.mark.parametrize('heads,kb', [(1, 128), (64, 128), (64, 512)])
def test_block_sparse_mqa_fp8_block_ids(heads, kb):
    n = 4 * kb - 24
    blocks = torch.tensor([[3, -1, 4, 0], [2**32, 1, 2, torch.iinfo(torch.int64).max]])
    start = torch.tensor([0, kb + 1], dtype=torch.int32)
    end = torch.tensor([n, 3 * kb - 1], dtype=torch.int32)
    q = torch.ones((2, heads, 128)).to(torch.float8_e4m3fn)
    k = torch.ones((n, 128)).to(q.dtype)
    scales = torch.arange(1, n + 1, dtype=torch.float32) / 2048
    weights = torch.ones(2, heads)
    expected = token_scores_ref(q, None, k, scales, weights, blocks, start, end, kb)
    invalid = (blocks < 0) | (blocks >= 4)
    assert expected.reshape(2, 4, kb)[invalid].isneginf().all()
    inputs = (q.npu(), k.npu(), scales.npu(), blocks.npu(), kb, weights.npu(), start.npu(), end.npu())
    check_operator(block_sparse_mqa_fp8, inputs, expected)


@pytest.mark.parametrize('heads', [1, 64])
def test_block_sparse_mqa_fp8_int32_positions(heads):
    # Adjacent positions at 2**24 and 2**24 + 1 coincide in FP32.
    first, kb, d = 2**24, 128, 32
    n = first + 3
    q = torch.ones(1, heads, d).to(torch.float8_e4m3fn).npu()
    # Only the selected tail and the first tile (used for padding) are read.
    k = q.new_empty((n, d))
    k[:kb].view(torch.int8).zero_()
    k[first:].copy_(q[0, :1].expand(n - first, -1).contiguous())
    scale = torch.empty(n, device=q.device)
    scale[first:] = 1
    weights = scale.new_ones((1, heads))
    ids = torch.tensor([[first // kb, first // kb]], dtype=torch.int64, device=q.device)
    start = torch.tensor([first + 1], dtype=torch.int32, device=q.device)
    out = block_sparse_mqa_fp8(q, k, scale, ids, kb, weights, start, start + 1)
    expected = torch.full((1, 2, kb), -torch.inf)
    expected[:, :, 1] = heads * d
    torch.testing.assert_close(out.cpu(), expected.flatten(1), atol=0, rtol=0)


# Expected SHA-256 of the original scorer's FP32 output at 2f9abfc for each fixed input.
@pytest.mark.parametrize(
    'n,blocks,expected_digest',
    [
        pytest.param(1024, 8, 'f7f09aa5df1c150f20613cda1a29f4e543a1304d6e493ad9f15883ac84916af5', id='1024-8'),
        pytest.param(4096, 32, '0dda1636e0e13b9aac4cce76d70d4bbe29a59de38e13acee89e984fe9d3c37b1', id='4096-32'),
        pytest.param(8192, 64, 'b238ad30c1cf92ba17d0213e32332010f288afa845643413b92ab840f588c116', id='8192-64'),
    ],
)
def test_block_sparse_mqa_fp8_scores(n, blocks, expected_digest):
    rng = np.random.default_rng(123 + n)
    m, h, d, kb = 32, 64, 128, 128

    def fp8(shape):
        return torch.from_numpy(rng.standard_normal(shape, dtype=np.float32)).to(torch.bfloat16).to(torch.float8_e4m3fn)

    q, k = fp8((m, h, d)), fp8((n, d))
    qs = torch.ones((m, h))
    ks = torch.from_numpy(rng.random(n, dtype=np.float32))
    w = torch.from_numpy(rng.standard_normal((m, h), dtype=np.float32))
    indices = torch.from_numpy(np.array([rng.permutation(blocks) for _ in range(m)], dtype=np.int32))
    start = rng.integers(0, n, size=m, dtype=np.int32)
    end = np.array([rng.integers(s, n + 1) for s in start], dtype=np.int32)
    start[:8] = [0, 0, 0, 127, 128, 129, n - 1, n]
    end[:8] = [n, 0, 1, 129, 128, 130, n, n]
    inputs = (q, qs, k, ks, w, indices, torch.from_numpy(start), torch.from_numpy(end))
    expected = token_scores_ref(*inputs, kb)
    npu_inputs = [t.npu() for t in inputs]
    query, query_scale, keys, key_scale, weights, block_ids, start, end = npu_inputs
    actual = block_sparse_mqa_fp8(query, keys, key_scale, block_ids.long(), kb, weights, start, end).cpu()
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-4)

    assert hashlib.sha256(actual.contiguous().numpy().tobytes()).hexdigest() == expected_digest


def _check_ranked_offsets(offsets, scores_by_position, start, end, k):
    # A tie can select different positions. Check the actual scores, their order
    # and the uniqueness of the chosen positions against an independent CPU top-k.
    offsets = offsets.cpu()
    assert offsets.dtype == torch.int32 and offsets.shape == (len(start), k)
    valid = offsets >= 0
    absolute = offsets.long() + start[:, None]
    assert ((offsets == -1) | (valid & (absolute < end[:, None]) & (absolute < scores_by_position.shape[1]))).all()
    ordered = offsets.sort(dim=1).values
    assert ((ordered[:, 1:] < 0) | (ordered[:, 1:] != ordered[:, :-1])).all()
    chosen = scores_by_position.gather(1, absolute.masked_fill(~valid, 0)).masked_fill(~valid, -torch.inf)
    expected = scores_by_position.topk(k, dim=1).values
    torch.testing.assert_close(chosen, expected, rtol=0, atol=0, equal_nan=True)


def test_token_selection_boundaries():
    kb, k = 128, 32
    blocks = torch.tensor([[3, 2, 1, 0]]).repeat(8, 1)
    pos = (blocks[:, :, None] * kb + torch.arange(kb)).flatten(1)
    start = torch.tensor([0, 127, 64, 90, 150, 50, 74, 550], dtype=torch.int32)
    span = torch.tensor([0, 1, k, 120, 8, 12, 21, 10], dtype=torch.int32)
    end = start + span
    visible = (pos >= start[:, None]) & (pos < end[:, None])
    scores = (pos % 3).float().masked_fill(~visible, -torch.inf)
    scores[1, visible[1]] = torch.inf
    scores[4, pos[4] == start[4]] = torch.nan
    scores[5, pos[5] == start[5]] = -torch.inf
    inputs = (scores.npu(), blocks.npu(), start.npu(), end.npu(), kb, k)
    scores_by_position = torch.empty_like(scores).scatter_(1, pos, scores)
    _check_ranked_offsets(_select_tokens(*inputs), scores_by_position, start, end, k)


@pytest.mark.parametrize('kb,block_count,k', [(128, 64, 2048), (16, 4, 8)])
def test_token_selection_nan_sign(kb, block_count, k):
    # Exactly k winning slots. Both NaN signs must beat a masked -inf; no boundary tie.
    n = kb * block_count
    scores = torch.full((4, n), -torch.inf)
    scores[:, 1:k] = 1
    scores[:, 1] = torch.inf
    scores.view(torch.int32)[:, 0] = torch.tensor([-4194303, 2143289345] * 2, dtype=torch.int32)
    blocks = torch.arange(block_count).repeat(4, 1).npu()
    start = torch.zeros(4, dtype=torch.int32, device='npu')
    end = torch.tensor([k, k, n, n], dtype=torch.int32, device='npu')
    expected = scores.topk(k).indices.sort(1).values.int()
    actual = _select_tokens(scores.npu(), blocks, start, end, kb, k)
    torch.testing.assert_close(actual.cpu().sort(1).values, expected, atol=0, rtol=0)


def test_token_selection_tied_cutoff():
    # Every strict winner in the reversed block table must precede the tied scores.
    kb, k = 128, 2048
    blocks = torch.arange(63, -1, -1)[None, :].repeat(2, 1)
    scores = torch.zeros(2, 8192)
    scores[1, 3000:3500] = 1
    start = torch.zeros(2, dtype=torch.int32)
    end = start + scores.shape[1]
    got = _select_tokens(scores.npu(), blocks.npu(), start.npu(), end.npu(), kb, k)
    scores_by_position = scores.view(2, 64, kb).flip(1).reshape_as(scores)
    _check_ranked_offsets(got, scores_by_position, start, end, k)


@pytest.mark.parametrize('kb,blocks', [(65, 64), (96, 4)])
def test_token_selection_int32_limits(kb, blocks):
    # Only allocate the candidate table. The logical key positions straddle INT32_MAX.
    n, k = 2147483616, 8
    last = (n - 1) // kb
    ids = torch.arange(blocks)[None, :]
    ids[0, 0], ids[0, 1] = last, 0
    slots = torch.tensor([[0, 1, (n - 8) % kb, kb - 2, kb - 1, kb, kb + 1, kb + 2]])
    scores = torch.full((1, blocks * kb), -torch.inf)
    scores.scatter_(1, slots, torch.arange(k, 0, -1).float()[None, :])
    start = torch.tensor([n - 32], dtype=torch.int32)
    end = torch.tensor([n], dtype=torch.int32)
    rel = ids.gather(1, slots // kb) * kb + slots % kb - start[:, None]
    expected = rel.masked_fill((rel < 0) | (rel >= 32), -1).int()
    args = scores.npu(), ids.npu(), start.npu(), end.npu(), kb, k
    actual = _select_tokens(*args)
    torch.testing.assert_close(actual.cpu(), expected, atol=0, rtol=0)


class HisaInputs(NamedTuple):
    q: torch.Tensor
    k: torch.Tensor
    scale: torch.Tensor
    weights: torch.Tensor
    start: torch.Tensor
    end: torch.Tensor


def _graph_inputs(window, n, topk):
    q, key, scale, weights, start, _ = make_inputs(8, n, topk, 0)
    short = torch.arange(8, dtype=torch.int32) + 1
    span = short if window == 'short' else torch.full_like(short, topk + 218)
    if window == 'mixed':
        span[::2] = short[::2]
    return HisaInputs(q, key, scale, weights, start, start + span)


def _check_graph_result(got, inputs, sizes):
    result = got.cpu()
    expected = hisa_ref(*inputs, **sizes)
    # The graph fixture has distinct visible scores, so the CPU reference also
    # fixes the exact output order, including for a complete short window.
    torch.testing.assert_close(result, expected, atol=0, rtol=0)


def _capture_hisa_graph(static, sizes):
    graph = torch.npu.NPUGraph()
    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        _run_hisa(*static, **sizes)
    torch.npu.current_stream().wait_stream(stream)
    with torch.npu.graph(graph, stream=stream):
        output = _run_hisa(*static, **sizes)
    return graph, output


@torch.inference_mode()
@pytest.mark.parametrize('n,blocks,topk', [(1024, 4, 32), (8192, 64, 2048)])
def test_hisa_native_graph_replay(n, blocks, topk):
    sizes = dict(k_block_size=128, block_topk=blocks, topk_tokens=topk)
    static = tuple(t.npu() for t in _graph_inputs('short', n, topk))
    graph, output = _capture_hisa_graph(static, sizes)
    for window in ('short', 'long', 'mixed', 'short'):
        cpu = _graph_inputs(window, n, topk)
        for fixed, new in zip(static, cpu, strict=True):
            fixed.copy_(new)
        graph.replay()
        torch.npu.synchronize()
        _check_graph_result(output, cpu, sizes)


# Compiled graphs can outlive this test. Keep the shared NPU RNG state writable
# when a later graph starts capture outside inference mode.
@torch.no_grad()
@pytest.mark.parametrize('n,blocks,topk', [(1024, 4, 32), (8192, 64, 2048)])
def test_hisa_graph_capture_replay(n, blocks, topk):
    compiled = torch.compile(_run_hisa, backend='npugraph_ex', fullgraph=True, dynamic=False)
    sizes = dict(k_block_size=128, block_topk=blocks, topk_tokens=topk)
    call = partial(compiled, **sizes)
    events = []
    inputs = ()
    for i, window in enumerate(('short', 'long', 'mixed', 'short')):
        cpu = _graph_inputs(window, n, topk)
        if i == 1:
            for current, new in zip(inputs, cpu, strict=True):
                current.copy_(new)
        else:
            inputs = tuple(v.npu() for v in cpu)
        got, event = profiled_call(call, *inputs)
        _check_graph_result(got, cpu, sizes)
        events.append(event)
        del got
    assert_capture_and_replay(events)
    assert all(event['acl_graph_capture'] == 0 for event in events[1:]), events


@torch.no_grad()
@pytest.mark.parametrize('backend', ['native', 'npugraph_ex'])
def test_hisa_graph_input_updates(backend):
    # Each change moves the unique winner, with both blocks visible for every replay.
    q = torch.zeros(1, 2, 32)
    q[0, 0, 0] = q[0, 1, 2] = 1
    k = torch.zeros(64, 32)
    k[1, 0], k[34, 1], k[36, 1], k[5, 2] = 4, 4, 1, 32
    fp8 = torch.float8_e4m3fn
    cpu = HisaInputs(
        q.to(fp8),
        k.to(fp8),
        torch.ones(64),
        torch.tensor([[1.0, 0.0]]),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([64], dtype=torch.int32),
    )
    static = HisaInputs(*(t.npu() for t in cpu))
    sizes = dict(k_block_size=32, block_topk=2, topk_tokens=1)
    events = []
    if backend == 'native':
        graph, output = _capture_hisa_graph(static, sizes)
        graph.replay()
    else:
        call = partial(torch.compile(_run_hisa, backend=backend, fullgraph=True, dynamic=False), **sizes)
        output, event = profiled_call(call, *static)
        events.append(event)
    assert output.item() == 1

    q[0, 0, 1] = 2
    k[3, 1] = 8
    scale = cpu.scale.clone()
    scale[36] = 16
    for field, new_value, winner in (
        ('q', q.to(fp8), 34),
        ('k', k.to(fp8), 3),
        ('scale', scale, 36),
        ('weights', torch.tensor([[0.0, 1.0]]), 5),
    ):
        cpu = cpu._replace(**{field: new_value})
        getattr(static, field).copy_(new_value)
        if backend == 'native':
            graph.replay()
        else:
            output, event = profiled_call(call, *static)
            events.append(event)
        expected = hisa_ref(*cpu, **sizes)
        assert expected.item() == winner
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)
    if backend == 'npugraph_ex':
        assert_capture_and_replay(events)
        assert all(event['acl_graph_capture'] == 0 for event in events[1:]), events


def test_hisa_block_selection():
    # With one active channel and unit keys, each token's FP32 score is its scale.
    # Block means increase with block id. The two boundary blocks are mandatory.
    m, h, d, kb = 1024, 64, 128, 128
    q = torch.zeros(m, h, d)
    q[:, 0, 0] = 1
    k = torch.zeros(m, d)
    k[:, 0] = 1
    scale = torch.arange(1, m + 1, dtype=torch.float32) / m
    weights = torch.ones(m, h, dtype=torch.float32)
    ends = torch.arange(1, m + 1, dtype=torch.int32, device='npu')
    out = _run_hisa(
        q.to(torch.float8_e4m3fn).npu(),
        k.to(torch.float8_e4m3fn).npu(),
        scale.npu(),
        weights.npu(),
        torch.zeros_like(ends),
        ends,
        k_block_size=kb,
        block_topk=4,
        topk_tokens=448,
    )
    selected = torch.tensor([0, 5, 6, 7])[:, None] * kb + torch.arange(kb)
    selected = selected.flatten()
    expected = selected[scale[selected].topk(448).indices].sort().values
    torch.testing.assert_close(out[-1].cpu().sort().values, expected.int(), rtol=0, atol=0)


@pytest.mark.benchmark
@pytest.mark.parametrize(
    'm,blocks,k,sequences',
    [
        (1024, 16, 256, 1),
        (1024, 16, 256, 4),
        (4096, 32, 1024, 1),
        (4096, 32, 1024, 4),
        (8192, 64, 2048, 1),
        (8192, 64, 2048, 8),
    ],
)
def test_hisa_benchmark(m, blocks, k, sequences, benchmark_timer, benchmark_record):
    device = torch.device('npu')
    g = torch.Generator(device='cpu').manual_seed(20261109)

    def fp8(shape):
        return torch.randn(shape, dtype=torch.bfloat16, generator=g).to(torch.float8_e4m3fn).to(device)

    q, key = fp8((m, 64, 128)), fp8((m, 128))
    scale = (0.1 + 0.01 * torch.rand((m,), generator=g)).to(device)
    weights = torch.randn((m, 64), generator=g).to(device)
    pos = torch.arange(m, device=device, dtype=torch.int32)
    start = pos // (m // sequences) * (m // sequences)
    end = pos + 1

    def run():
        return _run_hisa(q, key, scale, weights, start, end, k_block_size=128, block_topk=blocks, topk_tokens=k)

    result = run()
    assert result.dtype == torch.int32 and result.shape == (m, k)
    valid = result >= 0
    expected = torch.minimum(end - start, torch.full_like(start, k))
    assert torch.equal(valid.sum(1).to(expected.dtype), expected)
    assert bool(((result == -1) | (valid & (result < (end - start)[:, None]))).all())
    torch.npu.synchronize()
    us = benchmark_timer(run)
    assert np.isfinite(us) and us > 0
    benchmark_record(
        kernel='hisa',
        operation='indexer',
        params=dict(M=m, H=64, D=128, block_topk=blocks, topk_tokens=k, num_seqs=sequences),
        time_us=us,
    )


def _weighted_scores(q, keys, scales, weights, q_scale=None):
    dots = q.float() @ keys.float().T
    if q_scale is not None:
        scales = q_scale.unsqueeze(-1) * scales
    return ((dots * scales).relu() * weights.unsqueeze(-1)).sum(dim=1)


def token_scores_ref(q, q_scale, k, k_scale, weights, block_indices, ks, ke, kb):
    """FP32 token logits ordered by candidate slot, including the window mask."""
    num_blocks = (k.shape[0] + kb - 1) // kb
    blocks = block_indices.long()
    physical = torch.where((blocks >= 0) & (blocks < num_blocks), blocks, num_blocks)
    positions = (physical.unsqueeze(-1) * kb + torch.arange(kb, device=k.device)).flatten(1)
    dense = _weighted_scores(q, k, k_scale, weights, q_scale)
    # All physical padding slots map to a sentinel outside the real key table.
    logits = torch.nn.functional.pad(dense, (0, 1), value=-torch.inf).gather(1, positions.clamp(max=k.shape[0]))
    return logits.masked_fill((positions < ks[:, None]) | (positions >= ke[:, None]), -torch.inf)


def pool_ref(k, k_scale, kb):
    keys = k.float() * k_scale[:, None]
    mean = torch.stack([block.mean(0) for block in keys.split(kb)]) if keys.shape[0] else keys
    scale = (mean.abs().amax(1) / torch.finfo(k.dtype).max).clamp_min(1e-10)
    return (mean / scale[:, None]).to(k.dtype), scale


def mask_ref(logits, start, end):
    col = torch.arange(logits.shape[1], device=logits.device)[None, :]
    lo, hi = start[:, None], end[:, None]
    scores = logits.masked_fill((col == lo) | (col == hi - 1), torch.inf)
    return scores.masked_fill((col < lo) | (col >= hi), -torch.inf)


def hisa_ref(q, k, k_scale, weights, ks, ke, *, k_block_size, block_topk, topk_tokens):
    pooled, scale = pool_ref(k, k_scale, k_block_size)
    coarse = _weighted_scores(q, pooled, scale, weights)
    coarse = mask_ref(coarse, ks // k_block_size, (ke + k_block_size - 1) // k_block_size)
    blocks = coarse.bfloat16().topk(min(block_topk, pooled.shape[0]), sorted=False).indices
    pos = (blocks[:, :, None] * k_block_size + torch.arange(k_block_size, device=k.device)).flatten(1)
    valid = (pos >= ks[:, None]) & (pos < ke[:, None])
    fine = token_scores_ref(q, None, k, k_scale, weights, blocks, ks, ke, k_block_size)
    slots = fine.topk(min(topk_tokens, fine.shape[1])).indices
    offsets = (pos - ks[:, None]).masked_fill(~valid, -1)
    return offsets.gather(1, slots).int()


def make_inputs(m, n, topk, step):
    """CPU FP8 inputs with distinct selections on successive graph calls."""
    pos = torch.arange(n)
    q = torch.zeros(m, 64, 128)
    k = torch.zeros(n, 128)
    q[:, 0, 0] = 2
    k[:, 0] = 1
    q[:, 0, 1] = step % 2
    k[:, 1] = (pos % 2) * 2 - 1
    scale = 0.5 + (pos + step * 61).remainder(max(n, 1)) / max(n, 1)
    weights = torch.ones(m, 64)
    start = (torch.arange(m, dtype=torch.int32) * 13 + step * 37).clamp(max=n)
    end = torch.full_like(start, n)
    end[::2] = (start[::2] + topk // 2 + step).clamp(max=n)
    return HisaInputs(q.to(torch.float8_e4m3fn), k.to(torch.float8_e4m3fn), scale, weights, start, end)


def check_operator(op, args, expected):
    native_allclose = torch.allclose

    def compare(before, after, **kwargs):
        if before.dtype == after.dtype == torch.float8_e4m3fn:
            return torch.equal(before.cpu().view(torch.uint8), after.cpu().view(torch.uint8))
        return native_allclose(before, after, **kwargs)

    with patch.object(torch, 'allclose', compare):
        torch.library.opcheck(op, args, test_utils=('test_schema', 'test_faketensor'))
    actual = op(*args)
    outputs = actual if isinstance(actual, tuple) else (actual,)
    references = expected if isinstance(expected, tuple) else (expected,)
    for output, golden in zip(outputs, references, strict=True):
        assert output.device == args[0].device and output.dtype == golden.dtype
        got = output.cpu()
        if got.dtype == torch.float8_e4m3fn:
            torch.testing.assert_close(got.float(), golden.float(), atol=0, rtol=0)
        elif got.is_floating_point():
            torch.testing.assert_close(got, golden, atol=1e-4, rtol=1e-5)
        else:
            torch.testing.assert_close(got, golden, atol=0, rtol=0)
