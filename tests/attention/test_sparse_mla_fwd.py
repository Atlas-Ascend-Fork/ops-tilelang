# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.
import logging
import math
import os
import sys

import pytest
import torch

import cann_ops_tilelang
from cann_ops_tilelang.attention._simd import is_pto_target
from cann_ops_tilelang.attention.sparse_mla_fwd_kernel import derive_num_blocks
from cann_ops_tilelang.config import get_device, reset_runtime_config, set_num_ai_cores
from tests.attention.sparse_mla_fwd_ref import (
    make_sparse_mla_indices,
    sparse_mla_fwd_ref,
    sparse_mla_fwd_ref_per_slot,
)
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level
from tests.testing.numeric import count_bytes

os.environ.setdefault('TILELANG_PRINT_ON_COMPILATION', '0')

logger = logging.getLogger(__name__)
# sparse_mla_fwd requires the AscendC backend: the PTO lowering rejects its
# L0C->UB tiles (n_size must fit ceil(M/16)*16, which the S/O tile shapes
# cannot satisfy), so the kernel build fails fast under TILELANG_DEFAULT_TARGET=pto.
pytestmark = [
    pytest.mark.npu,
    pytest.mark.skipif(is_pto_target(), reason='sparse_mla_fwd requires the AscendC backend (PTO L0C->UB tiles).'),
]


def generate_test_data(params: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = get_device()
    seed = params.get('seed', 0)
    torch.manual_seed(seed)
    batch, seq_len = params['b'], params['s']
    seq_len_kv, heads, kv_group, topk = params['skv'], params['h'], params['hkv'], params['topk']
    q = torch.randn((batch, seq_len, heads, 576), dtype=torch.bfloat16, device=device)
    scale = params.get('input_scale')
    if scale is not None:
        q = q * scale
        kv = torch.randn((batch, seq_len_kv, kv_group, 576), dtype=torch.bfloat16, device=device) * scale
    else:
        kv = torch.randn((batch, seq_len_kv, kv_group, 576), dtype=torch.bfloat16, device=device)
    indices = make_sparse_mla_indices(batch, seq_len, kv_group, topk, seq_len_kv, device, seed=seed)
    return q, kv, indices


def generate_test_params(level: int) -> list[dict]:
    core = [
        {'b': 1, 's': 128, 'skv': 256, 'h': 16, 'hkv': 1, 'topk': 64},
        {'b': 1, 's': 64, 'skv': 128, 'h': 64, 'hkv': 1, 'topk': 64},
        {'b': 1, 's': 64, 'skv': 128, 'h': 64, 'hkv': 4, 'topk': 64},
    ]
    default = core + [
        {'b': 1, 's': 64, 'skv': 128, 'h': 128, 'hkv': 1, 'topk': 64},
        {'b': 1, 's': 128, 'skv': 256, 'h': 16, 'hkv': 1, 'topk': 128},
        {'b': 2, 's': 96, 'skv': 192, 'h': 32, 'hkv': 1, 'topk': 64},
        {'b': 1, 's': 8, 'skv': 64, 'h': 16, 'hkv': 1, 'topk': 64},
    ]
    full = default + [
        {'b': 1, 's': 1, 'skv': 64, 'h': 16, 'hkv': 1, 'topk': 64},
        {'b': 1, 's': 64, 'skv': 128, 'h': 192, 'hkv': 1, 'topk': 64},
        {'b': 1, 's': 256, 'skv': 512, 'h': 16, 'hkv': 1, 'topk': 192},
        {'b': 1, 's': 64, 'skv': 64, 'h': 16, 'hkv': 1, 'topk': 256},
        {'b': 1, 's': 64, 'skv': 128, 'h': 256, 'hkv': 2, 'topk': 64},
        {'b': 1, 's': 128, 'skv': 256, 'h': 16, 'hkv': 1, 'topk': 64, 'sm_scale': 0.05},
        {'b': 1, 's': 128, 'skv': 256, 'h': 16, 'hkv': 1, 'topk': 64, 'input_scale': 8.0},
    ]
    return {0: core, 1: default, 2: full}[level]


def assert_similar(out: torch.Tensor, ref_out: torch.Tensor, lse: torch.Tensor, ref_lse: torch.Tensor) -> None:
    assert not torch.isnan(out.float()).any(), 'Output contains NaN'
    assert not torch.isnan(lse).any(), 'Lse contains NaN'
    # -inf must appear at exactly the reference positions: a fully-masked row
    # that silently turned finite on the kernel side would otherwise pass the
    # isfinite-filtered tolerance check below.
    neginf_mismatch = torch.isneginf(ref_lse) != torch.isneginf(lse)
    assert not neginf_mismatch.any(), 'Lse -inf positions differ from reference'
    out_diff = (out.float() - ref_out.float()).abs()
    denom = max(ref_out.float().abs().max().item(), 1e-6)
    rel = out_diff.max().item() / denom
    assert rel < 1e-2, f'Output rel diff {rel:.4f} >= 1e-2'
    lse_diff = (lse - ref_lse).abs()
    lse_tol = 5e-2 * (1.0 + ref_lse.abs())
    bad = (lse_diff > lse_tol) & torch.isfinite(ref_lse)
    assert not bad.any(), f'Lse mismatch: max diff {lse_diff.max().item():.4f}'


@pytest.mark.parametrize('params', generate_test_params(get_test_level()), ids=make_param_id)
def test_sparse_mla_fwd(params):
    q, kv, indices = generate_test_data(params)
    q_ref, kv_ref, idx_ref = q.clone(), kv.clone(), indices.clone()

    out, lse = cann_ops_tilelang.sparse_mla_fwd(q, kv, indices, sm_scale=params.get('sm_scale'))
    torch.npu.synchronize()

    assert out.dtype == torch.bfloat16 and lse.dtype == torch.float32
    assert out.shape == (params['b'], params['s'], params['h'], 512)
    assert lse.shape == (params['b'], params['s'], params['h'])
    assert out.is_contiguous() and lse.is_contiguous()
    assert torch.equal(q, q_ref) and torch.equal(kv, kv_ref) and torch.equal(indices, idx_ref)
    ref_out, ref_lse = sparse_mla_fwd_ref(q, kv, indices, sm_scale=params.get('sm_scale'))
    assert_similar(out, ref_out, lse, ref_lse)


def test_sparse_mla_fwd_duplicate_indices():
    device = get_device()
    torch.manual_seed(0)
    batch, seq_len, seq_len_kv, heads, kv_group, topk = 1, 128, 256, 16, 1, 64
    q = torch.randn((batch, seq_len, heads, 576), dtype=torch.bfloat16, device=device)
    kv = torch.randn((batch, seq_len_kv, kv_group, 576), dtype=torch.bfloat16, device=device)
    indices = torch.zeros((batch, seq_len, kv_group, topk), dtype=torch.int32, device=device)

    out, lse = cann_ops_tilelang.sparse_mla_fwd(q, kv, indices)
    torch.npu.synchronize()

    ref_out, ref_lse = sparse_mla_fwd_ref_per_slot(q, kv, indices)
    assert_similar(out, ref_out, lse, ref_lse)


def test_sparse_mla_fwd_determinism():
    q, kv, indices = generate_test_data({'b': 1, 's': 128, 'skv': 256, 'h': 16, 'hkv': 1, 'topk': 64})

    out1, lse1 = cann_ops_tilelang.sparse_mla_fwd(q, kv, indices)
    out2, lse2 = cann_ops_tilelang.sparse_mla_fwd(q, kv, indices)
    torch.npu.synchronize()

    assert torch.equal(out1, out2), 'Output not deterministic across launches'
    assert torch.equal(lse1, lse2), 'Lse not deterministic across launches'


def test_sparse_mla_fwd_extreme_scores():
    # Reviewer regression: constant q=-256 / kv=256 rows scale to about
    # -1.57e6, far below the historical fixed -1e6 softmax floor, which turned
    # the whole row into 0/0 (NaN output, lse=-inf). Legitimate scores must
    # never be clipped.
    device = get_device()
    batch, seq_len, seq_len_kv, heads, kv_group, topk = 1, 64, 64, 16, 1, 64
    q = torch.full((batch, seq_len, heads, 576), -256.0, dtype=torch.bfloat16, device=device)
    kv = torch.full((batch, seq_len_kv, kv_group, 576), 256.0, dtype=torch.bfloat16, device=device)
    indices = torch.zeros((batch, seq_len, kv_group, topk), dtype=torch.int32, device=device)

    out, lse = cann_ops_tilelang.sparse_mla_fwd(q, kv, indices)
    torch.npu.synchronize()

    assert not torch.isnan(out.float()).any(), 'extreme-score output contains NaN'
    assert torch.isfinite(lse).all(), 'extreme-score lse is not finite'
    assert torch.allclose(out.float(), torch.full_like(out.float(), 256.0), atol=5e-2), (
        f'expected uniform 256 output, got {out.float().mean().item()}'
    )
    expected_lse = 576 * (-256.0 * 256.0) * (576**-0.5) + math.log(topk)
    assert (lse - expected_lse).abs().max().item() < 5e-2 * (1.0 + abs(expected_lse))

    # Extreme scores combined with future-only padding slots: the first half
    # keeps the causal-valid index 0, the second half is masked padding.
    indices[..., topk // 2 :] = seq_len_kv
    out, lse = cann_ops_tilelang.sparse_mla_fwd(q, kv, indices)
    torch.npu.synchronize()
    ref_out, ref_lse = sparse_mla_fwd_ref(q, kv, indices)
    assert_similar(out, ref_out, lse, ref_lse)
    assert torch.allclose(out.float(), torch.full_like(out.float(), 256.0), atol=5e-2)


def test_sparse_mla_fwd_padding_index_mask():
    # Reviewer regression (index bounds): with seq_len > seq_len_kv a padding
    # value of seq_len_kv passes the causal-only mask from query seq_len_kv
    # on, reads the clamp-gathered last KV row and joins the softmax. 63
    # valid zero-index slots plus one padding slot must give output 0 (row 0
    # is all zeros) and lse = ln(63), not the padding row's contribution.
    device = get_device()
    batch, seq_len, seq_len_kv, heads, kv_group, topk = 1, 8, 4, 16, 1, 64
    torch.manual_seed(0)
    q = torch.randn((batch, seq_len, heads, 576), dtype=torch.bfloat16, device=device)
    kv = torch.zeros((batch, seq_len_kv, kv_group, 576), dtype=torch.bfloat16, device=device)
    kv[:, -1] = 8.0
    indices = torch.zeros((batch, seq_len, kv_group, topk), dtype=torch.int32, device=device)
    indices[..., -1] = seq_len_kv

    out, lse = cann_ops_tilelang.sparse_mla_fwd(q, kv, indices)
    torch.npu.synchronize()

    ref_out, ref_lse = sparse_mla_fwd_ref_per_slot(q, kv, indices)
    assert_similar(out, ref_out, lse, ref_lse)
    assert torch.count_nonzero(out.float()) == 0
    expected_lse = math.log(topk - 1)  # scores are q @ kv[0] = 0, 63 valid slots
    assert (lse - expected_lse).abs().max().item() < 1e-3

    # Negative filler slots must be masked as well (lower bound): the clamped
    # row 0 content is identical to the valid slots, so only lse separates
    # ln(63) (masked) from ln(64) (leaked into the softmax).
    indices[..., -1] = -1
    out, lse = cann_ops_tilelang.sparse_mla_fwd(q, kv, indices)
    torch.npu.synchronize()
    assert torch.count_nonzero(out.float()) == 0
    assert (lse - expected_lse).abs().max().item() < 1e-3


def test_sparse_mla_fwd_num_blocks_cache_key(monkeypatch):
    # Reviewer regression (stale kernel reuse): the default core count was
    # read inside the JIT factory, so it never entered the tilelang cache
    # key. After set_num_ai_cores(1) the query reports 1 core, but the cached
    # multi-block kernel was silently reused. The wrapper must resolve the
    # grid extent before entering the JIT and pass it as an explicit argument.
    # The op function shadows its own submodule name in the package
    # namespace, so resolve the module object through sys.modules.
    fwd_impl = sys.modules['cann_ops_tilelang.attention.sparse_mla_fwd']

    captured = []
    real_factory = fwd_impl.get_sparse_mla_fwd_kernel

    def spy(*args, **kwargs):
        captured.append(kwargs['num_blocks'])
        return real_factory(*args, **kwargs)

    monkeypatch.setattr(fwd_impl, 'get_sparse_mla_fwd_kernel', spy)
    params = {'b': 1, 's': 64, 'skv': 128, 'h': 16, 'hkv': 1, 'topk': 64}
    q, kv, indices = generate_test_data(params)
    default_blocks = derive_num_blocks(params['h'], params['hkv'], params['b'], params['s'])

    cann_ops_tilelang.sparse_mla_fwd(q, kv, indices)
    set_num_ai_cores(1)
    # Restore the configured core count even on failure: the autouse conftest
    # fixture resets it between tests, but an explicit finally keeps later
    # same-process tests (compile and the trailing benchmark cases) from
    # silently running single-core inside this test's failure paths too.
    try:
        out, lse = cann_ops_tilelang.sparse_mla_fwd(q, kv, indices)
        torch.npu.synchronize()
    finally:
        reset_runtime_config()

    ref_out, ref_lse = sparse_mla_fwd_ref(q, kv, indices)
    assert_similar(out, ref_out, lse, ref_lse)
    assert captured == [default_blocks, 1], f'expected [{default_blocks}, 1], got {captured}'


def test_sparse_mla_fwd_fully_masked_rows():
    device = get_device()
    batch, seq_len, seq_len_kv, heads, kv_group, topk = 1, 8, 64, 16, 1, 64
    torch.manual_seed(0)
    q = torch.randn((batch, seq_len, heads, 576), dtype=torch.bfloat16, device=device)
    kv = torch.randn((batch, seq_len_kv, kv_group, 576), dtype=torch.bfloat16, device=device)
    indices = torch.full((batch, seq_len, kv_group, topk), seq_len_kv, dtype=torch.int32, device=device)

    out, lse = cann_ops_tilelang.sparse_mla_fwd(q, kv, indices)
    torch.npu.synchronize()

    ref_out, ref_lse = sparse_mla_fwd_ref(q, kv, indices)
    assert torch.equal(torch.isnan(out.float()), torch.isnan(ref_out.float()))
    assert torch.equal(torch.isneginf(lse), torch.isneginf(ref_lse))
    assert torch.isnan(out.float()).all()
    assert torch.isneginf(lse).all()

    # Future-only indices (position past every query) mask the rows as well.
    indices = torch.full_like(indices, seq_len)
    out, lse = cann_ops_tilelang.sparse_mla_fwd(q, kv, indices)
    torch.npu.synchronize()
    ref_out, ref_lse = sparse_mla_fwd_ref(q, kv, indices)
    assert torch.equal(torch.isnan(out.float()), torch.isnan(ref_out.float()))
    assert torch.isneginf(lse).all()


def test_sparse_mla_fwd_empty():
    device = get_device()
    q = torch.empty((0, 8, 16, 576), dtype=torch.bfloat16, device=device)
    kv = torch.empty((0, 16, 1, 576), dtype=torch.bfloat16, device=device)
    indices = torch.empty((0, 8, 1, 64), dtype=torch.int32, device=device)

    out, lse = cann_ops_tilelang.sparse_mla_fwd(q, kv, indices)

    assert out.shape == (0, 8, 16, 512) and out.dtype == torch.bfloat16
    assert lse.shape == (0, 8, 16) and lse.dtype == torch.float32


def test_sparse_mla_fwd_empty_seq_len():
    # seq_len == 0 with a non-empty KV cache: no kernel launch, empty outputs
    # (seq_len_kv is unconstrained for empty queries, matching batch == 0).
    device = get_device()
    q = torch.empty((1, 0, 16, 576), dtype=torch.bfloat16, device=device)
    kv = torch.randn((1, 16, 1, 576), dtype=torch.bfloat16, device=device)
    indices = torch.empty((1, 0, 1, 64), dtype=torch.int32, device=device)

    out, lse = cann_ops_tilelang.sparse_mla_fwd(q, kv, indices)

    assert out.shape == (1, 0, 16, 512) and out.dtype == torch.bfloat16
    assert lse.shape == (1, 0, 16) and lse.dtype == torch.float32


def test_sparse_mla_fwd_invalid_inputs():
    device = get_device()
    q, kv, indices = generate_test_data({'b': 1, 's': 64, 'skv': 128, 'h': 16, 'hkv': 1, 'topk': 64})

    # Non-Tensor inputs are rejected by the custom-op schema binding (a
    # RuntimeError naming the Tensor conversion) before the interface checks.
    with pytest.raises((TypeError, RuntimeError), match='Tensor'):
        cann_ops_tilelang.sparse_mla_fwd(q.tolist(), kv, indices)
    with pytest.raises(ValueError, match='NPU'):
        cann_ops_tilelang.sparse_mla_fwd(q.to('cpu'), kv.to('cpu'), indices.to('cpu'))
    with pytest.raises(TypeError, match='bfloat16'):
        cann_ops_tilelang.sparse_mla_fwd(q.to(torch.float16), kv, indices)
    with pytest.raises(TypeError, match='int32'):
        cann_ops_tilelang.sparse_mla_fwd(q, kv, indices.to(torch.int64))
    with pytest.raises(ValueError, match='contiguous'):
        cann_ops_tilelang.sparse_mla_fwd(q.transpose(1, 2), kv, indices)
    with pytest.raises(ValueError, match='topk'):
        cann_ops_tilelang.sparse_mla_fwd(q, kv, indices[..., :32].contiguous())
    with pytest.raises(ValueError, match='576'):
        cann_ops_tilelang.sparse_mla_fwd(q[..., :128].contiguous(), kv, indices)
    bad_q = torch.randn((1, 64, 14, 576), dtype=torch.bfloat16, device=device)
    bad_kv = torch.randn((1, 128, 4, 576), dtype=torch.bfloat16, device=device)
    bad_indices = torch.zeros((1, 64, 4, 64), dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match='divisible'):
        cann_ops_tilelang.sparse_mla_fwd(bad_q, bad_kv, bad_indices)
    bad_heads = torch.randn((1, 64, 24, 576), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match='ratio'):
        cann_ops_tilelang.sparse_mla_fwd(bad_heads, kv, indices)

    # Reviewer regressions: kv_group == 0 must raise ValueError (not
    # ZeroDivisionError), topk == 0 must not slip past the multiple-of-64
    # check, and seq_len_kv == 0 is only legal for empty queries.
    zero_group_kv = torch.randn((1, 128, 0, 576), dtype=torch.bfloat16, device=device)
    zero_group_indices = torch.zeros((1, 64, 0, 64), dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match='kv_group'):
        cann_ops_tilelang.sparse_mla_fwd(q, zero_group_kv, zero_group_indices)
    zero_topk_indices = torch.zeros((1, 64, 1, 0), dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match='topk'):
        cann_ops_tilelang.sparse_mla_fwd(q, kv, zero_topk_indices)
    empty_kv = torch.randn((1, 0, 1, 576), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match='seq_len_kv'):
        cann_ops_tilelang.sparse_mla_fwd(q, empty_kv, indices)


def _compiled_sparse_mla_fwd():
    # Mirrors the recommended user entry: compile the public custom op itself.
    return torch.compile(cann_ops_tilelang.sparse_mla_fwd, backend='npugraph_ex', fullgraph=True, dynamic=False)


_COMPILE_PARAMS = {'b': 1, 's': 8, 'skv': 64, 'h': 16, 'hkv': 1, 'topk': 64}


@torch.inference_mode()
def test_sparse_mla_fwd_compile():
    params = _COMPILE_PARAMS
    q, kv, indices = generate_test_data(params)
    compiled = _compiled_sparse_mla_fwd()
    for step in range(3):
        if step == 1:
            q.neg_().mul_(0.5)
        elif step == 2:
            q, kv, indices = generate_test_data({**params, 'seed': step})
        before = (q.clone(), kv.clone(), indices.clone())
        ref_out, ref_lse = sparse_mla_fwd_ref(q, kv, indices)
        out, lse = compiled(q, kv, indices)
        assert out.dtype == torch.bfloat16 and out.shape == (params['b'], params['s'], params['h'], 512)
        assert lse.dtype == torch.float32 and lse.shape == (params['b'], params['s'], params['h'])
        assert_similar(out, ref_out, lse, ref_lse)
        assert torch.equal(q, before[0]) and torch.equal(kv, before[1]) and torch.equal(indices, before[2])
        del out, lse


@torch.inference_mode()
def test_sparse_mla_fwd_compile_empty():
    device = get_device()
    q = torch.empty((0, 8, 16, 576), dtype=torch.bfloat16, device=device)
    kv = torch.empty((0, 16, 1, 576), dtype=torch.bfloat16, device=device)
    indices = torch.empty((0, 8, 1, 64), dtype=torch.int32, device=device)
    compiled = _compiled_sparse_mla_fwd()

    out, lse = compiled(q, kv, indices)

    assert out.shape == (0, 8, 16, 512) and out.dtype == torch.bfloat16
    assert lse.shape == (0, 8, 16) and lse.dtype == torch.float32


def test_sparse_mla_fwd_compile_opcheck():
    q, kv, indices = generate_test_data({'b': 1, 's': 8, 'skv': 64, 'h': 16, 'hkv': 1, 'topk': 64})
    args = (q, kv, indices, 576**-0.5)
    torch.library.opcheck(
        torch.ops.cann_ops_tilelang.sparse_mla_fwd.default, args, test_utils=('test_schema', 'test_faketensor')
    )


@torch.inference_mode()
def test_sparse_mla_fwd_compile_composition():
    def model(q, kv, indices):
        out, _ = cann_ops_tilelang.sparse_mla_fwd(q, kv, indices)
        return out.float().abs().mean()

    q, kv, indices = generate_test_data({'b': 1, 's': 8, 'skv': 64, 'h': 16, 'hkv': 1, 'topk': 64})
    compiled = torch.compile(model, backend='npugraph_ex', fullgraph=True, dynamic=False)
    for step in range(3):
        if step == 1:
            q.neg_().mul_(0.5)
        elif step == 2:
            q, kv, indices = generate_test_data({'b': 1, 's': 8, 'skv': 64, 'h': 16, 'hkv': 1, 'topk': 64, 'seed': 2})
        ref_out, _ = sparse_mla_fwd_ref(q, kv, indices)
        expected = ref_out.float().abs().mean()
        result = compiled(q, kv, indices)
        # Bitwise equality does not hold across the TileLang kernel and the
        # PyTorch reference; compare the reduced statistic with tolerance.
        torch.testing.assert_close(result, expected, rtol=5e-2, atol=1e-3)
        del result


@torch.inference_mode()
def test_sparse_mla_fwd_compile_replay():
    # A test-specific sm_scale keeps the ACL graphs distinct from the graphs
    # captured by the compile tests above, so capture must happen in step 0.
    sm_scale = 576**-0.5 * 0.9375
    q, kv, indices = generate_test_data({'b': 1, 's': 8, 'skv': 64, 'h': 16, 'hkv': 1, 'topk': 64})
    compiled = _compiled_sparse_mla_fwd()
    records = []
    for step in range(3):
        if step:
            q.neg_().mul_(0.5)
        ref_out, ref_lse = sparse_mla_fwd_ref(q, kv, indices, sm_scale=sm_scale)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            result_out, result_lse = compiled(q, kv, indices, sm_scale=sm_scale)
            torch.npu.synchronize()
        events = {event.key: event.count for event in profile.key_averages()}
        counts = {name: events.get(name, 0) for name in ('acl_graph_capture', 'acl_graph_replay', 'fx_run_eagerly')}
        records.append(counts)
        logger.info('graph call %s: %s', step, counts)
        assert_similar(result_out, ref_out, result_lse, ref_lse)
        del result_out, result_lse
    assert sum(e['acl_graph_capture'] for e in records) > 0, records
    assert records[-1]['acl_graph_replay'] > 0, records
    assert records[-1]['acl_graph_capture'] == 0, records
    assert records[-1]['fx_run_eagerly'] == 0, records


@pytest.mark.benchmark
@pytest.mark.parametrize('params', generate_test_params(0), ids=make_param_id)
def test_sparse_mla_fwd_benchmark(benchmark_timer, benchmark_record, params):
    q, kv, indices = generate_test_data(params)
    out, lse = cann_ops_tilelang.sparse_mla_fwd(q, kv, indices)

    time_us = benchmark_timer(lambda: cann_ops_tilelang.sparse_mla_fwd(q, kv, indices))
    num_bytes = count_bytes(q, kv, indices, out, lse)
    benchmark_record(
        kernel='sparse_mla_fwd',
        operation='fwd',
        params=params,
        time_us=time_us,
        bandwidth_gbs=num_bytes / time_us / 1e3,
    )
