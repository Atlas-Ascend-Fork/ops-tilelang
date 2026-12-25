# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Accuracy tests for fused_dit_gate_residual_layernorm_gamma_beta (BF16 path).

Golden follows the FlashInfer CUDA kernel semantics: the gated residual is formed
in FP32, ``residual_out`` is its BF16 rounding, and the LayerNorm statistics /
output are computed from the FP32 gated residual.
"""

import re
from typing import NamedTuple

import pytest
import torch
import torch_npu  # noqa: F401  (registers the NPU device and npugraph_ex backend)

from cann_ops_tilelang.config import (
    get_device,
    get_num_ai_cores,
    get_num_vector_cores,
    require_ascend,
    reset_runtime_config,
    set_num_ai_cores,
)
from cann_ops_tilelang.normalization import (
    fused_dit_gate_residual_layernorm_gamma_beta,
    fused_dit_gate_residual_layernorm_gamma_beta_bwd,
    fused_dit_gate_residual_layernorm_gamma_beta_quant,
)
from tests.testing.generator import get_test_level

pytestmark = pytest.mark.npu

HIDDEN = 3072
EPS = 1e-6

# WAN 2.2 5B shapes used by the upstream benchmark; (1, 1920) is production.
_TEST_LEVEL = get_test_level()
_SHAPES = [(1, 1920)] if _TEST_LEVEL == 0 else [(1, 1920), (1, 768), (2, 1920), (2, 768), (4, 1920), (1, 769)]


def assert_close(actual: torch.Tensor, expected: torch.Tensor, name: str = '') -> None:
    try:
        torch.testing.assert_close(actual, expected, atol=4e-3, rtol=1e-2)
    except AssertionError as error:
        if name:
            raise AssertionError(f'{name}: {error}') from error
        raise


def _make_gate(shape, device, gate_bias_mode, strided):
    """Build gate and gate_bias. ``strided`` reproduces WAN temb.chunk(6, dim=2)."""
    if strided:
        temb = torch.randn(*shape[:2], 6, HIDDEN, dtype=torch.bfloat16, device=device)
        gate = temb[:, :, 2, :]
        assert gate.stride(1) == 6 * HIDDEN
    else:
        gate = torch.randn(*shape, dtype=torch.bfloat16, device=device)
    if gate_bias_mode == 'none':
        gate_bias = None
    elif gate_bias_mode == 'vec':
        gate_bias = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    else:  # 'row'
        gate_bias = torch.randn(1, HIDDEN, dtype=torch.float32, device=device)
    return gate, gate_bias


def _golden(input_tensor, residual, gate, gate_bias, gamma, beta, eps):
    r = residual.float() + input_tensor.float() * (
        gate.float() + (0.0 if gate_bias is None else gate_bias.reshape(-1).float())
    )
    residual_out = r.to(torch.bfloat16)
    mean = r.mean(dim=-1, keepdim=True)
    dev = r - mean
    var = (dev * dev).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(var + eps)
    norm_out = ((r - mean) * rstd * gamma.float() + beta.float()).to(torch.bfloat16)
    return residual_out, norm_out


@pytest.mark.parametrize('batch,seqlen', _SHAPES)
@pytest.mark.parametrize('gate_bias_mode', ['none', 'vec', 'row'])
def test_fused_dit_gate_residual_layernorm_strided_gate(batch, seqlen, gate_bias_mode):
    require_ascend()
    device = get_device()
    torch.manual_seed(batch * 1000 + seqlen)

    shape = (batch, seqlen, HIDDEN)
    input_tensor = torch.randn(shape, dtype=torch.bfloat16, device=device)
    residual = torch.randn(shape, dtype=torch.bfloat16, device=device)
    gate, gate_bias = _make_gate(shape, device, gate_bias_mode, strided=True)
    gamma = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    beta = torch.randn(HIDDEN, dtype=torch.float32, device=device)

    residual_out, norm_out = fused_dit_gate_residual_layernorm_gamma_beta(
        input_tensor, residual, gate, gamma, beta, gate_bias=gate_bias, epsilon=EPS
    )

    ref_residual_out, ref_norm_out = _golden(input_tensor, residual, gate, gate_bias, gamma, beta, EPS)
    assert residual_out.shape == shape and norm_out.shape == shape
    assert residual_out.dtype == torch.bfloat16 and norm_out.dtype == torch.bfloat16
    assert_close(residual_out, ref_residual_out, 'residual_out')
    assert_close(norm_out, ref_norm_out, 'norm_out')


@pytest.mark.parametrize('gate_bias_mode', ['none', 'vec'])
def test_fused_dit_gate_residual_layernorm_contiguous_gate(gate_bias_mode):
    """Contiguous gate (row stride d) is accepted too; the kernel is stride-generic."""
    require_ascend()
    device = get_device()
    torch.manual_seed(7)
    shape = (2, 768, HIDDEN)
    input_tensor = torch.randn(shape, dtype=torch.bfloat16, device=device)
    residual = torch.randn(shape, dtype=torch.bfloat16, device=device)
    gate, gate_bias = _make_gate(shape, device, gate_bias_mode, strided=False)
    gamma = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    beta = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    residual_out, norm_out = fused_dit_gate_residual_layernorm_gamma_beta(
        input_tensor, residual, gate, gamma, beta, gate_bias=gate_bias, epsilon=EPS
    )
    ref_residual_out, ref_norm_out = _golden(input_tensor, residual, gate, gate_bias, gamma, beta, EPS)
    assert_close(residual_out, ref_residual_out, 'residual_out')
    assert_close(norm_out, ref_norm_out, 'norm_out')


# ---------------------------------------------------------------------------
# torch.compile (npugraph_ex) graph integration
# ---------------------------------------------------------------------------

_GRAPH_EVENTS = ('acl_graph_capture', 'acl_graph_replay', 'fx_run_eagerly')


def _compile_op():
    return torch.compile(
        fused_dit_gate_residual_layernorm_gamma_beta,
        backend='npugraph_ex',
        fullgraph=True,
        dynamic=False,
    )


def _call_with_events(compiled, args, kwargs):
    with torch.inference_mode(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        result = compiled(*args, **kwargs)
        torch.npu.synchronize()
    events = {event.key: event.count for event in profile.key_averages()}
    return result, {name: events.get(name, 0) for name in _GRAPH_EVENTS}


def _make_case(batch, seqlen, seed):
    device = get_device()
    torch.manual_seed(seed)
    shape = (batch, seqlen, HIDDEN)
    input_tensor = torch.randn(shape, dtype=torch.bfloat16, device=device)
    residual = torch.randn(shape, dtype=torch.bfloat16, device=device)
    temb = torch.randn(batch, seqlen, 6, HIDDEN, dtype=torch.bfloat16, device=device)
    gate = temb[:, :, 2, :]
    gate_bias = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    gamma = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    beta = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    return {
        'temb': temb,
        'input_tensor': input_tensor,
        'residual': residual,
        'gate': gate,
        'gate_bias': gate_bias,
        'gamma': gamma,
        'beta': beta,
    }


def _check(case, gate_bias, name):
    args = (case['input_tensor'], case['residual'], case['gate'], case['gamma'], case['beta'])
    kwargs = {'gate_bias': gate_bias(case)}
    compiled = _compile_op()
    # Round 1: first compiled call.
    (residual_out, norm_out), _ = _call_with_events(compiled, args, kwargs)
    ref_residual_out, ref_norm_out = _golden(
        case['input_tensor'], case['residual'], case['gate'], gate_bias(case), case['gamma'], case['beta'], EPS
    )
    assert_close(residual_out, ref_residual_out, f'{name} round1 residual_out')
    assert_close(norm_out, ref_norm_out, f'{name} round1 norm_out')
    # Round 2: update data in the same storage.
    case['input_tensor'].copy_(torch.randn_like(case['input_tensor']))
    case['temb'].copy_(torch.randn_like(case['temb']))
    (residual_out, norm_out), _ = _call_with_events(compiled, args, kwargs)
    ref_residual_out, ref_norm_out = _golden(
        case['input_tensor'], case['residual'], case['gate'], gate_bias(case), case['gamma'], case['beta'], EPS
    )
    assert_close(residual_out, ref_residual_out, f'{name} round2 residual_out')
    assert_close(norm_out, ref_norm_out, f'{name} round2 norm_out')
    # Round 3: same metadata, new storage.
    fresh = _make_case(case['input_tensor'].shape[0], case['input_tensor'].shape[1], seed=99)
    args3 = (fresh['input_tensor'], fresh['residual'], fresh['gate'], fresh['gamma'], fresh['beta'])
    kwargs3 = {'gate_bias': gate_bias(fresh)}
    (residual_out, norm_out), _ = _call_with_events(compiled, args3, kwargs3)
    ref_residual_out, ref_norm_out = _golden(
        fresh['input_tensor'], fresh['residual'], fresh['gate'], gate_bias(fresh), fresh['gamma'], fresh['beta'], EPS
    )
    assert_close(residual_out, ref_residual_out, f'{name} round3 residual_out')
    assert_close(norm_out, ref_norm_out, f'{name} round3 norm_out')


def test_fused_dit_gate_residual_layernorm_compile():
    require_ascend()
    case = _make_case(2, 768, seed=11)
    _check(case, lambda c: c['gate_bias'], 'compile')

    # Prove real capture + replay with no eager fallback on a refactored call.
    compiled = _compile_op()
    args = (case['input_tensor'], case['residual'], case['gate'], case['gamma'], case['beta'])
    kwargs = {'gate_bias': case['gate_bias']}
    seen = []
    with torch.inference_mode():
        for _ in range(3):
            _, events = _call_with_events(compiled, args, kwargs)
            seen.append(events)
            torch.npu.synchronize()
    for events in seen:
        assert events['fx_run_eagerly'] == 0, events
    assert sum(e['acl_graph_capture'] + e['acl_graph_replay'] for e in seen) > 0, seen
    assert seen[-1]['acl_graph_replay'] > 0, seen


def test_fused_dit_gate_residual_layernorm_compile_no_gate_bias():
    require_ascend()
    case = _make_case(1, 768, seed=13)
    _check(case, lambda c: None, 'compile_no_bias')


def test_fused_dit_gate_residual_layernorm_opcheck():
    require_ascend()
    case = _make_case(1, 768, seed=17)
    args = (case['input_tensor'], case['residual'], case['gate'], case['gamma'], case['beta'])
    kwargs = {'gate_bias': case['gate_bias'], 'epsilon': EPS}
    torch.library.opcheck(
        fused_dit_gate_residual_layernorm_gamma_beta,
        args,
        kwargs=kwargs,
        test_utils=('test_schema', 'test_faketensor'),
    )


def test_fused_dit_gate_residual_layernorm_precision_bf16_standard():
    """Measure BF16 accuracy against a torch FP32 reference.

    Two-pass variance keeps norm_out within a couple of BF16 ULP. A strict
    rtol=4e-3 is finer than BF16's own step (up to ~0.78% relative), so isolated
    1-ULP ties can exceed it; we assert residual_out is exact, norm_out is within
    a few BF16 ULP, and a bf16-appropriate tolerance passes.
    """
    require_ascend()
    device = get_device()
    torch.manual_seed(123)
    shape = (2, 768, HIDDEN)
    input_tensor = torch.randn(shape, dtype=torch.bfloat16, device=device)
    residual = torch.randn(shape, dtype=torch.bfloat16, device=device)
    temb = torch.randn(2, 768, 6, HIDDEN, dtype=torch.bfloat16, device=device)
    gate = temb[:, :, 2, :]
    gate_bias = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    gamma = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    beta = torch.randn(HIDDEN, dtype=torch.float32, device=device)

    residual_out, norm_out = fused_dit_gate_residual_layernorm_gamma_beta(
        input_tensor, residual, gate, gamma, beta, gate_bias=gate_bias, epsilon=EPS
    )
    ref_residual_out, ref_norm_out = _golden(input_tensor, residual, gate, gate_bias, gamma, beta, EPS)
    assert torch.equal(residual_out, ref_residual_out)
    ref = ref_norm_out.float()
    step = torch.pow(2.0, torch.floor(torch.log2(ref.abs().clamp_min(2.0**-126))) - 7.0)
    ulp = (norm_out.float() - ref).abs() / step
    assert float(ulp.max()) <= 8.0, f'max {float(ulp.max()):.2f} bf16 ULP'
    torch.testing.assert_close(norm_out, ref_norm_out, atol=4e-3, rtol=1e-2)


def test_fused_dit_gate_residual_layernorm_input_global_scaling_factor():
    require_ascend()
    device = get_device()
    torch.manual_seed(4242)
    shape = (2, 256, HIDDEN)
    x = torch.randn(shape, dtype=torch.bfloat16, device=device)
    r = torch.randn(shape, dtype=torch.bfloat16, device=device)
    g = torch.randn(2, 256, 6, HIDDEN, dtype=torch.bfloat16, device=device)[:, :, 2, :]
    gb = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    ga = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    be = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    sc = torch.tensor([0.5], dtype=torch.float32, device=device)
    ro, no = fused_dit_gate_residual_layernorm_gamma_beta(
        x, r, g, ga, be, gate_bias=gb, epsilon=EPS, input_global_scaling_factor=sc
    )
    rr = r.float() + x.float() * ((g.float() + gb) * sc)
    mean = rr.mean(dim=-1, keepdim=True)
    dev = rr - mean
    var = (dev * dev).mean(dim=-1, keepdim=True)
    norm = dev * torch.rsqrt(var + EPS) * ga.float() + be.float()
    assert torch.equal(ro, rr.to(torch.bfloat16))
    torch.testing.assert_close(no, norm.to(torch.bfloat16), atol=4e-3, rtol=1e-2)


def test_fused_dit_gate_residual_layernorm_compile_core_config():
    require_ascend()
    case = _make_case(1, 768, seed=3)
    args = (case['input_tensor'], case['residual'], case['gate'], case['gamma'], case['beta'])
    kwargs = {'gate_bias': case['gate_bias'], 'epsilon': EPS}
    compiled = _compile_op()
    (ro, no), _ = _call_with_events(compiled, args, kwargs)
    default = get_num_ai_cores()
    try:
        set_num_ai_cores(default - 1)
        (ro, no), ev = _call_with_events(compiled, args, kwargs)
    finally:
        reset_runtime_config()
    assert ev['fx_run_eagerly'] == 0, ev
    assert ev['acl_graph_capture'] > 0, ev
    ref_ro, ref_no = _golden(
        case['input_tensor'], case['residual'], case['gate'], case['gate_bias'], case['gamma'], case['beta'], EPS
    )
    assert_close(ro, ref_ro, 'core-config residual_out')
    assert_close(no, ref_no, 'core-config norm_out')


def test_fused_dit_gate_residual_layernorm_rejects_noncontiguous_input():
    """FlashInfer requires input_tensor/residual contiguous (gate is the strided one)."""
    require_ascend()
    device = get_device()
    big = torch.randn(1, 128, HIDDEN + 1024, dtype=torch.bfloat16, device=device)
    input_tensor = big[:, :, :HIDDEN]  # non-contiguous (row stride HIDDEN+1024)
    assert not input_tensor.is_contiguous()
    residual = torch.randn(1, 128, HIDDEN, dtype=torch.bfloat16, device=device)
    gate = torch.randn(1, 128, 6, HIDDEN, dtype=torch.bfloat16, device=device)[:, :, 2, :]
    gamma = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    beta = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    with pytest.raises(ValueError):
        fused_dit_gate_residual_layernorm_gamma_beta(input_tensor, residual, gate, gamma, beta)


def test_fused_dit_gate_residual_layernorm_empty_input():
    """Empty batch/seqlen returns correctly-shaped empty outputs (no kernel)."""
    require_ascend()
    device = get_device()
    for batch, seqlen in [(0, 768), (2, 0)]:
        shape = (batch, seqlen, HIDDEN)
        x = torch.randn(shape, dtype=torch.bfloat16, device=device)
        r = torch.randn(shape, dtype=torch.bfloat16, device=device)
        g = torch.randn(batch, seqlen, 6, HIDDEN, dtype=torch.bfloat16, device=device)[:, :, 2, :]
        ga = torch.randn(HIDDEN, dtype=torch.float32, device=device)
        be = torch.randn(HIDDEN, dtype=torch.float32, device=device)
        ro, no = fused_dit_gate_residual_layernorm_gamma_beta(x, r, g, ga, be)
        assert ro.shape == shape and no.shape == shape
        assert ro.dtype == torch.bfloat16 and no.dtype == torch.bfloat16
        assert ro.numel() == 0 and no.numel() == 0


def test_fused_dit_gate_residual_layernorm_root_export():
    import cann_ops_tilelang

    assert hasattr(cann_ops_tilelang, 'fused_dit_gate_residual_layernorm_gamma_beta')
    assert hasattr(cann_ops_tilelang, 'fused_dit_gate_residual_layernorm_gamma_beta_bwd')
    assert hasattr(cann_ops_tilelang, 'fused_dit_gate_residual_layernorm_gamma_beta_quant')


def test_fused_dit_gate_residual_layernorm_invalid_contracts():
    """Synced from FlashInfer error tests: dtype, gate stride, quant switch/scale validation."""
    require_ascend()
    device = get_device()
    shape = (1, 128, HIDDEN)
    x = torch.randn(shape, dtype=torch.bfloat16, device=device)
    r = torch.randn(shape, dtype=torch.bfloat16, device=device)
    gate = torch.randn(1, 128, 6, HIDDEN, dtype=torch.bfloat16, device=device)[:, :, 2, :]
    ga = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    be = torch.randn(HIDDEN, dtype=torch.float32, device=device)

    with pytest.raises(ValueError):
        fused_dit_gate_residual_layernorm_gamma_beta(x.float(), r, gate, ga, be)
    bad_gate = torch.randn(1, 128, 3, HIDDEN, dtype=torch.bfloat16, device=device)[:, :, 0:1, :].squeeze(2)
    with pytest.raises(ValueError):
        fused_dit_gate_residual_layernorm_gamma_beta(x, r, bad_gate, ga, be)
    with pytest.raises(ValueError):
        fused_dit_gate_residual_layernorm_gamma_beta_quant(x, r, gate, ga, be, use_nvfp4=True)
    with pytest.raises(ValueError):
        fused_dit_gate_residual_layernorm_gamma_beta_quant(x, r, gate, ga, be, use_mxfp8=True, use_nvfp4=True)
    empty_bias = torch.empty((0, HIDDEN), dtype=torch.float32, device=device)
    with pytest.raises(ValueError):
        fused_dit_gate_residual_layernorm_gamma_beta(x, r, gate, ga, be, gate_bias=empty_bias)
    with pytest.raises(ValueError):
        fused_dit_gate_residual_layernorm_gamma_beta_quant(x, r, gate, ga, be, gate_bias=empty_bias, use_mxfp8=True)


class _BenchInputs(NamedTuple):
    x: torch.Tensor
    r: torch.Tensor
    gate: torch.Tensor
    ga: torch.Tensor
    be: torch.Tensor
    gb: torch.Tensor


def _make_bench_inputs(batch, seqlen):
    device = get_device()
    shape = (batch, seqlen, HIDDEN)
    torch.manual_seed(0)
    x = torch.randn(shape, dtype=torch.bfloat16, device=device)
    r = torch.randn(shape, dtype=torch.bfloat16, device=device)
    gate = torch.randn(batch, seqlen, 6, HIDDEN, dtype=torch.bfloat16, device=device)[:, :, 2, :]
    ga = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    be = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    gb = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    return _BenchInputs(x, r, gate, ga, be, gb)


@pytest.mark.benchmark
@pytest.mark.parametrize('params', [{'batch': 1, 'seqlen': 1920}, {'batch': 4, 'seqlen': 1920}])
def test_fused_dit_gate_residual_layernorm_benchmark(benchmark_timer, benchmark_record, params):
    from tests.testing.numeric import count_bytes

    require_ascend()
    x, r, gate, ga, be, gb = _make_bench_inputs(params['batch'], params['seqlen'])

    def run():
        return fused_dit_gate_residual_layernorm_gamma_beta(x, r, gate, ga, be, gate_bias=gb, epsilon=EPS)

    ro, no = run()
    time_us = benchmark_timer(run)
    num_bytes = count_bytes(x, r, gate, ro, no)
    benchmark_record(
        kernel='fused_dit_gate_residual_layernorm_gamma_beta',
        operation='fwd',
        params=params,
        time_us=time_us,
        bandwidth_gbs=num_bytes / time_us / 1e3,
    )


# ===== Quantized (MXFP8 / NVFP4) output tests =====


def _norm_f32(input_tensor, residual, gate, gate_bias, gamma, beta, input_scale=1.0):
    r = residual.float() + input_tensor.float() * (
        (gate.float() + (0.0 if gate_bias is None else gate_bias.reshape(-1).float())) * input_scale
    )
    residual_out = r.to(torch.bfloat16)
    mean = r.mean(dim=-1, keepdim=True)
    dev = r - mean
    var = (dev * dev).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(var + EPS)
    norm = (r - mean) * rstd * gamma.float() + beta.float()
    return residual_out, norm


def _mxfp8_golden(input_tensor, residual, gate, gate_bias, gamma, beta, input_scale=1.0):
    residual_out, norm = _norm_f32(input_tensor, residual, gate, gate_bias, gamma, beta, input_scale)
    batch, seqlen, d = norm.shape
    nb = d // 32
    nbf = norm.to(torch.bfloat16).float()
    blocks = nbf.view(batch, seqlen, nb, 32)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    # Use a CPU FP64 oracle, independent of the kernel's integer exponent path.
    scaled = amax.cpu().double() / 448.0
    exponent = (torch.ceil(torch.log2(scaled)).clamp(-127, 127) + 127).to(torch.int32)
    exponent = torch.where(torch.isfinite(scaled), exponent, torch.full_like(exponent, 255))
    inverse = torch.exp2(127.0 - exponent.double())
    inverse = torch.where(exponent == 255, torch.full_like(inverse, float('nan')), inverse)
    inverse = inverse.float().to(norm.device)
    q = (blocks * inverse).reshape(batch, seqlen, d).to(torch.float8_e4m3fn)
    norm_out = q.view(torch.uint8).view(torch.int32)

    sf_byte = exponent.squeeze(-1).to(device=norm.device, dtype=torch.uint8)  # [b, s, nb]
    num_m_tiles = (seqlen + 127) // 128
    num_k_tiles = (nb + 3) // 4
    sf = torch.zeros((batch, num_m_tiles, num_k_tiles, 32, 4, 4), dtype=torch.uint8, device=norm.device)
    for bi in range(batch):
        for m in range(seqlen):
            m_tile, outer_m, inner_m = m // 128, m % 32, (m % 128) // 32
            for kk in range(nb):
                sf[bi, m_tile, kk // 4, outer_m, inner_m, kk % 4] = sf_byte[bi, m, kk]
    return residual_out, norm_out, sf, nbf, sf_byte


def _dequant_mxfp8(norm_out, sf_byte):
    batch, seqlen = norm_out.shape[0], norm_out.shape[1]
    q = norm_out.cpu().contiguous().view(torch.uint8).view(torch.float8_e4m3fn).float()
    d = q.numel() // (batch * seqlen)
    nb = d // 32
    q = q.reshape(batch, seqlen, nb, 32)
    scale = torch.pow(2.0, sf_byte.cpu().float().reshape(batch, seqlen, nb) - 127.0)
    return (q * scale.unsqueeze(-1)).reshape(batch, seqlen, nb * 32)


class _QuantInputs(NamedTuple):
    input_tensor: torch.Tensor
    residual: torch.Tensor
    gate: torch.Tensor
    gate_bias: torch.Tensor | None
    gamma: torch.Tensor
    beta: torch.Tensor


def _make(batch, seqlen, gate_bias_mode, seed):
    device = get_device()
    torch.manual_seed(seed)
    shape = (batch, seqlen, HIDDEN)
    input_tensor = torch.randn(shape, dtype=torch.bfloat16, device=device)
    residual = torch.randn(shape, dtype=torch.bfloat16, device=device)
    temb = torch.randn(batch, seqlen, 6, HIDDEN, dtype=torch.bfloat16, device=device)
    gate = temb[:, :, 2, :]
    if gate_bias_mode == 'none':
        gate_bias = None
    elif gate_bias_mode == 'vec':
        gate_bias = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    else:
        gate_bias = torch.randn(1, HIDDEN, dtype=torch.float32, device=device)
    gamma = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    beta = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    return _QuantInputs(input_tensor, residual, gate, gate_bias, gamma, beta)


def _assert_bit_exact(name, actual, expected):
    actual = actual.contiguous()
    expected = expected.contiguous()
    assert actual.shape == expected.shape, (name, actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (name, actual.dtype, expected.dtype)
    if not torch.equal(actual, expected):
        diff = (actual.reshape(-1).to(torch.int64) - expected.reshape(-1).to(torch.int64)).abs()
        raise AssertionError(f'{name}: {int((actual != expected).sum())} mismatches, max {int(diff.max())}')


def _assert_nvfp4_packed_close(name, actual, expected):
    """Allow rare 1-ULP midpoint flips from independent FP32 norm rounding.

    The FP4 quantization threshold is exact; a 1-ULP difference in the forward
    BF16 norm (different FP32 reduction order) can flip one nibble to the
    adjacent E2M1 code. SF bytes and bulk packing are still checked bit-exact.
    """
    actual = actual.contiguous().cpu().to(torch.int64) & 0xFFFFFFFF
    expected = expected.contiguous().cpu().to(torch.int64) & 0xFFFFFFFF
    assert actual.shape == expected.shape, (name, actual.shape, expected.shape)
    codes = torch.stack([(actual >> (4 * i)) & 0xF for i in range(8)], dim=-1).reshape(-1)
    refs = torch.stack([(expected >> (4 * i)) & 0xF for i in range(8)], dim=-1).reshape(-1)
    mismatch = codes != refs
    num_bad = int(mismatch.sum().item())
    limit = max(2, int(codes.numel() // 1_000_000))
    if num_bad > limit:
        raise AssertionError(f'{name}: {num_bad} nibble mismatches exceed limit {limit}')
    if num_bad:
        max_step = int((codes[mismatch] - refs[mismatch]).abs().max().item())
        assert max_step <= 1, f'{name}: non-adjacent E2M1 code delta {max_step}'


_MX_SHAPES = [(1, 128)] if _TEST_LEVEL == 0 else [(1, 128), (2, 256), (1, 768), (2, 1920)]
_NV_SHAPES = [(1, 128)] if _TEST_LEVEL == 0 else [(1, 128), (2, 256), (1, 768), (2, 1920)]


@pytest.mark.parametrize('batch,seqlen', _MX_SHAPES)
@pytest.mark.parametrize('gate_bias_mode', ['none', 'vec', 'row'])
def test_fused_dit_gate_residual_layernorm_mxfp8(batch, seqlen, gate_bias_mode):
    require_ascend()
    inputs = _make(batch, seqlen, gate_bias_mode, seed=batch * 31 + seqlen)
    input_tensor, residual, gate, gate_bias, gamma, beta = inputs
    residual_out, norm_out, sf = fused_dit_gate_residual_layernorm_gamma_beta_quant(
        input_tensor, residual, gate, gamma, beta, gate_bias=gate_bias, epsilon=EPS, use_mxfp8=True
    )
    ref_residual_out, _, ref_sf, ref_norm_bf16, ref_sf_byte = _mxfp8_golden(
        input_tensor, residual, gate, gate_bias, gamma, beta
    )
    assert norm_out.dtype == torch.int32 and norm_out.shape == (batch, seqlen, HIDDEN // 4)
    _assert_bit_exact('residual_out', residual_out, ref_residual_out)
    _assert_bit_exact('sf_out', sf, ref_sf)
    dequant = _dequant_mxfp8(norm_out.cpu(), ref_sf_byte.cpu())
    torch.testing.assert_close(dequant, ref_norm_bf16.cpu(), atol=2e-3, rtol=0.08)


# ---- NVFP4 (FlashInfer ``FP4Converter``) --------------------------------
_E2M1_MAGS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _e2m1_pack(xq):
    """Round f32 to E2M1 (RN, tie->even, satfinite) and pack 8 nibbles/int32 (CUDA order)."""
    # Keep reference encoding independent of asynchronous NPU temporary-buffer reuse.
    xq = xq.cpu()
    d = xq.shape[-1]
    mags = _E2M1_MAGS
    a = xq.abs().clamp(max=6.0)
    idx = (a.unsqueeze(-1) - mags).abs().argmin(-1)
    for j in range(7):
        mid = (mags[j] + mags[j + 1]) / 2
        even = j if j % 2 == 0 else j + 1
        idx = torch.where(a == mid, torch.full_like(idx, even), idx)
    code = (idx | (torch.signbit(xq).to(idx.dtype) << 3)).to(torch.uint8)
    pairs = code.reshape(*xq.shape[:-1], d // 2, 2)
    packed = (pairs[..., 0] | (pairs[..., 1] << 4)).contiguous()
    return packed.view(torch.int32)


def _nvfp4_golden(input_tensor, residual, gate, gate_bias, gamma, beta, gs, input_scale=1.0):
    residual_out, norm = _norm_f32(input_tensor, residual, gate, gate_bias, gamma, beta, input_scale)
    batch, seqlen, d = norm.shape
    nb = d // 16
    nbf = norm.to(torch.bfloat16).float()
    blocks = nbf.view(batch, seqlen, nb, 16)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    sf8 = ((amax * (1.0 / 6.0)) * gs).to(torch.float8_e4m3fn)
    sf_val = sf8.float()
    # Scalar / Tensor uses reciprocal()*scalar in PyTorch, changing FP4 midpoint rounding.
    numerator = torch.full_like(sf_val, gs)
    out_scale = torch.where(sf_val != 0, numerator / sf_val, torch.zeros_like(sf_val))
    norm_out = _e2m1_pack((blocks * out_scale).reshape(batch, seqlen, d))
    sf_byte = sf8.view(torch.uint8).squeeze(-1)
    num_m_tiles = (seqlen + 127) // 128
    num_k_tiles = (nb + 3) // 4
    sf = torch.zeros((batch, num_m_tiles, num_k_tiles, 32, 4, 4), dtype=torch.uint8, device=norm.device)
    for bi in range(batch):
        for m in range(seqlen):
            m_tile, outer_m, inner_m = m // 128, m % 32, (m % 128) // 32
            for kk in range(nb):
                sf[bi, m_tile, kk // 4, outer_m, inner_m, kk % 4] = sf_byte[bi, m, kk]
    return residual_out, norm_out, sf


@pytest.mark.parametrize('batch,seqlen', _NV_SHAPES)
@pytest.mark.parametrize('gate_bias_mode', ['none', 'vec'])
def test_fused_dit_gate_residual_layernorm_nvfp4(batch, seqlen, gate_bias_mode):
    require_ascend()
    inputs = _make(batch, seqlen, gate_bias_mode, seed=batch * 17 + seqlen)
    input_tensor, residual, gate, gate_bias, gamma, beta = inputs
    gs = 0.5
    gsf = torch.tensor([gs], dtype=torch.float32, device=input_tensor.device)
    residual_out, norm_out, sf = fused_dit_gate_residual_layernorm_gamma_beta_quant(
        input_tensor,
        residual,
        gate,
        gamma,
        beta,
        gate_bias=gate_bias,
        epsilon=EPS,
        use_nvfp4=True,
        global_scaling_factor=gsf,
    )
    ref_residual_out, ref_norm_out, ref_sf = _nvfp4_golden(input_tensor, residual, gate, gate_bias, gamma, beta, gs)
    assert norm_out.dtype == torch.int32 and norm_out.shape == (batch, seqlen, HIDDEN // 8)
    _assert_bit_exact('residual_out', residual_out, ref_residual_out)
    _assert_nvfp4_packed_close('norm_out', norm_out, ref_norm_out)
    _assert_bit_exact('sf_out', sf, ref_sf)


# ---- torch.compile (npugraph_ex) graph integration ----------------------
def _graph_events(compiled, args, kwargs):
    with torch.inference_mode(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        out = compiled(*args, **kwargs)
        torch.npu.synchronize()
    events = {event.key: event.count for event in profile.key_averages()}
    return out, {name: events.get(name, 0) for name in _GRAPH_EVENTS}


def _unswizzle_sf(sf, seqlen, nb):
    b = sf.shape[0]
    out = torch.zeros((b, seqlen, nb), dtype=torch.uint8, device=sf.device)
    for bi in range(b):
        for m in range(seqlen):
            m_tile, outer_m, inner_m = m // 128, m % 32, (m % 128) // 32
            for kk in range(nb):
                out[bi, m, kk] = sf[bi, m_tile, kk // 4, outer_m, inner_m, kk % 4]
    return out


def _check_quant_result(mode, ro, no, sf, inputs, gs, iscale):
    """Validate one quantized-output result against the transcribed golden for its inputs."""
    scale = float(iscale.item()) if iscale is not None else 1.0
    if mode == 'mxfp8':
        ref_res, _, ref_sf, nbf, _ = _mxfp8_golden(*inputs, input_scale=scale)
        _assert_bit_exact('residual_out', ro, ref_res)
        _assert_bit_exact('sf_out', sf, ref_sf)
        d = inputs.input_tensor.shape[-1]
        seqlen = inputs.input_tensor.shape[1]
        sf_blocks = _unswizzle_sf(sf.cpu(), seqlen, d // 32)
        torch.testing.assert_close(_dequant_mxfp8(no.cpu(), sf_blocks), nbf.cpu(), atol=2e-3, rtol=0.08)
    else:
        ref_res, ref_norm, ref_sf = _nvfp4_golden(*inputs, float(gs.item()), input_scale=scale)
        _assert_bit_exact('residual_out', ro, ref_res)
        _assert_nvfp4_packed_close('norm_out', no, ref_norm)
        _assert_bit_exact('sf_out', sf, ref_sf)


@pytest.mark.parametrize('mode', ['mxfp8', 'nvfp4'])
def test_fused_dit_gate_residual_layernorm_quant_compile(mode):
    require_ascend()
    device = get_device()
    compiled = torch.compile(
        fused_dit_gate_residual_layernorm_gamma_beta_quant,
        backend='npugraph_ex',
        fullgraph=True,
        dynamic=False,
    )
    inputs = _make(1, 128, 'vec', seed=5)
    input_tensor, residual, gate, gate_bias, gamma, beta = inputs
    gsf = torch.tensor([0.5], dtype=torch.float32, device=device)
    iscale = torch.tensor([1.0], dtype=torch.float32, device=device)
    kwargs = {
        'gate_bias': gate_bias,
        'epsilon': EPS,
        'use_mxfp8': mode == 'mxfp8',
        'use_nvfp4': mode == 'nvfp4',
        'input_global_scaling_factor': iscale,
    }
    if mode == 'nvfp4':
        kwargs['global_scaling_factor'] = gsf
    args = (input_tensor, residual, gate, gamma, beta)

    # round 1: first call
    (ro, no, sf), ev1 = _graph_events(compiled, args, kwargs)
    assert ev1['fx_run_eagerly'] == 0
    assert ev1['acl_graph_capture'] + ev1['acl_graph_replay'] > 0
    _check_quant_result(mode, ro, no, sf, inputs, gsf, iscale)
    del ro, no, sf
    # round 2: same storage, updated data -> replay (no recapture)
    input_tensor.copy_(torch.randn_like(input_tensor))
    residual.copy_(torch.randn_like(residual))
    (ro, no, sf), ev2 = _graph_events(compiled, args, kwargs)
    assert ev2['fx_run_eagerly'] == 0
    assert ev2['acl_graph_capture'] == 0 and ev2['acl_graph_replay'] > 0, ev2
    _check_quant_result(mode, ro, no, sf, inputs, gsf, iscale)
    del ro, no, sf
    # round 3: SAME addresses, ONLY input_global_scaling_factor value updated in place
    #   -> must replay the existing graph (no recapture) and read the new scale
    iscale.fill_(0.5)
    (ro, no, sf), ev3 = _graph_events(compiled, args, kwargs)
    assert ev3['fx_run_eagerly'] == 0
    assert ev3['acl_graph_capture'] == 0 and ev3['acl_graph_replay'] > 0, ev3
    _check_quant_result(mode, ro, no, sf, inputs, gsf, iscale)
    del ro, no, sf
    _check_quant_new_storage(compiled, mode, kwargs, gsf, iscale)


def _check_quant_new_storage(compiled, mode, kwargs, gsf, iscale):
    # round 4: same metadata, new storage (addresses change; may recapture)
    f_inputs = _make(1, 128, 'vec', seed=99)
    f_in, f_res, f_gate, f_gb, f_ga, f_be = f_inputs
    fargs = (f_in, f_res, f_gate, f_ga, f_be)
    fkwargs = dict(kwargs)
    fkwargs['gate_bias'] = f_gb
    (ro, no, sf), ev4 = _graph_events(compiled, fargs, fkwargs)
    assert ev4['fx_run_eagerly'] == 0
    _check_quant_result(mode, ro, no, sf, f_inputs, gsf, iscale)
    del ro, no, sf
    # round 5 (nvfp4): SAME addresses, ONLY global_scaling_factor updated -> replay
    if mode == 'nvfp4':
        gsf.fill_(0.25)
        (ro, no, sf), ev5 = _graph_events(compiled, fargs, fkwargs)
        assert ev5['fx_run_eagerly'] == 0
        assert ev5['acl_graph_capture'] == 0 and ev5['acl_graph_replay'] > 0, ev5
        _check_quant_result(mode, ro, no, sf, f_inputs, gsf, iscale)
        del ro, no, sf


def test_fused_dit_gate_residual_layernorm_quant_opcheck():
    require_ascend()
    inputs = _make(1, 128, 'vec', seed=9)
    input_tensor, residual, gate, gate_bias, gamma, beta = inputs
    args = (input_tensor, residual, gate, gamma, beta)
    kwargs = {'gate_bias': gate_bias, 'epsilon': EPS, 'use_mxfp8': True}
    torch.library.opcheck(
        fused_dit_gate_residual_layernorm_gamma_beta_quant,
        args,
        kwargs=kwargs,
        test_utils=('test_schema', 'test_faketensor'),
    )


@pytest.mark.parametrize('mode', ['mxfp8', 'nvfp4'])
def test_fused_dit_gate_residual_layernorm_quant_empty_input(mode):
    """Empty batch returns correctly-shaped empty packed outputs (no kernel)."""
    require_ascend()
    device = get_device()
    batch, seqlen = 0, 128
    shape = (batch, seqlen, HIDDEN)
    x = torch.randn(shape, dtype=torch.bfloat16, device=device)
    r = torch.randn(shape, dtype=torch.bfloat16, device=device)
    g = torch.randn(batch, seqlen, 6, HIDDEN, dtype=torch.bfloat16, device=device)[:, :, 2, :]
    ga = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    be = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    kwargs = {'use_mxfp8': mode == 'mxfp8', 'use_nvfp4': mode == 'nvfp4'}
    if mode == 'nvfp4':
        kwargs['global_scaling_factor'] = torch.tensor([0.5], dtype=torch.float32, device=device)
    ro, no, sf = fused_dit_gate_residual_layernorm_gamma_beta_quant(x, r, g, ga, be, **kwargs)
    words = 4 if mode == 'mxfp8' else 8
    assert ro.shape == shape and no.shape == (batch, seqlen, HIDDEN // words)
    assert ro.numel() == 0 and no.numel() == 0 and sf.numel() == 0


def test_fused_dit_gate_residual_layernorm_invalid_gamma_beta():
    """gamma/beta must be float32 on the input_tensor device with unit stride (dense [d])."""
    require_ascend()
    device = get_device()
    shape = (1, 128, HIDDEN)
    x = torch.randn(shape, dtype=torch.bfloat16, device=device)
    r = torch.randn(shape, dtype=torch.bfloat16, device=device)
    g = torch.randn(1, 128, 6, HIDDEN, dtype=torch.bfloat16, device=device)[:, :, 2, :]
    gamma = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    beta = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    gamma_cpu = torch.randn(HIDDEN, dtype=torch.float32)
    # TileLang adapters report device mismatches as RuntimeError or ValueError.
    with pytest.raises((RuntimeError, ValueError), match='device.*mismatch'):
        fused_dit_gate_residual_layernorm_gamma_beta(x, r, g, gamma_cpu, beta)
    big = torch.randn(2 * HIDDEN, dtype=torch.float32, device=device)
    gamma_nc = big[::2]  # shape (HIDDEN,), stride 2 -> non-contiguous
    assert not gamma_nc.is_contiguous()
    with pytest.raises(ValueError):
        fused_dit_gate_residual_layernorm_gamma_beta(x, r, g, gamma_nc, beta)
    with pytest.raises(ValueError):
        fused_dit_gate_residual_layernorm_gamma_beta(x, r, g, gamma, big[::2])


def test_fused_dit_gate_residual_layernorm_hidden_dim_scope():
    """Accepts hidden dims that are multiples of 64 (>= the WAN 3072), rejects others."""
    require_ascend()
    device = get_device()
    d = 512  # valid non-3072 multiple of 64
    shape = (1, 64, d)
    torch.manual_seed(1)
    x = torch.randn(shape, dtype=torch.bfloat16, device=device)
    r = torch.randn(shape, dtype=torch.bfloat16, device=device)
    g = torch.randn(1, 64, 6, d, dtype=torch.bfloat16, device=device)[:, :, 2, :]
    ga = torch.randn(d, dtype=torch.float32, device=device)
    be = torch.randn(d, dtype=torch.float32, device=device)
    ro, no = fused_dit_gate_residual_layernorm_gamma_beta(x, r, g, ga, be)
    ref_ro, ref_no = _golden(x, r, g, None, ga, be, EPS)
    assert_close(ro, ref_ro, 'hidden512 residual_out')
    assert_close(no, ref_no, 'hidden512 norm_out')

    # invalid hidden dims (not multiple of 64 for bf16; not multiple of 128 for quant)
    bad = 100
    xb = torch.randn(1, 16, bad, dtype=torch.bfloat16, device=device)
    rb = torch.randn_like(xb)
    gb = torch.randn(1, 16, 6, bad, dtype=torch.bfloat16, device=device)[:, :, 2, :]
    gab = torch.randn(bad, dtype=torch.float32, device=device)
    beb = torch.randn(bad, dtype=torch.float32, device=device)
    with pytest.raises(ValueError):
        fused_dit_gate_residual_layernorm_gamma_beta(xb, rb, gb, gab, beb)

    dq = 192  # multiple of 64 but not of 128 -> rejected for quant
    xq = torch.randn(1, 16, dq, dtype=torch.bfloat16, device=device)
    rq = torch.randn_like(xq)
    gq = torch.randn(1, 16, 6, dq, dtype=torch.bfloat16, device=device)[:, :, 2, :]
    gaq = torch.randn(dq, dtype=torch.float32, device=device)
    beq = torch.randn(dq, dtype=torch.float32, device=device)
    with pytest.raises(ValueError):
        fused_dit_gate_residual_layernorm_gamma_beta_quant(xq, rq, gq, gaq, beq, use_mxfp8=True)


def _record_dit_core_counts(factory, monkeypatch):
    seen = []
    original = factory.get_tir

    def record(*args, **kwargs):
        tir = original(*args, **kwargs)
        binding = re.search(r'thread_binding\((\d+)', tir.script())
        assert binding is not None
        seen.append(int(binding.group(1)))
        return tir

    monkeypatch.setattr(factory, 'get_tir', record)
    return seen


@pytest.mark.parametrize('mode', ['mxfp8', 'nvfp4'])
def test_fused_dit_gate_residual_layernorm_quant_compile_core_config(mode, monkeypatch):
    """Core-count/env switches: recapture on change, replay on same/invalid, numeric checks each round."""
    require_ascend()
    from cann_ops_tilelang.normalization import fused_dit_gate_residual_layernorm_kernel as kern

    factory = (
        kern.get_fused_dit_gate_residual_layernorm_gamma_beta_quant_mxfp8_kernel
        if mode == 'mxfp8'
        else kern.get_fused_dit_gate_residual_layernorm_gamma_beta_quant_nvfp4_kernel
    )
    seen = _record_dit_core_counts(factory, monkeypatch)
    device = get_device()
    inputs = _make(1, 128, 'vec', seed=7)
    input_tensor, residual, gate, gate_bias, gamma, beta = inputs
    gsf = torch.tensor([0.5], dtype=torch.float32, device=device)
    iscale = torch.tensor([1.0], dtype=torch.float32, device=device)
    compiled = torch.compile(
        fused_dit_gate_residual_layernorm_gamma_beta_quant,
        backend='npugraph_ex',
        fullgraph=True,
        dynamic=False,
    )
    args = (input_tensor, residual, gate, gamma, beta)
    kwargs = {
        'gate_bias': gate_bias,
        'epsilon': EPS,
        'use_mxfp8': mode == 'mxfp8',
        'use_nvfp4': mode == 'nvfp4',
        'input_global_scaling_factor': iscale,
    }
    if mode == 'nvfp4':
        kwargs['global_scaling_factor'] = gsf
    default_cores = get_num_vector_cores()
    detected = get_num_ai_cores()

    def _call():
        (ro, no, sf), ev = _graph_events(compiled, args, kwargs)
        assert ev['fx_run_eagerly'] == 0, ev
        _check_quant_result(mode, ro, no, sf, inputs, gsf, iscale)
        del ro, no, sf
        return ev

    try:
        _check_dit_core_transitions(_call, seen, detected, default_cores, monkeypatch)
    finally:
        reset_runtime_config()


def _check_dit_core_transitions(call, seen, detected, default_cores, monkeypatch):
    from cann_ops_tilelang.config import clear_runtime_caches

    ev = call()
    assert ev['acl_graph_capture'] or ev['acl_graph_replay']
    # changed -> recapture, factory sees new cores (fresh count)
    set_num_ai_cores(detected - 1)
    assert get_num_vector_cores() == default_cores - 2
    ev = call()
    assert ev['acl_graph_capture'] > 0 and seen[-1] == default_cores - 2, ev
    # same value repeated -> no reset/recompile, replay
    n = len(seen)
    set_num_ai_cores(detected - 1)
    ev = call()
    assert ev['acl_graph_capture'] == 0 and ev['acl_graph_replay'] > 0 and len(seen) == n, ev
    # invalid -> raises, config/cache retained -> replay, no recompile
    n = len(seen)
    with pytest.raises(ValueError):
        set_num_ai_cores(detected + 1)
    assert get_num_vector_cores() == default_cores - 2
    ev = call()
    assert ev['acl_graph_capture'] == 0 and ev['acl_graph_replay'] > 0 and len(seen) == n, ev
    # reset -> default cores, recapture
    reset_runtime_config()
    ev = call()
    assert ev['acl_graph_capture'] > 0 and get_num_vector_cores() == default_cores, ev
    # env var add / change / remove (via config API); fresh core counts for forensic
    if default_cores >= 6:
        e1, e2 = default_cores - 2, default_cores - 3
        monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', str(e1))
        clear_runtime_caches()
        ev = call()
        assert ev['acl_graph_capture'] > 0 and seen[-1] == e1, ev
        monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', str(e2))
        clear_runtime_caches()
        ev = call()
        assert ev['acl_graph_capture'] > 0 and seen[-1] == e2, ev
        monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        clear_runtime_caches()
        ev = call()
        assert ev['acl_graph_capture'] > 0 and get_num_vector_cores() == default_cores, ev


@pytest.mark.benchmark
@pytest.mark.parametrize('mode', ['mxfp8', 'nvfp4'])
@pytest.mark.parametrize('params', [{'batch': 1, 'seqlen': 1920}, {'batch': 4, 'seqlen': 1920}])
def test_fused_dit_gate_residual_layernorm_quant_benchmark(benchmark_timer, benchmark_record, mode, params):
    from tests.testing.numeric import count_bytes

    require_ascend()
    device = get_device()
    x, r, gate, ga, be, gb = _make_bench_inputs(params['batch'], params['seqlen'])
    kwargs = {'gate_bias': gb, 'epsilon': EPS, 'use_mxfp8': mode == 'mxfp8', 'use_nvfp4': mode == 'nvfp4'}
    if mode == 'nvfp4':
        kwargs['global_scaling_factor'] = torch.tensor([0.5], dtype=torch.float32, device=device)

    def run():
        return fused_dit_gate_residual_layernorm_gamma_beta_quant(x, r, gate, ga, be, **kwargs)

    ro, no, sf = run()
    time_us = benchmark_timer(run)
    num_bytes = count_bytes(x, r, gate, ro, no, sf)
    benchmark_record(
        kernel='fused_dit_gate_residual_layernorm_gamma_beta_quant',
        operation=f'fwd_{mode}',
        params=params,
        time_us=time_us,
        bandwidth_gbs=num_bytes / time_us / 1e3,
    )


# ===== Backward (BF16 path) =====
_BWD_SHAPES = [(1, 128)] if _TEST_LEVEL == 0 else [(1, 128), (2, 256)]


class _BackwardTestInputs(NamedTuple):
    input_tensor: torch.Tensor
    residual: torch.Tensor
    gate: torch.Tensor
    gate_bias: torch.Tensor | None
    gamma: torch.Tensor
    beta: torch.Tensor
    grad_residual_out: torch.Tensor
    grad_norm_out: torch.Tensor


class _BackwardTestGradients(NamedTuple):
    grad_input: torch.Tensor
    grad_residual: torch.Tensor
    grad_gate: torch.Tensor
    grad_gate_bias: torch.Tensor | None
    grad_gamma: torch.Tensor
    grad_beta: torch.Tensor


def _make_bwd_inputs(batch, seqlen, gate_bias_mode, seed, strided=True, hidden=HIDDEN):
    device = get_device()
    torch.manual_seed(seed)
    shape = (batch, seqlen, hidden)
    x = torch.randn(shape, dtype=torch.bfloat16, device=device)
    r = torch.randn(shape, dtype=torch.bfloat16, device=device)
    if strided:
        gate = torch.randn(batch, seqlen, 6, hidden, dtype=torch.bfloat16, device=device)[:, :, 2, :]
    else:
        gate = torch.randn(shape, dtype=torch.bfloat16, device=device)
    if gate_bias_mode == 'none':
        gb = None
    elif gate_bias_mode == 'vec':
        gb = torch.randn(hidden, dtype=torch.float32, device=device)
    elif gate_bias_mode == 'multirow':
        gb = torch.randn(2, hidden, dtype=torch.float32, device=device)
    else:
        gb = torch.randn(1, hidden, dtype=torch.float32, device=device)
    ga = torch.randn(hidden, dtype=torch.float32, device=device)
    be = torch.randn(hidden, dtype=torch.float32, device=device)
    gro = torch.randn(shape, dtype=torch.bfloat16, device=device)
    gno = torch.randn(shape, dtype=torch.bfloat16, device=device)
    return _BackwardTestInputs(x, r, gate, gb, ga, be, gro, gno)


def _bwd_golden(gro, gno, x, r, gate, ga, be, gb, epsilon=EPS, input_scale=1.0):
    """FP32 autograd golden matching the BF16 forward's straight-through outputs."""
    d = x.shape[2]
    xf = x.detach().float().requires_grad_(True)
    rf = r.detach().float().requires_grad_(True)
    gf = gate.detach().float().requires_grad_(True)
    gaf = ga.detach().float().requires_grad_(True)
    bef = be.detach().float().requires_grad_(True)
    gbf = None if gb is None else gb.detach().reshape(-1)[:d].float().requires_grad_(True)
    gate_scaled = (gf + (0.0 if gbf is None else gbf)) * input_scale
    fused = rf + xf * gate_scaled
    mean = fused.mean(dim=-1, keepdim=True)
    dev = fused - mean
    var = (dev * dev).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(var + epsilon)
    norm = (dev * rstd) * gaf + bef
    res_out = fused.to(torch.bfloat16)
    norm_out = norm.to(torch.bfloat16)
    loss = (res_out.float() * gro.float()).sum() + (norm_out.float() * gno.float()).sum()
    loss.backward()
    return _BackwardTestGradients(xf.grad, rf.grad, gf.grad, None if gbf is None else gbf.grad, gaf.grad, bef.grad)


def _assert_bwd_bf16_grad(name, actual, expected, shape):
    assert actual.shape == shape, (name, actual.shape)
    assert actual.dtype == torch.bfloat16, (name, actual.dtype)
    try:
        torch.testing.assert_close(actual.float(), expected.float(), atol=4e-3, rtol=1e-2)
    except AssertionError as err:
        raise AssertionError(f'{name}: {err}') from err


def _assert_bwd_fp32_grad(name, actual, expected, shape):
    assert actual.shape == shape and actual.dtype == torch.float32, (name, actual.shape, actual.dtype)
    try:
        torch.testing.assert_close(actual.float(), expected.float(), atol=1e-4, rtol=1e-4)
    except AssertionError as err:
        raise AssertionError(f'{name}: {err}') from err


def _check_bwd_result(outs, refs, x, gb, name=''):
    gi, gr, gg, ggb, ggamma, gbet = outs
    egi, egr, egg, egb, egga, egbe = refs
    _assert_bwd_bf16_grad(f'{name} grad_input', gi, egi, x.shape)
    _assert_bwd_bf16_grad(f'{name} grad_residual', gr, egr, x.shape)
    _assert_bwd_bf16_grad(f'{name} grad_gate', gg, egg, x.shape)
    d = x.shape[2]
    _assert_bwd_fp32_grad(f'{name} grad_gamma', ggamma, egga, (d,))
    _assert_bwd_fp32_grad(f'{name} grad_beta', gbet, egbe, (d,))
    if gb is None:
        assert ggb is None, (name, 'grad_gate_bias should be None')
        return
    assert ggb is not None and ggb.shape == gb.shape and ggb.dtype == torch.float32, (
        name,
        'grad_gate_bias meta',
        None if ggb is None else (ggb.shape, ggb.dtype),
    )
    flat = ggb.reshape(-1).float()
    try:
        torch.testing.assert_close(flat[:d], egb.float(), atol=1e-4, rtol=1e-4)
    except AssertionError as err:
        raise AssertionError(f'{name} grad_gate_bias: {err}') from err
    if flat.numel() > d:
        assert bool((flat[d:] == 0).all()), (name, 'unused grad_gate_bias trailing elements must be zero')


@pytest.mark.parametrize('strided', [True, False])
@pytest.mark.parametrize('gate_bias_mode', ['none', 'vec', 'row'])
@pytest.mark.parametrize('batch,seqlen', _BWD_SHAPES)
def test_fused_dit_gate_residual_layernorm_bwd(batch, seqlen, gate_bias_mode, strided):
    require_ascend()
    x, r, gate, gb, ga, be, gro, gno = _make_bwd_inputs(
        batch, seqlen, gate_bias_mode, seed=batch * 13 + seqlen, strided=strided
    )
    refs = _bwd_golden(gro, gno, x, r, gate, ga, be, gb)
    outs = fused_dit_gate_residual_layernorm_gamma_beta_bwd(gro, gno, x, r, gate, ga, be, gate_bias=gb, epsilon=EPS)
    _check_bwd_result(outs, refs, x, gb, name=f'{batch}x{seqlen}-{gate_bias_mode}-strided{strided}')


def test_fused_dit_gate_residual_layernorm_bwd_input_global_scaling_factor():
    require_ascend()
    device = get_device()
    x, r, gate, gb, ga, be, gro, gno = _make_bwd_inputs(1, 128, 'vec', seed=21, strided=True)
    iscale = torch.tensor([0.5], dtype=torch.float32, device=device)
    refs = _bwd_golden(gro, gno, x, r, gate, ga, be, gb, input_scale=float(iscale.item()))
    outs = fused_dit_gate_residual_layernorm_gamma_beta_bwd(
        gro, gno, x, r, gate, ga, be, gate_bias=gb, epsilon=EPS, input_global_scaling_factor=iscale
    )
    _check_bwd_result(outs, refs, x, gb, name='input_global_scaling_factor')


@pytest.mark.parametrize('gate_bias_mode', ['none', 'vec', 'multirow'])
def test_fused_dit_gate_residual_layernorm_bwd_compile(gate_bias_mode):
    require_ascend()
    device = get_device()
    compiled = torch.compile(
        fused_dit_gate_residual_layernorm_gamma_beta_bwd,
        backend='npugraph_ex',
        fullgraph=True,
        dynamic=False,
    )
    x, r, gate, gb, ga, be, gro, gno = _make_bwd_inputs(1, 128, gate_bias_mode, seed=31, strided=True)
    iscale = torch.tensor([1.0], dtype=torch.float32, device=device)
    args = (gro, gno, x, r, gate, ga, be)
    kwargs = {'gate_bias': gb, 'epsilon': EPS, 'input_global_scaling_factor': iscale}

    def run_and_check(tag):
        outs, ev = _graph_events(compiled, args, kwargs)
        assert ev['fx_run_eagerly'] == 0, (tag, ev)
        refs = _bwd_golden(gro, gno, x, r, gate, ga, be, gb, input_scale=float(iscale.item()))
        _check_bwd_result(outs, refs, x, gb, name=tag)
        del outs, refs
        return ev

    ev1 = run_and_check('round1')
    assert ev1['acl_graph_capture'] + ev1['acl_graph_replay'] > 0
    x.copy_(torch.randn_like(x))
    r.copy_(torch.randn_like(r))
    gate.copy_(torch.randn_like(gate))
    gro.copy_(torch.randn_like(gro))
    gno.copy_(torch.randn_like(gno))
    ga.add_(0.125)
    if gb is not None:
        gb.mul_(-0.5)
    ev2 = run_and_check('round2')
    assert ev2['acl_graph_capture'] == 0 and ev2['acl_graph_replay'] > 0, ev2
    iscale.fill_(0.5)
    ev3 = run_and_check('round3-iscale')
    assert ev3['acl_graph_capture'] == 0 and ev3['acl_graph_replay'] > 0, ev3
    nx, nr, ngate, ngb, nga, nbe, ngro, ngno = _make_bwd_inputs(1, 128, gate_bias_mode, seed=37, strided=True)
    nargs = (ngro, ngno, nx, nr, ngate, nga, nbe)
    nkwargs = {'gate_bias': ngb, 'epsilon': EPS, 'input_global_scaling_factor': iscale}
    outs, ev4 = _graph_events(compiled, nargs, nkwargs)
    assert ev4['fx_run_eagerly'] == 0, ev4
    refs = _bwd_golden(ngro, ngno, nx, nr, ngate, nga, nbe, ngb, input_scale=float(iscale.item()))
    _check_bwd_result(outs, refs, nx, ngb, name='round4-new-storage')


def test_fused_dit_gate_residual_layernorm_bwd_opcheck():
    require_ascend()
    x, r, gate, gb, ga, be, gro, gno = _make_bwd_inputs(1, 128, 'vec', seed=41, strided=True)
    args = (gro, gno, x, r, gate, ga, be)
    kwargs = {'gate_bias': gb, 'epsilon': EPS}
    torch.library.opcheck(
        fused_dit_gate_residual_layernorm_gamma_beta_bwd,
        args,
        kwargs=kwargs,
        test_utils=('test_schema', 'test_faketensor'),
    )


def _check_bwd_empty_case(batch, seqlen, gate_bias_mode):
    device = get_device()
    shape = (batch, seqlen, HIDDEN)
    x = torch.randn(shape, dtype=torch.bfloat16, device=device)
    r = torch.randn(shape, dtype=torch.bfloat16, device=device)
    gate = torch.randn(batch, seqlen, 6, HIDDEN, dtype=torch.bfloat16, device=device)[:, :, 2, :]
    ga = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    be = torch.randn(HIDDEN, dtype=torch.float32, device=device)
    gb = torch.randn(1, HIDDEN, dtype=torch.float32, device=device) if gate_bias_mode == 'vec' else None
    gro = torch.empty(shape, dtype=torch.bfloat16, device=device)
    gno = torch.empty(shape, dtype=torch.bfloat16, device=device)
    outs = fused_dit_gate_residual_layernorm_gamma_beta_bwd(gro, gno, x, r, gate, ga, be, gate_bias=gb, epsilon=EPS)
    gi, gr, gg, ggb, ggamma, gbet = outs
    assert gi.shape == shape and gi.dtype == torch.bfloat16 and gi.numel() == 0
    assert gr.shape == shape and gr.dtype == torch.bfloat16 and gr.numel() == 0
    assert gg.shape == shape and gg.dtype == torch.bfloat16 and gg.numel() == 0
    assert ggamma.shape == (HIDDEN,) and ggamma.dtype == torch.float32 and bool((ggamma == 0).all())
    assert gbet.shape == (HIDDEN,) and gbet.dtype == torch.float32 and bool((gbet == 0).all())
    if gb is None:
        assert ggb is None
    else:
        assert ggb.shape == gb.shape and ggb.dtype == torch.float32 and bool((ggb == 0).all())


@pytest.mark.parametrize('gate_bias_mode', ['none', 'vec'])
def test_fused_dit_gate_residual_layernorm_bwd_empty_input(gate_bias_mode):
    require_ascend()
    _check_bwd_empty_case(0, 128, gate_bias_mode)
    _check_bwd_empty_case(2, 0, gate_bias_mode)


def test_fused_dit_gate_residual_layernorm_bwd_invalid_inputs():
    require_ascend()
    device = get_device()
    x, r, gate, gb, ga, be, gro, gno = _make_bwd_inputs(1, 128, 'vec', seed=43, strided=True)
    with pytest.raises(ValueError):
        fused_dit_gate_residual_layernorm_gamma_beta_bwd(gro.float(), gno, x, r, gate, ga, be, gate_bias=gb)
    with pytest.raises(ValueError):
        fused_dit_gate_residual_layernorm_gamma_beta_bwd(gro[:, :, :-64], gno, x, r, gate, ga, be, gate_bias=gb)
    big = torch.randn(1, 128, HIDDEN + 64, dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError):
        fused_dit_gate_residual_layernorm_gamma_beta_bwd(big[:, :, :HIDDEN], gno, x, r, gate, ga, be, gate_bias=gb)

    wide = torch.zeros((1, 1, HIDDEN + 64), dtype=torch.bfloat16, device=device)
    weights = torch.zeros(HIDDEN + 64, dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match='3072'):
        fused_dit_gate_residual_layernorm_gamma_beta_bwd(wide, wide, wide, wide, wide, weights, weights)


@pytest.mark.benchmark
@pytest.mark.parametrize('params', [{'batch': 1, 'seqlen': 1920}, {'batch': 4, 'seqlen': 1920}])
def test_fused_dit_gate_residual_layernorm_bwd_benchmark(benchmark_timer, benchmark_record, params):
    from tests.testing.numeric import count_bytes

    require_ascend()
    x, r, gate, gb, ga, be, gro, gno = _make_bwd_inputs(params['batch'], params['seqlen'], 'vec', seed=0, strided=True)

    def run():
        return fused_dit_gate_residual_layernorm_gamma_beta_bwd(gro, gno, x, r, gate, ga, be, gate_bias=gb, epsilon=EPS)

    outs = run()
    time_us = benchmark_timer(run)
    num_bytes = count_bytes(gro, gno, x, r, gate, gb, ga, be, *outs)
    benchmark_record(
        kernel='fused_dit_gate_residual_layernorm_gamma_beta_bwd',
        operation='bwd',
        params=params,
        time_us=time_us,
        bandwidth_gbs=num_bytes / time_us / 1e3,
    )


@pytest.mark.parametrize('case', ['single-row', 'tail-multirow-bias', 'constant-row'])
def test_fused_dit_gate_residual_layernorm_bwd_boundaries(case):
    batch, seqlen, bias_mode = (2, 65, 'multirow') if case == 'tail-multirow-bias' else (1, 1, 'none')
    if case == 'constant-row':
        batch, seqlen, bias_mode = 1, 3, 'vec'
    inputs = _make_bwd_inputs(batch, seqlen, bias_mode, seed=51)
    x, residual, gate, bias, gamma, beta, grad_residual, grad_norm = inputs
    if case == 'constant-row':
        x.zero_()
        residual.fill_(1)
        grad_residual.zero_()
    elif case == 'single-row':
        grad_norm.zero_()
    snapshots = tuple(None if value is None else value.clone() for value in inputs)
    refs = _bwd_golden(grad_residual, grad_norm, x, residual, gate, gamma, beta, bias)
    outs = fused_dit_gate_residual_layernorm_gamma_beta_bwd(
        grad_residual, grad_norm, x, residual, gate, gamma, beta, gate_bias=bias
    )
    _check_bwd_result(outs, refs, x, bias, name=case)
    for value, before in zip(inputs, snapshots, strict=True):
        if value is not None:
            assert torch.equal(value, before)


def test_fused_dit_gate_residual_layernorm_bwd_compile_core_config(monkeypatch):
    from cann_ops_tilelang.normalization import fused_dit_gate_residual_layernorm_bwd_kernel as kernel_module

    factory = kernel_module.get_fused_dit_gate_residual_layernorm_gamma_beta_bwd_kernel
    seen = _record_dit_core_counts(factory, monkeypatch)
    inputs = _make_bwd_inputs(1, 128, 'vec', seed=53)
    x, residual, gate, bias, gamma, beta, grad_residual, grad_norm = inputs
    refs = _bwd_golden(grad_residual, grad_norm, x, residual, gate, gamma, beta, bias)
    compiled = torch.compile(
        fused_dit_gate_residual_layernorm_gamma_beta_bwd, backend='npugraph_ex', fullgraph=True, dynamic=False
    )
    args = (grad_residual, grad_norm, x, residual, gate, gamma, beta)

    def call():
        outs, events = _graph_events(compiled, args, {'gate_bias': bias})
        assert events['fx_run_eagerly'] == 0
        _check_bwd_result(outs, refs, x, bias, name='core-config')
        del outs
        return events

    try:
        _check_dit_core_transitions(call, seen, get_num_ai_cores(), get_num_vector_cores(), monkeypatch)
    finally:
        monkeypatch.undo()
        reset_runtime_config()


@pytest.mark.parametrize('hidden', [64, 512])
def test_fused_dit_gate_residual_layernorm_bwd_hidden(hidden):
    require_ascend()
    inputs = _make_bwd_inputs(2, 65, 'vec', seed=61, hidden=hidden)
    _check_bwd_inputs_result(inputs, 'hidden')


def _check_bwd_inputs_result(inputs, name):
    x, residual, gate, bias, gamma, beta, grad_residual, grad_norm = inputs
    refs = _bwd_golden(grad_residual, grad_norm, x, residual, gate, gamma, beta, bias)
    outs = fused_dit_gate_residual_layernorm_gamma_beta_bwd(
        grad_residual, grad_norm, x, residual, gate, gamma, beta, gate_bias=bias
    )
    _check_bwd_result(outs, refs, x, bias, name=name)


@pytest.mark.skipif(_TEST_LEVEL == 0, reason='Production-size gradient reduction is covered at L1/L2')
def test_fused_dit_gate_residual_layernorm_bwd_production():
    require_ascend()
    inputs = _make_bwd_inputs(4, 1920, 'vec', seed=17)
    _check_bwd_inputs_result(inputs, 'production')


@pytest.mark.parametrize('fake', [False, True], ids=['eager', 'fake'])
@pytest.mark.parametrize('invalid', ['empty-bias', 'strided-grad'])
def test_fused_dit_gate_residual_layernorm_bwd_invalid_contract(fake, invalid):
    from contextlib import nullcontext

    from torch._subclasses.fake_tensor import FakeTensorMode

    require_ascend()
    x, residual, gate, bias, gamma, beta, grad_residual, grad_norm = _make_bwd_inputs(1, 2, 'vec', seed=67, hidden=64)
    message = 'at least' if invalid == 'empty-bias' else 'contiguous'
    if invalid == 'empty-bias':
        bias = bias.new_empty((0, 64))
    else:
        grad_residual = grad_residual.new_empty((1, 2, 128))[:, :, ::2]
    context = FakeTensorMode(allow_non_fake_inputs=True) if fake else nullcontext()
    with context, pytest.raises(ValueError, match=message):
        fused_dit_gate_residual_layernorm_gamma_beta_bwd(
            grad_residual, grad_norm, x, residual, gate, gamma, beta, gate_bias=bias
        )


def _singleton_row_stride(tensor):
    batch, seqlen, hidden = tensor.shape
    assert seqlen == 1
    result = torch.empty_strided(tensor.shape, (hidden, 2 * hidden, 1), dtype=tensor.dtype, device=tensor.device)
    result.copy_(tensor)
    assert result.is_contiguous()
    assert result.view(batch, hidden).stride(0) != result.stride(1)
    return result


@torch.inference_mode()
def test_fused_dit_gate_residual_layernorm_nvfp4_singleton_stride():
    require_ascend()
    x, residual, gate, bias, gamma, beta = _make(2, 1, 'none', seed=42)
    scale = torch.ones(1, dtype=torch.float32, device=x.device)
    kwargs = dict(gate_bias=bias, epsilon=EPS, use_nvfp4=True, global_scaling_factor=scale)
    expected = fused_dit_gate_residual_layernorm_gamma_beta_quant(x, residual, gate, gamma, beta, **kwargs)
    actual = fused_dit_gate_residual_layernorm_gamma_beta_quant(
        _singleton_row_stride(x), _singleton_row_stride(residual), gate, gamma, beta, **kwargs
    )
    for name, value, reference in zip(('residual_out', 'norm_out'), actual[:2], expected[:2], strict=True):
        _assert_bit_exact(name, value, reference)
    # Only valid SF entries belong to the output contract; padding is unused.
    _assert_bit_exact('sf_out', _unswizzle_sf(actual[2], 1, HIDDEN // 16), _unswizzle_sf(expected[2], 1, HIDDEN // 16))


def test_fused_dit_gate_residual_layernorm_bwd_singleton_stride():
    require_ascend()
    x, residual, gate, bias, gamma, beta, gro, gno = _make_bwd_inputs(2, 1, 'none', 42, hidden=128)
    inputs = _BackwardTestInputs(
        _singleton_row_stride(x),
        _singleton_row_stride(residual),
        gate,
        bias,
        gamma,
        beta,
        _singleton_row_stride(gro),
        _singleton_row_stride(gno),
    )
    _check_bwd_inputs_result(inputs, 'singleton_stride')


@pytest.mark.parametrize('backward', [False, True], ids=['forward', 'backward'])
def test_fused_dit_gate_residual_layernorm_strided_bias(backward):
    """Device-side bias preparation preserves the first-row contract and input storage."""
    require_ascend()
    x, r, gate, _, gamma, beta, gro, gno = _make_bwd_inputs(1, 3, 'none', seed=73, hidden=128)
    backing = torch.randn((2, 256), dtype=torch.float32, device=x.device)
    bias = backing[:, ::2]
    before = backing.clone()
    if backward:
        expected = _bwd_golden(gro, gno, x, r, gate, gamma, beta, bias)
        result = fused_dit_gate_residual_layernorm_gamma_beta_bwd(gro, gno, x, r, gate, gamma, beta, bias)
        _check_bwd_result(result, expected, x, bias)
    else:
        expected = _golden(x, r, gate, bias[0], gamma, beta, EPS)
        result = fused_dit_gate_residual_layernorm_gamma_beta(x, r, gate, gamma, beta, bias)
        for actual, reference in zip(result, expected, strict=True):
            assert_close(actual, reference)
    torch.testing.assert_close(backing, before, rtol=0, atol=0)


def _dit_boundary_reference(inputs):
    """Independent CPU FP64 oracle for the exactly representable, bias-free fixtures."""
    source = (inputs.input_tensor, inputs.residual, inputs.gate, inputs.gamma, inputs.beta)
    leaves = tuple(value.detach().cpu().double().requires_grad_(True) for value in source)
    x, residual, gate, gamma, beta = leaves
    fused = residual + x * gate
    norm = torch.nn.functional.layer_norm(fused, (x.shape[-1],), gamma, beta, EPS)
    upstream = (inputs.grad_residual_out.cpu().double(), inputs.grad_norm_out.cpu().double())
    gradients = torch.autograd.grad((fused, norm), leaves, upstream)
    expected = _BackwardTestGradients(*gradients[:3], None, *gradients[3:])
    return (fused.detach().bfloat16(), norm.detach().bfloat16()), expected


@pytest.mark.parametrize(
    ('perturb', 'grad_base'),
    [(False, 1.0), (False, 1536.0), (True, 1536.0)],
    ids=['constant', 'constant-large-gradient', 'low-variance'],
)
def test_fused_dit_gate_residual_layernorm_precision_shifted(perturb, grad_base):
    require_ascend()
    inputs = _make_bwd_inputs(1, 1, 'none', seed=83, strided=False, hidden=896)
    x, residual, gate, _, gamma, beta, grad_residual, grad_norm = inputs
    x.zero_()
    residual.fill_(1536.0)
    gate.fill_(1.0 / 128.0)
    gamma.fill_(1.0)
    beta.zero_()
    grad_residual.zero_()
    grad_norm.fill_(grad_base)
    if perturb:
        x[0, 0, 0] = 1.0
        pattern = (torch.arange(896, device=x.device) % 3).float() - 1.0
        grad_norm.add_(pattern * 8.0)
    expected_forward, expected_backward = _dit_boundary_reference(inputs)
    actual_forward = fused_dit_gate_residual_layernorm_gamma_beta(x, residual, gate, gamma, beta)
    for actual, expected in zip(actual_forward, expected_forward, strict=True):
        assert_close(actual.cpu(), expected)
    actual_backward = fused_dit_gate_residual_layernorm_gamma_beta_bwd(
        grad_residual, grad_norm, x, residual, gate, gamma, beta
    )
    cpu_backward = tuple(None if value is None else value.cpu() for value in actual_backward)
    _check_bwd_result(cpu_backward, expected_backward, x, None)
    if not perturb:
        assert torch.count_nonzero(actual_forward[1]).item() == 0
        assert torch.count_nonzero(actual_backward[1]).item() == 0


@pytest.mark.parametrize('mode', ['mxfp8', 'nvfp4'])
def test_fused_dit_gate_residual_layernorm_quant_constant_row(mode):
    require_ascend()
    device = get_device()
    x = torch.zeros((1, 1, 896), dtype=torch.bfloat16, device=device)
    residual = torch.full_like(x, 1536.0)
    gamma = torch.ones(896, dtype=torch.float32, device=device)
    beta = torch.zeros_like(gamma)
    kwargs = {'use_mxfp8': mode == 'mxfp8', 'use_nvfp4': mode == 'nvfp4'}
    if mode == 'nvfp4':
        kwargs['global_scaling_factor'] = torch.ones(1, device=device)
    actual_residual, packed, sf = fused_dit_gate_residual_layernorm_gamma_beta_quant(
        x, residual, x, gamma, beta, **kwargs
    )
    groups = 896 // (16 if mode == 'nvfp4' else 32)
    valid_sf = _unswizzle_sf(sf.cpu(), 1, groups)
    torch.testing.assert_close(actual_residual, residual, rtol=0, atol=0)
    assert torch.count_nonzero(packed).item() == 0
    assert torch.count_nonzero(valid_sf).item() == 0


@pytest.mark.parametrize(
    ('global_scale', 'maximum', 'probe', 'sf_byte', 'packed_byte'),
    [
        (1.25, 7.5, 3.125, 0x3C, 0x57),
        (1.5, 6.25, 2.625, 0x3D, 0x47),
        (1.5, 7.5, 1.5625, 0x3F, 0x27),
    ],
    ids=['midpoint-even', 'above-midpoint', 'fp4-midpoint'],
)
def test_fused_dit_gate_residual_layernorm_nvfp4_rounding_order(global_scale, maximum, probe, sf_byte, packed_byte):
    require_ascend()
    device = get_device()
    x = torch.zeros((1, 1, 128), dtype=torch.bfloat16, device=device)
    gamma = torch.ones(128, dtype=torch.float32, device=device)
    beta = torch.full_like(gamma, maximum)
    beta[1::16] = probe
    scale = torch.tensor([global_scale], dtype=torch.float32, device=device)
    actual = fused_dit_gate_residual_layernorm_gamma_beta_quant(
        x, x, x, gamma, beta, use_nvfp4=True, global_scaling_factor=scale
    )
    golden = _nvfp4_golden(x, x, x, None, gamma, beta, global_scale)
    for _, packed, sf in (actual, golden):
        valid_sf = _unswizzle_sf(sf.cpu(), 1, 8)
        torch.testing.assert_close(valid_sf, torch.full_like(valid_sf, sf_byte), rtol=0, atol=0)
        data = packed.cpu().view(torch.uint8).reshape(-1)
        expected = torch.full_like(data, 0x77)
        expected[::8] = packed_byte
        torch.testing.assert_close(data, expected, rtol=0, atol=0)


def test_fused_dit_gate_residual_layernorm_mxfp8_min_scale():
    """Exercise both sides of the smallest UE8M0 scale without FP32 ratio underflow."""
    require_ascend()
    device = get_device()
    x = torch.zeros((1, 1, 128), dtype=torch.bfloat16, device=device)
    gamma = torch.ones(128, dtype=torch.float32, device=device)
    values = [1.5 * 2**-119, 1.75 * 2**-119, 1.875 * 2**-119, 1.5 * 2**-118]
    beta = torch.tensor(values, dtype=torch.float32, device=device).repeat_interleave(32)
    actual = fused_dit_gate_residual_layernorm_gamma_beta_quant(x, x, x, gamma, beta, use_mxfp8=True)
    golden = _mxfp8_golden(x, x, x, None, gamma, beta)
    expected_sf = torch.tensor([0, 0, 1, 1], dtype=torch.uint8).reshape(1, 1, 4)
    expected_data = torch.tensor([384.0, 448.0, 240.0, 384.0]).repeat_interleave(32)
    expected_data = expected_data.to(torch.float8_e4m3fn).view(torch.int32).reshape(1, 1, 32)
    for _, packed, sf in (actual, golden[:3]):
        torch.testing.assert_close(_unswizzle_sf(sf.cpu(), 1, 4), expected_sf, rtol=0, atol=0)
        torch.testing.assert_close(packed.cpu(), expected_data, rtol=0, atol=0)
