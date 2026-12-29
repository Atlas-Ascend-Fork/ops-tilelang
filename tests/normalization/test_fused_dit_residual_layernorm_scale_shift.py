# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Accuracy, contract and benchmark tests for fused_dit_residual_layernorm_scale_shift.

Golden matches the reference kernel semantics: the residual sum is formed in
FP32 (``residual + input_tensor * input_global_scaling_factor``), ``residual_out`` is its
BF16 rounding, the LayerNorm statistics / adaLN output are computed from the FP32
sum, and quantized outputs quantize the BF16-rounded norm value.
"""

from typing import NamedTuple

import pytest
import torch
import torch_npu  # noqa: F401  (registers the NPU device and npugraph_ex backend)

from cann_ops_tilelang import (
    fused_dit_residual_layernorm_scale_shift,
    fused_dit_residual_layernorm_scale_shift_quant,
)
from cann_ops_tilelang.config import (
    clear_runtime_caches,
    get_device,
    get_num_ai_cores,
    get_num_vector_cores,
    require_ascend,
    reset_runtime_config,
    set_num_ai_cores,
)
from tests.testing.generator import get_test_level
from tests.testing.numeric import count_bytes

pytestmark = pytest.mark.npu

HIDDEN = 3072
EPS = 1e-6

_TEST_LEVEL = get_test_level()
if _TEST_LEVEL == 0:
    _SHAPES = [(1, 1920)]
elif _TEST_LEVEL == 1:
    _SHAPES = [(1, 1920), (1, 768), (2, 1920), (2, 768), (4, 1920)]
else:
    _SHAPES = [(1, 1920), (1, 768), (2, 1920), (2, 768), (4, 1920), (1, 1), (1, 127), (1, 129), (3, 100)]


def assert_close(actual: torch.Tensor, expected: torch.Tensor, name: str = '') -> None:
    msg = (lambda text: f'{name}: {text}') if name else None
    torch.testing.assert_close(actual.float(), expected.float(), atol=4e-3, rtol=1e-2, msg=msg)


def _make_scale_shift(batch, seqlen, device, strided):
    """Build scale/shift tensors; strided mode matches the WAN chunk layout."""
    if strided:
        temb = torch.randn(batch, seqlen, 6, HIDDEN, dtype=torch.bfloat16, device=device)
        tc = temb.chunk(6, dim=2)
        scale = tc[4].squeeze(2)
        shift = tc[3].squeeze(2)
        assert scale.stride(1) == 6 * HIDDEN
    else:
        scale = torch.randn(batch, seqlen, HIDDEN, dtype=torch.bfloat16, device=device)
        shift = torch.randn(batch, seqlen, HIDDEN, dtype=torch.bfloat16, device=device)
        assert scale.stride(1) == HIDDEN
    return scale, shift


def _make_bias(device, bias_mode):
    if bias_mode == 'none':
        return None
    if bias_mode == 'vec':
        return torch.randn(HIDDEN, dtype=torch.float32, device=device)
    return torch.randn(1, HIDDEN, dtype=torch.float32, device=device)


class DitInputs(NamedTuple):
    input_tensor: torch.Tensor
    residual: torch.Tensor | None
    scale: torch.Tensor
    shift: torch.Tensor
    scale_bias: torch.Tensor | None
    shift_bias: torch.Tensor | None


def _make(batch, seqlen, bias_mode, seed, *, strided=True, with_residual=True) -> DitInputs:
    device = get_device()
    torch.manual_seed(seed)
    shape = (batch, seqlen, HIDDEN)
    input_tensor = torch.randn(shape, dtype=torch.bfloat16, device=device)
    residual = torch.randn(shape, dtype=torch.bfloat16, device=device) if with_residual else None
    scale, shift = _make_scale_shift(batch, seqlen, device, strided)
    scale_bias = _make_bias(device, bias_mode)
    shift_bias = _make_bias(device, bias_mode)
    return DitInputs(input_tensor, residual, scale, shift, scale_bias, shift_bias)


def _golden(input_tensor, residual, scale, shift, scale_bias, shift_bias, eps=EPS, input_scale=1.0):
    r = (0.0 if residual is None else residual.float()) + input_tensor.float() * input_scale
    residual_out = r.to(torch.bfloat16)
    mean = r.mean(dim=-1, keepdim=True)
    dev = r - mean
    var = (dev * dev).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(var + eps)
    sc = (scale.float() + (0.0 if scale_bias is None else scale_bias.reshape(-1).float())) + 1.0
    sh = shift.float() + (0.0 if shift_bias is None else shift_bias.reshape(-1).float())
    norm_out = ((dev * rstd) * sc + sh).to(torch.bfloat16)
    return residual_out, norm_out


@pytest.mark.parametrize('batch,seqlen', _SHAPES)
@pytest.mark.parametrize('bias_mode', ['none', 'vec', 'row'])
def test_fused_dit_residual_layernorm_scale_shift_bf16(batch, seqlen, bias_mode):
    require_ascend()
    input_tensor, residual, scale, shift, scale_bias, shift_bias = _make(
        batch, seqlen, bias_mode, seed=batch * 31 + seqlen
    )
    residual_out, norm_out = fused_dit_residual_layernorm_scale_shift(
        input_tensor, scale, shift, residual=residual, scale_bias=scale_bias, shift_bias=shift_bias, epsilon=EPS
    )
    ref_residual_out, ref_norm_out = _golden(input_tensor, residual, scale, shift, scale_bias, shift_bias)
    assert residual_out.dtype == torch.bfloat16 and norm_out.dtype == torch.bfloat16
    assert residual_out.shape == input_tensor.shape and norm_out.shape == input_tensor.shape
    assert torch.equal(residual_out, ref_residual_out)
    assert_close(norm_out, ref_norm_out, 'norm_out')


@pytest.mark.parametrize('batch,seqlen', _SHAPES[:2])
@pytest.mark.parametrize('strided', [True, False], ids=['strided', 'contiguous'])
def test_fused_dit_residual_layernorm_scale_shift_layout(batch, seqlen, strided):
    require_ascend()
    input_tensor, residual, scale, shift, scale_bias, shift_bias = _make(
        batch, seqlen, 'vec', seed=batch * 7 + seqlen, strided=strided
    )
    residual_out, norm_out = fused_dit_residual_layernorm_scale_shift(
        input_tensor, scale, shift, residual=residual, scale_bias=scale_bias, shift_bias=shift_bias, epsilon=EPS
    )
    ref_residual_out, ref_norm_out = _golden(input_tensor, residual, scale, shift, scale_bias, shift_bias)
    assert torch.equal(residual_out, ref_residual_out)
    assert_close(norm_out, ref_norm_out, 'norm_out')


@pytest.mark.parametrize('batch,seqlen', _SHAPES[:2])
def test_fused_dit_residual_layernorm_scale_shift_no_residual(batch, seqlen):
    require_ascend()
    input_tensor, _, scale, shift, scale_bias, shift_bias = _make(
        batch, seqlen, 'vec', seed=batch * 13 + seqlen, with_residual=False
    )
    residual_out, norm_out = fused_dit_residual_layernorm_scale_shift(
        input_tensor, scale, shift, residual=None, scale_bias=scale_bias, shift_bias=shift_bias, epsilon=EPS
    )
    ref_residual_out, ref_norm_out = _golden(input_tensor, None, scale, shift, scale_bias, shift_bias)
    assert torch.equal(residual_out, ref_residual_out)
    assert_close(norm_out, ref_norm_out, 'norm_out')


@pytest.mark.parametrize('batch,seqlen', _SHAPES[:2])
def test_fused_dit_residual_layernorm_scale_shift_input_global_scaling_factor(batch, seqlen):
    require_ascend()
    device = get_device()
    input_tensor, residual, scale, shift, scale_bias, shift_bias = _make(batch, seqlen, 'vec', seed=batch * 3 + seqlen)
    iscale = torch.tensor([0.5], dtype=torch.float32, device=device)
    residual_out, norm_out = fused_dit_residual_layernorm_scale_shift(
        input_tensor,
        scale,
        shift,
        residual=residual,
        scale_bias=scale_bias,
        shift_bias=shift_bias,
        epsilon=EPS,
        input_global_scaling_factor=iscale,
    )
    ref_residual_out, ref_norm_out = _golden(
        input_tensor, residual, scale, shift, scale_bias, shift_bias, input_scale=float(iscale.item())
    )
    assert torch.equal(residual_out, ref_residual_out)
    assert_close(norm_out, ref_norm_out, 'norm_out')


# ---------------------------------------------------------------------------
# torch.compile (npugraph_ex) graph integration
# ---------------------------------------------------------------------------

_GRAPH_EVENTS = ('acl_graph_capture', 'acl_graph_replay', 'fx_run_eagerly')


def _compile_op(op):
    return torch.compile(op, backend='npugraph_ex', fullgraph=True, dynamic=False)


def _call_with_events(compiled, args, kwargs):
    with torch.inference_mode(), torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        result = compiled(*args, **kwargs)
        torch.npu.synchronize()
    events = {event.key: event.count for event in profile.key_averages()}
    return result, {name: events.get(name, 0) for name in _GRAPH_EVENTS}


def _check_bf16(case, bias_mode, name):
    input_tensor, residual, scale, shift = case['input_tensor'], case['residual'], case['scale'], case['shift']
    scale_bias = _make_bias(input_tensor.device, bias_mode) if bias_mode != 'none' else None
    shift_bias = _make_bias(input_tensor.device, bias_mode) if bias_mode != 'none' else None
    kwargs = {'residual': residual, 'scale_bias': scale_bias, 'shift_bias': shift_bias, 'epsilon': EPS}
    compiled = _compile_op(fused_dit_residual_layernorm_scale_shift)
    args = (input_tensor, scale, shift)
    (residual_out, norm_out), _ = _call_with_events(compiled, args, kwargs)
    ref_residual_out, ref_norm_out = _golden(input_tensor, residual, scale, shift, scale_bias, shift_bias)
    assert torch.equal(residual_out, ref_residual_out)
    assert_close(norm_out, ref_norm_out, f'{name} round1 norm_out')
    # Round 2: update data in the same storage.
    case['input_tensor'].copy_(torch.randn_like(case['input_tensor']))
    case['residual'].copy_(torch.randn_like(case['residual']))
    (residual_out, norm_out), _ = _call_with_events(compiled, args, kwargs)
    ref_residual_out, ref_norm_out = _golden(input_tensor, residual, scale, shift, scale_bias, shift_bias)
    assert torch.equal(residual_out, ref_residual_out)
    assert_close(norm_out, ref_norm_out, f'{name} round2 norm_out')
    # Round 3: same metadata, new storage.
    fresh = _make_case(input_tensor.shape[0], input_tensor.shape[1], seed=99)
    args3 = (fresh['input_tensor'], fresh['scale'], fresh['shift'])
    kwargs3 = dict(kwargs)
    kwargs3['residual'] = fresh['residual']
    (residual_out, norm_out), _ = _call_with_events(compiled, args3, kwargs3)
    ref_residual_out, ref_norm_out = _golden(
        fresh['input_tensor'], fresh['residual'], fresh['scale'], fresh['shift'], scale_bias, shift_bias
    )
    assert torch.equal(residual_out, ref_residual_out)
    assert_close(norm_out, ref_norm_out, f'{name} round3 norm_out')


def _make_case(batch, seqlen, seed):
    device = get_device()
    torch.manual_seed(seed)
    shape = (batch, seqlen, HIDDEN)
    input_tensor = torch.randn(shape, dtype=torch.bfloat16, device=device)
    residual = torch.randn(shape, dtype=torch.bfloat16, device=device)
    temb = torch.randn(batch, seqlen, 6, HIDDEN, dtype=torch.bfloat16, device=device)
    tc = temb.chunk(6, dim=2)
    return {
        'input_tensor': input_tensor,
        'residual': residual,
        'temb': temb,
        'scale': tc[4].squeeze(2),
        'shift': tc[3].squeeze(2),
    }


def test_fused_dit_residual_layernorm_scale_shift_compile():
    require_ascend()
    case = _make_case(2, 768, seed=11)
    _check_bf16(case, 'vec', 'compile')

    compiled = _compile_op(fused_dit_residual_layernorm_scale_shift)
    input_tensor, residual, scale, shift = case['input_tensor'], case['residual'], case['scale'], case['shift']
    kwargs = {'residual': residual, 'epsilon': EPS}
    args = (input_tensor, scale, shift)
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


def test_fused_dit_residual_layernorm_scale_shift_compile_no_residual():
    require_ascend()
    case = _make_case(1, 768, seed=13)
    compiled = _compile_op(fused_dit_residual_layernorm_scale_shift)
    args = (case['input_tensor'], case['scale'], case['shift'])
    kwargs = {'residual': None, 'epsilon': EPS}
    (residual_out, norm_out), events = _call_with_events(compiled, args, kwargs)
    assert events['fx_run_eagerly'] == 0
    ref_residual_out, ref_norm_out = _golden(case['input_tensor'], None, case['scale'], case['shift'], None, None)
    assert torch.equal(residual_out, ref_residual_out)
    assert_close(norm_out, ref_norm_out, 'compile_no_residual norm_out')


def _thread_extent(tir) -> int:
    """Extract the first ``thread_binding`` extent from TIR script text."""
    script = tir.script()
    marker = 'thread_binding('
    start = script.find(marker)
    assert start >= 0
    start += len(marker)
    end = start
    while end < len(script) and script[end].isdigit():
        end += 1
    assert end > start
    return int(script[start:end])


def test_fused_dit_residual_layernorm_scale_shift_opcheck():
    require_ascend()
    case = _make_case(1, 768, seed=17)
    args = (case['input_tensor'], case['scale'], case['shift'])
    kwargs = {'residual': case['residual'], 'epsilon': EPS}
    torch.library.opcheck(
        fused_dit_residual_layernorm_scale_shift,
        args,
        kwargs=kwargs,
        test_utils=('test_schema', 'test_faketensor'),
    )


def test_fused_dit_residual_layernorm_scale_shift_compile_core_config(monkeypatch):
    require_ascend()
    seen = _capture_thread_extents(monkeypatch)
    case = _make_case(1, 768, seed=3)
    args = (case['input_tensor'], case['scale'], case['shift'])
    kwargs = {'residual': case['residual'], 'epsilon': EPS}
    compiled = _compile_op(fused_dit_residual_layernorm_scale_shift)

    def _call():
        (ro, no), ev = _call_with_events(compiled, args, kwargs)
        assert ev['fx_run_eagerly'] == 0, ev
        ref_ro, ref_no = _golden(case['input_tensor'], case['residual'], case['scale'], case['shift'], None, None)
        assert torch.equal(ro, ref_ro)
        assert_close(no, ref_no, 'core-config norm_out')
        return ev

    _run_core_config_checks(monkeypatch, seen, _call)


# ---------------------------------------------------------------------------
# Contract / validation
# ---------------------------------------------------------------------------


def test_fused_dit_residual_layernorm_scale_shift_rejects_noncontiguous_input():
    require_ascend()
    device = get_device()
    big = torch.randn(1, 128, HIDDEN + 1024, dtype=torch.bfloat16, device=device)
    input_tensor = big[:, :, :HIDDEN]
    assert not input_tensor.is_contiguous()
    scale, shift = _make_scale_shift(1, 128, device, strided=True)
    with pytest.raises(ValueError):
        fused_dit_residual_layernorm_scale_shift(input_tensor, scale, shift)


def test_fused_dit_residual_layernorm_scale_shift_invalid_inputs():
    require_ascend()
    device = get_device()
    input_tensor, residual, scale, shift, scale_bias, shift_bias = _make(1, 16, 'vec', seed=5)

    with pytest.raises(ValueError):
        fused_dit_residual_layernorm_scale_shift(input_tensor.float(), scale, shift)
    with pytest.raises(ValueError):
        fused_dit_residual_layernorm_scale_shift(input_tensor[:, :, :1536], scale, shift)
    with pytest.raises(ValueError):
        fused_dit_residual_layernorm_scale_shift(input_tensor, scale, shift, epsilon=0.0)
    with pytest.raises(ValueError):
        fused_dit_residual_layernorm_scale_shift(input_tensor, scale, shift, epsilon=float('nan'))
    with pytest.raises(ValueError):
        fused_dit_residual_layernorm_scale_shift(input_tensor, scale, shift, epsilon=1e-50)
    with pytest.raises(ValueError):
        fused_dit_residual_layernorm_scale_shift(input_tensor, scale, shift, epsilon=1e40)
    with pytest.raises(ValueError):
        fused_dit_residual_layernorm_scale_shift(input_tensor, scale, shift, epsilon=5.877471754111438e-39)
    with pytest.raises(ValueError):
        fused_dit_residual_layernorm_scale_shift(input_tensor, scale, shift, residual=residual[:, :, :1536])
    with pytest.raises(ValueError):
        empty_scale = torch.empty((1, 0, HIDDEN), dtype=torch.bfloat16, device=device)
        fused_dit_residual_layernorm_scale_shift(input_tensor, empty_scale, shift)
    with pytest.raises(ValueError):
        fused_dit_residual_layernorm_scale_shift(input_tensor, scale.float(), shift)
    with pytest.raises(ValueError):
        fused_dit_residual_layernorm_scale_shift(input_tensor, scale, shift, scale_bias=scale_bias.to(torch.bfloat16))
    with pytest.raises(ValueError):
        fused_dit_residual_layernorm_scale_shift(input_tensor, scale, shift, scale_bias=scale_bias[:1024])
    # row stride not in {d, 6*d}
    bad_scale = torch.randn(1, 16, 2 * HIDDEN, dtype=torch.bfloat16, device=device)[:, :, :HIDDEN]
    with pytest.raises(ValueError):
        fused_dit_residual_layernorm_scale_shift(input_tensor, bad_scale, shift)
    # 2D scale with batch > 1
    x2 = torch.randn(2, 16, HIDDEN, dtype=torch.bfloat16, device=device)
    scale2, shift2 = _make_scale_shift(2, 16, device, strided=True)
    with pytest.raises(ValueError):
        fused_dit_residual_layernorm_scale_shift(x2, scale2[0], shift2[0])
    # quant validation
    with pytest.raises(ValueError):
        fused_dit_residual_layernorm_scale_shift_quant(input_tensor, scale, shift, use_nvfp4=True, use_mxfp8=True)
    with pytest.raises(ValueError):
        fused_dit_residual_layernorm_scale_shift_quant(input_tensor, scale, shift, use_nvfp4=True)
    with pytest.raises(ValueError):
        fused_dit_residual_layernorm_scale_shift_quant(
            input_tensor, scale, shift, use_nvfp4=True, global_scaling_factor=torch.ones(2, device=device)
        )
    with pytest.raises(ValueError):
        fused_dit_residual_layernorm_scale_shift_quant(
            input_tensor, scale, shift, use_mxfp8=True, input_global_scaling_factor=torch.ones(2, device=device)
        )


def test_fused_dit_residual_layernorm_scale_shift_empty_input():
    require_ascend()
    device = get_device()
    for batch, seqlen in [(0, 768), (2, 0)]:
        shape = (batch, seqlen, HIDDEN)
        input_tensor = torch.randn(shape, dtype=torch.bfloat16, device=device)
        residual = torch.randn(shape, dtype=torch.bfloat16, device=device)
        scale, shift = _make_scale_shift(batch, seqlen, device, strided=True)
        ro, no = fused_dit_residual_layernorm_scale_shift(input_tensor, scale, shift, residual=residual)
        assert ro.shape == shape and no.shape == shape
        assert ro.dtype == torch.bfloat16 and no.dtype == torch.bfloat16
        assert ro.numel() == 0 and no.numel() == 0
        for mode, kwargs in [('mxfp8', {'use_mxfp8': True}), ('nvfp4', {'use_nvfp4': True})]:
            if mode == 'nvfp4':
                kwargs['global_scaling_factor'] = torch.ones(1, dtype=torch.float32, device=device)
            ro, no, sf = fused_dit_residual_layernorm_scale_shift_quant(input_tensor, scale, shift, **kwargs)
            assert ro.numel() == 0 and no.numel() == 0 and sf.numel() == 0


def test_fused_dit_residual_layernorm_scale_shift_root_export():
    import cann_ops_tilelang

    assert hasattr(cann_ops_tilelang, 'fused_dit_residual_layernorm_scale_shift')
    assert hasattr(cann_ops_tilelang, 'fused_dit_residual_layernorm_scale_shift_quant')


# ---------------------------------------------------------------------------
# Quantized (MXFP8 / NVFP4) output tests
# ---------------------------------------------------------------------------


def _norm_f32(input_tensor, residual, scale, shift, scale_bias, shift_bias, input_scale=1.0):
    r = (0.0 if residual is None else residual.float()) + input_tensor.float() * input_scale
    residual_out = r.to(torch.bfloat16)
    mean = r.mean(dim=-1, keepdim=True)
    dev = r - mean
    var = (dev * dev).mean(dim=-1, keepdim=True)
    rstd = torch.rsqrt(var + EPS)
    sc = (scale.float() + (0.0 if scale_bias is None else scale_bias.reshape(-1).float())) + 1.0
    sh = shift.float() + (0.0 if shift_bias is None else shift_bias.reshape(-1).float())
    norm = (dev * rstd) * sc + sh
    return residual_out, norm


def _swizzle_sf(sf_byte, num_k_tiles):
    batch, seqlen, nb = sf_byte.shape
    num_m_tiles = (seqlen + 127) // 128
    sf = torch.zeros((batch, num_m_tiles, num_k_tiles, 32, 4, 4), dtype=torch.uint8, device=sf_byte.device)
    for bi in range(batch):
        for m in range(seqlen):
            m_tile, outer_m, inner_m = m // 128, m % 32, (m % 128) // 32
            for kk in range(nb):
                sf[bi, m_tile, kk // 4, outer_m, inner_m, kk % 4] = sf_byte[bi, m, kk]
    return sf


class MxGolden(NamedTuple):
    residual_out: torch.Tensor
    norm_out: torch.Tensor
    sf_out: torch.Tensor
    norm_bf16: torch.Tensor
    sf_byte: torch.Tensor


def _mxfp8_golden(input_tensor, residual, scale, shift, scale_bias, shift_bias, input_scale=1.0) -> MxGolden:
    residual_out, norm = _norm_f32(input_tensor, residual, scale, shift, scale_bias, shift_bias, input_scale)
    batch, seqlen, d = norm.shape
    nb = d // 32
    nbf = norm.to(torch.bfloat16).float()
    blocks = nbf.view(batch, seqlen, nb, 32)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scaled = (amax * (1.0 / 448.0)).contiguous()
    bits = scaled.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    exponent = (((bits - 1) >> 23) + 1) & 0xFFFFFFFF
    inv_bits = (((254 - exponent) << 23) & 0xFFFFFFFF).to(torch.int32)
    inverse = inv_bits.view(torch.float32)
    q = (blocks * inverse).reshape(batch, seqlen, d).to(torch.float8_e4m3fn)
    norm_out = q.view(torch.uint8).view(torch.int32)
    sf_byte = (exponent & 0xFF).squeeze(-1).to(torch.uint8)
    return MxGolden(residual_out, norm_out, _swizzle_sf(sf_byte, (nb + 3) // 4), nbf, sf_byte)


def _unswizzle_sf(sf, seqlen, nb):
    b = sf.shape[0]
    out = torch.zeros((b, seqlen, nb), dtype=torch.uint8, device=sf.device)
    for bi in range(b):
        for m in range(seqlen):
            m_tile, outer_m, inner_m = m // 128, m % 32, (m % 128) // 32
            for kk in range(nb):
                out[bi, m, kk] = sf[bi, m_tile, kk // 4, outer_m, inner_m, kk % 4]
    return out


def _dequant_mxfp8(norm_out, sf_byte):
    batch, seqlen = norm_out.shape[0], norm_out.shape[1]
    q = norm_out.cpu().contiguous().view(torch.uint8).view(torch.float8_e4m3fn).float()
    d = q.numel() // (batch * seqlen)
    nb = d // 32
    q = q.reshape(batch, seqlen, nb, 32)
    scale = torch.pow(2.0, sf_byte.cpu().float().reshape(batch, seqlen, nb) - 127.0)
    return (q * scale.unsqueeze(-1)).reshape(batch, seqlen, nb * 32)


def _assert_bit_exact(name, actual, expected):
    actual = actual.contiguous()
    expected = expected.contiguous()
    assert actual.shape == expected.shape, (name, actual.shape, expected.shape)
    assert actual.dtype == expected.dtype, (name, actual.dtype, expected.dtype)
    if not torch.equal(actual, expected):
        diff = (actual.reshape(-1).to(torch.int64) - expected.reshape(-1).to(torch.int64)).abs()
        raise AssertionError(f'{name}: {int((actual != expected).sum())} mismatches, max {int(diff.max())}')


_MX_SHAPES = [(1, 128)] if _TEST_LEVEL == 0 else [(1, 128), (2, 256), (1, 768), (1, 1), (1, 127), (1, 129)]
_NV_SHAPES = [(1, 128)] if _TEST_LEVEL == 0 else [(1, 128), (2, 256), (1, 1), (1, 127), (1, 129)]


@pytest.mark.parametrize('batch,seqlen', _MX_SHAPES)
@pytest.mark.parametrize('bias_mode', ['none', 'vec', 'row'])
def test_fused_dit_residual_layernorm_scale_shift_mxfp8(batch, seqlen, bias_mode):
    require_ascend()
    input_tensor, residual, scale, shift, scale_bias, shift_bias = _make(
        batch, seqlen, bias_mode, seed=batch * 31 + seqlen
    )
    residual_out, norm_out, sf = fused_dit_residual_layernorm_scale_shift_quant(
        input_tensor,
        scale,
        shift,
        residual=residual,
        scale_bias=scale_bias,
        shift_bias=shift_bias,
        epsilon=EPS,
        use_mxfp8=True,
    )
    ref = _mxfp8_golden(input_tensor, residual, scale, shift, scale_bias, shift_bias)
    assert norm_out.dtype == torch.int32 and norm_out.shape == (batch, seqlen, HIDDEN // 4)
    _assert_bit_exact('residual_out', residual_out, ref.residual_out)
    _assert_bit_exact('sf_out', sf, ref.sf_out)
    dequant = _dequant_mxfp8(norm_out.cpu(), ref.sf_byte.cpu())
    torch.testing.assert_close(dequant, ref.norm_bf16.cpu(), atol=2e-3, rtol=0.08)


_E2M1_MAGS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def _e2m1_pack(xq):
    d = xq.shape[-1]
    mags = _E2M1_MAGS.to(xq.device)
    a = xq.abs().clamp(max=6.0)
    idx = (a.unsqueeze(-1) - mags).abs().argmin(-1)
    for j in range(7):
        mid = (mags[j] + mags[j + 1]) / 2
        even = j if j % 2 == 0 else j + 1
        idx = torch.where(torch.eq(a, mid), torch.full_like(idx, even), idx)
    code = (idx | ((xq < 0).to(idx.dtype) << 3)).to(torch.uint8)
    pairs = code.reshape(*xq.shape[:-1], d // 2, 2)
    packed = (pairs[..., 0] | (pairs[..., 1] << 4)).contiguous()
    return packed.view(torch.int32)


def _nvfp4_golden(input_tensor, residual, scale, shift, scale_bias, shift_bias, gs, input_scale=1.0):
    residual_out, norm = _norm_f32(input_tensor, residual, scale, shift, scale_bias, shift_bias, input_scale)
    batch, seqlen, d = norm.shape
    nb = d // 16
    nbf = norm.to(torch.bfloat16).float()
    blocks = nbf.view(batch, seqlen, nb, 16)
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    sf8 = (gs * amax * (1.0 / 6.0)).to(torch.float8_e4m3fn)
    sf_val = sf8.float()
    out_scale = torch.where(torch.ne(sf_val, 0), gs / sf_val, torch.zeros_like(sf_val))
    norm_out = _e2m1_pack((blocks * out_scale).reshape(batch, seqlen, d))
    sf_byte = sf8.view(torch.uint8).squeeze(-1)
    return residual_out, norm_out, _swizzle_sf(sf_byte, (nb + 3) // 4)


def test_fused_dit_residual_layernorm_scale_shift_mxfp8_zero_and_low_amplitude():
    require_ascend()
    for amplitude in (0.0, 1e-8):
        input_tensor, residual, scale, shift, scale_bias, shift_bias = _make(1, 16, 'none', seed=7)
        input_tensor.mul_(amplitude)
        residual.zero_()
        scale.zero_()
        shift.zero_()
        residual_out, norm_out, sf = fused_dit_residual_layernorm_scale_shift_quant(
            input_tensor, scale, shift, residual=residual, epsilon=EPS, use_mxfp8=True
        )
        ref = _mxfp8_golden(input_tensor, residual, scale, shift, None, None)
        _assert_bit_exact('residual_out', residual_out, ref.residual_out)
        _assert_bit_exact('norm_out', norm_out, ref.norm_out)
        _assert_bit_exact('sf_out', sf, ref.sf_out)


@pytest.mark.parametrize('batch,seqlen', _NV_SHAPES)
@pytest.mark.parametrize('bias_mode', ['none', 'vec'])
def test_fused_dit_residual_layernorm_scale_shift_nvfp4(batch, seqlen, bias_mode):
    require_ascend()
    input_tensor, residual, scale, shift, scale_bias, shift_bias = _make(
        batch, seqlen, bias_mode, seed=batch * 17 + seqlen
    )
    gs = 0.5
    gsf = torch.tensor([gs], dtype=torch.float32, device=input_tensor.device)
    residual_out, norm_out, sf = fused_dit_residual_layernorm_scale_shift_quant(
        input_tensor,
        scale,
        shift,
        residual=residual,
        scale_bias=scale_bias,
        shift_bias=shift_bias,
        epsilon=EPS,
        use_nvfp4=True,
        global_scaling_factor=gsf,
    )
    ref_residual_out, ref_norm_out, ref_sf = _nvfp4_golden(
        input_tensor, residual, scale, shift, scale_bias, shift_bias, gs
    )
    assert norm_out.dtype == torch.int32 and norm_out.shape == (batch, seqlen, HIDDEN // 8)
    _assert_bit_exact('residual_out', residual_out, ref_residual_out)
    _assert_bit_exact('norm_out', norm_out, ref_norm_out)
    _assert_bit_exact('sf_out', sf, ref_sf)


# ---- quant torch.compile (npugraph_ex) graph integration ----------------


def _check_quant_result(mode, outputs, inputs: DitInputs, gs, iscale):
    ro, no, sf = outputs
    scale_val = float(iscale.item()) if iscale is not None else 1.0
    if mode == 'mxfp8':
        ref = _mxfp8_golden(*inputs, input_scale=scale_val)
        _assert_bit_exact('residual_out', ro, ref.residual_out)
        _assert_bit_exact('sf_out', sf, ref.sf_out)
        sf_blocks = _unswizzle_sf(sf.cpu(), inputs.input_tensor.shape[1], inputs.input_tensor.shape[2] // 32)
        torch.testing.assert_close(_dequant_mxfp8(no.cpu(), sf_blocks), ref.norm_bf16.cpu(), atol=2e-3, rtol=0.08)
    else:
        ref_res, ref_norm, ref_sf = _nvfp4_golden(*inputs, float(gs.item()), input_scale=scale_val)
        _assert_bit_exact('residual_out', ro, ref_res)
        _assert_bit_exact('norm_out', no, ref_norm)
        _assert_bit_exact('sf_out', sf, ref_sf)


def _quant_kwargs(mode, residual, scale_bias, shift_bias, gsf, iscale):
    kwargs = {
        'residual': residual,
        'scale_bias': scale_bias,
        'shift_bias': shift_bias,
        'epsilon': EPS,
        'use_mxfp8': mode == 'mxfp8',
        'use_nvfp4': mode == 'nvfp4',
        'input_global_scaling_factor': iscale,
    }
    if mode == 'nvfp4':
        kwargs['global_scaling_factor'] = gsf
    return kwargs


def _run_quant_checked(mode, compiled, args, kwargs, inputs, gsf, iscale, *, capture=False, replay=False):
    (ro, no, sf), ev = _call_with_events(compiled, args, kwargs)
    assert ev['fx_run_eagerly'] == 0
    if capture:
        assert ev['acl_graph_capture'] + ev['acl_graph_replay'] > 0
    if replay:
        assert ev['acl_graph_capture'] == 0 and ev['acl_graph_replay'] > 0, ev
    _check_quant_result(mode, (ro, no, sf), inputs, gsf, iscale)
    del ro, no, sf
    return ev


def _capture_thread_extents(monkeypatch):
    from cann_ops_tilelang.normalization import fused_dit_residual_layernorm_scale_shift_kernel as kern

    factory = kern.get_fused_dit_residual_layernorm_scale_shift_kernel
    seen = []
    orig = factory.get_tir

    def rec(*a, **k):
        tir = orig(*a, **k)
        seen.append(_thread_extent(tir))
        return tir

    monkeypatch.setattr(factory, 'get_tir', rec)
    return seen


def _run_core_config_checks(monkeypatch, seen, call):
    default_cores = get_num_vector_cores()
    detected = get_num_ai_cores()
    try:
        ev = call()
        assert ev['acl_graph_capture'] or ev['acl_graph_replay']
        set_num_ai_cores(detected - 1)
        assert get_num_vector_cores() == default_cores - 2
        ev = call()
        assert ev['acl_graph_capture'] > 0 and seen[-1] == default_cores - 2, ev
        n = len(seen)
        set_num_ai_cores(detected - 1)
        ev = call()
        assert ev['acl_graph_capture'] == 0 and ev['acl_graph_replay'] > 0 and len(seen) == n, ev
        n = len(seen)
        with pytest.raises(ValueError):
            set_num_ai_cores(detected + 1)
        assert get_num_vector_cores() == default_cores - 2
        ev = call()
        assert ev['acl_graph_capture'] == 0 and ev['acl_graph_replay'] > 0 and len(seen) == n, ev
        reset_runtime_config()
        ev = call()
        assert ev['acl_graph_capture'] > 0 and get_num_vector_cores() == default_cores, ev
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
    finally:
        reset_runtime_config()


@pytest.mark.parametrize('mode', ['mxfp8', 'nvfp4'])
def test_fused_dit_residual_layernorm_scale_shift_quant_compile(mode):
    require_ascend()
    device = get_device()
    compiled = _compile_op(fused_dit_residual_layernorm_scale_shift_quant)
    input_tensor, residual, scale, shift, scale_bias, shift_bias = _make(1, 128, 'vec', seed=5)
    gsf = torch.tensor([0.5], dtype=torch.float32, device=device)
    iscale = torch.tensor([1.0], dtype=torch.float32, device=device)
    kwargs = _quant_kwargs(mode, residual, scale_bias, shift_bias, gsf, iscale)
    args = (input_tensor, scale, shift)
    inputs = DitInputs(input_tensor, residual, scale, shift, scale_bias, shift_bias)
    _run_quant_checked(mode, compiled, args, kwargs, inputs, gsf, iscale, capture=True)

    input_tensor.copy_(torch.randn_like(input_tensor))
    residual.copy_(torch.randn_like(residual))
    _run_quant_checked(mode, compiled, args, kwargs, inputs, gsf, iscale, replay=True)

    iscale.fill_(0.5)
    _run_quant_checked(mode, compiled, args, kwargs, inputs, gsf, iscale, replay=True)

    f_in, f_res, f_scale, f_shift, f_sb, f_tb = _make(1, 128, 'vec', seed=99)
    fargs = (f_in, f_scale, f_shift)
    fkwargs = dict(kwargs)
    fkwargs['residual'] = f_res
    fkwargs['scale_bias'] = f_sb
    fkwargs['shift_bias'] = f_tb
    finputs = DitInputs(f_in, f_res, f_scale, f_shift, f_sb, f_tb)
    _run_quant_checked(mode, compiled, fargs, fkwargs, finputs, gsf, iscale)
    if mode == 'nvfp4':
        gsf.fill_(0.25)
        _run_quant_checked(mode, compiled, fargs, fkwargs, finputs, gsf, iscale, replay=True)


@pytest.mark.parametrize('mode', ['mxfp8', 'nvfp4'])
def test_fused_dit_residual_layernorm_scale_shift_quant_opcheck(mode):
    require_ascend()
    device = get_device()
    input_tensor, residual, scale, shift, scale_bias, shift_bias = _make(1, 128, 'vec', seed=21)
    gsf = torch.tensor([0.5], dtype=torch.float32, device=device) if mode == 'nvfp4' else None
    kwargs = _quant_kwargs(mode, residual, scale_bias, shift_bias, gsf, None)
    args = (input_tensor, scale, shift)
    torch.library.opcheck(
        fused_dit_residual_layernorm_scale_shift_quant,
        args,
        kwargs=kwargs,
        test_utils=('test_schema', 'test_faketensor'),
    )


@pytest.mark.parametrize('mode', ['mxfp8', 'nvfp4'])
def test_fused_dit_residual_layernorm_scale_shift_quant_compile_core_config(mode, monkeypatch):
    require_ascend()
    seen = _capture_thread_extents(monkeypatch)
    device = get_device()
    input_tensor, residual, scale, shift, scale_bias, shift_bias = _make(1, 128, 'vec', seed=7)
    gsf = torch.tensor([0.5], dtype=torch.float32, device=device)
    iscale = torch.tensor([1.0], dtype=torch.float32, device=device)
    compiled = _compile_op(fused_dit_residual_layernorm_scale_shift_quant)
    args = (input_tensor, scale, shift)
    kwargs = _quant_kwargs(mode, residual, scale_bias, shift_bias, gsf, iscale)
    inputs = DitInputs(input_tensor, residual, scale, shift, scale_bias, shift_bias)

    def _call():
        return _run_quant_checked(mode, compiled, args, kwargs, inputs, gsf, iscale)

    _run_core_config_checks(monkeypatch, seen, _call)


# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------


@pytest.mark.benchmark
@pytest.mark.parametrize('params', [{'batch': 1, 'seqlen': 1920}, {'batch': 4, 'seqlen': 1920}])
def test_fused_dit_residual_layernorm_scale_shift_benchmark(benchmark_timer, benchmark_record, params):
    require_ascend()
    batch, seqlen = params['batch'], params['seqlen']
    input_tensor, residual, scale, shift, scale_bias, shift_bias = _make(batch, seqlen, 'vec', seed=1)
    ro, no = fused_dit_residual_layernorm_scale_shift(
        input_tensor, scale, shift, residual=residual, scale_bias=scale_bias, shift_bias=shift_bias, epsilon=EPS
    )

    def run():
        fused_dit_residual_layernorm_scale_shift(
            input_tensor, scale, shift, residual=residual, scale_bias=scale_bias, shift_bias=shift_bias, epsilon=EPS
        )

    time_us = benchmark_timer(run)
    num_bytes = count_bytes(input_tensor, residual, scale, shift, scale_bias, shift_bias, ro, no)
    benchmark_record(
        kernel='fused_dit_residual_layernorm_scale_shift',
        operation='fwd',
        params=params,
        time_us=time_us,
        bandwidth_gbs=num_bytes / time_us / 1e3,
    )


@pytest.mark.benchmark
@pytest.mark.parametrize('mode', ['mxfp8', 'nvfp4'])
@pytest.mark.parametrize('params', [{'batch': 1, 'seqlen': 1920}, {'batch': 4, 'seqlen': 1920}])
def test_fused_dit_residual_layernorm_scale_shift_quant_benchmark(benchmark_timer, benchmark_record, mode, params):
    require_ascend()
    device = get_device()
    batch, seqlen = params['batch'], params['seqlen']
    input_tensor, residual, scale, shift, scale_bias, shift_bias = _make(batch, seqlen, 'vec', seed=2)
    gsf = torch.tensor([0.5], dtype=torch.float32, device=device)
    kwargs = {
        'residual': residual,
        'scale_bias': scale_bias,
        'shift_bias': shift_bias,
        'epsilon': EPS,
        'use_mxfp8': mode == 'mxfp8',
        'use_nvfp4': mode == 'nvfp4',
    }
    if mode == 'nvfp4':
        kwargs['global_scaling_factor'] = gsf
    ro, no, sf = fused_dit_residual_layernorm_scale_shift_quant(input_tensor, scale, shift, **kwargs)

    def run():
        fused_dit_residual_layernorm_scale_shift_quant(input_tensor, scale, shift, **kwargs)

    time_us = benchmark_timer(run)
    num_bytes = count_bytes(input_tensor, residual, scale, shift, scale_bias, shift_bias, ro, no, sf)
    benchmark_record(
        kernel='fused_dit_residual_layernorm_scale_shift_quant',
        operation=f'fwd_{mode}',
        params=params,
        time_us=time_us,
        bandwidth_gbs=num_bytes / time_us / 1e3,
    )
