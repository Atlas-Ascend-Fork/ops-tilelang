# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.
"""Tests for ``fused_dit_gate_residual_layernorm_scale_shift_bwd``.

The TileLang operator is compared with the fp32 autograd reference in
``fused_dit_gate_residual_layernorm_scale_shift_bwd_ref.py`` using atol 4e-3 / rtol 1e-2 for
bf16 outputs and atol = rtol = 1e-4 for fp32 outputs.
"""

import re
from typing import NamedTuple

import pytest
import torch
import torch_npu  # noqa: F401  (registers the NPU device and npugraph_ex backend)

import cann_ops_tilelang
from cann_ops_tilelang.config import (
    get_device,
    get_num_ai_cores,
    get_num_vector_cores,
    reset_runtime_config,
    set_num_ai_cores,
)
from cann_ops_tilelang.normalization import fused_dit_gate_residual_layernorm_scale_shift_bwd_kernel as kernel_module
from tests.normalization.fused_dit_gate_residual_layernorm_scale_shift_bwd_ref import (
    fused_dit_gate_residual_layernorm_scale_shift_bwd_ref,
    make_scale_shift_inputs,
)
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level
from tests.testing.numeric import count_bytes

pytestmark = pytest.mark.npu

_EPS = 1e-6
_HIDDEN = 3072
_TOL = {torch.bfloat16: (4e-3, 1e-2), torch.float32: (1e-4, 1e-4)}
_GRAD_NAMES = (
    'grad_input',
    'grad_residual',
    'grad_gate',
    'grad_scale',
    'grad_shift',
    'grad_gate_bias',
    'grad_scale_bias',
    'grad_shift_bias',
)
_BENCHMARK_SHAPES = [(1, 768), (1, 1920), (2, 768), (2, 1920), (4, 1920)]
_GRAPH_EVENTS = ('acl_graph_capture', 'acl_graph_replay', 'fx_run_eagerly')
_BIAS_FLAGS = {
    'all': (True, True, True),
    'none': (False, False, False),
    'gate': (True, False, False),
    'scale': (False, True, False),
    'shift': (False, False, True),
}


def _params(batch, rows, bias='all', *, hidden=_HIDDEN, strided=1, bias2d=0):
    return {
        'batch': batch,
        'rows': rows,
        'hidden': hidden,
        'bias': bias,
        'strided': strided,
        'bias2d': bias2d,
    }


def generate_test_params(level: int) -> list[dict]:
    shapes = [(1, 768), (1, 1920)]
    params = [_params(batch, rows, bias) for batch, rows in shapes for bias in ('all', 'none')]
    if level >= 1:
        shapes += [(2, 768), (2, 1920), (1, 769)]
        params += [_params(batch, rows, bias) for batch, rows in shapes[2:] for bias in ('all', 'none')]
        params += [_params(1, 768, bias) for bias in ('gate', 'scale', 'shift')]
        params += [_params(1, 768, 'all', strided=0), _params(1, 768, 'all', bias2d=1)]
        params += [_params(2, 1920, 'gate', strided=0, bias2d=1)]
    if level >= 2:
        shapes += [(4, 1920), (1, 17), (3, 5)]
        params += [_params(batch, rows, bias) for batch, rows in shapes[-3:] for bias in ('all', 'none')]
        for hidden in (64, 128, 1024, 3392, 4672):
            params.append(_params(1, 131, 'all', hidden=hidden))
        params += [_params(2, 3, 'gate', strided=0), _params(1, 769, 'none', strided=0)]
    return params


def _make_inputs(params, device):
    with_gate_bias, with_scale_bias, with_shift_bias = _BIAS_FLAGS[params['bias']]
    return make_scale_shift_inputs(
        params['batch'],
        params['rows'],
        hidden=params['hidden'],
        with_gate_bias=with_gate_bias,
        with_scale_bias=with_scale_bias,
        with_shift_bias=with_shift_bias,
        strided=bool(params['strided']),
        bias_2d=bool(params['bias2d']),
        device=device,
    )


class _RowArgs(NamedTuple):
    grad_norm_out: torch.Tensor
    grad_residual_out: torch.Tensor
    x: torch.Tensor
    residual: torch.Tensor
    gate: torch.Tensor
    scale: torch.Tensor
    shift: torch.Tensor


def _row_args(inp):
    return _RowArgs(
        inp['grad_norm_out'],
        inp['grad_residual_out'],
        inp['input'],
        inp['residual'],
        inp['gate'],
        inp['scale'],
        inp['shift'],
    )


def _bias_kwargs(inp, eps):
    return {
        'gate_bias': inp['gate_bias'],
        'scale_bias': inp['scale_bias'],
        'shift_bias': inp['shift_bias'],
        'eps': eps,
    }


def _call(inp, params=None, compiled=None, eps=_EPS):
    fn = compiled if compiled is not None else cann_ops_tilelang.fused_dit_gate_residual_layernorm_scale_shift_bwd
    return fn(*_row_args(inp), **_bias_kwargs(inp, eps))


def _assert_matches_reference(outs, inp, params=None, eps=_EPS):
    ref = fused_dit_gate_residual_layernorm_scale_shift_bwd_ref(*_row_args(inp), **_bias_kwargs(inp, eps))
    assert len(outs) == len(_GRAD_NAMES)
    for name, out, ref_grad in zip(_GRAD_NAMES, outs, (ref[name] for name in _GRAD_NAMES), strict=True):
        assert (out is None) == (ref_grad is None), name
        if out is None:
            continue
        atol, rtol = _TOL[out.dtype]
        try:
            torch.testing.assert_close(out.float().cpu(), ref_grad, rtol=rtol, atol=atol)
        except AssertionError as error:
            raise AssertionError(f'{name}: {error}') from error

    expected_dtypes = (torch.bfloat16,) * 5 + (torch.float32,) * 3
    for out, dtype in zip(outs, expected_dtypes, strict=True):
        if out is not None:
            assert out.dtype == dtype, out.dtype
            assert out.device == inp['input'].device
    for out in outs[:5]:
        assert out.shape == inp['input'].shape
        assert out.is_contiguous()
        assert out.data_ptr() != inp['input'].data_ptr()
        assert out.data_ptr() != inp['grad_norm_out'].data_ptr()
    for out, bias in zip(outs[5:], (inp['gate_bias'], inp['scale_bias'], inp['shift_bias']), strict=True):
        if bias is None:
            assert out is None
        else:
            assert out.shape == bias.shape
            assert out.is_contiguous()
    assert torch.equal(outs[4], inp['grad_norm_out'])


@pytest.mark.parametrize('params', generate_test_params(get_test_level()), ids=make_param_id)
def test_fused_dit_gate_residual_layernorm_scale_shift_bwd(params):
    inp = _make_inputs(params, get_device())
    outs = _call(inp, params)
    torch.npu.synchronize()
    _assert_matches_reference(outs, inp, params)


@pytest.mark.parametrize('shape', [(0, 7), (2, 0)])
def test_fused_dit_gate_residual_layernorm_scale_shift_bwd_empty_input(shape):
    device = get_device()
    inp = make_scale_shift_inputs(shape[0], shape[1], device=device)
    outs = _call(inp)
    for out in outs[:5]:
        assert out.shape == (shape[0], shape[1], _HIDDEN)
        assert out.dtype == torch.bfloat16
        assert out.numel() == 0
    for out, bias in zip(outs[5:], (inp['gate_bias'], inp['scale_bias'], inp['shift_bias']), strict=True):
        assert out is not None and out.shape == bias.shape
        assert out.dtype == torch.float32
        assert torch.equal(out, torch.zeros_like(bias))
    inp_no_bias = make_scale_shift_inputs(
        shape[0], shape[1], with_gate_bias=False, with_scale_bias=False, with_shift_bias=False, device=device
    )
    outs_no_bias = _call(inp_no_bias)
    assert outs_no_bias[5:] == (None, None, None)


def test_fused_dit_gate_residual_layernorm_scale_shift_bwd_no_mutation():
    inp = make_scale_shift_inputs(1, 64, device=get_device())
    before = {name: value.clone() for name, value in inp.items() if value is not None}
    outs = _call(inp)
    _assert_matches_reference(outs, inp)
    for name, value in inp.items():
        if value is not None:
            assert torch.equal(value, before[name]), name


def test_fused_dit_gate_residual_layernorm_scale_shift_bwd_deterministic():
    inp = make_scale_shift_inputs(2, 64, device=get_device(), seed=7)
    first = _call(inp)
    second = _call(inp)
    for name, out, again in zip(_GRAD_NAMES, first, second, strict=True):
        assert (out is None) == (again is None), name
        if out is not None:
            assert torch.equal(out, again), name


def test_fused_dit_gate_residual_layernorm_scale_shift_bwd_constant_row():
    device = get_device()
    shape = (1, 64, _HIDDEN)
    inp = make_scale_shift_inputs(1, 64, device=device)
    inp['input'] = torch.zeros(shape, dtype=torch.bfloat16, device=device)
    inp['residual'] = torch.ones(shape, dtype=torch.bfloat16, device=device)
    inp['gate'] = torch.ones(shape, dtype=torch.bfloat16, device=device)
    inp['scale'] = torch.zeros(shape, dtype=torch.bfloat16, device=device)
    inp['shift'] = torch.zeros(shape, dtype=torch.bfloat16, device=device)
    inp['gate_bias'] = torch.zeros(_HIDDEN, dtype=torch.float32, device=device)
    inp['scale_bias'] = torch.zeros(_HIDDEN, dtype=torch.float32, device=device)
    inp['shift_bias'] = torch.ones(_HIDDEN, dtype=torch.float32, device=device)
    outs = _call(inp, eps=1e-2)
    _assert_matches_reference(outs, inp, eps=1e-2)
    torch.testing.assert_close(outs[3], torch.zeros_like(outs[3]), atol=0.0, rtol=0.0)
    torch.testing.assert_close(outs[5], torch.zeros_like(outs[5]), atol=0.0, rtol=0.0)
    torch.testing.assert_close(outs[6], torch.zeros_like(outs[6]), atol=0.0, rtol=0.0)


def test_fused_dit_gate_residual_layernorm_scale_shift_bwd_overflow_cast():
    device = get_device()
    shape = (1, 1, 64)
    inp = make_scale_shift_inputs(
        1,
        1,
        hidden=64,
        with_gate_bias=False,
        with_scale_bias=False,
        with_shift_bias=False,
        strided=False,
        device=device,
    )
    inp['input'] = torch.full(shape, 1e10, dtype=torch.bfloat16, device=device)
    inp['residual'] = torch.zeros(shape, dtype=torch.bfloat16, device=device)
    inp['gate'] = torch.zeros(shape, dtype=torch.bfloat16, device=device)
    inp['scale'] = torch.zeros(shape, dtype=torch.bfloat16, device=device)
    inp['shift'] = torch.zeros(shape, dtype=torch.bfloat16, device=device)
    inp['grad_norm_out'] = torch.zeros(shape, dtype=torch.bfloat16, device=device)
    inp['grad_residual_out'] = torch.full(shape, 1e30, dtype=torch.bfloat16, device=device)
    outs = _call(inp)
    _assert_matches_reference(outs, inp)
    assert torch.isinf(outs[2]).all()


def test_fused_dit_gate_residual_layernorm_scale_shift_bwd_cancelling_scale_bias():
    device = get_device()
    inp = make_scale_shift_inputs(
        1,
        2,
        hidden=64,
        with_gate_bias=False,
        with_scale_bias=True,
        with_shift_bias=False,
        strided=False,
        device=device,
    )
    inp['scale'] = torch.full_like(inp['scale'], -(2.0**26))
    inp['scale_bias'] = torch.full_like(inp['scale_bias'], 2.0**26)
    outs = _call(inp)
    _assert_matches_reference(outs, inp)


def test_fused_dit_gate_residual_layernorm_scale_shift_bwd_precision_stress():
    device = get_device()
    inp = make_scale_shift_inputs(2, 64, device=device)
    inp['input'] = (inp['input'].float() * 10.0).to(torch.bfloat16)
    inp['residual'] = (inp['residual'].float() * 10.0).to(torch.bfloat16)
    inp['grad_norm_out'] = (inp['grad_norm_out'].float() * 10.0).to(torch.bfloat16)
    outs = _call(inp, eps=1e-5)
    _assert_matches_reference(outs, inp, eps=1e-5)


def _replace(inp: dict, name: str, value) -> None:
    inp[name] = value


def _invalid_tensors():
    def strided_scale(inp):
        return inp['scale'].contiguous()

    def short_row_stride(inp):
        shape = inp['gate'].shape
        return inp['gate'].as_strided(shape, (shape[1] * 1024, 1024, 1), 0)

    def bad_batch_stride(inp):
        shape = inp['gate'].shape
        row_stride = shape[2] * 6
        return inp['gate'].as_strided(shape, (shape[1] * row_stride + 64, row_stride, 1), 0)

    def non_contiguous_bias(inp):
        flat = torch.randn(2 * inp['gate_bias'].numel(), dtype=torch.float32, device=inp['gate_bias'].device)
        return flat[::2].view_as(inp['gate_bias'])

    def too_large_hidden(inp):
        device = inp['input'].device
        return torch.zeros(inp['input'].shape[0], inp['input'].shape[1], 4736, dtype=torch.bfloat16, device=device)

    return {
        'x_not_tensor': (lambda inp: _replace(inp, 'input', [inp['input']]), (TypeError, RuntimeError)),
        'x_dtype': (lambda inp: _replace(inp, 'input', inp['input'].to(torch.float16)), TypeError),
        'x_hidden': (lambda inp: _replace(inp, 'input', inp['input'][:, :, :1000].contiguous()), ValueError),
        'x_hidden_too_large': (lambda inp: _replace(inp, 'input', too_large_hidden(inp)), ValueError),
        'x_ndim': (lambda inp: _replace(inp, 'input', inp['input'][0]), ValueError),
        'x_non_contiguous': (lambda inp: _replace(inp, 'input', inp['input'].transpose(1, 2)), ValueError),
        'grad_shape': (lambda inp: _replace(inp, 'grad_residual_out', inp['grad_residual_out'][:, :4]), ValueError),
        'grad_dtype': (lambda inp: _replace(inp, 'grad_norm_out', inp['grad_norm_out'].float()), TypeError),
        'residual_dtype': (lambda inp: _replace(inp, 'residual', inp['residual'].float()), TypeError),
        'residual_non_contiguous': (
            lambda inp: _replace(inp, 'residual', inp['residual'].transpose(1, 2)),
            ValueError,
        ),
        'gate_dtype': (lambda inp: _replace(inp, 'gate', inp['gate'].float()), TypeError),
        'gate_last_stride': (lambda inp: _replace(inp, 'gate', inp['gate'].transpose(1, 2)), ValueError),
        'gate_row_stride': (lambda inp: _replace(inp, 'gate', short_row_stride(inp)), ValueError),
        'gate_batch_stride': (lambda inp: _replace(inp, 'gate', bad_batch_stride(inp)), ValueError),
        'gate_scale_stride_mismatch': (lambda inp: _replace(inp, 'scale', strided_scale(inp)), ValueError),
        'shift_shape': (lambda inp: _replace(inp, 'shift', inp['shift'][:, :4]), ValueError),
        'gate_bias_dtype': (lambda inp: _replace(inp, 'gate_bias', inp['gate_bias'].bfloat16()), TypeError),
        'scale_bias_shape': (
            lambda inp: _replace(inp, 'scale_bias', inp['scale_bias'].reshape(1, -1)[:, :1536]),
            ValueError,
        ),
        'bias_ndim': (lambda inp: _replace(inp, 'gate_bias', inp['gate_bias'].reshape(1, 1, -1)), ValueError),
        'bias_non_contiguous': (lambda inp: _replace(inp, 'shift_bias', non_contiguous_bias(inp)), ValueError),
    }


@pytest.mark.parametrize('violation', sorted(_invalid_tensors()))
def test_fused_dit_gate_residual_layernorm_scale_shift_bwd_invalid_tensors(violation):
    inp = make_scale_shift_inputs(2, 8, device=get_device())
    corrupt, error = _invalid_tensors()[violation]
    corrupt(inp)
    with pytest.raises(error):
        _call(inp)


@pytest.mark.parametrize('eps', [0.0, -1e-6, float('nan'), float('inf'), 1e-50, 1e-40, 1e50])
def test_fused_dit_gate_residual_layernorm_scale_shift_bwd_invalid_eps(eps):
    inp = make_scale_shift_inputs(1, 8, device=get_device())
    with pytest.raises(ValueError, match='eps must be'):
        _call(inp, eps=eps)


def test_fused_dit_gate_residual_layernorm_scale_shift_bwd_rejects_too_many_rows():
    device = torch.device('meta')
    shape = (1, 2**31, 64)
    tensor = torch.empty(shape, dtype=torch.bfloat16, device=device)
    inp = {
        'grad_norm_out': tensor,
        'grad_residual_out': tensor,
        'input': tensor,
        'residual': tensor,
        'gate': tensor,
        'scale': tensor,
        'shift': tensor,
        'gate_bias': None,
        'scale_bias': None,
        'shift_bias': None,
    }
    with pytest.raises(ValueError, match='must fit in int32'):
        _call(inp)


def test_fused_dit_gate_residual_layernorm_scale_shift_bwd_root_export():
    assert hasattr(cann_ops_tilelang, 'fused_dit_gate_residual_layernorm_scale_shift_bwd')


def test_fused_dit_gate_residual_layernorm_scale_shift_bwd_opcheck():
    inp = make_scale_shift_inputs(1, 8, device=get_device())
    args = (
        inp['grad_norm_out'],
        inp['grad_residual_out'],
        inp['input'],
        inp['residual'],
        inp['gate'],
        inp['scale'],
        inp['shift'],
    )
    kwargs = {
        'gate_bias': inp['gate_bias'],
        'scale_bias': inp['scale_bias'],
        'shift_bias': inp['shift_bias'],
        'eps': _EPS,
    }
    torch.library.opcheck(
        torch.ops.cann_ops_tilelang.fused_dit_gate_residual_layernorm_scale_shift_bwd.default,
        args,
        kwargs=kwargs,
        test_utils=('test_schema', 'test_faketensor'),
    )


def _compile_op():
    return torch.compile(
        cann_ops_tilelang.fused_dit_gate_residual_layernorm_scale_shift_bwd,
        backend='npugraph_ex',
        fullgraph=True,
        dynamic=False,
    )


def _call_with_events(compiled, inp):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        result = _call(inp, compiled=compiled)
        torch.npu.synchronize()
    events = {event.key: event.count for event in profile.key_averages()}
    return result, {name: events.get(name, 0) for name in _GRAPH_EVENTS}


@pytest.mark.parametrize('bias', ['all', 'none'])
@torch.inference_mode()
def test_fused_dit_gate_residual_layernorm_scale_shift_bwd_compile(bias):
    params = _params(1, 64, bias)
    inp = _make_inputs(params, get_device())
    compiled = _compile_op()
    for step in range(3):
        if step == 1:
            inp['input'].add_(1)
            inp['grad_norm_out'].neg_()
        elif step == 2:
            inp = _make_inputs(params, get_device())
        outs, events = _call_with_events(compiled, inp)
        _assert_matches_reference(outs, inp, params)
        assert events['fx_run_eagerly'] == 0, events
        del outs


def _assert_core_config_recompiles(call, factory, monkeypatch):
    seen = []
    original = factory.get_tir

    def recorded(*args, **kwargs):
        tir = original(*args, **kwargs)
        binding = re.search(r'thread_binding\((\d+)', tir.script())
        assert binding is not None
        seen.append(int(binding.group(1)))
        return tir

    monkeypatch.setattr(factory, 'get_tir', recorded)
    default_cores = get_num_vector_cores()
    try:
        _, first = _call_with_events_for(call)
        assert first.get('acl_graph_capture', 0) or first.get('acl_graph_replay', 0)
        set_num_ai_cores(get_num_ai_cores() - 1)
        assert get_num_vector_cores() == default_cores - 2
        _, changed = _call_with_events_for(call)
        assert changed.get('acl_graph_capture', 0) > 0
        assert seen[-1] == default_cores - 2
        count = len(seen)
        set_num_ai_cores(get_num_ai_cores())
        _, repeated = _call_with_events_for(call)
        assert repeated.get('acl_graph_replay', 0) > 0
        assert len(seen) == count
        reset_runtime_config()
        _, restored = _call_with_events_for(call)
        assert restored.get('acl_graph_capture', 0) > 0
    finally:
        reset_runtime_config()


def _call_with_events_for(call):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        result = call()
        torch.npu.synchronize()
    events = {event.key: event.count for event in profile.key_averages()}
    return result, {name: events.get(name, 0) for name in _GRAPH_EVENTS}


@torch.inference_mode()
def test_fused_dit_gate_residual_layernorm_scale_shift_bwd_compile_core_config(monkeypatch):
    params = _params(1, 64, 'all')
    inp = _make_inputs(params, get_device())
    compiled = _compile_op()
    factory = kernel_module.get_fused_dit_gate_residual_layernorm_scale_shift_bwd_kernel
    _assert_core_config_recompiles(lambda: _call(inp, params, compiled=compiled), factory, monkeypatch)


@pytest.mark.benchmark
@pytest.mark.parametrize('params', [_params(batch, rows) for batch, rows in _BENCHMARK_SHAPES], ids=make_param_id)
def test_fused_dit_gate_residual_layernorm_scale_shift_bwd_benchmark(params, benchmark_timer, benchmark_record):
    batch, rows = params['batch'], params['rows']
    inp = _make_inputs(params, get_device())

    def fn():
        return _call(inp, params)

    time_us = benchmark_timer(fn)
    assert time_us > 0, f'time_us must be positive, got {time_us}'
    io_bytes = count_bytes(
        inp['grad_norm_out'],
        inp['grad_residual_out'],
        inp['input'],
        inp['residual'],
        inp['gate'],
        inp['scale'],
        inp['gate_bias'],
        inp['scale_bias'],
        fn(),
    )
    benchmark_record(
        kernel='fused_dit_gate_residual_layernorm_scale_shift_bwd',
        operation='bwd',
        params={'batch': batch, 'rows': rows},
        time_us=time_us,
        bandwidth_gbs=io_bytes / 1e9 / (time_us / 1e6),
    )
