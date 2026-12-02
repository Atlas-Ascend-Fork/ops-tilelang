# MIT License
#
# Copyright (c) 2026 ops-tilelang contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import os
from importlib import import_module

import pytest
import torch

import cann_ops_tilelang
from cann_ops_tilelang.config import get_device, set_num_ai_cores, set_token_alignment
from tests.quant.cast_ref import cast
from tests.quant.swiglu_ref import swiglu_forward
from tests.testing.bench import get_cast_params, make_param_id
from tests.testing.generator import (
    generate_cast_config,
    generate_hidden_sizes,
    generate_moe_params,
    generate_num_sms,
    generate_psum_layout,
    generate_samples,
    get_test_level,
)
from tests.testing.numeric import assert_equal, count_bytes
from tests.testing.quant import clear_unused_sf

# Disable TileLang prints
os.environ['TILELANG_PRINT_ON_COMPILATION'] = '0'
pytestmark = pytest.mark.npu


def generate_test_data(params):
    hidden = params['hidden']
    mask, psum_num_tokens_per_expert = generate_psum_layout(params)
    num_expanded_tokens = mask.shape[0]
    topk_weights = torch.randn((num_expanded_tokens,), dtype=torch.float32, device=get_device())
    x = torch.randn((num_expanded_tokens, hidden * 2), dtype=torch.bfloat16, device=get_device())
    _clamped_count = torch.zeros(4, dtype=torch.int64, device=get_device())

    return (x, mask, psum_num_tokens_per_expert, topk_weights, _clamped_count)


def generate_test_params(level: int) -> list[dict]:
    params = [
        {
            **moe,
            **args,
            'fmt': fmt,
            'hidden': hidden_size,
            'with_psum_layout': with_psum_layout,
            'num_per_channels': num_per_channels,
            'use_tma_aligned_col_major_sf': use_tma_aligned_col_major_sf,
            'round_sf': round_sf,
            'use_packed_ue8m0': use_packed_ue8m0,
            'routed_scaling_factor': routed_scaling_factor,
        }
        for moe in generate_moe_params(level)
        for fmt in ('bf16', 'fp32', 'e4m3', 'e2m1')
        for num_per_channels in ((128, 32) if fmt in ('e4m3', 'e2m1') else (None,))
        for hidden_size in [h // 2 for h in ([4096, 7168] if level == 0 else generate_hidden_sizes(64 * 2))]
        for use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0 in generate_cast_config(level, fmt)
        for with_psum_layout in ((True,) if level == 0 else (True, False))
        for args in generate_samples(
            level,
            clamp_value=(None, 0.5),
            num_sms=generate_num_sms(level),
            with_weights=(True, False),
            alignment=(256,),
        )
        for routed_scaling_factor in (((2.5,) if level == 0 else (2.5, None)) if args['with_weights'] else (None,))
    ]
    return params


def _call_swiglu_forward(**kwargs):
    clamped_count = kwargs.pop('clamped_count')
    ops = {
        'swiglu_forward': cann_ops_tilelang.swiglu_forward,
        'swiglu_forward_with_clamped_count': cann_ops_tilelang.swiglu_forward_with_clamped_count,
        'swiglu_forward_and_per_token_cast': cann_ops_tilelang.swiglu_forward_and_per_token_cast,
        'swiglu_forward_and_per_token_cast_with_clamped_count': (
            cann_ops_tilelang.swiglu_forward_and_per_token_cast_with_clamped_count
        ),
    }
    name = 'swiglu_forward_and_per_token_cast' if kwargs['fmt'] in ('e4m3', 'e2m1') else 'swiglu_forward'
    if clamped_count is not None:
        name += '_with_clamped_count'
        kwargs['clamped_count'] = clamped_count
    op = ops.get(name)
    if op is None:
        raise ValueError(f'Unknown SwiGLU operator: {name}')
    return op(**kwargs)


@pytest.mark.parametrize('params', generate_test_params(get_test_level()), ids=make_param_id)
def test_swiglu_forward_and_per_token_cast(params):
    hidden = params['hidden']
    fmt = params['fmt']
    with_weights = params['with_weights']
    num_per_channels = params['num_per_channels']
    with_psum_layout = params['with_psum_layout']
    use_packed_ue8m0 = params['use_packed_ue8m0']
    clamp_value = params['clamp_value']
    routed_scaling_factor = params['routed_scaling_factor']

    set_token_alignment(params['alignment'])
    set_num_ai_cores(params['num_sms'])
    x, mask, psum_num_tokens_per_expert, post_weights, _clamped_count = generate_test_data(params)

    do_clamp_count = clamp_value is not None
    clamped_count_ref = _clamped_count.clone() if do_clamp_count else None
    clamped_count = _clamped_count.clone() if do_clamp_count else None
    args = dict(
        x=x,
        fmt=fmt,
        num_per_channels=num_per_channels,
        psum_num_tokens_per_expert=psum_num_tokens_per_expert if with_psum_layout else None,
        clamp_value=clamp_value,
        topk_weights=post_weights if with_weights else None,
        routed_scaling_factor=routed_scaling_factor,
        **get_cast_params(params),
    )

    def func_ref():
        out = swiglu_forward(
            x,
            psum_num_tokens_per_expert if with_psum_layout else None,
            post_weights if with_weights else None,
            routed_scaling_factor,
            clamp_value,
            clamped_count_ref,
        )
        if fmt in ('e4m3', 'e2m1'):
            out = cast(out, fmt, (1, num_per_channels), **get_cast_params(params))
        elif fmt == 'bf16':
            out = out.bfloat16()
        return out

    out_ref = func_ref()

    if fmt in ('e4m3', 'e2m1'):
        out = _call_swiglu_forward(**args, clamped_count=clamped_count)
        x_quant_ref, x_sf_ref = out_ref
        x_quant, x_sf = out
        if use_packed_ue8m0:
            x_sf_ref = clear_unused_sf(x_sf_ref, hidden, num_per_channels).to(torch.int32)
            x_sf = clear_unused_sf(x_sf, hidden, num_per_channels).to(torch.int32)
        if with_psum_layout:
            x_quant_ref = x_quant_ref.float().masked_fill(~mask.unsqueeze(1), 0)
            x_sf_ref = x_sf_ref.masked_fill(~mask.unsqueeze(1), 0)
            x_quant = x_quant.float().masked_fill(~mask.unsqueeze(1), 0)
            x_sf = x_sf.masked_fill(~mask.unsqueeze(1), 0)
        assert_equal(x_sf, x_sf_ref)
        assert_equal(x_quant, x_quant_ref)
    else:
        out = _call_swiglu_forward(
            x=x,
            fmt=fmt,
            psum_num_tokens_per_expert=psum_num_tokens_per_expert if with_psum_layout else None,
            topk_weights=post_weights if with_weights else None,
            routed_scaling_factor=routed_scaling_factor,
            clamp_value=clamp_value,
            clamped_count=clamped_count,
        )
        if with_psum_layout:
            out_ref = out_ref.masked_fill(~mask.unsqueeze(1), 0)
            out = out.masked_fill(~mask.unsqueeze(1), 0)
        assert_equal(out, out_ref)

    if do_clamp_count:
        assert_equal(clamped_count, clamped_count_ref)


@pytest.mark.benchmark
@pytest.mark.parametrize('params', generate_test_params(0), ids=make_param_id)
def test_swiglu_forward_and_per_token_cast_benchmark(benchmark_timer, benchmark_record, params):
    with_psum_layout = params['with_psum_layout']
    with_weights = params['with_weights']
    num_per_channels = params['num_per_channels']
    clamp_value = params['clamp_value']
    fmt = params['fmt']
    routed_scaling_factor = params['routed_scaling_factor']

    set_token_alignment(params['alignment'])
    x, mask, psum_num_tokens_per_expert, post_weights, _clamped_count = generate_test_data(params)

    do_clamp_count = clamp_value is not None
    clamped_count = _clamped_count.clone() if do_clamp_count else None
    if fmt in ('e4m3', 'e2m1'):
        args = dict(
            x=x,
            fmt=fmt,
            num_per_channels=num_per_channels,
            psum_num_tokens_per_expert=psum_num_tokens_per_expert if with_psum_layout else None,
            clamp_value=clamp_value,
            topk_weights=post_weights if with_weights else None,
            routed_scaling_factor=routed_scaling_factor,
            **get_cast_params(params),
        )

        def func():
            return _call_swiglu_forward(**args, clamped_count=clamped_count)

    else:

        def func():
            return _call_swiglu_forward(
                x=x,
                fmt=fmt,
                psum_num_tokens_per_expert=psum_num_tokens_per_expert if with_psum_layout else None,
                topk_weights=post_weights if with_weights else None,
                routed_scaling_factor=routed_scaling_factor,
                clamp_value=clamp_value,
                clamped_count=clamped_count,
            )

    out = func()

    t_us = benchmark_timer(func)
    if isinstance(out, torch.Tensor):
        num_bytes = count_bytes(x[mask], out[mask])
    elif isinstance(out, tuple):
        assert len(out) == 2
        num_bytes = count_bytes(x[mask], (out[0][mask], out[1][mask]))
    else:
        raise NotImplementedError('Unsupported out type')

    benchmark_record(
        kernel='swiglu_forward_and_per_token_cast',
        operation='fwd',
        params=params,
        time_us=t_us,
        bandwidth_gbs=num_bytes / t_us / 1e3,
    )


def _swiglu_forward_compile_inputs(rich):
    x = torch.randn((128, 512), dtype=torch.bfloat16, device=get_device())
    weights = torch.rand(128, device=x.device) if rich else None
    count = torch.zeros(4, dtype=torch.int64, device=x.device) if rich else None
    kw = dict(topk_weights=weights, routed_scaling_factor=2.5 if rich else None, clamp_value=0.5 if rich else None)
    if rich:
        kw['clamped_count'] = count
    return x, kw, count


def _update_swiglu_forward_compile_input(x, weights, step):
    if step == 1:
        x.mul_(-2)
        if weights is not None:
            weights.add_(0.25)
    elif step == 2:
        x = torch.randn_like(x)
    return x


@pytest.mark.parametrize(('fmt', 'rich'), [('fp32', False), ('bf16', False), ('bf16', True)])
@torch.inference_mode()
def test_swiglu_forward_compile(fmt, rich):
    from tests.testing.quant import call_quant_graph, check_quant_graph_replay, compile_quant_graph

    op = cann_ops_tilelang.swiglu_forward_with_clamped_count if rich else cann_ops_tilelang.swiglu_forward
    compiled = compile_quant_graph(op)
    x, kw, count = _swiglu_forward_compile_inputs(rich)
    dtype = torch.float32 if fmt == 'fp32' else torch.bfloat16
    records = []
    for step in range(3):
        x = _update_swiglu_forward_compile_input(x, kw['topk_weights'], step)
        before = x.clone()
        expected_count = count.clone() if count is not None else None
        expected = swiglu_forward(x, **dict(kw, clamped_count=expected_count)).to(dtype)
        result, events = call_quant_graph(compiled, x, fmt, **kw)
        records.append(events)
        assert_equal(result, expected)
        assert_equal(x, before)
        if count is not None:
            assert_equal(count, expected_count)
        del result
    check_quant_graph_replay(records)
    torch.library.opcheck(op, (x, fmt), kwargs=kw, test_utils=('test_schema', 'test_faketensor'))


@pytest.mark.parametrize(
    ('fmt', 'tma', 'packed', 'with_count'),
    [
        ('e4m3', False, False, False),
        ('e2m1', True, True, False),
        ('e4m3', False, False, True),
        ('e2m1', True, True, True),
    ],
)
@torch.inference_mode()
def test_swiglu_forward_cast_compile(fmt, tma, packed, with_count):
    from tests.testing.quant import call_quant_graph, check_quant_graph_replay, compile_quant_graph

    op = (
        cann_ops_tilelang.swiglu_forward_and_per_token_cast_with_clamped_count
        if with_count
        else cann_ops_tilelang.swiglu_forward_and_per_token_cast
    )
    compiled = compile_quant_graph(op)
    x = torch.randn((128, 512), dtype=torch.bfloat16, device=get_device())
    count = torch.zeros(4, dtype=torch.int64, device=x.device) if with_count else None
    clamp = 0.5 if with_count else None
    kw = dict(use_tma_aligned_col_major_sf=tma, round_sf=True, use_packed_ue8m0=packed)
    call_kw = dict(kw, clamp_value=clamp)
    if with_count:
        call_kw['clamped_count'] = count
    records = []
    for step in range(3):
        if step == 1:
            x.neg_()
        elif step == 2:
            x = torch.randn_like(x)
        before = x.clone()
        expected_count = count.clone() if with_count else None
        expected = cast(swiglu_forward(x, clamp_value=clamp, clamped_count=expected_count), fmt, (1, 32), **kw)
        result, events = call_quant_graph(compiled, x, fmt, 32, **call_kw)
        records.append(events)
        for actual, reference in zip(result, expected, strict=True):
            assert_equal(actual, reference)
        assert_equal(x, before)
        if with_count:
            assert_equal(count, expected_count)
        del result, actual
    check_quant_graph_replay(records)
    op_args = (x, fmt, 32, None, None, None, tma, True, packed, clamp)
    if with_count:
        op_args = op_args[:3] + (count,) + op_args[3:]
    torch.library.opcheck(op, op_args, test_utils=('test_schema', 'test_faketensor'))


def _check_swiglu_forward_kernel_args(kernel_args, clamp):
    import math

    from cann_ops_tilelang import config

    assert kernel_args[2] == config.get_token_alignment()
    if clamp is None:
        assert kernel_args[5] is None
    else:
        assert math.isclose(kernel_args[5], clamp, rel_tol=0.0, abs_tol=0.0)


@pytest.mark.parametrize('quantized', [False, True], ids=['forward', 'forward-cast'])
@torch.inference_mode()
def test_swiglu_forward_compile_config_changes(quantized, monkeypatch):
    from tests.testing.quant import (
        check_quant_config_result,
        check_swiglu_config_updates,
        compile_quant_graph,
        quant_config_test_context,
        record_quant_config_factory,
    )

    with quant_config_test_context(monkeypatch) as patch:
        x = torch.full((128, 512), 0.01, dtype=torch.bfloat16, device=get_device())
        args = (
            [x, 'e4m3', 32, None, None, None, False, True, False, None]
            if quantized
            else ([x, 'bf16', None, None, None, None])
        )
        swiglu_forward_module = import_module('cann_ops_tilelang.quant.swiglu_forward')

        name = 'swiglu_forward_and_per_token_cast' if quantized else 'swiglu_forward'
        op = cann_ops_tilelang.swiglu_forward_and_per_token_cast if quantized else cann_ops_tilelang.swiglu_forward
        clamp_index = -1

        def check_arguments(kernel_args, _kwargs):
            _check_swiglu_forward_kernel_args(kernel_args, args[clamp_index])

        calls = record_quant_config_factory(swiglu_forward_module, 'get_' + name + '_kernel', patch, check_arguments)
        compiled = compile_quant_graph(op)

        def check(recapture):
            activation = swiglu_forward(x, clamp_value=args[clamp_index])
            expected = cast(activation, 'e4m3', (1, 32), round_sf=True) if quantized else activation.to(x.dtype)
            return check_quant_config_result(compiled, args, expected, calls, recapture, quant_clamp=quantized)

        check_swiglu_config_updates(check, args, patch, quant_clamp=quantized, clamp_index=clamp_index)


@pytest.mark.parametrize('fmt', ['e4m3', 'e2m1'])
def test_swiglu_fake_without_runtime_queries(fmt, monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
    from torch.utils._pytree import tree_leaves

    swiglu_backward_module = import_module('cann_ops_tilelang.quant.swiglu_backward')
    swiglu_forward_module = import_module('cann_ops_tilelang.quant.swiglu_forward')

    def reject_query(*args, **kwargs):
        raise AssertionError('Fake execution must not query runtime configuration or build kernels.')

    for name, module in (
        ('swiglu_forward', swiglu_forward_module),
        ('swiglu_backward', swiglu_backward_module),
    ):
        for attribute in (
            'get_num_vector_cores',
            'get_token_alignment',
            'require_ascend',
            'should_print_kernel_source',
        ):
            monkeypatch.setattr(module, attribute, reject_query)
        monkeypatch.setattr(module, 'get_' + name + '_kernel', reject_query)
    monkeypatch.setattr(swiglu_forward_module, 'get_amax_clamp_for_quant', reject_query)
    monkeypatch.setattr(swiglu_forward_module, 'get_swiglu_forward_and_per_token_cast_kernel', reject_query)
    with FakeTensorMode():
        x = torch.empty((128, 512), dtype=torch.bfloat16, device='npu')
        grad = torch.empty((128, 256), dtype=x.dtype, device=x.device)
        count = torch.empty((4,), dtype=torch.int64, device=x.device)
        results = (
            cann_ops_tilelang.swiglu_forward(x, 'bf16'),
            cann_ops_tilelang.swiglu_forward_with_clamped_count(x, 'bf16', count, clamp_value=1.0),
            cann_ops_tilelang.swiglu_forward_and_per_token_cast(x, fmt, 32),
            cann_ops_tilelang.swiglu_forward_and_per_token_cast_with_clamped_count(x, fmt, 32, count, clamp_value=1.0),
            cann_ops_tilelang.swiglu_backward(x, grad, 'bf16', do_recompute=True),
        )
        for value in tree_leaves(results):
            if not isinstance(value, FakeTensor):
                raise AssertionError('Expected metadata-only FakeTensor outputs.')


def test_swiglu_forward_cast_count_argument_binding(monkeypatch):
    from unittest.mock import Mock

    module = import_module('cann_ops_tilelang.quant.swiglu_forward')
    x = torch.empty((1, 2))
    count = torch.zeros(4, dtype=torch.int64)
    # Expected argument order and defaults follow the public schema.
    defaults = dict(
        x=x,
        fmt='e4m3',
        num_per_channels=32,
        clamped_count=count,
        psum_num_tokens_per_expert=None,
        topk_weights=None,
        routed_scaling_factor=None,
        use_tma_aligned_col_major_sf=False,
        round_sf=False,
        use_packed_ue8m0=False,
        clamp_value=None,
    )
    full = dict(
        defaults,
        psum_num_tokens_per_expert=torch.ones(1, dtype=torch.int32),
        topk_weights=torch.ones(1),
        routed_scaling_factor=2.5,
        use_tma_aligned_col_major_sf=True,
        round_sf=True,
        use_packed_ue8m0=True,
        clamp_value=0.5,
    )
    # Verify the public schema's binding without launching an NPU kernel.
    record = Mock(side_effect=lambda arguments: (torch.empty_like(arguments.x), torch.empty_like(arguments.x)))
    monkeypatch.setattr(module, '_swiglu_forward_and_per_token_cast_with_clamped_count_impl', record)
    op = cann_ops_tilelang.swiglu_forward_and_per_token_cast_with_clamped_count
    cases = [((x, 'e4m3', 32, count), {}, defaults), (tuple(full.values()), {}, full), ((), full, full)]
    for args, kwargs, expected in cases:
        op(*args, **kwargs)
        record.assert_called_once_with(tuple(expected.values()))
        record.reset_mock()
