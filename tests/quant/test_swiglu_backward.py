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
from cann_ops_tilelang.config import get_device, set_token_alignment
from cann_ops_tilelang.utils import str_to_dtype
from tests.quant.swiglu_ref import swiglu_backward as swiglu_backward_ref
from tests.testing.bench import make_param_id
from tests.testing.generator import (
    generate_cast_config,
    generate_hidden_sizes,
    generate_moe_params,
    generate_psum_layout,
    generate_samples,
    get_test_level,
)
from tests.testing.numeric import assert_equal, count_bytes

# Disable TileLang prints
os.environ['TILELANG_PRINT_ON_COMPILATION'] = '0'
pytestmark = pytest.mark.npu


def generate_test_data(params):
    hidden = params['hidden']
    with_weights = params['with_weights']
    fmt = params['fmt']
    with_psum_layout = params['with_psum_layout']

    mask, psum_num_tokens_per_expert = generate_psum_layout(params)
    num_expanded_tokens = mask.numel()
    psum_num_tokens_per_expert = psum_num_tokens_per_expert if with_psum_layout else None

    x_dtype = str_to_dtype(fmt)
    x = torch.randn((num_expanded_tokens, hidden * 2), dtype=x_dtype, device=get_device())
    x[~mask] = 0
    weighted_act_x_grad = torch.randn((num_expanded_tokens, hidden), dtype=x_dtype, device=get_device())
    weighted_act_x_grad[~mask] = 0

    topk_weights = None
    if with_weights:
        topk_weights = torch.rand((num_expanded_tokens,), dtype=torch.float32, device=get_device())
        topk_weights[~mask] = 0

    return x, topk_weights, psum_num_tokens_per_expert, weighted_act_x_grad


def extract(values, with_weights, has_act_out):
    values = list(values)
    x_grad = values.pop(0)
    weight_grad = values.pop(0) if with_weights else None
    act_out = values.pop(0) if has_act_out else None
    assert not values
    return x_grad, weight_grad, act_out


def generate_test_params(level: int) -> list[dict]:
    params = [
        {
            **moe,
            **args,
            'hidden': hidden_size,
            'with_psum_layout': with_psum_layout,
            'num_per_channels': num_per_channels,
            'fmt': fmt,
            'use_tma_aligned_col_major_sf': use_tma_aligned_col_major_sf,
            'round_sf': round_sf,
            'use_packed_ue8m0': use_packed_ue8m0,
            'routed_scaling_factor': routed_scaling_factor,
        }
        for moe in generate_moe_params(level)
        for fmt in ('bf16', 'fp32')
        for num_per_channels in (None,)
        for hidden_size in (
            [2048, 3584]
            if level == 0
            else [h // 2 for h in generate_hidden_sizes((num_per_channels if num_per_channels is not None else 1) * 2)]
        )
        for use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0 in generate_cast_config(level, fmt)
        for with_psum_layout in ((True,) if level == 0 else (True, False))
        for args in generate_samples(
            level,
            clamp_value=(None, 0.5),
            do_recompute=(True, False),
            with_weights=(True, False),
            alignment=(128, 224),
        )
        for routed_scaling_factor in (((2.5,) if level == 0 else (2.5, None)) if args['with_weights'] else (None,))
    ]
    return params


@pytest.mark.parametrize('params', generate_test_params(get_test_level()), ids=make_param_id)
def test_swiglu_backward_and_per_token_cast(params):
    clamp_value = params['clamp_value']
    with_weights = params['with_weights']
    fmt = params['fmt']
    alignment = params['alignment']
    do_recompute = params['do_recompute']
    routed_scaling_factor = params['routed_scaling_factor']

    set_token_alignment(alignment)
    x, topk_weights, psum_num_tokens_per_expert, weighted_act_x_grad = generate_test_data(params)

    def func():
        return cann_ops_tilelang.swiglu_backward(
            x,
            weighted_act_x_grad,
            fmt,
            psum_num_tokens_per_expert,
            topk_weights,
            routed_scaling_factor=routed_scaling_factor,
            clamp_value=clamp_value,
            do_recompute=do_recompute,
        )

    def func_ref():
        x_fp32 = x.float()

        result = list(
            swiglu_backward_ref(
                x_fp32,
                weighted_act_x_grad,
                psum_num_tokens_per_expert=psum_num_tokens_per_expert,
                topk_weights=topk_weights,
                routed_scaling_factor=routed_scaling_factor,
                clamp_value=clamp_value,
                alignment=alignment,
            )
        )
        x_grad_full, weight_grad, out = extract(result, with_weights, True)

        # Build return in the new field order
        out_dtype = torch.bfloat16 if fmt != 'fp32' else torch.float32
        result = [x_grad_full.to(out_dtype)]
        if with_weights:
            result.append(weight_grad)
        if do_recompute:
            result.append(out.to(out_dtype))
        return tuple(result)

    x_grad, topk_weights_grad, weighted_act_x = extract(func(), with_weights, has_act_out=do_recompute)
    x_grad_ref, topk_weights_grad_ref, weighted_act_x_ref = extract(func_ref(), with_weights, has_act_out=do_recompute)

    assert_equal(x_grad, x_grad_ref)
    if with_weights:
        torch.testing.assert_close(topk_weights_grad, topk_weights_grad_ref, atol=1e-4, rtol=1e-4)
    if do_recompute:
        assert_equal(weighted_act_x, weighted_act_x_ref)


@pytest.mark.benchmark
@pytest.mark.parametrize('params', generate_test_params(0), ids=make_param_id)
def test_swiglu_backward_and_per_token_cast_benchmark(benchmark_timer, benchmark_record, params):
    clamp_value = params['clamp_value']
    fmt = params['fmt']
    alignment = params['alignment']
    do_recompute = params['do_recompute']
    routed_scaling_factor = params['routed_scaling_factor']

    set_token_alignment(alignment)
    x, topk_weights, psum_num_tokens_per_expert, weighted_act_x_grad = generate_test_data(params)

    def func():
        return cann_ops_tilelang.swiglu_backward(
            x,
            weighted_act_x_grad,
            fmt,
            psum_num_tokens_per_expert,
            topk_weights,
            routed_scaling_factor=routed_scaling_factor,
            clamp_value=clamp_value,
            do_recompute=do_recompute,
        )

    result_list = func()
    t_us = benchmark_timer(func)
    num_bytes = count_bytes(
        x,
        weighted_act_x_grad,
        topk_weights,
        *result_list,
    )

    benchmark_record(
        kernel='swiglu_backward',
        operation='bwd',
        params=params,
        time_us=t_us,
        bandwidth_gbs=num_bytes / t_us / 1e3,
    )


@pytest.mark.parametrize(
    ('weighted', 'recompute', 'fmt'),
    [
        (False, False, 'bf16'),
        (False, True, 'fp32'),
        (True, False, 'fp32'),
        (True, True, 'bf16'),
    ],
)
@torch.inference_mode()
def test_swiglu_backward_compile(weighted, recompute, fmt):
    from tests.testing.quant import call_quant_graph, check_quant_graph_replay, compile_quant_graph

    compiled = compile_quant_graph(cann_ops_tilelang.swiglu_backward)
    dtype = str_to_dtype(fmt)
    x = torch.randn((128, 512), dtype=dtype, device=get_device())
    grad = torch.randn((128, 256), dtype=dtype, device=x.device)
    weights = torch.rand(128, device=x.device) if weighted else None
    kw = dict(
        topk_weights=weights,
        routed_scaling_factor=2.5 if weighted else None,
        clamp_value=0.5 if weighted else None,
        do_recompute=recompute,
    )
    records = []
    for step in range(3):
        if step == 1:
            x.mul_(-1.5)
            grad.neg_()
            if weighted:
                weights.add_(0.25)
        elif step == 2:
            x = torch.randn_like(x)
            grad = torch.randn_like(grad)
        snapshots = (x.clone(), grad.clone())
        reference = swiglu_backward_ref(
            x.float().clone(),
            grad,
            topk_weights=weights,
            routed_scaling_factor=kw['routed_scaling_factor'],
            clamp_value=kw['clamp_value'],
        )
        expected = [reference[0].to(dtype)]
        if weighted:
            expected.append(reference[1])
        if recompute:
            expected.append(reference[-1].to(dtype))
        result, events = call_quant_graph(compiled, x, grad, fmt, **kw)
        records.append(events)
        _check_swiglu_compile_outputs(result, expected, weighted)
        assert_equal(x, snapshots[0])
        assert_equal(grad, snapshots[1])
        del result
    check_quant_graph_replay(records)
    torch.library.opcheck(
        torch.ops.cann_ops_tilelang.swiglu_backward.default,
        (x, grad, fmt, None, weights, 2.5 if weighted else None, 0.5 if weighted else None, recompute),
        test_utils=('test_schema', 'test_faketensor'),
    )


def _check_swiglu_compile_outputs(result, expected, weighted):
    assert isinstance(result, tuple) and len(result) == len(expected)
    for index, (actual, reference) in enumerate(zip(result, expected, strict=True)):
        if weighted and index == 1:
            assert actual.shape == reference.shape and actual.stride() == reference.stride()
            assert actual.dtype == reference.dtype and actual.device == reference.device
            torch.testing.assert_close(actual, reference, atol=1e-4, rtol=1e-4)
        else:
            assert_equal(actual, reference)


@torch.inference_mode()
def test_swiglu_backward_compile_config_changes(monkeypatch):
    from cann_ops_tilelang import config
    from tests.testing.quant import (
        check_quant_config_result,
        check_swiglu_config_updates,
        compile_quant_graph,
        quant_config_test_context,
        record_quant_config_factory,
    )

    swiglu_backward_module = import_module('cann_ops_tilelang.quant.swiglu_backward')

    with quant_config_test_context(monkeypatch) as patch:
        x = torch.randn((128, 512), dtype=torch.bfloat16, device=get_device())
        grad = torch.randn((128, 256), dtype=x.dtype, device=x.device)
        args = [x, grad, 'bf16', None, None, None, None, True]

        def check_arguments(kernel_args, _kwargs):
            assert kernel_args[2] == config.get_token_alignment()
            assert kernel_args[5] is (args[-2] is not None)

        calls = record_quant_config_factory(
            swiglu_backward_module, 'get_swiglu_backward_kernel', patch, check_arguments
        )
        compiled = compile_quant_graph(cann_ops_tilelang.swiglu_backward)

        def check(recapture):
            reference = swiglu_backward_ref(x.float().clone(), grad, clamp_value=args[-2])
            expected = (reference[0].to(x.dtype), reference[-1].to(x.dtype))
            return check_quant_config_result(compiled, args, expected, calls, recapture, quant_clamp=False)

        check_swiglu_config_updates(check, args, patch)
