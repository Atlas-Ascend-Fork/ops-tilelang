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
from tests.quant.cast_ref import cast, cast_back
from tests.testing.bench import make_param_id
from tests.testing.generator import (
    generate_cast_config,
    generate_hidden_sizes,
    generate_num_tokens,
    generate_rand_float,
    get_test_level,
)
from tests.testing.numeric import assert_equal, count_bytes

# Disable TileLang prints
os.environ['TILELANG_PRINT_ON_COMPILATION'] = '0'
pytestmark = pytest.mark.npu


def clamp_abs_ratio(t: torch.Tensor, max_ratio: float = 2**9):
    if t.numel() == 0:
        return t
    floor_val = t.abs().max() / max_ratio
    t = torch.sign(t) * torch.max(t.abs(), floor_val)
    return t


def generate_test_data(params):
    num_tokens = params['num_tokens']
    hidden = params['hidden']
    in_use_tma_aligned_col_major_sf = params['in_use_tma_aligned_col_major_sf']
    in_round_sf = params['in_round_sf']
    in_use_packed_ue8m0 = params['in_use_packed_ue8m0']
    out_use_tma_aligned_col_major_sf = params['out_use_tma_aligned_col_major_sf']
    out_round_sf = params['out_round_sf']
    out_use_packed_ue8m0 = params['out_use_packed_ue8m0']
    in_sf_block_m = params['in_sf_block'][0]
    in_sf_block_k = params['in_sf_block'][1]
    out_sf_block_m = params['out_sf_block'][0]
    out_sf_block_k = params['out_sf_block'][1]

    x = generate_rand_float((num_tokens, hidden))
    x = clamp_abs_ratio(x)
    x_fp4 = cast(
        x,
        'e2m1',
        (in_sf_block_m, in_sf_block_k),
        use_tma_aligned_col_major_sf=in_use_tma_aligned_col_major_sf,
        round_sf=in_round_sf,
        use_packed_ue8m0=in_use_packed_ue8m0,
    )

    def cast_func():
        return cann_ops_tilelang.per_block_cast_lossless(
            x_fp4,
            'e4m3',
            x_block_size=(in_sf_block_m, in_sf_block_k),
            out_block_size=(out_sf_block_m, out_sf_block_k),
            use_tma_aligned_col_major_sf=out_use_tma_aligned_col_major_sf,
            round_sf=out_round_sf,
            use_packed_ue8m0=out_use_packed_ue8m0,
        )

    return (x, x_fp4, cast_func)


def generate_test_params(level: int) -> list[dict]:
    out_sf_blocks = ((1, 128), (32, 32), (128, 128))
    hidden_sizes = generate_hidden_sizes()
    params = [
        {
            'num_tokens': num_tokens,
            'hidden': hidden_size,
            'in_use_tma_aligned_col_major_sf': in_use_tma_aligned_col_major_sf,
            'in_round_sf': in_round_sf,
            'in_use_packed_ue8m0': in_use_packed_ue8m0,
            'out_use_tma_aligned_col_major_sf': out_use_tma_aligned_col_major_sf,
            'out_round_sf': out_round_sf,
            'out_use_packed_ue8m0': out_use_packed_ue8m0,
            'out_sf_block': (out_sf_block_m, out_sf_block_k),
            'in_sf_block': (in_sf_block_m, in_sf_block_k),
        }
        for num_tokens in generate_num_tokens(level, 128)
        for hidden_size in hidden_sizes
        for in_use_tma_aligned_col_major_sf, in_round_sf, in_use_packed_ue8m0 in (
            [(False, True, False)] if level == 0 else generate_cast_config(level, 'e4m3')
        )
        if in_round_sf
        for out_use_tma_aligned_col_major_sf, out_round_sf, out_use_packed_ue8m0 in (
            [(False, True, False)] if level == 0 else generate_cast_config(level, 'e4m3')
        )
        if out_round_sf
        for out_sf_block_m, out_sf_block_k in out_sf_blocks
        for in_sf_block_m, in_sf_block_k in ((1, 32),)
        if hidden_size % out_sf_block_k == 0
    ]
    return params


@pytest.mark.parametrize('params', generate_test_params(get_test_level()), ids=make_param_id)
def test_per_block_cast_lossless(params):
    out_sf_block = params['out_sf_block']
    in_sf_block = params['in_sf_block']

    out_sf_block_m, out_sf_block_k = out_sf_block
    in_sf_block_m, in_sf_block_k = in_sf_block

    # Test Correctness
    _, x_fp4, cast_func = generate_test_data(params)
    x_fp8 = cast_func()

    x_fp8_fp32_ref = cast_back(x_fp4, 'fp32', (in_sf_block_m, in_sf_block_k))
    x_fp8_fp32 = cast_back(x_fp8, 'fp32', (out_sf_block_m, out_sf_block_k))
    assert_equal(x_fp8_fp32, x_fp8_fp32_ref)


@pytest.mark.benchmark
@pytest.mark.parametrize('params', generate_test_params(0), ids=make_param_id)
def test_per_block_cast_lossless_benchmark(benchmark_timer, benchmark_record, params):
    _, x_fp4, cast_func = generate_test_data(params)

    x_fp8 = cast_func()

    t_us = benchmark_timer(cast_func)
    num_bytes = count_bytes(x_fp4, x_fp8)
    benchmark_record(
        kernel='per_block_cast_lossless',
        operation='fwd',
        params=params,
        time_us=t_us,
        bandwidth_gbs=num_bytes / t_us / 1e3,
    )


@pytest.mark.parametrize(
    ('out_block', 'tma', 'packed'),
    [
        ((32, 32), False, False),
        ((1, 128), True, True),
        ((128, 128), False, True),
    ],
)
@torch.inference_mode()
def test_per_block_cast_lossless_compile(out_block, tma, packed):
    from tests.testing.quant import call_quant_graph, check_quant_graph_replay, compile_quant_graph

    compiled = compile_quant_graph(cann_ops_tilelang.per_block_cast_lossless)
    kw = dict(use_tma_aligned_col_major_sf=tma, round_sf=True, use_packed_ue8m0=packed)
    source = None
    records = []
    for step in range(3):
        raw = clamp_abs_ratio(torch.randn((128, 256), dtype=torch.float32, device='npu'))
        refreshed = cast(raw, 'e2m1', (1, 32), **kw)
        if step == 1:
            source[0].copy_(refreshed[0])
            source[1].copy_(refreshed[1])
        else:
            source = refreshed
        snapshots = tuple(value.clone() for value in source)
        strides = tuple(value.stride() for value in source)
        expected = cast_back(source, 'fp32', (1, 32))
        reference = cann_ops_tilelang.per_block_cast_lossless(source, 'e4m3', (1, 32), out_block, **kw)
        result, events = call_quant_graph(compiled, source, 'e4m3', (1, 32), out_block, **kw)
        records.append(events)
        assert_equal(cast_back(result, 'fp32', out_block), expected)
        assert_equal(result[0].view(torch.uint8), reference[0].view(torch.uint8))
        assert_equal(result[1], reference[1])
        for actual, ref in zip(result, reference, strict=True):
            assert actual.shape == ref.shape and actual.stride() == ref.stride()
            assert actual.dtype == ref.dtype and actual.device == ref.device
        for value, before, stride in zip(source, snapshots, strides, strict=True):
            assert_equal(value, before, check_stride=False)
            assert value.stride() == stride
        del result, actual
    check_quant_graph_replay(records)

    torch.library.opcheck(
        torch.ops.cann_ops_tilelang.per_block_cast_lossless.default,
        (
            source,
            'e4m3',
            [1, 32],
            list(out_block),
            tma,
            True,
            packed,
        ),
        test_utils=('test_schema', 'test_faketensor'),
    )


@torch.inference_mode()
def test_per_block_cast_lossless_compile_config_changes(monkeypatch):
    from tests.testing.quant import (
        check_quant_config_result,
        check_quant_config_updates,
        compile_quant_graph,
        quant_config_test_context,
        record_quant_config_factory,
    )

    per_block_cast_lossless_module = import_module('cann_ops_tilelang.quant.per_block_cast_lossless')

    with quant_config_test_context(monkeypatch) as patch:
        calls = record_quant_config_factory(
            per_block_cast_lossless_module, 'get_per_block_cast_lossless_kernel_asc', patch
        )
        raw = torch.ones((128, 128), dtype=torch.float32, device='npu')
        source = cast(raw, 'e2m1', (1, 32), round_sf=True)
        block = (32, 32)
        args = (source, 'e4m3', (1, 32), block, False, True, False)
        compiled = compile_quant_graph(cann_ops_tilelang.per_block_cast_lossless)

        def check(recapture):
            # Lossless SF comes from input exponents, independently of clamp.
            decoded = cast_back(source, 'fp32', (1, 32))
            expected = cast(decoded, 'e4m3', block, round_sf=True)
            return check_quant_config_result(compiled, args, expected, calls, recapture)

        check_quant_config_updates(check, patch)
