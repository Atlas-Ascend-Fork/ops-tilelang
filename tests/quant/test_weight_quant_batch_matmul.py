# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

from importlib import import_module

import pytest
import torch

from cann_ops_tilelang import weight_quant_batch_matmul as op
from cann_ops_tilelang.config import get_device, set_num_ai_cores
from tests.attention.graph_test_utils import (
    assert_capture_and_replay,
    capture_graph_events,
    core_configuration_session,
    track_kernel_cores,
)
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level
from tests.testing.numeric import count_bytes

pytestmark = pytest.mark.npu


def params(level):
    shapes = [(4, 256, 128), (5, 256, 64), (128, 512, 192)]
    cases = []
    for m, k, n in shapes[: level + 1]:
        for dtype in ('float16', 'bfloat16'):
            for offset, bias in ((False, False), (True, True), (False, True), (True, False)):
                cases.append(dict(m=m, k=k, n=n, dtype=dtype, offset=offset, bias=bias))
    return cases


def make_inputs(p):
    m, k, n = p['m'], p['k'], p['n']
    dt = getattr(torch, p['dtype'])
    return (
        torch.randn(m, k, dtype=dt),
        torch.randint(-6, 7, (k, n), dtype=torch.int8),
        torch.rand(n, dtype=dt),
        torch.rand(n, dtype=dt) if p['offset'] else None,
        torch.rand(n, dtype=torch.float16 if dt == torch.float16 else torch.float32) if p['bias'] else None,
    )


def reference(args):
    x, w, scale, offset, bias = args
    w = w.to(x.dtype)
    if offset is not None:
        w = w + offset
    out = x.float() @ (w * scale).float()
    if bias is not None:
        out += bias
    return out.to(x.dtype)


def device_args(args):
    return tuple(x.to(get_device()) if isinstance(x, torch.Tensor) else x for x in args)


@pytest.mark.parametrize(
    'p',
    params(get_test_level())
    + [
        {'m': 1, 'k': 256, 'n': 64, 'dtype': 'float16', 'offset': False, 'bias': False},
        # Exercise odd rows beyond the original four-row cutoff at K=256.
        {'m': 5, 'k': 256, 'n': 128, 'dtype': 'float16', 'offset': False, 'bias': False},
    ],
    ids=make_param_id,
)
def test_weight_quant_batch_matmul(p):
    args = make_inputs(p)
    expected = reference(args)
    actual = op(*device_args(args))
    assert actual.device == get_device()
    assert actual.dtype == expected.dtype
    tolerance = 0.008 if expected.dtype == torch.bfloat16 else 0.001
    torch.testing.assert_close(actual.cpu(), expected, rtol=tolerance, atol=tolerance)


def test_weight_quant_batch_matmul_contract():
    x, w, scale, *_ = device_args(make_inputs(params(0)[0]))
    with pytest.raises(RuntimeError, match='out'):
        op(x, w, scale, out=x.new_empty((x.shape[0], w.shape[1])))
    with pytest.raises(RuntimeError, match='antiquant_scale'):
        op(x, w, antiquantScale=scale)
    with pytest.raises(RuntimeError, match='antiquantOffset'):
        op(x, w, scale, antiquantOffset=scale)
    assert op(x[:0], w, antiquant_scale=scale).shape == (0, w.shape[1])
    with pytest.raises(ValueError):
        op(x, w[:, :-1], scale[:-1])
    with pytest.raises(ValueError):
        op(x, w.float(), scale)

    with pytest.raises((RuntimeError, ValueError), match='device'):
        op(x.cpu(), w, scale)
    with pytest.raises(ValueError):
        op(x, w, scale[:1])
    with pytest.raises(ValueError):
        op(x[:, :128].contiguous(), w[:128], scale)
    with pytest.raises(ValueError):
        op(x, w, scale, bias=scale.double())


@pytest.fixture
def isolated_compile_cache():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


@pytest.mark.usefixtures('isolated_compile_cache')
@pytest.mark.parametrize('p', params(0), ids=make_param_id)
@torch.inference_mode()
def test_weight_quant_batch_matmul_compile(p):
    compiled = torch.compile(op, backend='npugraph_ex', fullgraph=True, dynamic=False)
    events = []
    args = make_inputs(p)
    inputs = device_args(args)
    for step in range(3):
        if step == 1:
            args[0].neg_()
            inputs[0].copy_(args[0])
        elif step == 2:
            args = make_inputs(p)
            inputs = device_args(args)
        expected = reference(args)
        with capture_graph_events(events):
            actual = compiled(*inputs)
        tolerance = 0.008 if expected.dtype == torch.bfloat16 else 0.001
        torch.testing.assert_close(actual.cpu(), expected, rtol=tolerance, atol=tolerance)
        del actual
    assert_capture_and_replay(events)


def _check_core_capture_and_replay(compiled, inputs, expected):
    events = []
    for _ in range(2):
        with capture_graph_events(events):
            actual = compiled(*inputs)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0.001, atol=0.001)
        del actual
    assert_capture_and_replay(events)


@torch.inference_mode()
def test_weight_quant_batch_matmul_core_recapture(monkeypatch):
    module = import_module('cann_ops_tilelang.quant.weight_quant_batch_matmul')
    args = make_inputs(params(0)[0])
    inputs = device_args(args)
    expected = reference(args)
    with core_configuration_session(monkeypatch) as (default_cores, environment):
        records = track_kernel_cores(environment, module, 'get_weight_quant_batch_matmul_kernel')
        compiled = torch.compile(op, backend='npugraph_ex', fullgraph=True, dynamic=False)
        # Switch between four narrow tiles and two wider tiles, then serialize the wider tiles.
        for cores, blocks in ((default_cores, 4), (2, 2), (1, 1), (default_cores, 4)):
            set_num_ai_cores(cores)
            records.clear()
            _check_core_capture_and_replay(compiled, inputs, expected)
            assert records and all(grid == [blocks] for _, grid in records), records


@pytest.mark.usefixtures('isolated_compile_cache')
def test_weight_quant_batch_matmul_graph_contract():
    for p in params(0)[:2]:
        args = device_args(make_inputs(p))
        torch.library.opcheck(op, args, test_utils=('test_schema', 'test_faketensor'))
    x, w, scale, offset, bias = args
    with torch.inference_mode():
        compiled = torch.compile(op, backend='npugraph_ex', fullgraph=True, dynamic=False)
        result = compiled(x, w, antiquant_scale=scale, antiquant_offset=offset, bias=bias)
        torch.testing.assert_close(result, op(x, w, scale, offset, bias))
        del result
        actual = compiled(x[:0], w, antiquant_scale=scale, antiquant_offset=offset, bias=bias)
        torch.testing.assert_close(actual, op(x[:0], w, scale, offset, bias))


@pytest.mark.benchmark
@pytest.mark.parametrize('p', params(0), ids=make_param_id)
def test_weight_quant_batch_matmul_benchmark(benchmark_timer, benchmark_record, p):
    args = device_args(make_inputs(p))
    out = op(*args)
    time_us = benchmark_timer(lambda: op(*args))
    size = count_bytes(*(x for x in args if isinstance(x, torch.Tensor)), out)
    benchmark_record(
        kernel='weight_quant_batch_matmul',
        operation='fwd',
        params=p,
        time_us=time_us,
        bandwidth_gbs=size / time_us / 1e3,
    )
