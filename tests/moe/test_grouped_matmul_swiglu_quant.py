# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import pytest
import torch

from cann_ops_tilelang import grouped_matmul_swiglu_quant as op
from cann_ops_tilelang.config import get_device
from cann_ops_tilelang.moe.grouped_matmul_swiglu_quant_kernel import get_grouped_matmul_swiglu_quant_kernels
from tests.attention.graph_test_utils import assert_capture_and_replay, capture_graph_events
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level
from tests.testing.numeric import count_bytes

pytestmark = pytest.mark.npu


def params(level):
    shapes = [(32, 64, 128), (17, 35, 96), (129, 256, 320)][: level + 1]
    if level >= 2:
        # Two SIMD chunks per tile and the largest possible K tail.
        shapes.append((2048, 95, 320))
    return [{'rows': m, 'k': k, 'n': n} for m, k, n in shapes]


def make_inputs(p):
    m, k, n = p['rows'], p['k'], p['n']
    return (
        torch.randint(-6, 7, (m, k), dtype=torch.int8),
        torch.randint(-6, 7, (3, k, n), dtype=torch.int8),
        torch.rand(3, n) * 0.1,
        torch.rand(m) * 0.1,
        [0, m // 2, m],
    )


def reference(args):
    x, w, ws, xs, ends = args
    start = 0
    chunks = []
    for expert, end in enumerate(ends):
        value = (x[start:end].int() @ w[expert].int()).float() * xs[start:end, None] * ws[expert]
        left, right = value.chunk(2, dim=1)
        chunks.append(torch.nn.functional.silu(left) * right)
        start = end
    act = torch.cat(chunks)
    peak = act.abs().amax(-1)
    scale = peak / 127
    return (act * (127 / peak.clamp_min(1e-30))[:, None]).half().round().clamp(-127, 127).to(torch.int8), scale


def device_args(args):
    return tuple(torch.as_tensor(x, device=get_device()) for x in args)


@pytest.mark.parametrize(
    'p',
    params(get_test_level()) + [{'rows': 1, 'k': 32, 'n': 32}],
    ids=make_param_id,
)
def test_grouped_matmul_swiglu_quant(p):
    args = make_inputs(p)
    expected = reference(args)
    actual = op(*device_args(args))
    quantized, scale = actual
    expected_quantized, expected_scale = expected
    assert quantized.device == scale.device == get_device()
    torch.testing.assert_close(quantized.cpu(), expected_quantized, rtol=0, atol=1)
    torch.testing.assert_close(scale.cpu(), expected_scale, rtol=0.001, atol=0.001)


@pytest.mark.parametrize('n', [128, 320])
def test_grouped_matmul_swiglu_quant_dynamic_routing(n):
    first = None
    for ends in ([0, 16, 32], [16, 16, 32], [16, 32, 48], [0, 16, 32]):
        rows = ends[-1]
        args = (*make_inputs({'rows': rows, 'k': 64, 'n': n})[:-1], ends)
        expected, expected_scale = reference(args)
        actual, scale = op(*device_args(args))
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=1)
        torch.testing.assert_close(scale.cpu(), expected_scale, rtol=0.001, atol=0.001)
        main, requantize, *_ = get_grouped_matmul_swiglu_quant_kernels(rows, 64, n, 3, ends)
        if first is None:
            first = main, requantize
        assert main is first[0]
        assert requantize is first[1]


@pytest.mark.parametrize('ends', [[16], [0, 16, 16, 32, 32], [0, 1, 1, 34, 35]])
def test_grouped_matmul_swiglu_quant_expert_boundaries(ends):
    rows = ends[-1]
    x, _, _, xs, _ = make_inputs({'rows': rows, 'k': 64, 'n': 128})
    w = torch.randint(-6, 7, (len(ends), 64, 128), dtype=torch.int8)
    ws = torch.rand(len(ends), 128) * 0.1
    expected, scale = reference((x, w, ws, xs, ends))
    inputs = device_args((x, w, ws, xs))
    groups = torch.tensor(ends, dtype=torch.int32)
    for boundaries in (groups, groups.to(get_device())):
        y, actual_scale = op(*inputs, boundaries)
        torch.testing.assert_close(y.cpu(), expected, rtol=0, atol=1)
        torch.testing.assert_close(actual_scale.cpu(), scale, rtol=0.001, atol=0.001)


@pytest.mark.parametrize('experts', [1, 9])
def test_grouped_matmul_swiglu_quant_wide_groups(experts):
    rows, k, n = 32, 64, 160
    ends = [rows * i // experts for i in range(1, experts + 1)]
    x, _, _, xs, _ = make_inputs({'rows': rows, 'k': k, 'n': n})
    w = torch.randint(-6, 7, (experts, k, n), dtype=torch.int8)
    args = (x, w, torch.rand(experts, n) * 0.1, xs, ends)
    expected, scale = reference(args)
    actual, actual_scale = op(*device_args(args))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=1)
    torch.testing.assert_close(actual_scale.cpu(), scale, rtol=0.001, atol=1e-7)


@pytest.mark.parametrize('n', [96, 128, 160])
def test_grouped_matmul_swiglu_quant_small_gate(n):
    # Exercise rowwise, fused and tiled paths. Each dot product has one term.
    x = torch.zeros((32, 64), dtype=torch.int8)
    x[:, 0] = 1
    w = torch.ones((2, 64, n), dtype=torch.int8)
    half_n = n // 2
    w[1, 0, :half_n] = -1
    w[:, 0, half_n::2] = -1
    ws = torch.full((2, n), 2.0**120)
    ws[0, :half_n] = torch.finfo(torch.float32).tiny
    ws[1, :half_n] = 100.0
    actual, scale = op(*device_args((x, w, ws, torch.ones(32), [16, 32])))
    # Use FP64 so the reference itself does not underflow before multiplication.
    left, right = (w[:, 0].double() * ws.double()).chunk(2, dim=1)
    act = torch.nn.functional.silu(left) * right
    expected = (act.sign() * 127).to(torch.int8).repeat_interleave(16, dim=0)
    expected_scale = (act.abs().amax(-1) / 127).float().repeat_interleave(16)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(scale.cpu(), expected_scale, rtol=0.001, atol=0)


def test_grouped_matmul_swiglu_quant_signed_tail():
    # Two full K tiles plus one element, and a partial 64-column output tile.
    x = torch.full((3, 65), -128, dtype=torch.int8)
    x[1].zero_()
    w = torch.full((3, 65, 160), -127, dtype=torch.int8)
    w[:, -1, ::2] = 127
    w[2, :, 80:] = 127
    args = (x, w, torch.full((3, 160), 0.001), torch.full((3,), 0.001), [1, 1, 3])
    expected, scale = reference(args)
    actual, actual_scale = op(*device_args(args))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=1)
    torch.testing.assert_close(actual_scale.cpu(), scale, rtol=0.001, atol=1e-7)


@pytest.mark.parametrize('k', [1024, 1088])
def test_grouped_matmul_swiglu_quant_accumulator_boundary(k):
    # At K=1024 the first dot product is exactly 2**24. At 1088 it exceeds
    # the exact fp32 integer range, so the rowwise kernel accumulates in int32.
    x = torch.full((32, k), -128, dtype=torch.int8)
    x[1].zero_()
    w = torch.full((3, k, 128), -128, dtype=torch.int8)
    w[2, :, 64:] = 127
    w[:, -1, 1::2] = 127
    args = (x, w, torch.full((3, 128), 0.001), torch.full((32,), 0.001), [16, 16, 32])
    expected, scale = reference(args)
    actual, actual_scale = op(*device_args(args))
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=1)
    torch.testing.assert_close(actual_scale.cpu(), scale, rtol=0.001, atol=1e-7)


def test_grouped_matmul_swiglu_quant_contract():
    x, w, ws, xs, groups = device_args(make_inputs(params(0)[0]))
    with pytest.raises(RuntimeError, match='expected at most 5 argument'):
        op(x, w, ws, xs, groups, out=x)
    for invalid in ([0, 16, 32], (0, 16, 32)):
        with pytest.raises(RuntimeError, match='group_list'):
            op(x, w, ws, xs, invalid)
    with pytest.raises(ValueError, match='vector of integers'):
        op(x, w, ws, xs, groups.float())
    with pytest.raises(ValueError, match='cover all'):
        op(x, w, ws, xs, groups.new_tensor([0, 1, 2]))
    with pytest.raises(ValueError):
        op(x.float(), w, ws, xs, groups)
    y, scale = op(x[:0], w, ws, xs[:0], torch.zeros_like(groups))
    assert y.shape == (0, w.shape[-1] // 2) and scale.shape == (0,)

    with pytest.raises((RuntimeError, ValueError), match='device'):
        op(x, w.cpu(), ws, xs, groups)
    with pytest.raises(ValueError):
        op(x, w, ws, xs, groups.new_tensor([3, 1, len(x)]))
    with pytest.raises(ValueError):
        op(x, w, ws.half(), xs, groups)
    with pytest.raises(ValueError):
        op(x[:, ::2], w[:, ::2], ws, xs, groups)


@pytest.fixture
def isolated_compile_cache():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


@pytest.mark.usefixtures('isolated_compile_cache')
@pytest.mark.parametrize('n', [128, 320])
@torch.inference_mode()
def test_grouped_matmul_swiglu_quant_compile(n):
    compiled = torch.compile(op, backend='npugraph_ex', fullgraph=True, dynamic=False)
    inputs = make_inputs({'rows': 32, 'k': 64, 'n': n})[:-1]
    tensors = device_args(inputs)
    groups = torch.tensor([0, 16, 32], device=get_device(), dtype=torch.int64)
    events = []
    for step, ends in enumerate(([0, 16, 32], [7, 7, 32], [1, 30, 32])):
        if step == 1:
            groups.copy_(torch.tensor(ends))
        elif step == 2:
            groups = torch.tensor(ends, device=get_device())
            tensors = device_args(inputs)
        expected, expected_scale = reference((*inputs, ends))
        with capture_graph_events(events):
            actual, scale = compiled(*tensors, groups)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=1)
        torch.testing.assert_close(scale.cpu(), expected_scale, rtol=0.001, atol=0.001)
        del actual, scale
    assert_capture_and_replay(events)
    for ends in ([16, 8, 32], [-1, 16, 32], [0, 16, 31]):
        groups.copy_(torch.tensor(ends))
        invalid_y, invalid_scale = compiled(*tensors, groups)
        assert invalid_scale.isnan().all().item()
        assert torch.count_nonzero(invalid_y).item() == 0
        del invalid_y, invalid_scale
    groups.copy_(torch.tensor([0, 16, 32]))
    expected, expected_scale = reference((*inputs, [0, 16, 32]))
    actual, scale = compiled(*tensors, groups)
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=1)
    torch.testing.assert_close(scale.cpu(), expected_scale, rtol=0.001, atol=0.001)


@pytest.mark.usefixtures('isolated_compile_cache')
def test_grouped_matmul_swiglu_quant_graph_contract():
    x, w, ws, xs, groups = device_args(make_inputs(params(0)[0]))
    args = (x, w, ws, xs, groups.int())
    torch.library.opcheck(op, args, test_utils=('test_schema', 'test_faketensor'))
    with torch.inference_mode():
        compiled = torch.compile(op, backend='npugraph_ex', fullgraph=True, dynamic=False)
        torch.testing.assert_close(compiled(*args), op(*args))
        empty = (x[:0], w, ws, xs[:0], torch.zeros_like(groups))
        torch.testing.assert_close(compiled(*empty), op(*empty))


@pytest.mark.benchmark
@pytest.mark.parametrize('p', params(0), ids=make_param_id)
def test_grouped_matmul_swiglu_quant_benchmark(benchmark_timer, benchmark_record, p):
    args = device_args(make_inputs(p))
    out = op(*args)
    time_us = benchmark_timer(lambda: op(*args))
    size = count_bytes(*args, out)
    benchmark_record(
        kernel='grouped_matmul_swiglu_quant',
        operation='fwd',
        params=p,
        time_us=time_us,
        bandwidth_gbs=size / time_us / 1e3,
    )
