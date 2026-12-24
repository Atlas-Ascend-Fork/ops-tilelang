# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import importlib
import logging

import pytest
import torch
from tilelang import tvm
from torch._subclasses.fake_tensor import FakeTensorMode

from cann_ops_tilelang import muon_update
from cann_ops_tilelang.config import get_device, get_num_vector_cores, reset_runtime_config, set_num_ai_cores
from cann_ops_tilelang.optim.muon_update_kernel import get_muon_update_kernel
from tests.optim.muon_update_ref import muon_update_ref
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level

pytestmark = pytest.mark.npu

_BENCHMARKS = [
    dict(shape='128x4096', dtype='float32'),
    dict(shape='4096x4096', dtype='float32'),
    dict(shape='4096x4096', dtype='bfloat16'),
    dict(shape='8x2048x2048', dtype='bfloat16'),
]


def _samples(level):
    samples = [*_BENCHMARKS, dict(shape='1', dtype='float32'), dict(shape='257', dtype='bfloat16')]
    if level >= 1:
        for shape in ('63', '64', '65', '127x129', '2x3x513', '1048577'):
            samples.extend(dict(shape=shape, dtype=dtype) for dtype in ('float32', 'bfloat16'))
    if level >= 2:
        for shape in ('1x1x1x1x1x1x1x7', '8191', '8192', '8193', '7168x2048', '32320x4096'):
            samples.extend(dict(shape=shape, dtype=dtype) for dtype in ('float32', 'bfloat16'))
        samples.extend(dict(shape=shape, dtype='float32') for shape in ('4095', '4096', '4097'))
    return samples


def _inputs(params):
    shape = tuple(map(int, params['shape'].split('x')))
    var = torch.randn(shape, device=get_device(), dtype=getattr(torch, params['dtype']))
    return var, torch.randn_like(var)


def _check_step(fn, var, update, lr, wd):
    old_update = update.clone()
    ptr = var.data_ptr()
    expected = muon_update_ref(var, update, lr, wd)
    assert fn(var, update, lr, wd) is None
    assert ptr == var.data_ptr()
    torch.testing.assert_close(update, old_update, rtol=0, atol=0)
    torch.testing.assert_close(var, expected, rtol=0, atol=0)


@pytest.mark.parametrize('params', _samples(get_test_level()), ids=make_param_id)
def test_muon_update(params):
    var, update = _inputs(params)
    _check_step(muon_update, var, update, 2.7e-4, 0.1)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@pytest.mark.parametrize('lr,wd', [(1.0, 0.5), (0.0, 0.5), (0.0, 0.0), (0, 0), (-0.0, 0.5)])
def test_muon_update_special_values(dtype, lr, wd):
    tiny = torch.finfo(dtype).tiny
    inf = float('inf')
    nan = float('nan')
    # At lr=0, opposite update signs distinguish -0 + (-0) from -0 + (+0).
    var = torch.tensor(
        [0.0, -0.0, -0.0, -0.0, tiny / 2, -tiny / 2, tiny, -tiny, nan, inf, -inf, inf, 1.0, 1.0, 1.0],
        dtype=dtype,
        device=get_device(),
    )
    update = var.new_tensor([0.0, 0.0, 1.0, -1.0, -0.0, 0.0, tiny / 2, -tiny / 2, 1.0, 1.0, 1.0, inf, nan, inf, -inf])
    old_update = update.cpu()
    expected = muon_update_ref(var, update, lr, wd).cpu()
    assert muon_update(var, update, lr, wd) is None
    for actual, reference in [(var.cpu(), expected), (update.cpu(), old_update)]:
        torch.testing.assert_close(actual, reference, rtol=0, atol=0, equal_nan=True)
        zeros = reference == 0
        assert torch.equal(actual[zeros].signbit(), reference[zeros].signbit())


@pytest.mark.parametrize(
    'dtype,wd,increment,overflow',
    [
        # BF16 decay rounding, including an update that would otherwise cancel the overflow.
        (torch.bfloat16, 2.001, 0.0, False),
        (torch.bfloat16, 2.003, 0.0, True),
        (torch.bfloat16, 2.003, 1e36, True),
        # Without decay, straddle the final BF16 and FP32 overflow thresholds.
        (torch.bfloat16, 0.0, 4e35, False),
        (torch.bfloat16, 0.0, 1e36, True),
        (torch.float32, 0.0, 2.0**102, False),
        (torch.float32, 0.0, 2.0**104, True),
    ],
)
def test_muon_update_overflow(dtype, wd, increment, overflow):
    limit = torch.finfo(dtype).max
    var = torch.tensor([limit, -limit], dtype=dtype, device=get_device())
    update = var.new_tensor([-increment, increment])
    _check_step(muon_update, var, update, 1.0, wd)
    magnitude = float('inf') if overflow else limit
    result = -magnitude if wd else magnitude
    assert var.tolist() == [result, -result]


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_muon_update_slices(dtype):
    n = 1048577
    buf = torch.randn(2 * n + 3, device=get_device(), dtype=dtype)
    stride = n + 1
    guards = buf[::stride].clone()
    var, update = buf.narrow(0, 1, n), buf.narrow(0, n + 2, n)
    for lr, wd in [(0.1, 0.1), (0.0, 0.3), (0.125, 0.0), (0.5, 2.0), (0.25, 0.5)]:
        _check_step(muon_update, var, update, lr, wd)
    torch.testing.assert_close(buf[::stride], guards, rtol=0, atol=0)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
def test_muon_update_tile_switch(dtype):
    boundary = get_num_vector_cores() * 3 * 16 * 1024 // dtype.itemsize
    var = torch.randn(boundary + 1, device=get_device(), dtype=dtype)
    update = torch.randn_like(var)
    for n in (boundary - 1, boundary, boundary + 1):
        _check_step(muon_update, var[:n], update[:n], 0.1, 0.1)


@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32])
@pytest.mark.parametrize('tile_kib', [16, 24])
@pytest.mark.parametrize('tail', [1, 63, 64, 65])
def test_muon_update_tail_guards(dtype, tile_kib, tail):
    # Two full 24 KiB waves reach the switch threshold, so any tail selects the larger tile.
    blocks = 1 if tile_kib == 16 else 2 * get_num_vector_cores()
    n = blocks * tile_kib * 1024 // dtype.itemsize + tail
    buf = torch.randn((2, n + 128), device=get_device(), dtype=dtype)
    left, inputs, right = buf.split([64, n, 64], dim=1)
    old_left, old_right = left.clone(), right.clone()
    var, update = inputs
    _check_step(muon_update, var, update, 0.1, 0.1)
    torch.testing.assert_close(left, old_left, rtol=0, atol=0)
    torch.testing.assert_close(right, old_right, rtol=0, atol=0)


@torch.no_grad()
def test_muon_update_parameter():
    var = torch.nn.Parameter(torch.tensor([2.0, 2.0], device=get_device()))
    update = torch.tensor([3.0, 0.0], device=get_device())
    muon_update(var, update, lr=0.25, weight_decay=0.5)
    torch.testing.assert_close(var, var.new_tensor([1.0, 1.75]), rtol=0, atol=0)


def test_muon_update_empty(monkeypatch):
    def unexpected_launch(*args):
        pytest.fail('empty inputs must skip JIT and launch')

    module = importlib.import_module('cann_ops_tilelang.optim.muon_update')
    monkeypatch.setattr(module, 'get_muon_update_kernel', unexpected_launch)
    var = torch.empty((4, 0, 8), device=get_device())
    assert muon_update(var, torch.empty_like(var), 0.1, 0.1) is None


def test_muon_update_print_source(monkeypatch, caplog):
    logger_name = 'cann_ops_tilelang.optim.muon_update'
    caplog.set_level(logging.INFO, logger=logger_name)
    var = torch.ones(17, device=get_device())
    update = torch.ones_like(var)
    # TileLang's own compilation logs also contain the kernel name.
    for value, expected_levels in [('0', []), ('1', [logging.INFO])]:
        caplog.clear()
        monkeypatch.setenv('OPS_TILELANG_PRINT_KERNEL_SOURCE', value)
        muon_update(var, update, 0.1, 0.1)
        levels = [
            level
            for name, level, message in caplog.record_tuples
            if name == logger_name and 'muon_update_kernel' in message
        ]
        assert levels == expected_levels


@pytest.mark.parametrize(
    'lr,wd', [(-1.0, 0.0), (0.0, -1.0), (float('nan'), 0.0), (0.0, float('inf')), (1e39, 0.0), (1e30, 1e30)]
)
def test_muon_update_invalid_scalars(lr, wd):
    var = torch.ones(1, device=get_device())
    with pytest.raises(ValueError, match='finite'):
        muon_update(var, torch.ones_like(var), lr, wd)


def test_muon_update_scalar_types():
    var = torch.ones(8, device=get_device())
    update = torch.full_like(var, 2)
    for value in (True, 0.1j):
        for lr, wd in [(value, 0.1), (0.1, value)]:
            with pytest.raises(TypeError, match='real host scalars'):
                muon_update(var, update, lr, wd)
    for device in ('cpu', get_device()):
        with pytest.raises(RuntimeError, match='Scalar|number'):
            muon_update(var, update, torch.tensor(0.1, device=device), 0.1)
    torch.testing.assert_close(var, torch.ones_like(var))
    _check_step(muon_update, var, update, 1, 0)


def test_muon_update_invalid_tensors():
    var = torch.empty((3, 3), device=get_device())
    update = torch.empty_like(var)
    for a, b, match in [
        (var, update.view(-1), 'shape'),
        (var[0, 0], update[0, 0], 'rank'),
        (var.view([1] * 8 + [9]), update.view([1] * 8 + [9]), 'rank'),
        (var.T, update, 'contiguous'),
        (var, update.T, 'contiguous'),
        (var, var, 'overlap'),
        (var[:-1], var[1:], 'overlap'),
    ]:
        with pytest.raises(ValueError, match=match):
            muon_update(a, b, 0.1, 0.1)
    with pytest.raises(ValueError, match='overlap'):
        muon_update(var, var, 0.0, 0.1)
    for a, b in [(var.half(), update.half()), (var, update.bfloat16())]:
        with pytest.raises(TypeError, match='dtype'):
            muon_update(a, b, 0.1, 0.1)


def test_muon_update_fake():
    a = torch.randn(17, device=get_device())
    torch.library.opcheck(
        muon_update,
        (a, torch.randn_like(a), 0.1, 0.1),
        test_utils=('test_schema', 'test_faketensor'),
    )
    with FakeTensorMode():
        var = torch.empty((3, 4), device=get_device())
        assert muon_update(var, torch.empty_like(var), 0.1, 0.1) is None
        with pytest.raises(ValueError, match='overlap'):
            muon_update(var[:-1], var[1:], 0.1, 0.1)


@pytest.fixture
def graph_context():
    device_index = torch.npu.current_device()
    gen = torch.npu.default_generators[device_index]
    old = gen.graphsafe_get_state()
    gen.graphsafe_set_state(gen.clone_state())
    torch.compiler.reset()
    try:
        yield
    finally:
        torch.compiler.reset()
        gen.graphsafe_set_state(old)


@pytest.mark.usefixtures('graph_context')
@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@torch.no_grad()
def test_muon_update_graph(dtype):
    var = torch.randn((1024, 1024), device=get_device(), dtype=dtype)
    compiled = torch.compile(muon_update, backend='npugraph_ex', fullgraph=True, dynamic=False)
    update = torch.randn_like(var)
    # Changing a Python scalar specializes a new graph. Reuse each graph once.
    settings = [(0.1, 0.1), (0.2, 0.1), (0.2, 0.3)]
    for step in range(2 * len(settings)):
        lr, wd = settings[step // 2]
        update.fill_(step + 1)
        expected = muon_update_ref(var, update, lr, wd)
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            assert compiled(var, update, lr, wd) is None
            torch.npu.synchronize()
        events = {event.key for event in profile.key_averages()}
        assert 'fx_run_eagerly' not in events
        assert ('acl_graph_capture' in events) == (step % 2 == 0)
        if step % 2:
            assert 'acl_graph_replay' in events
        torch.testing.assert_close(var, expected, rtol=0, atol=0)
        torch.testing.assert_close(update, torch.full_like(update, step + 1), rtol=0, atol=0)
    _check_step(compiled, torch.randn_like(var), torch.randn_like(update), 0.1, 0.1)
    empty = var[:0]
    assert compiled(empty, update[:0], 0.1, 0.1) is None


def test_muon_update_index_width():
    # Check all global indexing expressions without allocating multi-GiB tensors.
    func = get_muon_update_kernel.get_tir('float32', get_num_vector_cores(), 4096)
    widths = {'size': func.buffer_map[func.params[0]].shape[0].dtype}

    def visit(node):
        if isinstance(node, tvm.tirx.For) and node.loop_var.name == 'wave':
            widths['wave'] = node.loop_var.dtype
            widths['extent'] = node.extent.dtype
        if isinstance(node, tvm.tirx.Var) and node.name in ('offset', 'valid'):
            widths[node.name] = node.dtype

    tvm.tirx.stmt_functor.post_order_visit(func.body, visit)
    assert widths == dict.fromkeys(('size', 'wave', 'extent', 'offset', 'valid'), 'int64')


@pytest.mark.usefixtures('graph_context')
@torch.no_grad()
def test_muon_update_core_config(monkeypatch):
    module = importlib.import_module('cann_ops_tilelang.optim.muon_update')
    build = module.get_muon_update_kernel
    launches = []

    def record(dtype, cores, block):
        launches.append(cores)
        return build(dtype, cores, block)

    try:
        with monkeypatch.context() as patch:
            patch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
            reset_runtime_config()
            patch.setattr(module, 'get_muon_update_kernel', record)
            compiled = torch.compile(muon_update, backend='npugraph_ex', fullgraph=True, dynamic=False)
            var = torch.randn(65537, device=get_device())
            update = torch.randn_like(var)
            default = get_num_vector_cores()
            for configure, expected in [
                (reset_runtime_config, default),
                (lambda: set_num_ai_cores(1), 2),
                (reset_runtime_config, default),
            ]:
                configure()
                launches.clear()
                _check_step(compiled, var, update, 0.1, 0.1)
                assert set(launches) == {expected}
    finally:
        reset_runtime_config()


@pytest.mark.benchmark
@pytest.mark.parametrize('params', _BENCHMARKS, ids=make_param_id)
def test_muon_update_benchmark(benchmark_timer, benchmark_record, params):
    var, update = _inputs(params)
    muon_update(var, update, 2.7e-4, 0.1)
    time_us = benchmark_timer(lambda: muon_update(var, update, 2.7e-4, 0.1))
    benchmark_record(
        kernel='muon_update',
        operation='update',
        params=params,
        time_us=time_us,
        bandwidth_gbs=3 * var.nbytes / time_us / 1e3,
    )
