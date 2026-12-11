# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import pytest
import torch

from cann_ops_tilelang import gather_elements
from cann_ops_tilelang.config import get_device
from cann_ops_tilelang.tensor.gather_elements import _gather_elements_fake
from tests.tensor import indexing_ref as ref
from tests.tensor.indexing_ref import graph_test_env as graph_test_env
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level


def _ge_case(x_shape, idx_shape, dim, dtype, idx_dtype='i64'):
    return {'x_shape': x_shape, 'idx_shape': idx_shape, 'dim': dim, 'dtype': dtype, 'idx_dtype': idx_dtype}


_L0_CASES = (
    _ge_case((128, 64), (128, 1), 1, 'bf16', 'i64'),
    _ge_case((4200, 32), (4200, 1), 1, 'bf16', 'i32'),
    _ge_case((64, 128), (64, 16), 1, 'i64', 'i64'),
    _ge_case((6000, 64), (6000, 6), 1, 'f32', 'i64'),
    _ge_case((32, 384), (32, 6), 1, 'f32', 'i32'),
    _ge_case((3, 8, 5), (2, 6, 4), 0, 'f16', 'i32'),
    _ge_case((4, 6, 8), (3, 5, 4), -1, 'bool', 'i64'),
    _ge_case((16, 12), (16, 4), 1, 'i16', 'i32'),
    _ge_case((16, 12), (16, 4), 1, 'fp8e4m3', 'i64'),
    _ge_case((2, 1, 1, 1, 1, 1, 3, 4), (2, 1, 1, 1, 1, 1, 2, 3), 7, 'i32', 'i32'),
    _ge_case((), (), 0, 'f32', 'i32'),
    _ge_case((8, 16), (8, 0), 1, 'bf16', 'i64'),
    _ge_case((0, 16), (0, 4), 1, 'f32', 'i32'),
)

_L1_EXTRA = (
    _ge_case((16, 32), (16, 8), 1, 'i8', 'i32'),
    _ge_case((16, 32), (16, 8), 1, 'u8', 'i64'),
    _ge_case((16, 32), (16, 8), 1, 'fp8e5m2', 'i32'),
    _ge_case((16, 32), (16, 8), 1, 'f64', 'i64'),
    _ge_case((4200, 16), (4200, 1), 1, 'i64', 'i64'),
    _ge_case((6001, 16), (6001, 6), 1, 'i16', 'i32'),
    _ge_case((12, 10), (8, 5), 0, 'bf16', 'i32'),
    _ge_case((19,), (11,), 0, 'i32', 'i64'),
    _ge_case((6001, 16), (6001, 6), 1, 'f32', 'i64'),
)

_L2_EXTRA = (
    _ge_case((4, 16384), (4, 4096), 1, 'i64', 'i64'),
    _ge_case((512, 128), (512, 6), 1, 'f32', 'i64'),
    _ge_case((2, 4, 6, 8, 3), (2, 3, 5, 4, 2), -2, 'f16', 'i64'),
)


def _make_inputs(x_shape, idx_shape, dim, dtype, idx_dtype, device, seed=0):
    x = ref.make_data_tensor(x_shape, dtype, device, seed=seed)
    axis = dim + len(x_shape) if len(x_shape) > 0 and dim < 0 else dim
    high = max(1, x_shape[axis]) if len(x_shape) > 0 else 1
    if len(x_shape) == 0:
        return x, torch.zeros((), dtype=idx_dtype, device=device)
    total = 1
    for s in idx_shape:
        total *= s
    raw = (torch.arange(total, dtype=torch.int64) * 17 + seed * 9) % high
    return x, raw.reshape(idx_shape).to(idx_dtype).to(device)


def test_gather_elements_reference_and_negative_control():
    x = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.int32)
    idx = torch.tensor([[2, 0], [1, 1]], dtype=torch.int64)
    expected = ref.gather_elements_golden(x, 1, idx)
    ref.assert_bitwise_equal(expected, torch.tensor([[3, 1], [5, 5]], dtype=torch.int32))
    bad = expected.clone()
    bad[1, 0] = -1
    with pytest.raises(AssertionError):
        ref.assert_bitwise_equal(bad, expected)


@pytest.mark.npu
@pytest.mark.parametrize(
    'params', ref.select_level_cases(get_test_level(), _L0_CASES, _L1_EXTRA, _L2_EXTRA), ids=make_param_id
)
def test_gather_elements_precision(params):
    device = get_device()
    dtype = ref.DTYPES.get(params.get('dtype'))
    idx_dtype = ref.IDX_DTYPES.get(params.get('idx_dtype'))
    dim = params.get('dim')
    x, idx = _make_inputs(params.get('x_shape'), params.get('idx_shape'), dim, dtype, idx_dtype, device)
    x_orig, idx_orig = x.cpu().clone(), idx.cpu().clone()
    actual = gather_elements(x, dim, idx)
    ref.assert_bitwise_equal(actual, ref.gather_elements_golden(x, dim, idx), label='gather_elements')
    ref.assert_bitwise_equal(x, x_orig, label='x_ro')
    ref.assert_bitwise_equal(idx, idx_orig, label='idx_ro')


@pytest.mark.npu
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32], ids=['bf16', 'f16', 'f32'])
@pytest.mark.parametrize(
    ('x_shape', 'idx_shape', 'dim'),
    [
        ((4200, 16), (4200, 1), 1),
        ((6000, 16), (6000, 6), 1),
        ((6001, 16), (6001, 6), 1),
        ((4, 8, 5), (3, 6, 4), 0),
    ],
    ids=['k1_ilp4', 'ub_io', 'coreseq_ilp4', 'flat_3d'],
)
def test_gather_elements_special_float_bits(dtype, x_shape, idx_shape, dim):
    device = get_device()
    x = ref.make_special_float_tensor(x_shape, dtype, device)
    _, idx = _make_inputs(x_shape, idx_shape, dim, dtype, torch.int64, device, seed=4)
    ref.assert_bitwise_equal(
        gather_elements(x, dim, idx), ref.gather_elements_golden(x, dim, idx), label='special_bits'
    )


@pytest.mark.npu
@pytest.mark.parametrize(
    'dtype', [torch.float64, torch.float8_e4m3fn, torch.float8_e5m2], ids=['f64', 'fp8e4m3', 'fp8e5m2']
)
def test_gather_elements_special_f64_fp8_bits(dtype):
    device = get_device()
    x = ref.make_special_float_tensor((16, 12), dtype, device)
    _, idx = _make_inputs((16, 12), (16, 6), 1, dtype, torch.int64, device, seed=5)
    ref.assert_bitwise_equal(gather_elements(x, 1, idx), ref.gather_elements_golden(x, 1, idx), label='f64_fp8_bits')


@pytest.mark.npu
def test_gather_elements_noncontiguous_and_offset():
    device = get_device()
    base = ref.make_data_tensor((12 * 16 + 7,), torch.float32, device, seed=2)
    x = base[slice(3, 3 + 12 * 16)].view(12, 16).t()
    idx = (torch.arange(16 * 6, dtype=torch.int64, device=device) % 12).view(6, 16).t()
    ref.assert_bitwise_equal(gather_elements(x, 1, idx), ref.gather_elements_golden(x, 1, idx), label='noncontig')


@pytest.mark.npu
@pytest.mark.parametrize(
    ('kind', 'exc'),
    [
        ('cpu_x', ValueError),
        ('bad_dtype', TypeError),
        ('bad_idx_dtype', TypeError),
        ('rank_mismatch', ValueError),
        ('prefix_exceeds', ValueError),
        ('dim_oob', IndexError),
        ('bad_dim_type', (TypeError, RuntimeError)),
        ('rank_9', ValueError),
        ('empty_target_axis', IndexError),
    ],
)
def test_gather_elements_validation(kind, exc):
    device = get_device()
    x = torch.randn((8, 16), dtype=torch.float32, device=device)
    idx = torch.zeros((8, 4), dtype=torch.int64, device=device)
    dim = 1
    if kind == 'cpu_x':
        x = x.cpu()
    elif kind == 'bad_dtype':
        x = torch.empty((8, 16), dtype=torch.complex64, device=device)
    elif kind == 'bad_idx_dtype':
        idx = idx.float()
    elif kind == 'rank_mismatch':
        idx = torch.zeros((8,), dtype=torch.int64, device=device)
    elif kind == 'prefix_exceeds':
        idx = torch.zeros((9, 4), dtype=torch.int64, device=device)
    elif kind == 'dim_oob':
        dim = 2
    elif kind == 'bad_dim_type':
        dim = '1'
    elif kind == 'rank_9':
        x = torch.empty((1,) * 9, dtype=torch.float32, device=device)
        idx = torch.zeros((1,) * 9, dtype=torch.int64, device=device)
    elif kind == 'empty_target_axis':
        x = torch.empty((8, 0), dtype=torch.float32, device=device)
    for fn in (gather_elements, _gather_elements_fake):
        with pytest.raises(exc):
            fn(x, dim, idx)


@pytest.mark.npu
def test_gather_elements_rejects_fractal_nz():
    device = get_device()
    x_nz = ref.make_fractal_nz(ref.make_data_tensor((64, 256), torch.bfloat16, device, seed=1))
    idx = torch.zeros((64, 1), dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match='physical format'):
        gather_elements(x_nz, 1, idx)
    x_nhwc = torch.ops.npu.npu_format_cast(ref.make_data_tensor((2, 3, 4, 5), torch.float32, device, seed=3), 1)
    idx_4d = torch.zeros((2, 2, 4, 5), dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match='physical format'):
        gather_elements(x_nhwc, 1, idx_4d)
    x_5d = ref.make_data_tensor((2, 2, 3, 4, 4), torch.bfloat16, device, seed=2)
    idx_5d = torch.zeros((2, 2, 2, 4, 4), dtype=torch.int32, device=device)
    ref.assert_bitwise_equal(
        gather_elements(x_5d, 2, idx_5d), ref.gather_elements_golden(x_5d, 2, idx_5d), label='ncdhw_ok'
    )


@pytest.mark.npu
def test_gather_elements_registration_and_fake(monkeypatch):
    device = get_device()
    x, idx = _make_inputs((32, 64), (32, 6), 1, torch.float32, torch.int32, device)
    torch.library.opcheck(gather_elements, (x, 1, idx), test_utils=('test_schema', 'test_faketensor'))

    def make_fake():
        return (
            torch.empty((32, 64), dtype=torch.float32, device='npu'),
            1,
            torch.empty((32, 6), dtype=torch.int64, device='npu'),
        ), {}

    ref.verify_fake_isolation(
        gather_elements, 'cann_ops_tilelang.tensor.gather_elements', '_gather_elements_impl', make_fake, monkeypatch
    )


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
@pytest.mark.parametrize(
    ('x_shape', 'idx_shape', 'dim', 'dtype'),
    [
        ((64, 128), (64, 1), 1, torch.bfloat16),
        ((64, 128), (64, 6), 1, torch.float32),
        ((6000, 16), (6000, 6), 1, torch.float32),
        ((4, 8, 5), (3, 6, 4), 0, torch.float16),
    ],
    ids=['k1', 'coreseq', 'ub_io', 'flat_3d'],
)
@torch.inference_mode()
def test_gather_elements_compile(x_shape, idx_shape, dim, dtype):
    device = get_device()
    compiled = torch.compile(gather_elements, backend='npugraph_ex', fullgraph=True, dynamic=False)
    x, idx = _make_inputs(x_shape, idx_shape, dim, dtype, torch.int64, device, seed=0)
    for step in range(3):
        if step == 1:
            nx, ni = _make_inputs(x_shape, idx_shape, dim, dtype, torch.int64, device, seed=1)
            x.copy_(nx)
            idx.copy_(ni)
        elif step == 2:
            x, idx = _make_inputs(x_shape, idx_shape, dim, dtype, torch.int64, device, seed=2)
        ref.assert_bitwise_equal(compiled(x, dim, idx), ref.gather_elements_golden(x, dim, idx), label=f'step={step}')


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
def test_gather_elements_compile_replay_and_model():
    device = get_device()
    x, idx = _make_inputs((64, 128), (64, 6), 1, torch.float32, torch.int64, device)

    def model(inp, ind):
        return gather_elements(inp, 1, ind) * 2.0

    def step_prepare(step):
        x.add_(float(step))
        return (x, idx), ref.gather_elements_golden(x, 1, idx) * 2.0

    def check_step(actual, args, expected, step):
        _ = args
        ref.assert_bitwise_equal(actual, expected, label=f'ge_replay={step}')

    ref.verify_model_replay(model, step_prepare, check_step)


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
@torch.inference_mode()
def test_gather_elements_compile_offset_switch():
    device = get_device()
    compiled = torch.compile(gather_elements, backend='npugraph_ex', fullgraph=True, dynamic=False)
    x = ref.make_data_tensor((6000, 16), torch.float32, device, seed=6)
    backing = (torch.arange(6000 * 6 + 32, dtype=torch.int64, device=device) * 7) % 16
    for off in (16, 1, 0, 1):
        idx = backing[slice(off, off + 6000 * 6)].view(6000, 6)
        ref.assert_bitwise_equal(compiled(x, 1, idx), ref.gather_elements_golden(x, 1, idx), label=f'off={off}')


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
@torch.inference_mode()
def test_gather_elements_compile_core_config(monkeypatch):
    device = get_device()
    x, idx = _make_inputs((256, 128), (256, 6), 1, torch.float32, torch.int64, device)
    expected = ref.gather_elements_golden(x, 1, idx)

    def make_args():
        return (x, 1, idx), {}, expected

    def check_res(result, args, exp, label):
        _ = args
        ref.assert_bitwise_equal(result, exp, label=label)

    ref.verify_core_reconfig(gather_elements, make_args, check_res, monkeypatch)


@pytest.mark.npu
@pytest.mark.benchmark
@pytest.mark.parametrize(
    'params',
    [
        {'case': 'GS14', 'rows': 16384, 'x_cols': 384, 'k': 6, 'dtype': 'f32', 'idx_dtype': 'i64'},
        {'case': 'GS16', 'rows': 4, 'x_cols': 16384, 'k': 4096, 'dtype': 'i64', 'idx_dtype': 'i64'},
        {'case': 'GS15', 'rows': 4096, 'x_cols': 129280, 'k': 1, 'dtype': 'bf16', 'idx_dtype': 'i64'},
        {'case': 'GS13', 'rows': 32, 'x_cols': 384, 'k': 6, 'dtype': 'f32', 'idx_dtype': 'i64'},
    ],
    ids=make_param_id,
)
def test_gather_elements_benchmark(benchmark_timer, benchmark_record, params):
    device = get_device()
    dtype = ref.DTYPES.get(params.get('dtype'))
    idx_dtype = ref.IDX_DTYPES.get(params.get('idx_dtype'))
    rows, x_cols, k = params.get('rows'), params.get('x_cols'), params.get('k')
    x, idx = _make_inputs((rows, x_cols), (rows, k), 1, dtype, idx_dtype, device)
    gather_elements(x, 1, idx)
    time_us = benchmark_timer(lambda: gather_elements(x, 1, idx))
    total_bytes = rows * k * (2 * x.element_size() + idx.element_size())
    benchmark_record(
        kernel='gather_elements',
        operation='forward',
        params=params,
        time_us=time_us,
        bandwidth_gbs=total_bytes / time_us / 1e3,
    )
