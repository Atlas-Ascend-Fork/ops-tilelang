# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import pytest
import torch

from cann_ops_tilelang import index_select
from cann_ops_tilelang.config import get_device
from cann_ops_tilelang.tensor.index_select import _index_select_fake
from tests.tensor import indexing_ref as ref
from tests.tensor.indexing_ref import graph_test_env as graph_test_env
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level


def _is_case(shape, dim, m, dtype, idx_dtype='i32'):
    return {'shape': shape, 'dim': dim, 'm': m, 'dtype': dtype, 'idx_dtype': idx_dtype}


_L0_CASES = (
    _is_case((32, 256), 0, 128, 'bf16', 'i32'),
    _is_case((64, 512), 0, 600, 'bf16', 'i64'),
    _is_case((16, 4608), 0, 32, 'f32', 'i64'),
    _is_case((128, 6), 0, 256, 'i32', 'i64'),
    _is_case((32, 33), 0, 48, 'i8', 'i32'),
    _is_case((1, 16), 1, 6, 'f32', 'i32'),
    _is_case((1, 16), -1, 5, 'bf16', 'i64'),
    _is_case((32, 64), 0, 48, 'bool', 'i32'),
    _is_case((32, 64), 0, 48, 'fp8e4m3', 'i32'),
    _is_case((4, 16, 7), 1, 9, 'f32', 'i32'),
    _is_case((3, 5, 4), -1, 6, 'i16', 'i64'),
    _is_case((19,), 0, 11, 'i64', 'i32'),
    _is_case((2, 1, 1, 1, 1, 1, 3, 4), 6, 5, 'f16', 'i32'),
    _is_case((), 0, 1, 'f32', 'i32'),
    _is_case((8, 16), 0, 0, 'bf16', 'i32'),
    _is_case((0, 16), 0, 0, 'f32', 'i64'),
)

_L1_EXTRA = (
    _is_case((32, 64), 0, 48, 'fp8e5m2', 'i64'),
    _is_case((64, 128), 0, 80, 'i8', 'i32'),
    _is_case((64, 128), 0, 80, 'u8', 'i64'),
    _is_case((2, 8, 16, 4), 2, 10, 'bf16', 'i32'),
    _is_case((32, 1024), 0, 520, 'f16', 'i32'),
    _is_case((32, 3072), 0, 600, 'bf16', 'i32'),
    _is_case((32, 6144), 0, 64, 'bf16', 'i64'),
    _is_case((1, 16, 4096), 1, 24, 'f32', 'i32'),
    _is_case((32, 2048), 0, 128, 'f32', 'i64'),
    _is_case((24, 3), 0, 40, 'i16', 'i32'),
)

_L2_EXTRA = (
    _is_case((4, 8, 16), 0, 12, 'bool', 'i64'),
    _is_case((8, 6, 5, 3, 2), -2, 7, 'i64', 'i64'),
    _is_case((32, 4096), 0, 192, 'bf16', 'i32'),
)


def _make_inputs(shape, dim, m, dtype, idx_dtype, device, seed=0):
    x = ref.make_data_tensor(shape, dtype, device, seed=seed)
    axis = dim + len(shape) if len(shape) > 0 and dim < 0 else dim
    high = max(1, shape[axis]) if len(shape) > 0 else 1
    if len(shape) == 0:
        idx = torch.zeros((), dtype=idx_dtype, device=device)
    else:
        raw = (torch.arange(m, dtype=torch.int64) * 13 + seed * 5) % high
        idx = raw.to(idx_dtype).to(device)
    return x, idx


def test_index_select_reference_and_negative_control():
    x = torch.tensor([[10, 20, 30], [40, 50, 60]], dtype=torch.int32)
    idx = torch.tensor([1, 0, 1], dtype=torch.int32)
    expected = ref.index_select_golden(x, 0, idx)
    ref.assert_bitwise_equal(expected, torch.tensor([[40, 50, 60], [10, 20, 30], [40, 50, 60]], dtype=torch.int32))
    bad = expected.clone()
    bad[0, 0] = 999
    with pytest.raises(AssertionError):
        ref.assert_bitwise_equal(bad, expected)


@pytest.mark.npu
@pytest.mark.parametrize(
    'params', ref.select_level_cases(get_test_level(), _L0_CASES, _L1_EXTRA, _L2_EXTRA), ids=make_param_id
)
def test_index_select_precision(params):
    device = get_device()
    dtype = ref.DTYPES.get(params.get('dtype'))
    idx_dtype = ref.IDX_DTYPES.get(params.get('idx_dtype'))
    x, idx = _make_inputs(params.get('shape'), params.get('dim'), params.get('m'), dtype, idx_dtype, device)
    x_orig = x.cpu().clone()
    idx_orig = idx.cpu().clone()
    actual = index_select(x, params.get('dim'), idx)
    expected = ref.index_select_golden(x, params.get('dim'), idx)
    ref.assert_bitwise_equal(actual, expected, label='index_select')
    ref.assert_bitwise_equal(x, x_orig, label='x_ro')
    ref.assert_bitwise_equal(idx, idx_orig, label='idx_ro')
    if actual.numel() > 0:
        ref.check_true(actual.data_ptr() != x.data_ptr(), 'output must not alias x')


@pytest.mark.npu
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32], ids=['bf16', 'f16', 'f32'])
@pytest.mark.parametrize(('shape', 'dim'), [((32, 64), 0), ((32, 6), 0), ((4, 8, 5), 1)], ids=['dma', 'narrow', 'simt'])
def test_index_select_special_float_bits(dtype, shape, dim):
    device = get_device()
    x = ref.make_special_float_tensor(shape, dtype, device)
    idx = (torch.arange(shape[dim] + 3, dtype=torch.int64) % shape[dim]).to(torch.int32).to(device)
    ref.assert_bitwise_equal(index_select(x, dim, idx), ref.index_select_golden(x, dim, idx), label='special_bits')


@pytest.mark.npu
def test_index_select_0d_index_and_offset():
    device = get_device()
    x2d = ref.make_data_tensor((8, 6), torch.int32, device, seed=2)
    idx0 = torch.tensor(3, dtype=torch.int32, device=device)
    ref.assert_bitwise_equal(index_select(x2d, 0, idx0), ref.index_select_golden(x2d, 0, idx0), label='0d_idx_dim0')
    ref.assert_bitwise_equal(index_select(x2d, 1, idx0), ref.index_select_golden(x2d, 1, idx0), label='0d_idx_dim1')
    for offset in (1, 16):
        base_x = ref.make_data_tensor((64 * 32 + offset + 4,), torch.bfloat16, device, seed=3)
        x = base_x[slice(offset, offset + 64 * 32)].view(64, 32)
        base_i = torch.arange(120 + offset, dtype=torch.int32, device=device) % 64
        idx = base_i[slice(offset, offset + 96)]
        ref.assert_bitwise_equal(index_select(x, 0, idx), ref.index_select_golden(x, 0, idx), label=f'off={offset}')
    x_al = ref.make_data_tensor((64, 32), torch.bfloat16, device, seed=4)
    i_un = (torch.arange(100, dtype=torch.int32, device=device) % 64)[1:97]
    ref.assert_bitwise_equal(index_select(x_al, 0, i_un), ref.index_select_golden(x_al, 0, i_un), label='unaligned_idx')
    x_un = ref.make_data_tensor((32 * 6 + 4,), torch.int32, device, seed=5)[slice(1, 1 + 32 * 6)].view(32, 6)
    i_al = torch.arange(48, dtype=torch.int32, device=device) % 32
    ref.assert_bitwise_equal(index_select(x_un, 0, i_al), ref.index_select_golden(x_un, 0, i_al), label='narrow_unx')
    for fp8_dt in (torch.float8_e4m3fn, torch.float8_e5m2):
        xf = ref.make_special_float_tensor((16, 32), fp8_dt, device)
        ixf = torch.arange(12, dtype=torch.int32, device=device)
        ref.assert_bitwise_equal(index_select(xf, 0, ixf), ref.index_select_golden(xf, 0, ixf), label=f'sp_{fp8_dt}')


@pytest.mark.npu
@pytest.mark.parametrize(
    ('kind', 'exc'),
    [
        ('cpu_x', ValueError),
        ('noncontig_x', ValueError),
        ('noncontig_idx', ValueError),
        ('bad_dtype', TypeError),
        ('bad_idx_dtype', TypeError),
        ('idx_2d', ValueError),
        ('dim_oob', IndexError),
        ('bad_dim_type', (TypeError, RuntimeError)),
        ('rank_9', ValueError),
        ('zero_d_bad_m', ValueError),
        ('empty_target_axis', IndexError),
    ],
)
def test_index_select_validation(kind, exc):
    device = get_device()
    x = torch.randn((8, 16), dtype=torch.float32, device=device)
    idx = torch.zeros((4,), dtype=torch.int32, device=device)
    dim = 0
    if kind == 'cpu_x':
        x = x.cpu()
    elif kind == 'noncontig_x':
        x = x.t()
    elif kind == 'noncontig_idx':
        idx = torch.arange(8, dtype=torch.int32, device=device)[::2]
    elif kind == 'bad_dtype':
        x = torch.empty((8, 16), dtype=torch.complex64, device=device)
    elif kind == 'bad_idx_dtype':
        idx = idx.float()
    elif kind == 'idx_2d':
        idx = idx.view(2, 2)
    elif kind == 'dim_oob':
        dim = 2
    elif kind == 'bad_dim_type':
        dim = '0'
    elif kind == 'rank_9':
        x = torch.empty((1,) * 9, dtype=torch.float32, device=device)
    elif kind == 'zero_d_bad_m':
        x = torch.tensor(1.0, dtype=torch.float32, device=device)
    elif kind == 'empty_target_axis':
        x = torch.empty((0, 16), dtype=torch.float32, device=device)
    for fn in (index_select, _index_select_fake):
        with pytest.raises(exc):
            fn(x, dim, idx)


@pytest.mark.npu
def test_index_select_rejects_fractal_nz():
    device = get_device()
    x_nz = ref.make_fractal_nz(ref.make_data_tensor((32, 64), torch.bfloat16, device, seed=1))
    idx = torch.zeros((16,), dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match='physical format'):
        index_select(x_nz, 0, idx)
    x_4d = ref.make_data_tensor((2, 3, 4, 8), torch.bfloat16, device, seed=2)
    idx_4d = torch.tensor([2, 0, 1], dtype=torch.int32, device=device)
    ref.assert_bitwise_equal(index_select(x_4d, 1, idx_4d), ref.index_select_golden(x_4d, 1, idx_4d), label='nchw_ok')
    x_1d = ref.make_data_tensor((8,), torch.float32, device, seed=3)[::2][:1]
    idx_z = torch.zeros((4,), dtype=torch.int32, device=device)
    ref.assert_bitwise_equal(index_select(x_1d, 0, idx_z), ref.index_select_golden(x_1d, 0, idx_z), label='size1_1d')
    x_2d = ref.make_data_tensor((16, 4), torch.float32, device, seed=4).t()[:, :1]
    idx_u = torch.zeros((10,), dtype=torch.int32, device=device)[1:5]
    ref.assert_bitwise_equal(index_select(x_2d, 1, idx_z), ref.index_select_golden(x_2d, 1, idx_z), label='size1_2d_d1')
    ref.assert_bitwise_equal(index_select(x_2d, 0, idx_u), ref.index_select_golden(x_2d, 0, idx_u), label='size1_2d_d0')
    x_3d = ref.make_data_tensor((8, 4, 32), torch.float32, device, seed=5).permute(1, 2, 0)[:, :, :1]
    idx_3d = torch.tensor([0, 3, 1], dtype=torch.int32, device=device)
    ref.assert_bitwise_equal(index_select(x_3d, 1, idx_3d), ref.index_select_golden(x_3d, 1, idx_3d), label='size1_3d')


@pytest.mark.npu
def test_index_select_registration_and_fake(monkeypatch):
    device = get_device()
    x, idx = _make_inputs((32, 64), 0, 16, torch.bfloat16, torch.int32, device)
    torch.library.opcheck(index_select, (x, 0, idx), test_utils=('test_schema', 'test_faketensor'))

    def make_fake():
        return (
            torch.empty((32, 64), dtype=torch.bfloat16, device='npu'),
            0,
            torch.empty((16,), dtype=torch.int32, device='npu'),
        ), {}

    ref.verify_fake_isolation(
        index_select, 'cann_ops_tilelang.tensor.index_select', '_index_select_impl', make_fake, monkeypatch
    )


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
@pytest.mark.parametrize(
    ('shape', 'dim', 'm', 'dtype'),
    [
        ((32, 256), 0, 64, torch.bfloat16),
        ((64, 6), 0, 32, torch.int32),
        ((4, 8, 5), 1, 6, torch.float32),
        ((8, 16), 0, 0, torch.float32),
    ],
    ids=['dma', 'narrow', 'simt', 'empty'],
)
@torch.inference_mode()
def test_index_select_compile(shape, dim, m, dtype):
    device = get_device()
    compiled = torch.compile(index_select, backend='npugraph_ex', fullgraph=True, dynamic=False)
    x, idx = _make_inputs(shape, dim, m, dtype, torch.int32, device, seed=0)
    for step in range(3):
        if step == 1:
            nx, ni = _make_inputs(shape, dim, m, dtype, torch.int32, device, seed=1)
            x.copy_(nx)
            idx.copy_(ni)
        elif step == 2:
            x, idx = _make_inputs(shape, dim, m, dtype, torch.int32, device, seed=2)
        ref.assert_bitwise_equal(compiled(x, dim, idx), ref.index_select_golden(x, dim, idx), label=f'step={step}')


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
def test_index_select_compile_no_grad_and_model():
    device = get_device()
    x, idx = _make_inputs((32, 128), 0, 48, torch.float32, torch.int32, device)

    def model(inp, ind):
        return index_select(inp, 0, ind) + 1.0

    def step_prepare(step):
        x.add_(float(step))
        return (x, idx), ref.index_select_golden(x, 0, idx) + 1.0

    def check_step(actual, args, expected, step):
        _ = args
        ref.assert_bitwise_equal(actual, expected, label=f'is_replay={step}')

    ref.verify_model_replay(model, step_prepare, check_step)


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
@torch.inference_mode()
def test_index_select_compile_offset_switch():
    device = get_device()
    compiled = torch.compile(index_select, backend='npugraph_ex', fullgraph=True, dynamic=False)
    backing = ref.make_data_tensor((64 * 128 + 32,), torch.bfloat16, device, seed=8)
    idx = torch.arange(64, dtype=torch.int32, device=device)
    for off in (16, 1, 0, 1):
        view = backing[slice(off, off + 64 * 128)].view(64, 128)
        ref.assert_bitwise_equal(compiled(view, 0, idx), ref.index_select_golden(view, 0, idx), label=f'off={off}')


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
@torch.inference_mode()
def test_index_select_compile_core_config(monkeypatch):
    device = get_device()
    x, idx = _make_inputs((64, 128), 0, 96, torch.bfloat16, torch.int32, device)
    expected = ref.index_select_golden(x, 0, idx)

    def make_args():
        return (x, 0, idx), {}, expected

    def check_res(result, args, exp, label):
        _ = args
        ref.assert_bitwise_equal(result, exp, label=label)

    ref.verify_core_reconfig(index_select, make_args, check_res, monkeypatch)


@pytest.mark.npu
@pytest.mark.benchmark
@pytest.mark.parametrize(
    'params',
    [
        {'case': 'GS03', 'rows': 4096, 'cols': 4096, 'm': 24576, 'dtype': 'bf16', 'idx_dtype': 'i32'},
        {'case': 'GS05', 'rows': 16160, 'cols': 7168, 'm': 8192, 'dtype': 'bf16', 'idx_dtype': 'i64'},
        {'case': 'GS04', 'rows': 32320, 'cols': 5120, 'm': 4096, 'dtype': 'bf16', 'idx_dtype': 'i64'},
        {'case': 'GS07', 'rows': 262144, 'cols': 256, 'm': 24576, 'dtype': 'bf16', 'idx_dtype': 'i64'},
        {'case': 'GS02', 'rows': 8192, 'cols': 512, 'm': 2048, 'dtype': 'bf16', 'idx_dtype': 'i32'},
        {'case': 'GS01', 'rows': 32, 'cols': 4096, 'm': 192, 'dtype': 'bf16', 'idx_dtype': 'i32'},
        {'case': 'GS06', 'rows': 129280, 'cols': 6, 'm': 4096, 'dtype': 'i32', 'idx_dtype': 'i64'},
    ],
    ids=make_param_id,
)
def test_index_select_benchmark(benchmark_timer, benchmark_record, params):
    device = get_device()
    dtype = ref.DTYPES.get(params.get('dtype'))
    idx_dtype = ref.IDX_DTYPES.get(params.get('idx_dtype'))
    rows, cols, m = params.get('rows'), params.get('cols'), params.get('m')
    x, idx = _make_inputs((rows, cols), 0, m, dtype, idx_dtype, device)
    index_select(x, 0, idx)
    time_us = benchmark_timer(lambda: index_select(x, 0, idx))
    total_bytes = m * cols * x.element_size() * 2 + m * idx.element_size()
    benchmark_record(
        kernel='index_select',
        operation='forward',
        params=params,
        time_us=time_us,
        bandwidth_gbs=total_bytes / time_us / 1e3,
    )
