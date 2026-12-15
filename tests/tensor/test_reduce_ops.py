# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import math
import sys

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import cann_ops_tilelang
from cann_ops_tilelang import reduce_max, reduce_mean, reduce_sum
from cann_ops_tilelang.config import (
    clear_runtime_caches,
    get_device,
    get_num_ai_cores,
    get_num_vector_cores,
    reset_runtime_config,
    set_num_ai_cores,
)
from cann_ops_tilelang.tensor.reduce_ops import (
    _normalize_dims,
    _reduce_sum_fake,
    _reduce_sum_impl,
)
from cann_ops_tilelang.tensor.reduce_ops_kernel import (
    get_last_dim_pack_r8_kernel,
    get_last_dim_vcg_shortrow_kernel,
    get_scale_exact_r_kernel,
    get_tiny_last_dim_scalar_kernel,
)
from tests.tensor.reduce_ops_ref import assert_reduce_close, normalize_dims, reduce_golden
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level
from tests.testing.numeric import count_bytes

_DTYPES = {
    'float16': torch.float16,
    'bfloat16': torch.bfloat16,
    'float32': torch.float32,
}


def _call_reduce(op: str, x: torch.Tensor, dim=None, keepdim: bool = False, dtype=None) -> torch.Tensor:
    if op == 'sum':
        return reduce_sum(x, dim=dim, keepdim=keepdim, dtype=dtype)
    if op == 'max':
        return reduce_max(x, dim=dim, keepdim=keepdim)
    if op == 'mean':
        return reduce_mean(x, dim=dim, keepdim=keepdim, dtype=dtype)
    raise ValueError(f'Unknown op {op}')


_L0_PARAMS = (
    {'op': 'sum', 'shape': (4, 6), 'dim': (-1,), 'keepdim': True, 'dtype': 'float32'},
    {'op': 'max', 'shape': (4, 6), 'dim': (-1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'max', 'shape': (4096, 8), 'dim': (-1,), 'keepdim': False, 'dtype': 'bfloat16'},
    {'op': 'mean', 'shape': (1024, 128), 'dim': (-1,), 'keepdim': True, 'dtype': 'bfloat16'},
    {'op': 'max', 'shape': (1024, 128), 'dim': (-1,), 'keepdim': True, 'dtype': 'bfloat16'},
    {'op': 'mean', 'shape': (256, 4096), 'dim': (-1,), 'keepdim': True, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (256, 7168), 'dim': (-1,), 'keepdim': True, 'dtype': 'bfloat16'},
    {'op': 'mean', 'shape': (112, 28672), 'dim': (-1,), 'keepdim': True, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (120, 28672), 'dim': (-1,), 'keepdim': True, 'dtype': 'float32'},
    {'op': 'mean', 'shape': (256, 4, 5120), 'dim': (1,), 'keepdim': False, 'dtype': 'bfloat16'},
    {'op': 'sum', 'shape': (4096, 384), 'dim': (0,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (32, 128, 512), 'dim': (1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (2, 16, 4096), 'dim': (1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (1024, 4096), 'dim': None, 'keepdim': False, 'dtype': 'float32'},
    {'op': 'mean', 'shape': (512,), 'dim': None, 'keepdim': True, 'dtype': 'bfloat16'},
    {'op': 'sum', 'shape': (32, 13), 'dim': (-1,), 'keepdim': False, 'dtype': 'bfloat16'},
    {'op': 'max', 'shape': (4, 9, 7), 'dim': (1,), 'keepdim': True, 'dtype': 'float16'},
    {'op': 'sum', 'shape': (4, 5, 6, 7), 'dim': (1, 3), 'keepdim': True, 'dtype': 'float16', 'out_dtype': 'float32'},
)

_L1_EXTRA_PARAMS = (
    {'op': 'mean', 'shape': (4, 6), 'dim': (-1,), 'keepdim': True, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (256, 8), 'dim': (-1,), 'keepdim': True, 'dtype': 'float16'},
    {'op': 'mean', 'shape': (256, 8), 'dim': (-1,), 'keepdim': False, 'dtype': 'bfloat16', 'out_dtype': 'float32'},
    {'op': 'sum', 'shape': (256, 128), 'dim': (-1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'mean', 'shape': (1024, 512), 'dim': (-1,), 'keepdim': True, 'dtype': 'bfloat16'},
    {'op': 'sum', 'shape': (256, 4096), 'dim': (-1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'max', 'shape': (256, 7168), 'dim': (-1,), 'keepdim': True, 'dtype': 'bfloat16'},
    {'op': 'mean', 'shape': (256, 7168), 'dim': (-1,), 'keepdim': True, 'dtype': 'bfloat16'},
    {'op': 'max', 'shape': (64, 129280), 'dim': (-1,), 'keepdim': True, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (256, 4, 5120), 'dim': (1,), 'keepdim': True, 'dtype': 'bfloat16'},
    {'op': 'mean', 'shape': (1024, 384), 'dim': (0,), 'keepdim': True, 'dtype': 'bfloat16'},
    {'op': 'max', 'shape': (1024, 4096), 'dim': None, 'keepdim': False, 'dtype': 'float32'},
    {'op': 'mean', 'shape': (4, 5, 6, 7), 'dim': (0, 2), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'mean', 'shape': (64, 128), 'dim': (-1,), 'keepdim': False, 'dtype': 'float32', 'out_dtype': 'bfloat16'},
    {'op': 'sum', 'shape': (65, 8), 'dim': (-1,), 'keepdim': False, 'dtype': 'float16'},
    {'op': 'mean', 'shape': (129, 128), 'dim': (-1,), 'keepdim': True, 'dtype': 'bfloat16'},
    {'op': 'max', 'shape': (65, 384), 'dim': (-1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (57, 192), 'dim': (-1,), 'keepdim': False, 'dtype': 'float16'},
    {'op': 'mean', 'shape': (4, 65, 320), 'dim': (1,), 'keepdim': False, 'dtype': 'bfloat16'},
    {'op': 'max', 'shape': (512, 192), 'dim': (0,), 'keepdim': False, 'dtype': 'float16'},
    {'op': 'sum', 'shape': (3, 4, 5, 6, 7), 'dim': (1, 3), 'keepdim': False, 'dtype': 'bfloat16'},
    {'op': 'mean', 'shape': (2, 16, 3072), 'dim': (1,), 'keepdim': False, 'dtype': 'bfloat16', 'out_dtype': 'float32'},
    {'op': 'sum', 'shape': (5000,), 'dim': None, 'keepdim': False, 'dtype': 'float16', 'out_dtype': 'float32'},
    {'op': 'mean', 'shape': (33, 64), 'dim': (-1,), 'keepdim': True, 'dtype': 'float16', 'out_dtype': 'bfloat16'},
    {'op': 'sum', 'shape': (16, 72), 'dim': (-1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'mean', 'shape': (16, 16400), 'dim': (-1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (5000,), 'dim': None, 'keepdim': False, 'dtype': 'float32'},
    {'op': 'max', 'shape': (500,), 'dim': None, 'keepdim': False, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (16, 144), 'dim': (-1,), 'keepdim': False, 'dtype': 'bfloat16'},
    {'op': 'mean', 'shape': (4, 32784), 'dim': (-1,), 'keepdim': False, 'dtype': 'bfloat16'},
    {'op': 'mean', 'shape': (4, 16, 128), 'dim': (1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (4, 8, 400), 'dim': (1,), 'keepdim': False, 'dtype': 'bfloat16'},
    {'op': 'sum', 'shape': (2, 8, 24), 'dim': (1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (2, 64, 24), 'dim': (1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (260, 24), 'dim': (0,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'mean', 'shape': (1, 16, 2056), 'dim': (1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (1, 20480), 'dim': (-1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'mean', 'shape': (4, 16384), 'dim': (-1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'mean', 'shape': (64, 192), 'dim': (-1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'max', 'shape': (64, 64), 'dim': (-1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (64, 512), 'dim': (-1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'mean', 'shape': (64, 1024), 'dim': (-1,), 'keepdim': False, 'dtype': 'bfloat16'},
    {'op': 'mean', 'shape': (20000, 3), 'dim': (-1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'mean', 'shape': (4, 6, 256), 'dim': (1,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'mean', 'shape': (4, 6, 256), 'dim': (1,), 'keepdim': False, 'dtype': 'bfloat16'},
)

_L2_EXTRA_PARAMS = (
    {'op': 'max', 'shape': (262144, 8), 'dim': (-1,), 'keepdim': False, 'dtype': 'bfloat16'},
    {'op': 'max', 'shape': (65536, 128), 'dim': (-1,), 'keepdim': True, 'dtype': 'bfloat16'},
    {'op': 'mean', 'shape': (65536, 128), 'dim': (-1,), 'keepdim': True, 'dtype': 'bfloat16'},
    {'op': 'mean', 'shape': (16384, 512), 'dim': (-1,), 'keepdim': True, 'dtype': 'bfloat16'},
    {'op': 'mean', 'shape': (4096, 4096), 'dim': (-1,), 'keepdim': True, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (4096, 4096), 'dim': (-1,), 'keepdim': True, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (4096, 7168), 'dim': (-1,), 'keepdim': True, 'dtype': 'bfloat16'},
    {'op': 'max', 'shape': (4096, 7168), 'dim': (-1,), 'keepdim': True, 'dtype': 'bfloat16'},
    {'op': 'mean', 'shape': (4096, 7168), 'dim': (-1,), 'keepdim': True, 'dtype': 'bfloat16'},
    {'op': 'mean', 'shape': (2048, 28672), 'dim': (-1,), 'keepdim': True, 'dtype': 'float32'},
    {'op': 'max', 'shape': (512, 129280), 'dim': (-1,), 'keepdim': True, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (512, 129280), 'dim': (-1,), 'keepdim': True, 'dtype': 'float32'},
    {'op': 'mean', 'shape': (4096, 4, 5120), 'dim': (1,), 'keepdim': False, 'dtype': 'bfloat16'},
    {'op': 'sum', 'shape': (4096, 4, 5120), 'dim': (1,), 'keepdim': False, 'dtype': 'bfloat16'},
    {'op': 'sum', 'shape': (16384, 384), 'dim': (0,), 'keepdim': False, 'dtype': 'float32'},
    {'op': 'sum', 'shape': (16160, 4096), 'dim': None, 'keepdim': False, 'dtype': 'float32'},
    {'op': 'max', 'shape': (16160, 4096), 'dim': None, 'keepdim': False, 'dtype': 'float32'},
)


def _generate_precision_params(level: int):
    if level == 0:
        return list(_L0_PARAMS)
    if level == 1:
        return list(_L0_PARAMS + _L1_EXTRA_PARAMS)
    return list(_L0_PARAMS + _L1_EXTRA_PARAMS + _L2_EXTRA_PARAMS)


@pytest.fixture
def isolated_graph_rng():
    device_index = torch.npu.current_device()
    generator = torch.npu.default_generators[device_index]
    original = generator.graphsafe_get_state()
    generator.graphsafe_set_state(generator.clone_state())
    try:
        yield
    finally:
        generator.graphsafe_set_state(original)


@pytest.fixture
def reset_compile_cache():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def test_reduce_ops_public_exports():
    if cann_ops_tilelang.reduce_sum is not reduce_sum:
        raise AssertionError('reduce_sum root export mismatch')
    if cann_ops_tilelang.reduce_max is not reduce_max:
        raise AssertionError('reduce_max root export mismatch')
    if cann_ops_tilelang.reduce_mean is not reduce_mean:
        raise AssertionError('reduce_mean root export mismatch')


def test_reduce_reference_examples():
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [-5.0, 6.0, 0.0, 3.0]], dtype=torch.float32)
    torch.testing.assert_close(
        reduce_golden(x, 'sum', dim=(-1,), keepdim=False),
        torch.tensor([10.0, 4.0], dtype=torch.float64),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        reduce_golden(x, 'max', dim=(0,), keepdim=True),
        torch.tensor([[1.0, 6.0, 3.0, 4.0]], dtype=torch.float64),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        reduce_golden(x, 'mean', dim=None, keepdim=False),
        torch.tensor(1.75, dtype=torch.float64),
        rtol=0,
        atol=0,
    )


def test_reduce_reference_negative_controls():
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]], dtype=torch.float32)
    good_sum = torch.tensor([10.0], dtype=torch.float32)
    assert_reduce_close(good_sum, x, 'sum', dim=(-1,))
    with pytest.raises(AssertionError, match='NaN position mismatch'):
        assert_reduce_close(torch.tensor([float('nan')], dtype=torch.float32), x, 'sum', dim=(-1,))
    with pytest.raises(AssertionError, match='Inf position mismatch'):
        assert_reduce_close(torch.tensor([float('inf')], dtype=torch.float32), x, 'sum', dim=(-1,))
    with pytest.raises(AssertionError, match='exceeded budget'):
        assert_reduce_close(torch.tensor([10.5], dtype=torch.float32), x, 'sum', dim=(-1,))

    x_inf = torch.tensor([[float('inf'), 1.0]], dtype=torch.float32)
    with pytest.raises(AssertionError, match='Inf sign mismatch'):
        assert_reduce_close(torch.tensor([float('-inf')], dtype=torch.float32), x_inf, 'sum', dim=(-1,))

    x_fp16_edge = torch.tensor([[65504.0, 15.0]], dtype=torch.float16)
    assert_reduce_close(torch.tensor([65504.0], dtype=torch.float16), x_fp16_edge, 'sum', dim=(-1,))
    with pytest.raises(AssertionError, match='Inf position mismatch'):
        assert_reduce_close(torch.tensor([float('inf')], dtype=torch.float16), x_fp16_edge, 'sum', dim=(-1,))

    x_sub = torch.tensor([[2.0**-24, 0.0]], dtype=torch.float16)
    with pytest.raises(AssertionError, match='exceeded budget'):
        assert_reduce_close(torch.tensor([0.0], dtype=torch.float16), x_sub, 'sum', dim=(-1,))

    x_small = torch.full((1, 4), 1e-8, dtype=torch.float32)
    with pytest.raises(AssertionError, match='exceeded budget'):
        assert_reduce_close(torch.zeros((1,), dtype=torch.float32), x_small, 'sum', dim=(-1,))

    with pytest.raises(AssertionError, match='exact finite values must match'):
        assert_reduce_close(torch.tensor([4.0 + 1e-6], dtype=torch.float32), x, 'max', dim=(-1,))


def test_reduce_reference_exact_r1_and_edge_controls():
    with pytest.raises(AssertionError, match='exact finite values must match'):
        assert_reduce_close(
            torch.tensor(2.0 - 2.0**-10, dtype=torch.float16), torch.tensor([2.0], dtype=torch.float16), 'sum', dim=(0,)
        )

    x_tie = torch.tensor([1.0 + 2.0**-11], dtype=torch.float32)
    with pytest.raises(AssertionError, match='exact finite values must match'):
        assert_reduce_close(
            torch.tensor(1.0 + 2.0**-10, dtype=torch.float16), x_tie, 'sum', dim=(0,), dtype=torch.float16
        )

    with pytest.raises(AssertionError, match='Inf position mismatch'):
        assert_reduce_close(
            torch.tensor(65504.0, dtype=torch.float16),
            torch.tensor([65520.0], dtype=torch.float32),
            'sum',
            dim=(0,),
            dtype=torch.float16,
        )

    with pytest.raises(AssertionError, match='Inf position mismatch'):
        assert_reduce_close(
            torch.tensor([65504.0], dtype=torch.float16),
            torch.tensor([[65504.0, 32.0]], dtype=torch.float16),
            'sum',
            dim=(-1,),
        )

    with pytest.raises(AssertionError, match='contiguous'):
        assert_reduce_close(
            torch.zeros((4, 2), dtype=torch.float32).t(), torch.zeros((2, 3, 4), dtype=torch.float32), 'sum', dim=(1,)
        )

    if tuple(reduce_golden(torch.empty((0, 0), dtype=torch.float32), 'max', dim=(1,)).shape) != (0,):
        raise AssertionError('reduce_golden must allow (0, 0) reduce_max')
    with pytest.raises(TypeError, match='ints'):
        normalize_dims(0, (True,))
    with pytest.raises(ValueError, match='multiple times'):
        normalize_dims(0, (0, -1))


def test_reduce_reference_round_and_sign_edges():
    with pytest.raises(AssertionError, match='exact finite values must match'):
        assert_reduce_close(
            torch.tensor([-0.0], dtype=torch.float32),
            torch.tensor([[-0.0, 0.0]], dtype=torch.float32),
            'max',
            dim=(-1,),
        )
    assert_reduce_close(
        torch.tensor([0.0], dtype=torch.float32),
        torch.tensor([[-0.0, 0.0]], dtype=torch.float32),
        'max',
        dim=(-1,),
    )
    with pytest.raises(AssertionError, match='exact finite values must match'):
        assert_reduce_close(
            torch.tensor([0.0], dtype=torch.float32),
            torch.tensor([[-0.0, -0.0]], dtype=torch.float32),
            'max',
            dim=(-1,),
        )
    assert_reduce_close(
        torch.tensor([-0.0], dtype=torch.float32),
        torch.tensor([[-0.0, -0.0]], dtype=torch.float32),
        'max',
        dim=(-1,),
    )
    x_mn = torch.tensor([[641.0 * 2.0**-15, -639.0 * 2.0**-15]], dtype=torch.float32)
    assert_reduce_close(
        torch.tensor([2.0**-14 - 2.0**-24], dtype=torch.float16), x_mn, 'sum', dim=(-1,), dtype=torch.float16
    )
    x_up = torch.tensor([[641.0 - 2.0**-14, -639.0]], dtype=torch.float32)
    assert_reduce_close(torch.tensor([2.0 + 2.0**-9], dtype=torch.float16), x_up, 'sum', dim=(-1,), dtype=torch.float16)
    x_sym = torch.tensor([[1.0e12, -1.0e12]], dtype=torch.float32)
    for val in (float('inf'), float('-inf')):
        assert_reduce_close(torch.tensor([val], dtype=torch.float16), x_sym, 'sum', dim=(-1,), dtype=torch.float16)


def test_reduce_validation_cpu():
    cpu_x = torch.randn((4, 8), dtype=torch.float32)
    with pytest.raises(ValueError, match='NPU'):
        reduce_sum(cpu_x, dim=(-1,))
    with FakeTensorMode():
        fake_int = torch.empty((4, 8), dtype=torch.int32, device='npu')
        with pytest.raises(TypeError, match='float16'):
            reduce_sum(fake_int, dim=(-1,))
        fake_nc = torch.empty((4, 8), dtype=torch.float32, device='npu').transpose(0, 1)
        with pytest.raises(ValueError, match='contiguous'):
            reduce_mean(fake_nc, dim=(-1,))
        fake_ok = torch.empty((4, 8), dtype=torch.float32, device='npu')
        with pytest.raises(IndexError, match='out of range'):
            reduce_sum(fake_ok, dim=(2,))
        with pytest.raises(IndexError, match='out of range'):
            reduce_sum(fake_ok, dim=(-3,))
        with pytest.raises(ValueError, match='multiple times'):
            reduce_sum(fake_ok, dim=(1, -1))
        with pytest.raises(TypeError, match='output dtype'):
            reduce_sum(fake_ok, dim=(-1,), dtype=torch.int32)
        with pytest.raises(TypeError, match='output dtype'):
            reduce_sum(fake_ok, dim=(-1,), dtype=torch.float64)
        with pytest.raises(TypeError, match='keepdim'):
            _reduce_sum_fake(fake_ok, dim=(-1,), keepdim=1)
        fake_0d = torch.empty((), dtype=torch.float32, device='npu')
        with pytest.raises(ValueError, match='multiple times'):
            reduce_sum(fake_0d, dim=(0, -1))
        with pytest.raises(IndexError, match='out of range'):
            reduce_sum(fake_0d, dim=(1,))
        with pytest.raises(IndexError, match='out of range'):
            reduce_sum(fake_0d, dim=(-2,))
        fake_empty = torch.empty((4, 0, 8), dtype=torch.float32, device='npu')
        with pytest.raises(ValueError, match='empty dimension'):
            reduce_max(fake_empty, dim=(1,))
        fake_empty_both = torch.empty((0, 0), dtype=torch.float32, device='npu')
        if tuple(reduce_max(fake_empty_both, dim=(1,)).shape) != (0,):
            raise AssertionError('fake reduce_max on (0, 0) must return empty (0,) tensor')


def test_reduce_dim_and_arg_validation_cpu():
    for bad_dim in (0, '0', b'\x00', bytearray(b'\x00'), (True,), (1.5,)):
        with pytest.raises(TypeError):
            _normalize_dims(2, bad_dim)
    with pytest.raises(TypeError):
        normalize_dims(2, bytearray(b'\x00'))
    with pytest.raises(TypeError, match='torch.Tensor'):
        _reduce_sum_impl([1.0, 2.0])
    with pytest.raises((TypeError, RuntimeError)):
        reduce_sum(torch.empty((2, 2)), dim=0)
    with pytest.raises((TypeError, RuntimeError)):
        reduce_sum(torch.empty((2, 2)), out=torch.empty(()))


def test_reduce_fake_tensor_isolation_cpu(monkeypatch):
    module = sys.modules.get('cann_ops_tilelang.tensor.reduce_ops')
    if module is None:
        raise AssertionError('reduce_ops module must be loaded')

    def fail(*args, **kwargs):
        raise AssertionError('fake execution must not call implementation or device query')

    monkeypatch.setattr(module, '_reduce_sum_impl', fail)
    monkeypatch.setattr(module, '_reduce_max_impl', fail)
    monkeypatch.setattr(module, '_reduce_mean_impl', fail)
    monkeypatch.setattr(module, '_reduce_impl', fail)
    monkeypatch.setattr(module, '_validate_npu_format', fail)
    monkeypatch.setattr(module, 'get_num_vector_cores', fail)

    with FakeTensorMode():
        fx = torch.empty((4, 8, 16), dtype=torch.bfloat16, device='npu')
        fy_sum = reduce_sum(fx, dim=(1,), keepdim=True, dtype=torch.float32)
        if tuple(fy_sum.shape) != (4, 1, 16) or fy_sum.dtype != torch.float32:
            raise AssertionError('fake reduce_sum metadata mismatch')
        if fy_sum.untyped_storage() is fx.untyped_storage():
            raise AssertionError('fake output must not alias input storage')
        fy_max = reduce_max(fx, dim=(-1,), keepdim=False)
        if tuple(fy_max.shape) != (4, 8) or fy_max.dtype != torch.bfloat16:
            raise AssertionError('fake reduce_max metadata mismatch')
        fy_mean = reduce_mean(fx, dim=None, keepdim=False, dtype=torch.float16)
        if tuple(fy_mean.shape) != () or fy_mean.dtype != torch.float16:
            raise AssertionError('fake reduce_mean metadata mismatch')


def test_reduce_fake_symint_cpu():
    se_backed = ShapeEnv()
    mode_backed = FakeTensorMode(shape_env=se_backed)
    meta_t = torch.empty((16, 32), dtype=torch.bfloat16, device='meta')
    with mode_backed:
        fx_b = mode_backed.from_tensor(meta_t, static_shapes=False).to('npu')
        for op in ('sum', 'max', 'mean'):
            fy_b = _call_reduce(op, fx_b, dim=(-1,))
            if not isinstance(fy_b.shape[0], torch.SymInt):
                raise AssertionError(f'{op} fake lost backed SymInt: {fy_b.shape}')

    se_unbacked = ShapeEnv()
    with FakeTensorMode(shape_env=se_unbacked):
        u0 = se_unbacked.create_unbacked_symint()
        fx_u = torch.empty((u0, 32), dtype=torch.float32, device='npu')
        for op in ('sum', 'max', 'mean'):
            fy_u = _call_reduce(op, fx_u, dim=(-1,))
            fy_uk = _call_reduce(op, fx_u, dim=(-1,), keepdim=True)
            if not isinstance(fy_u.shape[0], torch.SymInt):
                raise AssertionError(f'{op} fake failed on unbacked SymInt: {fy_u.shape}')
            if len(fy_uk.shape) != 2 or not isinstance(fy_uk.shape[0], torch.SymInt) or fy_uk.shape[1] != 1:
                raise AssertionError(f'{op} fake keepdim failed on unbacked SymInt: {fy_uk.shape}')
        with pytest.raises(ValueError, match='empty dimension'):
            reduce_max(torch.empty((u0, 0), dtype=torch.float32, device='npu'), dim=None)
        with pytest.raises(ValueError, match='empty dimension'):
            reduce_max(torch.empty((4, u0, 0), dtype=torch.float32, device='npu'), dim=(1, 2))


@pytest.mark.npu
@pytest.mark.parametrize('params', _generate_precision_params(get_test_level()), ids=make_param_id)
def test_reduce_ops_precision(params):
    device = get_device()
    op = params.get('op')
    dtype = _DTYPES.get(params.get('dtype'))
    out_dtype_name = params.get('out_dtype')
    out_dtype = _DTYPES.get(out_dtype_name) if out_dtype_name is not None else None
    dim = params.get('dim')
    keepdim = params.get('keepdim')
    x = torch.randn(params.get('shape'), dtype=dtype, device=device)
    before = x.cpu().clone()
    out = _call_reduce(op, x, dim=dim, keepdim=keepdim, dtype=out_dtype)
    if out.device != x.device:
        raise AssertionError(f'device mismatch: {out.device} vs {x.device}')
    if out.untyped_storage() is x.untyped_storage():
        raise AssertionError('output must not alias input storage')
    assert_reduce_close(out, x, op, dim=dim, keepdim=keepdim, dtype=out_dtype)
    torch.testing.assert_close(x.cpu(), before, rtol=0, atol=0)


@pytest.mark.npu
def test_reduce_empty_and_zero_dim():
    device = get_device()
    scalar = torch.tensor(3.25, dtype=torch.float32, device=device)
    for op in ('sum', 'max', 'mean'):
        for dim in (None, (), (0,), (-1,)):
            out = _call_reduce(op, scalar, dim=dim, keepdim=False)
            if out.untyped_storage() is scalar.untyped_storage():
                raise AssertionError('0D output must not alias input')
            assert_reduce_close(out, scalar, op, dim=dim, keepdim=False)

    unit_x = torch.randn((4, 1, 8), dtype=torch.bfloat16, device=device)
    out_unit = reduce_sum(unit_x, dim=(1,), keepdim=False, dtype=torch.float32)
    if out_unit.untyped_storage() is unit_x.untyped_storage():
        raise AssertionError('size-1 reduced output must not alias input')
    assert_reduce_close(out_unit, unit_x, 'sum', dim=(1,), keepdim=False, dtype=torch.float32)

    empty_outer = torch.empty((0, 128), dtype=torch.bfloat16, device=device)
    for op in ('sum', 'max', 'mean'):
        out_empty = _call_reduce(op, empty_outer, dim=(-1,), keepdim=True)
        if tuple(out_empty.shape) != (0, 1) or out_empty.untyped_storage() is empty_outer.untyped_storage():
            raise AssertionError('empty outer output mismatch')

    empty_red = torch.empty((4, 0, 8), dtype=torch.float32, device=device)
    assert_reduce_close(reduce_sum(empty_red, dim=(1,)), empty_red, 'sum', dim=(1,))
    assert_reduce_close(reduce_mean(empty_red, dim=(1,)), empty_red, 'mean', dim=(1,))
    with pytest.raises(ValueError, match='empty dimension'):
        reduce_max(empty_red, dim=(1,))

    empty_both = torch.empty((0, 0, 8), dtype=torch.float32, device=device)
    for op in ('sum', 'max', 'mean'):
        out_both = _call_reduce(op, empty_both, dim=(1,), keepdim=False)
        assert_reduce_close(out_both, empty_both, op, dim=(1,), keepdim=False)

    r1_edge = torch.tensor([65520.0, 1.0 + 2.0**-11], dtype=torch.float32, device=device).view(2, 1)
    assert_reduce_close(
        reduce_sum(r1_edge, dim=(-1,), dtype=torch.float16), r1_edge, 'sum', dim=(-1,), dtype=torch.float16
    )

    named_x = torch.randn((4, 8), dtype=torch.float32, device=device, names=('N', 'C'))
    with pytest.raises(RuntimeError, match='Named tensors'):
        reduce_sum(named_x, dim=(-1,))
    with pytest.raises(RuntimeError, match='Named tensors'):
        _reduce_sum_impl(named_x, dim=(-1,))
    with pytest.raises(RuntimeError, match='Named tensors'):
        _reduce_sum_fake(named_x, dim=(-1,))


@pytest.mark.npu
def test_reduce_api_edges_and_ops_entry():
    device = get_device()
    x2 = torch.randn((4, 6), dtype=torch.float32, device=device)
    for op in ('sum', 'max', 'mean'):
        for empty_dim in ((), []):
            for keepdim in (False, True):
                out = _call_reduce(op, x2, dim=empty_dim, keepdim=keepdim)
                assert_reduce_close(out, x2, op, dim=empty_dim, keepdim=keepdim)
    scalar = torch.tensor(2.5, dtype=torch.float32, device=device)
    for op in ('sum', 'max', 'mean'):
        assert_reduce_close(_call_reduce(op, scalar, dim=None, keepdim=True), scalar, op, dim=None, keepdim=True)

    assert_reduce_close(torch.ops.cann_ops_tilelang.reduce_sum(x2, [-1], False, None), x2, 'sum', dim=(-1,))
    assert_reduce_close(torch.ops.cann_ops_tilelang.reduce_max(x2, [-1], False), x2, 'max', dim=(-1,))
    assert_reduce_close(torch.ops.cann_ops_tilelang.reduce_mean(x2, [-1], False, None), x2, 'mean', dim=(-1,))

    x_grad = torch.randn((4, 6), dtype=torch.float32, device=device, requires_grad=True)
    y_grad = reduce_sum(x_grad, dim=(-1,))
    with pytest.raises((RuntimeError, NotImplementedError)):
        y_grad.sum().backward()

    with pytest.raises((TypeError, RuntimeError)):
        reduce_sum(x2, dim=0)
    with pytest.raises((TypeError, RuntimeError)):
        reduce_sum(x2, out=torch.empty((4,), dtype=torch.float32, device=device))
    with pytest.raises(TypeError, match='output dtype'):
        reduce_sum(x2, dim=(-1,), dtype=torch.float64)
    with pytest.raises(IndexError, match='out of range'):
        reduce_sum(x2, dim=(-3,))
    with pytest.raises(ValueError, match='contiguous'):
        reduce_sum(x2.t(), dim=(-1,))


@pytest.mark.npu
def test_reduce_nonzero_storage_offset_and_guard_zone():
    device = get_device()
    backing = torch.randn((160, 128), dtype=torch.bfloat16, device=device)
    before = backing.cpu().clone()
    aligned_slice = backing[16:144]
    if aligned_slice.storage_offset() == 0:
        raise AssertionError('expected non-zero storage_offset')
    out_aligned = reduce_mean(aligned_slice, dim=(-1,), keepdim=True)
    assert_reduce_close(out_aligned, aligned_slice, 'mean', dim=(-1,), keepdim=True)
    torch.testing.assert_close(backing.cpu(), before, rtol=0, atol=0)

    backing_u = torch.randn((4096,), dtype=torch.bfloat16, device=device)
    before_u = backing_u.cpu().clone()
    unaligned = backing_u[slice(3, 259)].view(16, 16)
    if (unaligned.data_ptr() & 31) == 0:
        raise AssertionError('expected non-32B-aligned pointer')
    out_u = reduce_sum(unaligned, dim=(-1,), keepdim=False)
    assert_reduce_close(out_u, unaligned, 'sum', dim=(-1,), keepdim=False)
    out_full_u = reduce_mean(backing_u[slice(1, 513)], dim=None)
    assert_reduce_close(out_full_u, backing_u[slice(1, 513)], 'mean', dim=None)
    torch.testing.assert_close(backing_u.cpu(), before_u, rtol=0, atol=0)


_SPECIAL_CASE_SPECS = (
    ('tiny_scalar', ('sum', 'max'), (4, 6), (-1,), torch.float32),
    ('pack_r8', ('max',), (128, 8), (-1,), torch.bfloat16),
    ('vcg_b16', ('max', 'mean'), (128, 128), (-1,), torch.bfloat16),
    ('vcg_f32', ('max',), (64, 128), (-1,), torch.float32),
    ('multirow_f32', ('mean', 'max'), (64, 4096), (-1,), torch.float32),
    ('multirow_b16', ('sum',), (64, 7168), (-1,), torch.bfloat16),
    ('longrow_nosplit', ('mean', 'max'), (56, 20480), (-1,), torch.float32),
    ('longrow_split', ('sum',), (64, 20480), (-1,), torch.float32),
    ('strided_full', ('mean', 'max'), (8, 4, 256), (1,), torch.bfloat16),
    ('strided_splitr', ('sum', 'max'), (512, 384), (0,), torch.float32),
    ('strided_rowbatch', ('sum',), (4, 128, 512), (1,), torch.float32),
    ('strided_wide', ('sum',), (2, 16, 4096), (1,), torch.float32),
    ('full_multicore', ('sum', 'max'), (64, 128), None, torch.float32),
    ('full_1core', ('mean',), (256,), None, torch.bfloat16),
    ('ors_simt_b16', ('sum',), (8, 9), (-1,), torch.bfloat16),
    ('ors_simt_f16', ('max',), (4, 9, 7), (1,), torch.float16),
)


@pytest.mark.npu
@pytest.mark.parametrize(('name', 'ops', 'shape', 'dim', 'dtype'), _SPECIAL_CASE_SPECS, ids=lambda x: str(x))
def test_reduce_special_values_nan_inf(name, ops, shape, dim, dtype):
    _ = name
    device = get_device()
    x = torch.randn(shape, dtype=dtype, device=device)
    flat = x.view(-1)
    flat[0] = float('nan')
    if flat.numel() > 17:
        flat[17] = float('inf')
    if flat.numel() > 35:
        flat[35] = float('-inf')
    flat[-1] = float('nan')
    for op in ops:
        out = _call_reduce(op, x, dim=dim, keepdim=False)
        assert_reduce_close(out, x, op, dim=dim, keepdim=False)
    if 'max' in ops:
        x_ninf = torch.full(shape, float('-inf'), dtype=dtype, device=device)
        assert_reduce_close(reduce_max(x_ninf, dim=dim), x_ninf, 'max', dim=dim)


@pytest.mark.npu
def test_reduce_fp16_overflow_boundary_and_near_max_finite():
    device = get_device()
    x_fp16 = torch.zeros((4, 128), dtype=torch.float16, device=device)
    x_fp16[0, :2] = torch.tensor([65504.0, 15.0], dtype=torch.float16)
    x_fp16[1, :2] = torch.tensor([65504.0, 16.0], dtype=torch.float16)
    x_fp16[2, :3] = torch.tensor([65504.0, 65504.0, -65504.0], dtype=torch.float16)
    x_fp16[3, 0] = 2.0**-24
    out_sum = reduce_sum(x_fp16, dim=(-1,))
    assert_reduce_close(out_sum, x_fp16, 'sum', dim=(-1,))
    if out_sum[0].item() != 65504.0 or not math.isinf(out_sum[1].item()):
        raise AssertionError('FP16 65520 boundary mismatch')
    if out_sum[2].item() != 65504.0:
        raise AssertionError('FP16 internal FP32 cancellation must remain finite')

    x_mean = torch.full((64, 128), 32768.0, dtype=torch.float16, device=device)
    out_mean = reduce_mean(x_mean, dim=(-1,))
    if not bool(torch.isfinite(out_mean.cpu()).all()):
        raise AssertionError('FP16 mean of 32768 must remain finite via FP32 accumulation')
    assert_reduce_close(out_mean, x_mean, 'mean', dim=(-1,))

    x_bf16 = torch.zeros((4, 128), dtype=torch.bfloat16, device=device)
    x_bf16[0, :2] = torch.tensor([1.0e38, 1.0e38], dtype=torch.bfloat16)
    x_bf16[1, :2] = torch.tensor([2.0e38, 2.0e38], dtype=torch.bfloat16)
    out_bf16 = reduce_sum(x_bf16, dim=(-1,))
    assert_reduce_close(out_bf16, x_bf16, 'sum', dim=(-1,))
    if not math.isfinite(out_bf16[0].item()) or not math.isinf(out_bf16[1].item()):
        raise AssertionError('BF16 near-max boundary mismatch')

    x_f32 = torch.full((4, 64), 1e-8, dtype=torch.float32, device=device)
    assert_reduce_close(reduce_sum(x_f32, dim=(-1,)), x_f32, 'sum', dim=(-1,))

    x_band = torch.zeros((64, 128), dtype=torch.float16, device=device)
    x_band[0, :4] = torch.tensor([65504.0, 15.9921875, 2.0**-8, 2.0**-9], dtype=torch.float16)
    x_band[1, :6] = torch.tensor([65504.0, 15.9921875, 2.0**-9, 2.0**-9, 2.0**-9, 2.0**-9], dtype=torch.float16)
    assert_reduce_close(reduce_sum(x_band, dim=(-1,)), x_band, 'sum', dim=(-1,))

    x_m_band = torch.tensor([[65520.0, 65520.0, 65520.0, 65520.0 - 2.0**-8]], dtype=torch.float32, device=device)
    assert_reduce_close(
        reduce_mean(x_m_band, dim=(-1,), dtype=torch.float16), x_m_band, 'mean', dim=(-1,), dtype=torch.float16
    )


@pytest.mark.npu
def test_reduce_redteam_absorption_and_signed_zero():
    device = get_device()
    u = 2.0**-24
    cases = (
        ((2, 501), (-1,), torch.float32, None),
        ((3, 501), (-1,), torch.float32, None),
        ((2, 64, 16), (1,), torch.float32, None),
        ((2, 64, 16), (1,), torch.bfloat16, torch.float32),
        ((2, 1024, 16), (1,), torch.float32, None),
        ((2, 32768, 16), (1,), torch.float16, None),
        ((1, 1024, 2056), (1,), torch.float32, None),
        ((524288, 16), (0,), torch.float32, None),
    )
    for shape, dim, dtype, out_dtype in cases:
        x = torch.full(shape, u, dtype=dtype, device=device)
        if dim == (-1,):
            x[:, 0] = 1.0
        elif dim == (0,):
            x[0, :] = 1.0
        else:
            x[:, 0, :] = 1.0
        assert_reduce_close(reduce_sum(x, dim=dim, dtype=out_dtype), x, 'sum', dim=dim, dtype=out_dtype)

    x_lr = torch.zeros((56, 524288), dtype=torch.float32, device=device)
    x_lr[:, 0] = 1.0
    x_lr[:, 128::128] = u
    assert_reduce_close(reduce_sum(x_lr, dim=(-1,)), x_lr, 'sum', dim=(-1,))

    for dt_rem in (torch.float32, torch.bfloat16):
        x_rem = torch.full((16, 80), 2.0, dtype=dt_rem, device=device)
        x_rem[1, 0] = float('nan')
        out_rem = reduce_sum(x_rem, dim=(-1,))
        assert_reduce_close(out_rem, x_rem, 'sum', dim=(-1,))
        if not math.isfinite(out_rem[0].item()):
            raise AssertionError('adjacent row NaN must not pollute rem64 tail row')
        x_next = torch.full((16, 80), 3.0, dtype=dt_rem, device=device)
        assert_reduce_close(reduce_sum(x_next, dim=(-1,)), x_next, 'sum', dim=(-1,))

    for dtype_z, shape_z in (
        (torch.float32, (2, 2)),
        (torch.bfloat16, (2, 3)),
        (torch.bfloat16, (64, 8)),
        (torch.float32, (64, 64)),
    ):
        xz = torch.full(shape_z, -0.0, dtype=dtype_z, device=device)
        xz[:, -1] = 0.0
        assert_reduce_close(reduce_max(xz, dim=(-1,)), xz, 'max', dim=(-1,))


@pytest.mark.npu
def test_reduce_mean_large_r_exact_divisor():
    device = get_device()
    r_len = (1 << 24) + 1
    x = torch.zeros((r_len,), dtype=torch.float32, device=device)
    x[0] = float(65520 * (1 << 24))
    out_fin = reduce_mean(x, dim=None, dtype=torch.float16)
    if out_fin.item() != 65504.0:
        raise AssertionError(f'expected finite 65504.0 for R=2^24+1, got {out_fin.item()}')
    assert_reduce_close(out_fin, x, 'mean', dim=None, dtype=torch.float16)

    x[0] = float(65520 * (1 << 24) + 65536)
    out_inf = reduce_mean(x, dim=None, dtype=torch.float16)
    if not math.isinf(out_inf.item()) or out_inf.item() < 0:
        raise AssertionError(f'expected +inf above 65520*R, got {out_inf.item()}')

    for special in (float('inf'), float('-inf'), float('nan'), 2.0**-80):
        x[0] = special
        assert_reduce_close(reduce_mean(x, dim=None, dtype=torch.float32), x, 'mean', dim=None, dtype=torch.float32)

    x.fill_(-0.0)
    assert_reduce_close(reduce_mean(x, dim=None, dtype=torch.float32), x, 'mean', dim=None, dtype=torch.float32)

    scale_k = get_scale_exact_r_kernel('float32')
    probe_in = torch.tensor(
        [-0.0, 0.0, float('inf'), float('-inf'), float('nan'), 2.0**-127, -(2.0**-127)],
        dtype=torch.float32,
        device=device,
    )
    probe_out = torch.empty_like(probe_in)
    scale_k(probe_in, probe_out, 5.960464477539063e-08, -3.552713467164201e-15)
    probe_cpu = probe_out.cpu()
    if math.copysign(1.0, probe_cpu[0].item()) >= 0.0 or probe_cpu[0].item() != 0.0:
        raise AssertionError(f'scale_exact_r_simd must preserve -0.0, got {probe_cpu[0].item()}')
    if math.copysign(1.0, probe_cpu[1].item()) < 0.0 or probe_cpu[1].item() != 0.0:
        raise AssertionError(f'scale_exact_r_simd must preserve +0.0, got {probe_cpu[1].item()}')
    if probe_cpu[5].item() != 0.0 or probe_cpu[6].item() != 0.0:
        raise AssertionError(f'scale_exact_r_simd must scale subnormal inputs, got {probe_cpu[5:].tolist()}')

    x_neg_mid = torch.zeros(((1 << 25) + 1,), dtype=torch.bfloat16, device=device)
    x_neg_mid[0] = 65536.0
    assert_reduce_close(
        reduce_mean(x_neg_mid, dim=None, dtype=torch.float32), x_neg_mid, 'mean', dim=None, dtype=torch.float32
    )

    x_multi = torch.zeros((2, r_len), dtype=torch.bfloat16, device=device)
    x_multi[0, 0] = 65536.0
    x_multi[1, 0] = -32768.0
    assert_reduce_close(
        reduce_mean(x_multi, dim=(-1,), dtype=torch.float32), x_multi, 'mean', dim=(-1,), dtype=torch.float32
    )


@pytest.mark.npu
def test_reduce_noncurrent_device_context_switch(monkeypatch):
    device = get_device()
    seen_devices = []
    real_device_ctx = torch.npu.device

    class RecordDeviceCtx:
        def __init__(self, target):
            seen_devices.append(target)
            self.inner = real_device_ctx(target)

        def __enter__(self):
            return self.inner.__enter__()

        def __exit__(self, exc_type, exc_val, exc_tb):
            return self.inner.__exit__(exc_type, exc_val, exc_tb)

    monkeypatch.setattr(torch.npu, 'current_device', lambda: device.index + 1)
    monkeypatch.setattr(torch.npu, 'device', RecordDeviceCtx)
    x = torch.randn((64, 128), dtype=torch.bfloat16, device=device)
    out = reduce_sum(x, dim=(-1,))
    assert_reduce_close(out, x, 'sum', dim=(-1,))
    if not seen_devices or seen_devices[0] != device:
        raise AssertionError(f'expected torch.npu.device({device}) switch, got {seen_devices}')


@pytest.mark.npu
def test_reduce_npu_physical_format_validation():
    import torch_npu

    device = get_device()
    x2 = torch.randn((16, 32), dtype=torch.float16, device=device)
    x2_nz = torch_npu.npu_format_cast(x2.clone(), 29)
    x3_r1_nz = torch_npu.npu_format_cast(torch.randn((1, 16, 32), dtype=torch.float16, device=device), 29)
    x4 = torch.randn((2, 4, 8, 16), dtype=torch.float16, device=device)
    x4_nhwc = torch_npu.npu_format_cast(x4.clone(), 1)
    if int(torch.ops.npu.get_npu_format(x2_nz)) != 29 or int(torch.ops.npu.get_npu_format(x4_nhwc)) != 1:
        raise AssertionError('expected FRACTAL_NZ (29) and NHWC (1) tensors for format rejection test')
    for bad_t, dim in ((x2_nz, (-1,)), (x3_r1_nz, (0,)), (x4_nhwc, (-1,))):
        for op in ('sum', 'max', 'mean'):
            with pytest.raises(ValueError, match='ND'):
                _call_reduce(op, bad_t, dim=dim)

    class WrapTensor(torch.Tensor):
        pass

    sub_nz = x2_nz.as_subclass(WrapTensor)
    with pytest.raises(ValueError, match='ND'):
        reduce_sum(sub_nz, dim=(-1,))

    x4_nchw = torch_npu.npu_format_cast(x4.clone(), 0)
    x5 = torch.randn((2, 3, 4, 8, 8), dtype=torch.float16, device=device)
    x5_ncdhw = torch_npu.npu_format_cast(x5.clone(), 30)
    if int(torch.ops.npu.get_npu_format(x4_nchw)) != 0 or int(torch.ops.npu.get_npu_format(x5_ncdhw)) != 30:
        raise AssertionError('expected NCHW (0) and NCDHW (30) linear formats')
    for good_t in (x4_nchw, x5_ncdhw):
        for op in ('sum', 'max', 'mean'):
            assert_reduce_close(_call_reduce(op, good_t, dim=(-1,)), good_t, op, dim=(-1,))


@pytest.mark.npu
def test_reduce_npu_format_fallback_and_bool_reject(monkeypatch):
    import torch_npu

    device = get_device()
    x2 = torch.randn((16, 32), dtype=torch.float16, device=device)
    x2_nz = torch_npu.npu_format_cast(x2.clone(), 29)
    x4 = torch.randn((2, 4, 8, 16), dtype=torch.float16, device=device)
    x4_nchw = torch_npu.npu_format_cast(x4.clone(), 0)

    monkeypatch.setattr(torch.ops, 'npu', object())
    with pytest.raises(ValueError, match='ND'):
        reduce_sum(x2_nz, dim=(-1,))
    assert_reduce_close(reduce_sum(x4_nchw, dim=(-1,)), x4_nchw, 'sum', dim=(-1,))

    for bad_fmt in (False, True, None, '2', 3, 16, 27):
        monkeypatch.setattr(torch_npu, 'get_npu_format', lambda tensor, f=bad_fmt: f)
        with pytest.raises(ValueError, match='ND'):
            reduce_sum(x2, dim=(-1,))

    monkeypatch.setattr(torch_npu, 'get_npu_format', lambda tensor: 29)
    for empty_t in (
        torch.empty((0, 16), dtype=torch.float16, device=device),
        torch.empty((4, 0), dtype=torch.float16, device=device),
    ):
        with pytest.raises(ValueError, match='ND'):
            reduce_sum(empty_t, dim=(-1,))

    for ok_fmt in (35, 47):
        monkeypatch.setattr(torch_npu, 'get_npu_format', lambda tensor, f=ok_fmt: f)
        assert_reduce_close(reduce_sum(x2, dim=(-1,)), x2, 'sum', dim=(-1,))


def _assert_match_cpu_special(act: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    if not bool(torch.equal(torch.isnan(act), torch.isnan(ref))):
        raise AssertionError(f'{label} NaN mismatch vs PyTorch CPU')
    if not bool(torch.equal(torch.isposinf(act), torch.isposinf(ref))):
        raise AssertionError(f'{label} +Inf mismatch vs PyTorch CPU')
    if not bool(torch.equal(torch.isneginf(act), torch.isneginf(ref))):
        raise AssertionError(f'{label} -Inf mismatch vs PyTorch CPU')
    fin = torch.isfinite(ref)
    if not bool(torch.equal(act[fin], ref[fin])):
        raise AssertionError(f'{label} finite mismatch vs PyTorch CPU')
    zero_m = fin & (ref == 0.0)
    if bool(zero_m.any()) and not bool(torch.equal(torch.signbit(act[zero_m]), torch.signbit(ref[zero_m]))):
        raise AssertionError(f'{label} signed-zero mismatch vs PyTorch CPU')


@pytest.mark.npu
def test_reduce_nonfinite_and_signed_zero_vs_pytorch_cpu():
    device = get_device()
    rows = [
        [0.0, 1.0, float('inf'), 0.0],
        [0.0, -1.0, float('-inf'), 0.0],
        [float('inf'), float('-inf'), 1.0, -1.0],
        [-0.0, -0.0, -0.0, -0.0],
        [0.0, -0.0, 2.0, -2.0],
        [float('nan'), 0.0, 1.0, 2.0],
    ]
    max_rows = [[-0.0, -0.0], [float('inf'), -1.0], [float('-inf'), -1.0], [float('nan'), 1.0]]
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        x_cpu = torch.tensor(rows, dtype=dt)
        x_npu = x_cpu.to(device=device)
        x0_cpu = torch.tensor(-0.0, dtype=dt)
        x1_cpu = torch.tensor([[-0.0]], dtype=dt)
        for op, ref_fn in (('sum', torch.sum), ('mean', torch.mean)):
            _assert_match_cpu_special(_call_reduce(op, x_npu, dim=(-1,)).cpu(), ref_fn(x_cpu, dim=(-1,)), f'{op} {dt}')
            _assert_match_cpu_special(_call_reduce(op, x0_cpu.to(device)).cpu(), ref_fn(x0_cpu), f'{op} 0d {dt}')
            _assert_match_cpu_special(
                _call_reduce(op, x1_cpu.to(device), dim=(-1,)).cpu(), ref_fn(x1_cpu, dim=(-1,)), f'{op} r1 {dt}'
            )
        xm_cpu = torch.tensor(max_rows, dtype=dt)
        _assert_match_cpu_special(
            reduce_max(xm_cpu.to(device), dim=(-1,)).cpu(), torch.amax(xm_cpu, dim=(-1,)), f'max {dt}'
        )
        _assert_match_cpu_special(reduce_max(x0_cpu.to(device)).cpu(), torch.amax(x0_cpu), f'max 0d {dt}')
        _assert_match_cpu_special(
            reduce_max(x1_cpu.to(device), dim=(-1,)).cpu(), torch.amax(x1_cpu, dim=(-1,)), f'max r1 {dt}'
        )
        x_mix = torch.tensor([[-0.0, 0.0], [0.0, -0.0]], dtype=dt, device=device)
        act_mix = reduce_max(x_mix, dim=(-1,)).cpu()
        if bool((act_mix != 0.0).any()) or bool(torch.signbit(act_mix).any()):
            raise AssertionError(f'max {dt} mixed +-0.0 must return +0.0')


@pytest.mark.npu
def test_reduce_r1_narrowing_underflow_sign():
    device = get_device()
    cases = (
        (torch.float32, torch.float16, -(2.0**-30)),
        (torch.float32, torch.float16, -(2.0**-25)),
        (torch.bfloat16, torch.float16, -(2.0**-30)),
        (torch.float32, torch.bfloat16, -(2.0**-140)),
    )
    for src_dt, out_dt, val in cases:
        x0 = torch.tensor(val, dtype=src_dt, device=device)
        x1 = torch.tensor([[val]], dtype=src_dt, device=device)
        z1 = torch.tensor([[-0.0]], dtype=src_dt, device=device)
        for op in ('sum', 'mean'):
            y0 = _call_reduce(op, x0, dtype=out_dt)
            y1 = _call_reduce(op, x1, dim=(-1,), dtype=out_dt)
            yz = _call_reduce(op, z1, dim=(-1,), dtype=out_dt)
            assert_reduce_close(y0, x0, op, dtype=out_dt)
            assert_reduce_close(y1, x1, op, dim=(-1,), dtype=out_dt)
            assert_reduce_close(yz, z1, op, dim=(-1,), dtype=out_dt)
            if not bool(torch.signbit(y1.cpu()).item()) or bool(torch.signbit(yz.cpu()).item()):
                raise AssertionError(f'{op} {src_dt}->{out_dt} underflow/-0.0 sign mismatch')


@pytest.mark.npu
def test_reduce_simd_kernels_signed_zero_vs_pytorch_cpu():
    device = get_device()
    cases = (
        ((64, 8), (-1,), torch.bfloat16),
        ((64, 64), (-1,), torch.float32),
        ((64, 192), (-1,), torch.float32),
        ((64, 128), (-1,), torch.bfloat16),
        ((2, 3, 64), (1,), torch.float32),
        ((2, 4, 448), (1,), torch.bfloat16),
    )
    for shape, dim, dt in cases:
        x_cpu = torch.full(shape, -0.0, dtype=dt)
        x_npu = x_cpu.to(device=device)
        for op, ref_fn in (('sum', torch.sum), ('mean', torch.mean), ('max', torch.amax)):
            ref = ref_fn(x_cpu, dim=dim)
            act = _call_reduce(op, x_npu, dim=dim).cpu()
            _assert_match_cpu_special(act, ref, f'{op} {shape} {dim} {dt}')


def _make_single_elem(shape, dtype, value: float) -> torch.Tensor:
    tensor = torch.zeros(shape, dtype=dtype)
    tensor.view(-1)[0] = value
    return tensor


def _assert_subnormal_ulp_close(act: torch.Tensor, ref: torch.Tensor, label: str) -> None:
    if not bool(torch.equal(torch.signbit(act), torch.signbit(ref))):
        raise AssertionError(f'{label} sign mismatch vs PyTorch CPU')
    if act.dtype == torch.float32:
        ulp = (act.contiguous().view(torch.int32) - ref.contiguous().view(torch.int32)).abs().max().item()
    else:
        a_i = act.contiguous().view(torch.int16).to(torch.int32)
        r_i = ref.contiguous().view(torch.int16).to(torch.int32)
        ulp = (a_i - r_i).abs().max().item()
    if ulp > 1:
        raise AssertionError(f'{label} exceeded 1 ULP vs PyTorch CPU: ulp={ulp}')


@pytest.mark.npu
def test_reduce_mean_subnormal_quotient_preservation():
    device = get_device()
    min_norm = 2.0**-126
    cases = (
        ((64,), None, torch.float32, min_norm, True),
        ((128,), None, torch.bfloat16, min_norm, True),
        ((65,), None, torch.float32, min_norm, False),
        ((8192,), None, torch.float32, min_norm, True),
        ((2, 64), (-1,), torch.float32, min_norm, True),
        ((2, 65), (-1,), torch.float32, min_norm, False),
        ((20, 65), (-1,), torch.float32, min_norm, False),
        ((2, 65, 3), (1,), torch.float32, min_norm, False),
        ((64, 192), (-1,), torch.float32, min_norm, False),
        ((2, 3, 64), (1,), torch.float32, min_norm, False),
        ((2, 128, 128), (1,), torch.bfloat16, min_norm, True),
        ((64,), None, torch.float32, 2.0**-135, True),
        ((4,), None, torch.bfloat16, 2.0**-130, True),
        ((2, 3), (-1,), torch.float32, 2.0**-140, False),
        ((20, 3), (-1,), torch.float32, 2.0**-140, False),
    )
    for shape, dim, dt, mag, exact_cpu in cases:
        for sign in (1.0, -1.0):
            x_cpu = _make_single_elem(shape, dt, sign * mag)
            out = reduce_mean(x_cpu.to(device=device), dim=dim)
            assert_reduce_close(out, x_cpu, 'mean', dim=dim)
            out_cpu = out.cpu()
            if not bool((out_cpu != 0).any()):
                raise AssertionError(f'subnormal mean flushed to 0 for {shape} {dim} {dt} sign={sign}')
            ref = torch.mean(x_cpu.float(), dim=dim).to(dt)
            if exact_cpu:
                _assert_match_cpu_special(out_cpu, ref, f'subnormal {shape} {dim} {dt} sign={sign}')
            else:
                _assert_subnormal_ulp_close(out_cpu, ref, f'subnormal {shape} {dim} {dt} sign={sign}')


@pytest.mark.npu
def test_reduce_mean_subnormal_scale_threshold_and_specials():
    device = get_device()
    prev_2p60 = math.nextafter(2.0**60, 0.0)
    flt_max = float(torch.finfo(torch.float32).max)
    vals = (prev_2p60, -prev_2p60, 2.0**60, -(2.0**60), 2.0**61, -(2.0**61), flt_max, -flt_max)
    for shape, dim in (((65,), None), ((2, 65), (-1,)), ((20, 65), (-1,)), ((2, 65, 3), (1,))):
        for val in vals:
            x_cpu = _make_single_elem(shape, torch.float32, val)
            out = reduce_mean(x_cpu.to(device=device), dim=dim)
            assert_reduce_close(out, x_cpu, 'mean', dim=dim)
        for sp in (0.0, -0.0, float('inf'), float('-inf'), float('nan')):
            x_cpu = torch.full(shape, sp, dtype=torch.float32)
            out = reduce_mean(x_cpu.to(device=device), dim=dim)
            assert_reduce_close(out, x_cpu, 'mean', dim=dim)
            _assert_match_cpu_special(out.cpu(), torch.mean(x_cpu, dim=dim), f'special {shape} {sp}')


@pytest.mark.npu
def test_reduce_kernel_cache_reuse(monkeypatch):
    monkeypatch.delenv('TILELANG_DISABLE_CACHE', raising=False)
    first_scalar = get_tiny_last_dim_scalar_kernel('sum', 'float32', 'float32')
    second_scalar = get_tiny_last_dim_scalar_kernel('sum', 'float32', 'float32')
    if first_scalar is not second_scalar:
        raise AssertionError('repeated @tilelang.jit scalar kernel lookup must reuse cached kernel')
    first_simd = get_last_dim_pack_r8_kernel('sum', 'bfloat16', 'bfloat16', 1)
    second_simd = get_last_dim_pack_r8_kernel('sum', 'bfloat16', 'bfloat16', 1)
    if first_simd is not second_simd:
        raise AssertionError('repeated @tilelang.jit SIMD kernel lookup must reuse cached kernel')


@pytest.mark.npu
@pytest.mark.parametrize(
    ('shape', 'dim', 'dtype', 'fill_val'),
    [
        ((128, 8), (-1,), torch.float16, 16384.0),
        ((64, 128), (-1,), torch.float16, 1024.0),
        ((8, 256), (-1,), torch.float32, 2.0e37),
        ((4, 20480), (-1,), torch.float32, 1.0e36),
        ((8, 4, 256), (1,), torch.float16, 32768.0),
    ],
    ids=['pack_r8', 'vcg_fp16', 'multirow_fp32', 'longrow_fp32', 'strided_fp16'],
)
def test_reduce_single_core_multirow_overflow_isolation(monkeypatch, shape, dim, dtype, fill_val):
    device = get_device()
    monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '1')
    try:
        clear_runtime_caches()
        x = torch.randn(shape, dtype=dtype, device=device)
        x[0] = fill_val
        x[1] = -fill_val
        out = reduce_sum(x, dim=dim, keepdim=False)
        assert_reduce_close(out, x, 'sum', dim=dim, keepdim=False)
        if not bool(torch.isfinite(out.cpu()[2:]).all()):
            raise AssertionError('trailing rows must stay finite after overflow rows on single core')
    finally:
        monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        reset_runtime_config()


@pytest.mark.npu
@pytest.mark.parametrize('cores_str', ['1', '2', '3'])
def test_reduce_odd_and_small_core_counts(monkeypatch, cores_str):
    device = get_device()
    if int(cores_str) > get_num_vector_cores():
        pytest.skip('insufficient vector cores on device')
    monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', cores_str)
    try:
        clear_runtime_caches()
        x_sr = torch.randn((512, 384), dtype=torch.float32, device=device)
        assert_reduce_close(reduce_sum(x_sr, dim=(0,)), x_sr, 'sum', dim=(0,))
        x_sr_b16 = torch.randn((512, 384), dtype=torch.bfloat16, device=device)
        assert_reduce_close(reduce_mean(x_sr_b16, dim=(0,)), x_sr_b16, 'mean', dim=(0,))
        if cores_str == '2':
            x_abs_b16 = torch.zeros((256, 128), dtype=torch.bfloat16, device=device)
            x_abs_b16[0, :] = 1.0
            x_abs_b16[1:128, :] = 2.0**-24
            assert_reduce_close(
                reduce_sum(x_abs_b16, dim=(0,), dtype=torch.float32), x_abs_b16, 'sum', dim=(0,), dtype=torch.float32
            )
        x_lr = torch.randn((7, 20480), dtype=torch.float32, device=device)
        assert_reduce_close(reduce_mean(x_lr, dim=(-1,)), x_lr, 'mean', dim=(-1,))
        x_full = torch.randn((64, 128), dtype=torch.float32, device=device)
        assert_reduce_close(reduce_sum(x_full, dim=None), x_full, 'sum', dim=None)
    finally:
        monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        reset_runtime_config()


@pytest.mark.npu
def test_reduce_subclass_and_opcheck():
    device = get_device()
    x = torch.randn((64, 128), dtype=torch.bfloat16, device=device)
    torch.library.opcheck(
        reduce_sum,
        (x,),
        {'dim': [-1], 'keepdim': True, 'dtype': torch.float32},
        test_utils=('test_schema', 'test_faketensor'),
    )
    torch.library.opcheck(
        reduce_max,
        (x,),
        {'dim': [-1], 'keepdim': False},
        test_utils=('test_schema', 'test_faketensor'),
    )
    torch.library.opcheck(
        reduce_mean,
        (x,),
        {'dim': None, 'keepdim': False, 'dtype': None},
        test_utils=('test_schema', 'test_faketensor'),
    )

    class WrapTensor(torch.Tensor):
        pass

    sub = torch.randn((64, 128), dtype=torch.bfloat16, device=device).as_subclass(WrapTensor)
    assert_reduce_close(reduce_sum(sub, dim=(-1,)), sub.as_subclass(torch.Tensor), 'sum', dim=(-1,))
    param = torch.nn.Parameter(torch.randn((64, 128), dtype=torch.bfloat16, device=device), requires_grad=False)
    assert_reduce_close(reduce_max(param, dim=(-1,)), param.detach(), 'max', dim=(-1,))


def _advance_compile_input(x, step, device, original_storage):
    if step == 1:
        x.mul_(0.5).add_(0.25)
        if x.untyped_storage() is not original_storage:
            raise AssertionError('expected in-place update on same storage')
        return x
    if step == 2:
        updated = torch.randn(x.shape, dtype=x.dtype, device=device)
        if updated.untyped_storage() is original_storage:
            raise AssertionError('expected new input storage')
        return updated
    return x


def _profile_graph_call(fn, *args):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        out = fn(*args)
        torch.npu.synchronize()
    events = {event.key: event.count for event in profile.key_averages()}
    names = ('acl_graph_capture', 'acl_graph_replay', 'fx_run_eagerly')
    return out, {name: events.get(name, 0) for name in names}


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
@pytest.mark.parametrize(
    ('op', 'shape', 'dim', 'keepdim', 'dtype'),
    [
        ('max', (2048, 8), (-1,), False, torch.bfloat16),
        ('mean', (256, 128), (-1,), True, torch.bfloat16),
        ('sum', (120, 28672), (-1,), True, torch.float32),
        ('sum', (1024, 384), (0,), False, torch.float32),
        ('mean', (4, 6, 256), (1,), False, torch.bfloat16),
        ('sum', (4, 48, 128), (1,), False, torch.float32),
        ('sum', (64, 128), None, False, torch.float32),
        ('mean', (4, 5, 6, 7), (1, 3), False, torch.float32),
        ('sum', (0, 128), (-1,), False, torch.bfloat16),
        ('mean', (4, 0, 8), (1,), False, torch.float32),
        ('sum', (4, 1, 8), (1,), False, torch.bfloat16),
    ],
    ids=[
        'pack_r8',
        'vcg_shortrow',
        'longrow_split',
        'strided_splitr',
        'strided_fullslice',
        'strided_rowbatch',
        'full_multicore',
        'multiaxis',
        'empty_outer',
        'empty_red',
        'r1_unit',
    ],
)
@torch.inference_mode()
def test_reduce_compile(op, shape, dim, keepdim, dtype):
    device = get_device()
    x = torch.randn(shape, dtype=dtype, device=device)

    def call_op(inp):
        return _call_reduce(op, inp, dim=dim, keepdim=keepdim)

    compiled = torch.compile(call_op, backend='npugraph_ex', fullgraph=True, dynamic=False)
    original_storage = x.untyped_storage()
    for step in range(3):
        x = _advance_compile_input(x, step, device, original_storage)
        out = compiled(x)
        if out.untyped_storage() is x.untyped_storage():
            raise AssertionError('compiled output must not alias input storage')
        assert_reduce_close(out, x, op, dim=dim, keepdim=keepdim)
        del out


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
def test_reduce_compile_no_grad_and_model():
    device = get_device()
    x = torch.randn((256, 128), dtype=torch.bfloat16, device=device)

    def model(inp):
        return reduce_mean(inp * 2.0, dim=(-1,), keepdim=True)

    compiled = torch.compile(model, backend='npugraph_ex', fullgraph=True, dynamic=False)
    grad_before = torch.is_grad_enabled()
    with torch.no_grad():
        for step in range(2):
            if step == 1:
                x.add_(0.25)
            out = compiled(x)
            assert_reduce_close(out, (x * 2.0).contiguous(), 'mean', dim=(-1,), keepdim=True)
            del out
    if torch.is_grad_enabled() != grad_before:
        raise AssertionError('compiled call changed caller grad mode')


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
@torch.inference_mode()
def test_reduce_compile_alignment_switch():
    device = get_device()
    backing = torch.randn((256 * 128 + 64,), dtype=torch.bfloat16, device=device)
    x_off0 = torch.randn((256, 128), dtype=torch.bfloat16, device=device)
    x_off16 = backing[slice(16, 16 + 256 * 128)].view(256, 128)
    x_off3 = backing[slice(3, 3 + 256 * 128)].view(256, 128)
    raw = torch.randn((256 * 128 + 16,), dtype=torch.bfloat16, device=device)
    unaligned_st = raw.untyped_storage()[slice(2, 2 + 256 * 128 * 2)]
    x_u2 = torch.empty((0,), dtype=torch.bfloat16, device=device).set_(unaligned_st, 0, (256, 128), (128, 1))
    if (x_off16.data_ptr() & 31) != 0 or x_off16.storage_offset() != 16:
        raise AssertionError('x_off16 must be 32B aligned with non-zero storage_offset')
    if (x_off3.data_ptr() & 31) == 0 or (x_u2.data_ptr() & 31) == 0 or x_u2.storage_offset() != 0:
        raise AssertionError('x_off3 and x_u2 must have unaligned data_ptr')
    compiled = torch.compile(
        lambda inp: reduce_sum(inp, dim=(-1,)),
        backend='npugraph_ex',
        fullgraph=True,
        dynamic=False,
    )
    for idx, sample in enumerate((x_off0, x_off16, x_off3, x_u2)):
        out, events = _profile_graph_call(compiled, sample)
        assert_reduce_close(out, sample, 'sum', dim=(-1,))
        del out
        if events.get('fx_run_eagerly'):
            raise AssertionError(f'alignment switch step {idx} fell back to eager: {events}')
        if idx == 0 and not events.get('acl_graph_capture'):
            raise AssertionError(f'expected initial capture: {events}')
        if idx > 0 and not events.get('acl_graph_replay'):
            raise AssertionError(f'expected graph replay on step {idx}: {events}')

    compiled_off = torch.compile(
        lambda inp: reduce_mean(inp, dim=(-1,)),
        backend='npugraph_ex',
        fullgraph=True,
        dynamic=False,
    )
    for sample in (x_off16, x_off3):
        out, events = _profile_graph_call(compiled_off, sample)
        assert_reduce_close(out, sample, 'mean', dim=(-1,))
        del out
        if events.get('fx_run_eagerly'):
            raise AssertionError(f'offset capture path fell back to eager: {events}')


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
@torch.inference_mode()
def test_reduce_graph_replay(monkeypatch):
    module = sys.modules.get('cann_ops_tilelang.tensor.reduce_ops')
    if module is None:
        raise AssertionError('reduce_ops module must be loaded')
    calls = []

    def spy_kernel(op, in_dtype, out_dtype, cores, pow2_mean):
        calls.append(cores)
        return get_last_dim_vcg_shortrow_kernel(op, in_dtype, out_dtype, cores, pow2_mean)

    monkeypatch.setattr(module, 'get_last_dim_vcg_shortrow_kernel', spy_kernel)
    device = get_device()
    x = torch.randn((256, 128), dtype=torch.bfloat16, device=device)
    compiled = torch.compile(
        lambda inp: reduce_mean(inp, dim=(-1,), keepdim=True),
        backend='npugraph_ex',
        fullgraph=True,
        dynamic=False,
    )

    first_out, first_events = _profile_graph_call(compiled, x)
    assert_reduce_close(first_out, x, 'mean', dim=(-1,), keepdim=True)
    del first_out
    if first_events.get('fx_run_eagerly') or not first_events.get('acl_graph_capture') or not calls:
        raise AssertionError(f'expected ACL graph capture on first call: {first_events}')

    calls.clear()
    x.add_(0.25)
    second_out, second_events = _profile_graph_call(compiled, x)
    assert_reduce_close(second_out, x, 'mean', dim=(-1,), keepdim=True)
    del second_out
    if second_events.get('fx_run_eagerly') or second_events.get('acl_graph_capture') or calls:
        raise AssertionError(f'unexpected fallback or recapture on second call: {second_events}, calls={calls}')
    if not second_events.get('acl_graph_replay'):
        raise AssertionError(f'expected ACL graph replay on second call: {second_events}')


def _assert_core_step(compiled, x, launched, expected_cores, expect_capture: bool) -> None:
    launched.clear()
    out, events = _profile_graph_call(compiled, x)
    assert_reduce_close(out, x, 'mean', dim=(-1,), keepdim=True)
    del out
    if events.get('fx_run_eagerly'):
        raise AssertionError(f'unexpected eager fallback for cores {expected_cores}: {events}')
    if expect_capture:
        if not events.get('acl_graph_capture') or set(launched) != {expected_cores}:
            raise AssertionError(f'expected capture with cores {expected_cores}: events={events}, launched={launched}')
        return
    if events.get('acl_graph_capture') or not events.get('acl_graph_replay') or launched:
        raise AssertionError(f'expected pure replay: events={events}, launched={launched}')


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
@torch.inference_mode()
def test_reduce_compile_core_config(monkeypatch):
    module = sys.modules.get('cann_ops_tilelang.tensor.reduce_ops')
    if module is None:
        raise AssertionError('reduce_ops module must be loaded')
    launched = []

    def record_kernel(op, in_dtype, out_dtype, cores, pow2_mean):
        launched.append(cores)
        return get_last_dim_vcg_shortrow_kernel(op, in_dtype, out_dtype, cores, pow2_mean)

    monkeypatch.setattr(module, 'get_last_dim_vcg_shortrow_kernel', record_kernel)
    monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
    try:
        reset_runtime_config()
        available = get_num_vector_cores()
        x = torch.randn((256, 128), dtype=torch.bfloat16, device=get_device())
        compiled = torch.compile(
            lambda inp: reduce_mean(inp, dim=(-1,), keepdim=True),
            backend='npugraph_ex',
            fullgraph=True,
            dynamic=False,
        )
        _assert_core_step(compiled, x, launched, available, True)
        _assert_core_step(compiled, x, launched, None, False)

        set_num_ai_cores(1)
        _assert_core_step(compiled, x, launched, 2, True)

        if get_num_ai_cores() >= 1:
            monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '1')
            clear_runtime_caches()
            _assert_core_step(compiled, x, launched, 1, True)

        if available >= 3:
            set_num_ai_cores(2)
            monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '3')
            clear_runtime_caches()
            _assert_core_step(compiled, x, launched, 3, True)

        monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        reset_runtime_config()
        _assert_core_step(compiled, x, launched, available, True)

        monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '0')
        clear_runtime_caches()
        with pytest.raises(ValueError, match='OPS_TILELANG_NUM_VECTOR_CORES'):
            get_num_vector_cores()
    finally:
        monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        reset_runtime_config()


_BENCHMARK_CASES = (
    ('R02_max', 'max', (262144, 8), (-1,), False, 'bfloat16'),
    ('R05_mean', 'mean', (4096, 4096), (-1,), True, 'float32'),
    ('R06_sum', 'sum', (4096, 7168), (-1,), True, 'bfloat16'),
    ('R07_mean', 'mean', (2048, 28672), (-1,), True, 'float32'),
    ('R08_max', 'max', (512, 129280), (-1,), True, 'float32'),
    ('R09_mean', 'mean', (4096, 4, 5120), (1,), False, 'bfloat16'),
    ('R10_sum', 'sum', (16384, 384), (0,), False, 'float32'),
    ('R12_sum', 'sum', (16160, 4096), None, False, 'float32'),
)


@pytest.mark.npu
@pytest.mark.benchmark
@pytest.mark.parametrize(
    ('case_id', 'op', 'shape', 'dim', 'keepdim', 'dtype_name'),
    _BENCHMARK_CASES,
    ids=[case[0] for case in _BENCHMARK_CASES],
)
def test_reduce_ops_benchmark(benchmark_timer, benchmark_record, case_id, op, shape, dim, keepdim, dtype_name):
    device = get_device()
    dtype = _DTYPES.get(dtype_name)
    x = torch.randn(shape, dtype=dtype, device=device)
    out = _call_reduce(op, x, dim=dim, keepdim=keepdim)
    time_us = benchmark_timer(lambda: _call_reduce(op, x, dim=dim, keepdim=keepdim))
    num_bytes = count_bytes(x, out)
    benchmark_record(
        kernel=f'reduce_{op}',
        operation='fwd',
        params={'case': case_id, 'shape': 'x'.join(map(str, shape)), 'dtype': dtype_name},
        time_us=time_us,
        bandwidth_gbs=num_bytes / time_us / 1e3,
    )
