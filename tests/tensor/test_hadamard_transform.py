# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import math
import sys

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import cann_ops_tilelang
from cann_ops_tilelang import hadamard_transform
from cann_ops_tilelang.config import (
    clear_runtime_caches,
    get_device,
    get_num_ai_cores,
    get_num_vector_cores,
    reset_runtime_config,
    set_num_ai_cores,
)
from cann_ops_tilelang.tensor.hadamard_transform_kernel import (
    get_hadamard_cube128_kernel,
    get_hadamard_simd128_paired_kernel,
)
from tests.tensor.hadamard_transform_ref import assert_hadamard_close, hadamard_golden
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level
from tests.testing.numeric import count_bytes

_DTYPES = {
    'float16': torch.float16,
    'bfloat16': torch.bfloat16,
    'float32': torch.float32,
}


def _sylvester_matrix(dim):
    matrix = torch.tensor([[1.0]], dtype=torch.float64)
    while matrix.shape[0] < dim:
        top = torch.cat((matrix, matrix), dim=1)
        bottom = torch.cat((matrix, -matrix), dim=1)
        matrix = torch.cat((top, bottom), dim=0)
    return matrix


_L0_PARAMS = (
    {'shape': (1, 4, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (1, 16, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (1, 64, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (4, 1, 16, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (1, 128, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (1, 512, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (1, 2048, 16, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (1, 4096, 16, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (2, 4096, 16, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (1, 64, 128), 'dtype': 'float16', 'scale': 128**-0.5},
    {'shape': (16, 128), 'dtype': 'bfloat16', 'scale': 1.0},
    {'shape': (4, 1), 'dtype': 'float32', 'scale': -0.5},
    {'shape': (3, 8), 'dtype': 'float16', 'scale': 8**-0.5},
    {'shape': (5, 32), 'dtype': 'bfloat16', 'scale': 32**-0.5},
    {'shape': (4, 64), 'dtype': 'float32', 'scale': 64**-0.5},
    {'shape': (4, 128), 'dtype': 'float32', 'scale': 128**-0.5},
    {'shape': (2, 512), 'dtype': 'bfloat16', 'scale': 512**-0.5},
)

_L1_EXTRA_PARAMS = (
    {'shape': (1, 5, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (1, 63, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (1, 65, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (1, 127, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (1, 129, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (1, 1, 5, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (1, 1, 65, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (1, 1, 129, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (128,), 'dtype': 'float16', 'scale': 128**-0.5},
    {'shape': (2, 2, 2, 2, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (2, 1024), 'dtype': 'float32', 'scale': 1024**-0.5},
    {'shape': (2, 4096), 'dtype': 'float16', 'scale': 4096**-0.5},
    {'shape': (3, 4096, 16, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
)

_L2_EXTRA_PARAMS = (
    {'shape': (1, 1, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (1, 1, 16, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (1, 16, 16, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (1, 32, 16, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (4, 4096, 16, 128), 'dtype': 'bfloat16', 'scale': 128**-0.5},
    {'shape': (2, 2), 'dtype': 'float32', 'scale': 2**-0.5},
    {'shape': (2, 16), 'dtype': 'float32', 'scale': 16**-0.5},
    {'shape': (2, 256), 'dtype': 'float16', 'scale': 256**-0.5},
    {'shape': (2, 16384), 'dtype': 'bfloat16', 'scale': 16384**-0.5},
    {'shape': (1, 32768), 'dtype': 'bfloat16', 'scale': 32768**-0.5},
    {'shape': (2, 32768), 'dtype': 'float32', 'scale': 32768**-0.5},
    {'shape': (1, 32768), 'dtype': 'float16', 'scale': 32768**-0.5},
)


def _generate_precision_params(level):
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


@pytest.mark.parametrize('dim', [1, 2, 4, 8, 16])
def test_hadamard_reference_matches_sylvester_matrix(dim):
    x = torch.randn((3, dim), dtype=torch.float32)
    scale = dim**-0.5
    scale_fp32 = torch.tensor(scale, dtype=torch.float32).item()
    actual = hadamard_golden(x, scale=scale)
    expected = (x.to(torch.float64) @ _sylvester_matrix(dim)) * scale_fp32
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)


def test_hadamard_reference_example_and_involution():
    x = torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32)
    torch.testing.assert_close(
        hadamard_golden(x, scale=1.0),
        torch.tensor([10.0, -2.0, -4.0, 0.0], dtype=torch.float64),
        rtol=0,
        atol=0,
    )
    normalized = hadamard_golden(x, scale=0.5).to(torch.float32)
    recovered = hadamard_golden(normalized, scale=0.5)
    torch.testing.assert_close(recovered, x.to(torch.float64), rtol=1e-12, atol=1e-12)


def test_hadamard_reference_exact_fp16_boundary_and_subnormal_budget():
    x_d128 = torch.zeros((1, 128), dtype=torch.float16)
    x_d128[0, :99] = 65504.0
    x_d128[0, 99:103] = torch.tensor(
        [65472.0, 5.75, float.fromhex('0x1.97p-13'), 2.0**-24],
        dtype=torch.float16,
    )
    scale_128 = float.fromhex('0x1.47c2e8p-7')
    exact_out = hadamard_golden(x_d128, scale_128).to(torch.float16)
    exact_out[0, 0] = 65504.0
    assert_hadamard_close(exact_out, x_d128, scale_128)
    wrong_inf = exact_out.clone()
    wrong_inf[0, 0] = float('inf')
    with pytest.raises(AssertionError, match='Inf position mismatch'):
        assert_hadamard_close(wrong_inf, x_d128, scale_128)

    x_d32k = torch.zeros((1, 32768), dtype=torch.float16)
    x_d32k[0, :16383] = 65504.0
    x_d32k[0, 16383] = -(2.0**-24)
    x_d32k[0, 16384:32766] = -65504.0
    x_d32k[0, 32766] = 16.0
    exact_32k_int = (x_d32k[0].to(torch.float64) * float(1 << 24)).to(torch.int64)
    half = 1
    while half < 32768:
        pairs = exact_32k_int.reshape(32768 // (2 * half), 2, half)
        exact_32k_int = torch.cat((pairs[:, 0, :] + pairs[:, 1, :], pairs[:, 0, :] - pairs[:, 1, :]), dim=-1)
        half *= 2
    exact_32k_int = exact_32k_int.reshape(1, 32768)
    limit_int = 65520 << 24
    exact_32k = (exact_32k_int.to(torch.float64) / float(1 << 24)).to(torch.float16)
    exact_32k = torch.where(exact_32k_int.abs() < limit_int, exact_32k.clamp(-65504.0, 65504.0), exact_32k)
    assert_hadamard_close(exact_32k, x_d32k, 1.0)
    wrong_32k = exact_32k.clone()
    wrong_32k[0, 0] = float('inf')
    with pytest.raises(AssertionError, match='Inf position mismatch'):
        assert_hadamard_close(wrong_32k, x_d32k, 1.0)

    x_sub = torch.zeros((2, 128), dtype=torch.float16)
    x_sub[:, 0] = 2.0**-24
    with pytest.raises(AssertionError, match='exceeded budget'):
        assert_hadamard_close(torch.zeros_like(x_sub), x_sub, 1.0)
    x_small = torch.full((4, 8), 1e-8, dtype=torch.float32)
    with pytest.raises(AssertionError, match='exceeded budget'):
        assert_hadamard_close(torch.zeros_like(x_small), x_small, 1.0)


@pytest.mark.npu
@pytest.mark.parametrize('params', _generate_precision_params(get_test_level()), ids=make_param_id)
def test_hadamard_transform_precision(params):
    device = get_device()
    dtype = _DTYPES.get(params.get('dtype'))
    if dtype is None:
        raise KeyError(params.get('dtype'))
    x = torch.randn(params.get('shape'), dtype=dtype, device=device)
    before = x.cpu().clone()
    scale = params.get('scale')
    out = cann_ops_tilelang.hadamard_transform(x, scale)
    if out.device != x.device:
        raise AssertionError(f'device mismatch: {out.device} vs {x.device}')
    if out.untyped_storage() is x.untyped_storage():
        raise AssertionError('output must not alias input storage')
    assert_hadamard_close(out, x, scale)
    torch.testing.assert_close(x.cpu(), before, rtol=0, atol=0)


@pytest.mark.npu
@pytest.mark.parametrize(
    ('shape', 'dtype'),
    [
        ((0, 128), torch.bfloat16),
        ((0, 16, 128), torch.bfloat16),
        ((2, 0, 16, 128), torch.float16),
        ((0, 8), torch.float32),
    ],
    ids=['empty_2d_bf16', 'empty_3d_bf16', 'empty_4d_fp16', 'empty_2d_fp32'],
)
def test_hadamard_transform_empty(shape, dtype):
    x = torch.empty(shape, dtype=dtype, device=get_device())
    out = hadamard_transform(x, 1.0)
    if out.shape != x.shape or out.dtype != x.dtype or out.device != x.device:
        raise AssertionError('empty output metadata mismatch')
    if out.untyped_storage() is x.untyped_storage():
        raise AssertionError('empty output must have independent storage')


@pytest.mark.npu
def test_hadamard_transform_offset_and_special_values():
    device = get_device()
    backing = torch.randn((1, 80, 128), dtype=torch.bfloat16, device=device)
    sliced = backing[:, 16:, :]
    if sliced.storage_offset() == 0:
        raise AssertionError('expected non-zero storage_offset')
    out_sliced = hadamard_transform(sliced, 128**-0.5)
    assert_hadamard_close(out_sliced, sliced, 128**-0.5)

    out_zero_scale = hadamard_transform(sliced, 0.0)
    torch.testing.assert_close(out_zero_scale.cpu(), torch.zeros_like(sliced.cpu()), rtol=0, atol=0)

    fp16_large = torch.full((2, 128), 1024.0, dtype=torch.float16, device=device)
    out_fp16 = hadamard_transform(fp16_large, 128**-0.5)
    assert_hadamard_close(out_fp16, fp16_large, 128**-0.5)

    fp16_overflow = torch.full((1, 128), 2048.0, dtype=torch.float16, device=device)
    out_inf = hadamard_transform(fp16_overflow, 1.0)
    assert_hadamard_close(out_inf, fp16_overflow, 1.0)


@pytest.mark.npu
@pytest.mark.parametrize(
    ('shape', 'dtype', 'fill_value'),
    [
        ((1, 4, 128), torch.bfloat16, 3.0e38),
        ((2, 4), torch.float32, 2.0e38),
        ((2, 128), torch.float16, 65504.0),
    ],
    ids=['bf16_d128_huge', 'fp32_d4_huge', 'fp16_d128_max'],
)
def test_hadamard_transform_zero_scale_large_finite(shape, dtype, fill_value):
    device = get_device()
    x = torch.full(shape, fill_value, dtype=dtype, device=device)
    out = hadamard_transform(x, 0.0)
    if out.untyped_storage() is x.untyped_storage():
        raise AssertionError('zero-scale output must not alias input storage')
    torch.testing.assert_close(out.cpu(), torch.zeros(shape, dtype=dtype), rtol=0, atol=0)


def _single_core_overflow_case(kind, device):
    if kind == 'paired_bf16':
        x = torch.randn((1, 40, 128), dtype=torch.bfloat16, device=device)
        x[0, 0, :] = 2.654215e36
        x[0, 1, :] = -2.654215e36
        return x, 1.0
    if kind == 'shuffle_fp16':
        x = torch.randn((40, 128), dtype=torch.float16, device=device)
        x[0, :] = 2048.0
        x[1, :] = -2048.0
        return x, 1.0
    if kind == 'shuffle_bf16':
        x = torch.randn((40, 128), dtype=torch.bfloat16, device=device)
        x[0, :] = 2.654215e36
        x[1, :] = -2.654215e36
        return x, 1.0
    if kind == 'generic_unit_fp32':
        x = torch.randn((8, 1), dtype=torch.float32, device=device)
        x[0, 0] = 2.0e38
        x[1, 0] = -2.0e38
        return x, 2.0
    if kind == 'generic_small_fp32':
        x = torch.randn((8, 8), dtype=torch.float32, device=device)
        x[0, :] = 2.0e37
        x[1, :] = -2.0e37
        return x, 4.0
    if kind == 'generic_shared_fp32':
        x = torch.randn((8, 128), dtype=torch.float32, device=device)
        x[0, :] = 1.0e36
        x[1, :] = -1.0e36
        return x, 4.0
    if kind == 'generic_small_fp16':
        x = torch.randn((8, 8), dtype=torch.float16, device=device)
        x[0, :] = 16384.0
        x[1, :] = -16384.0
        return x, 1.0
    if kind == 'generic_shared_fp16':
        x = torch.randn((8, 64), dtype=torch.float16, device=device)
        x[0, :] = 2048.0
        x[1, :] = -2048.0
        return x, 1.0
    raise KeyError(kind)


@pytest.mark.npu
@pytest.mark.parametrize(
    'kind',
    [
        'paired_bf16',
        'shuffle_fp16',
        'shuffle_bf16',
        'generic_unit_fp32',
        'generic_small_fp32',
        'generic_shared_fp32',
        'generic_small_fp16',
        'generic_shared_fp16',
    ],
)
def test_hadamard_transform_single_core_multirow_overflow_isolation(monkeypatch, kind):
    device = get_device()
    monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '1')
    try:
        clear_runtime_caches()
        x, scale = _single_core_overflow_case(kind, device)
        out = hadamard_transform(x, scale)
        assert_hadamard_close(out, x, scale)
        out_rows = out.cpu().reshape(-1, x.shape[-1])
        if not bool(torch.isfinite(out_rows[2:]).all()):
            raise AssertionError('finite trailing rows must remain finite after overflow rows')
    finally:
        monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        reset_runtime_config()


def _near_max_and_scale_case(kind, device):
    if kind == 'huge_scale_normal_bf16':
        return torch.full((1, 4, 128), 2.0**-126, dtype=torch.bfloat16, device=device), 2.0**127
    if kind == 'huge_scale_normal_fp32':
        return torch.full((4, 128), 2.0**-126, dtype=torch.float32, device=device), 2.0**127
    if kind == 'huge_scale_subnormal_bf16':
        x = torch.zeros((1, 4, 128), dtype=torch.bfloat16, device=device)
        x[:, :, :2] = 2.0**-130
        return x, 2.0**127
    if kind == 'huge_scale_subnormal_fp32':
        x = torch.zeros((4, 128), dtype=torch.float32, device=device)
        x[:, :2] = 2.0**-130
        return x, 2.0**127
    if kind == 'near_bf16_max_paired':
        val = torch.tensor(2.640625e36, dtype=torch.bfloat16)
        return torch.full((1, 16, 128), val, dtype=torch.bfloat16, device=device), 1.0
    if kind == 'near_bf16_max_shuffle':
        val = torch.tensor(2.640625e36, dtype=torch.bfloat16)
        return torch.full((16, 128), val, dtype=torch.bfloat16, device=device), 1.0
    if kind == 'near_fp16_max_shuffle':
        return torch.full((2, 128), 511.75, dtype=torch.float16, device=device), 1.0
    if kind == 'fp16_max_input_tiny_scale':
        return torch.full((2, 128), 65504.0, dtype=torch.float16, device=device), 2.0**-10
    if kind == 'near_flt_max_fp32_d128':
        return torch.full((4, 128), float.fromhex('0x1.fffffep+120'), dtype=torch.float32, device=device), 1.0
    if kind == 'near_flt_max_fp32_d8':
        return torch.full((1, 8), float.fromhex('0x1.fffffep+124'), dtype=torch.float32, device=device), 1.0
    raise KeyError(kind)


@pytest.mark.npu
@pytest.mark.parametrize(
    'kind',
    [
        'huge_scale_normal_bf16',
        'huge_scale_normal_fp32',
        'huge_scale_subnormal_bf16',
        'huge_scale_subnormal_fp32',
        'near_bf16_max_paired',
        'near_bf16_max_shuffle',
        'near_fp16_max_shuffle',
        'fp16_max_input_tiny_scale',
        'near_flt_max_fp32_d128',
        'near_flt_max_fp32_d8',
    ],
)
def test_hadamard_transform_near_max_and_extreme_scale_finite(kind):
    x, scale = _near_max_and_scale_case(kind, get_device())
    out = hadamard_transform(x, scale)
    if not bool(torch.isfinite(out.cpu()).all()):
        raise AssertionError(f'expected finite output for {kind}')
    assert_hadamard_close(out, x, scale)


@pytest.mark.npu
def test_hadamard_transform_cube_near_max_and_overflow_isolation():
    device = get_device()
    x = torch.zeros((2, 4096, 16, 128), dtype=torch.bfloat16, device=device)
    x[0, 0, 0, :] = torch.tensor(2.640625e36, dtype=torch.bfloat16)
    x[0, 0, 1, :] = 2.654215e36
    x[0, 0, 2, :] = -2.654215e36
    x[0, 0, 3, :] = 1.0
    out = hadamard_transform(x, 1.0)
    assert_hadamard_close(out, x, 1.0)
    out_cpu = out.cpu()
    if not bool(torch.isfinite(out_cpu[0, 0, 0]).all()):
        raise AssertionError('near-BF16_MAX row must stay finite on cube path')
    if not bool(torch.isfinite(out_cpu[0, 0, 3]).all()):
        raise AssertionError('trailing finite row must stay finite after overflow rows on cube path')


def _fp16_boundary_row(kind):
    if kind == 'exact_cancel':
        return [65504.0, 65504.0, -(2.0**-8), 0.0, -65504.0, 16.0, 0.0, 0.0]
    if kind == 'subnormal_below':
        return [65504.0, 65504.0, -(2.0**-24), 0.0, -65504.0, 16.0, 0.0, 0.0]
    if kind == 'neg_subnormal_below':
        return [-65504.0, -65504.0, 2.0**-24, 0.0, 65504.0, -16.0, 0.0, 0.0]
    if kind == 'exact_inf':
        return [65504.0, 65504.0, 0.0, 0.0, -65504.0, 16.0, 0.0, 0.0]
    if kind == 'subnormal_above':
        return [65504.0, 65504.0, 2.0**-24, 0.0, -65504.0, 16.0, 0.0, 0.0]
    raise KeyError(kind)


@pytest.mark.npu
def test_hadamard_transform_fp16_overflow_boundary_simd():
    device = get_device()
    x_2d = torch.zeros((1, 128), dtype=torch.float16, device=device)
    x_2d[0, :8] = torch.tensor(_fp16_boundary_row('exact_cancel'), dtype=torch.float16)
    out_2d = hadamard_transform(x_2d, 1.0)
    assert_hadamard_close(out_2d, x_2d, 1.0)
    if out_2d[0, 0].item() != 65504.0:
        raise AssertionError(f'expected 65504.0 on FP16 boundary, got {out_2d[0, 0].item()}')

    x_3d = torch.zeros((1, 64, 128), dtype=torch.float16, device=device)
    kinds = ('exact_cancel', 'subnormal_below', 'neg_subnormal_below', 'exact_inf', 'subnormal_above')
    for idx, kind in enumerate(kinds):
        x_3d[0, idx, :8] = torch.tensor(_fp16_boundary_row(kind), dtype=torch.float16)
    out_3d = hadamard_transform(x_3d, 1.0)
    assert_hadamard_close(out_3d, x_3d, 1.0)
    if out_3d[0, 1, 0].item() != 65504.0 or out_3d[0, 2, 0].item() != -65504.0:
        raise AssertionError('subnormal FP16 boundary must stay finite')
    if not math.isinf(out_3d[0, 3, 0].item()) or not math.isinf(out_3d[0, 4, 0].item()):
        raise AssertionError('exact or above-threshold FP16 boundary must overflow to inf')

    x_scale = torch.zeros((1, 128), dtype=torch.float16, device=device)
    x_scale[0, :4] = torch.tensor([65504.0, 65504.0, 65504.0, 21888.0], dtype=torch.float16)
    assert_hadamard_close(hadamard_transform(x_scale, 0.3), x_scale, 0.3)

    x_huge = torch.zeros((1, 128), dtype=torch.float16, device=device)
    x_huge[0, 1] = torch.tensor(2.0**-24, dtype=torch.float16)
    assert_hadamard_close(hadamard_transform(x_huge, 2.0**127), x_huge, 2.0**127)

    out_neg = hadamard_transform(x_2d, -1.0)
    assert_hadamard_close(out_neg, x_2d, -1.0)
    if out_neg[0, 0].item() != -65504.0:
        raise AssertionError(f'expected -65504.0 for negative scale, got {out_neg[0, 0].item()}')

    x_exact_ref = torch.zeros((1, 128), dtype=torch.float16, device=device)
    x_exact_ref[0, :99] = 65504.0
    x_exact_ref[0, 99:103] = torch.tensor(
        [65472.0, 5.75, float.fromhex('0x1.97p-13'), 2.0**-24],
        dtype=torch.float16,
    )
    scale_exact = float.fromhex('0x1.47c2e8p-7')
    out_exact = hadamard_transform(x_exact_ref, scale_exact)
    assert_hadamard_close(out_exact, x_exact_ref, scale_exact)
    if out_exact[0, 0].item() != 65504.0:
        raise AssertionError(f'expected 65504.0 for scaled FP16 boundary, got {out_exact[0, 0].item()}')


@pytest.mark.npu
def test_hadamard_transform_small_subnormal_unit_scale():
    device = get_device()
    x_fp16 = torch.zeros((2, 128), dtype=torch.float16, device=device)
    x_fp16[:, 0] = 2.0**-24
    assert_hadamard_close(hadamard_transform(x_fp16, 1.0), x_fp16, 1.0)

    x_fp16_d8 = torch.zeros((2, 8), dtype=torch.float16, device=device)
    x_fp16_d8[:, 0] = 2.0**-24
    assert_hadamard_close(hadamard_transform(x_fp16_d8, 1.0), x_fp16_d8, 1.0)

    x_fp32 = torch.full((4, 8), 1e-8, dtype=torch.float32, device=device)
    assert_hadamard_close(hadamard_transform(x_fp32, 1.0), x_fp32, 1.0)

    x_bf16 = torch.full((1, 4, 128), 2.0**-31, dtype=torch.bfloat16, device=device)
    assert_hadamard_close(hadamard_transform(x_bf16, 1.0), x_bf16, 1.0)


@pytest.mark.npu
def test_hadamard_transform_subclass_and_canonical_stride(monkeypatch):
    device = get_device()
    module = sys.modules.get('cann_ops_tilelang.tensor.hadamard_transform')
    if module is None:
        raise AssertionError('hadamard_transform module must be loaded')

    class WrapTensor(torch.Tensor):
        pass

    native_calls = []

    def fail_native(*args, **kwargs):
        native_calls.append((args, kwargs))
        raise AssertionError('Tensor subclass must not enter native-rank kernel path')

    monkeypatch.setattr(module, '_run_native_simd', fail_native)
    sub = torch.randn((1, 16, 128), dtype=torch.bfloat16, device=device).as_subclass(WrapTensor)
    out_sub = hadamard_transform(sub, 128**-0.5)
    assert_hadamard_close(out_sub, sub.as_subclass(torch.Tensor), 128**-0.5)
    param = torch.nn.Parameter(torch.randn((1, 16, 128), dtype=torch.bfloat16, device=device), requires_grad=False)
    out_param = hadamard_transform(param, 128**-0.5)
    assert_hadamard_close(out_param, param.detach(), 128**-0.5)
    if native_calls:
        raise AssertionError('Tensor subclass unexpectedly hit native-rank path')

    x_d1 = torch.randn((16, 4), dtype=torch.float32, device=device).T[:, :1]
    out_d1 = hadamard_transform(x_d1, 1.0)
    if out_d1.stride() != (1, 1):
        raise AssertionError(f'expected canonical stride (1, 1), got {out_d1.stride()}')
    assert_hadamard_close(out_d1, x_d1, 1.0)


@pytest.mark.npu
def test_hadamard_transform_cube_guards_and_cache_refresh(monkeypatch):
    device = get_device()
    module = sys.modules.get('cann_ops_tilelang.tensor.hadamard_transform')
    if module is None:
        raise AssertionError('hadamard_transform module must be loaded')
    try:
        reset_runtime_config()
        set_num_ai_cores(min(get_num_ai_cores(), 2))
        x = torch.randn((1, 64, 128, 128), dtype=torch.bfloat16, device=device)
        out_first = hadamard_transform(x, 1.0)
        assert_hadamard_close(out_first, x, 1.0)

        invoked = []

        def record_cube(cores):
            invoked.append(cores)
            return get_hadamard_cube128_kernel(cores)

        monkeypatch.setattr(module, 'get_hadamard_cube128_kernel', record_cube)
        out_second = hadamard_transform(x, -0.5)
        assert_hadamard_close(out_second, x, -0.5)
        if not invoked:
            raise AssertionError('patched Cube kernel factory was bypassed by stale cache')

        invoked.clear()
        out_big_scale = hadamard_transform(x, 2.0)
        assert_hadamard_close(out_big_scale, x, 2.0)
        if invoked:
            raise AssertionError('abs(scale) > 1 must fall back to SIMD instead of Cube')

        x_unaligned = torch.randn((1, 65, 128, 128), dtype=torch.bfloat16, device=device)
        out_unaligned = hadamard_transform(x_unaligned, 1.0)
        assert_hadamard_close(out_unaligned, x_unaligned, 1.0)
        if invoked:
            raise AssertionError('rows % 256 != 0 must fall back to SIMD instead of Cube')
    finally:
        reset_runtime_config()


@pytest.mark.npu
def test_hadamard_transform_fp16_overflow_boundary_generic():
    device = get_device()
    x_unit = torch.tensor([[1.7285346984863281e-06], [-1.7285346984863281e-06]], dtype=torch.float16, device=device)
    out_unit = hadamard_transform(x_unit, 37904936960.0)
    assert_hadamard_close(out_unit, x_unit, 37904936960.0)
    if out_unit[0, 0].item() != 65504.0 or out_unit[1, 0].item() != -65504.0:
        raise AssertionError('D=1 FP16 double-rounding boundary must stay finite')

    x_d8 = torch.zeros((3, 8), dtype=torch.float16, device=device)
    x_d8[0, :] = torch.tensor(_fp16_boundary_row('exact_cancel'), dtype=torch.float16)
    x_d8[1, :] = torch.tensor(_fp16_boundary_row('subnormal_below'), dtype=torch.float16)
    x_d8[2, :] = torch.tensor(_fp16_boundary_row('exact_inf'), dtype=torch.float16)
    out_d8 = hadamard_transform(x_d8, 1.0)
    assert_hadamard_close(out_d8, x_d8, 1.0)
    if out_d8[0, 0].item() != 65504.0 or out_d8[1, 0].item() != 65504.0 or not math.isinf(out_d8[2, 0].item()):
        raise AssertionError('D=8 FP16 boundary mismatch')

    x_d64 = torch.zeros((2, 64), dtype=torch.float16, device=device)
    x_d64[0, :8] = torch.tensor(_fp16_boundary_row('exact_cancel'), dtype=torch.float16)
    x_d64[1, :8] = torch.tensor(_fp16_boundary_row('subnormal_below'), dtype=torch.float16)
    out_d64 = hadamard_transform(x_d64, 1.0)
    assert_hadamard_close(out_d64, x_d64, 1.0)
    if out_d64[0, 0].item() != 65504.0 or out_d64[1, 0].item() != 65504.0:
        raise AssertionError('D=64 FP16 boundary must stay finite')


@pytest.mark.npu
def test_hadamard_transform_cube_respects_vector_core_limit(monkeypatch):
    device = get_device()
    module = sys.modules.get('cann_ops_tilelang.tensor.hadamard_transform')
    if module is None:
        raise AssertionError('hadamard_transform module must be loaded')
    cube_calls = []
    simd_calls = []

    def record_cube(cores):
        cube_calls.append(cores)
        return get_hadamard_cube128_kernel(cores)

    def record_simd(dtype, cores, rows, rank):
        simd_calls.append(cores)
        return get_hadamard_simd128_paired_kernel(dtype, cores, rows, rank)

    monkeypatch.setattr(module, 'get_hadamard_cube128_kernel', record_cube)
    monkeypatch.setattr(module, 'get_hadamard_simd128_paired_kernel', record_simd)
    try:
        reset_runtime_config()
        if get_num_ai_cores() < 2:
            pytest.skip('requires at least 2 AI cores')
        x = torch.randn((1, 64, 128, 128), dtype=torch.bfloat16, device=device)

        set_num_ai_cores(2)
        monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '1')
        clear_runtime_caches()
        out_one = hadamard_transform(x, 1.0)
        assert_hadamard_close(out_one, x, 1.0)
        if cube_calls or simd_calls != [1]:
            raise AssertionError(f'expected SIMD fallback with 1 core, got cube={cube_calls}, simd={simd_calls}')

        cube_calls.clear()
        simd_calls.clear()
        monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '3')
        clear_runtime_caches()
        out_three = hadamard_transform(x, 1.0)
        assert_hadamard_close(out_three, x, 1.0)
        if cube_calls != [1] or simd_calls:
            raise AssertionError(f'expected Cube capped to 1 core, got cube={cube_calls}, simd={simd_calls}')
    finally:
        monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        reset_runtime_config()


def _invalid_case(kind, device):
    builders = {
        'scalar': lambda: (torch.tensor(1.0, dtype=torch.float32, device=device), 1.0),
        'dtype': lambda: (torch.zeros((2, 128), dtype=torch.int32, device=device), 1.0),
        'dim_zero': lambda: (torch.empty((2, 0), dtype=torch.bfloat16, device=device), 1.0),
        'dim_non_pow2': lambda: (torch.randn((2, 12), dtype=torch.bfloat16, device=device), 1.0),
        'dim_too_large': lambda: (torch.empty((0, 65536), dtype=torch.float32, device=device), 1.0),
        'non_contiguous': lambda: (torch.randn((4, 128), dtype=torch.bfloat16, device=device)[::2], 1.0),
        'cpu': lambda: (torch.randn((2, 128), dtype=torch.bfloat16, device='cpu'), 1.0),
        'nan': lambda: (torch.randn((2, 128), dtype=torch.bfloat16, device=device), float('nan')),
        'inf': lambda: (torch.randn((2, 128), dtype=torch.bfloat16, device=device), float('inf')),
        'overflow': lambda: (torch.randn((2, 128), dtype=torch.bfloat16, device=device), 1e40),
    }
    builder = builders.get(kind)
    if builder is None:
        raise KeyError(kind)
    return builder()


@pytest.mark.npu
@pytest.mark.parametrize(
    'kind',
    ['scalar', 'dtype', 'dim_zero', 'dim_non_pow2', 'dim_too_large', 'non_contiguous', 'cpu', 'nan', 'inf', 'overflow'],
)
def test_hadamard_transform_validation(kind):
    x, scale = _invalid_case(kind, get_device())
    with pytest.raises((TypeError, ValueError)):
        hadamard_transform(x, scale)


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


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
@pytest.mark.parametrize(
    ('shape', 'dtype', 'scale'),
    [
        ((1, 64, 128), torch.bfloat16, 128**-0.5),
        ((1, 64, 128), torch.float16, 128**-0.5),
        ((4, 64), torch.float32, 64**-0.5),
        ((2, 4096, 16, 128), torch.bfloat16, 128**-0.5),
    ],
    ids=['bf16_3d_simd', 'fp16_3d_simd', 'fp32_2d_generic', 'bf16_4d_cube_fallback'],
)
@torch.inference_mode()
def test_hadamard_transform_compile(shape, dtype, scale):
    device = get_device()
    x = torch.randn(shape, dtype=dtype, device=device)
    compiled = torch.compile(
        hadamard_transform,
        backend='npugraph_ex',
        fullgraph=True,
        dynamic=False,
    )
    original_storage = x.untyped_storage()
    for step in range(3):
        x = _advance_compile_input(x, step, device, original_storage)
        out = compiled(x, scale)
        if out.untyped_storage() is x.untyped_storage():
            raise AssertionError('compiled output must not alias input storage')
        assert_hadamard_close(out, x, scale)
        del out


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
def test_hadamard_transform_compile_no_grad():
    device = get_device()
    x = torch.randn((1, 64, 128), dtype=torch.bfloat16, device=device)
    scale = 128**-0.5
    compiled = torch.compile(hadamard_transform, backend='npugraph_ex', fullgraph=True, dynamic=False)
    grad_before = torch.is_grad_enabled()
    with torch.no_grad():
        out = compiled(x, scale)
        assert_hadamard_close(out, x, scale)
        del out
        x.add_(0.25)
        out = compiled(x, scale)
        assert_hadamard_close(out, x, scale)
        del out
    if torch.is_grad_enabled() != grad_before:
        raise AssertionError('compiled call changed caller grad mode')


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
@torch.inference_mode()
def test_hadamard_transform_compile_model():
    scale = 128**-0.5

    def model(inp):
        return hadamard_transform(inp * 2.0, scale) + 1.0

    device = get_device()
    x = torch.randn((1, 64, 128), dtype=torch.bfloat16, device=device)
    compiled = torch.compile(model, backend='npugraph_ex', fullgraph=True, dynamic=False)
    for step in range(3):
        if step == 1:
            x.add_(0.5)
        elif step == 2:
            x = torch.randn((1, 64, 128), dtype=torch.bfloat16, device=device)
        expected = (hadamard_golden((x * 2.0).cpu(), scale) + 1.0).to(torch.bfloat16)
        out = compiled(x)
        torch.testing.assert_close(out.cpu(), expected, rtol=2e-2, atol=2e-2)
        del out


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
@torch.inference_mode()
def test_hadamard_transform_graph_replay():
    device = get_device()
    x = torch.randn((1, 64, 128), dtype=torch.bfloat16, device=device)
    scale = 128**-0.5
    compiled = torch.compile(hadamard_transform, backend='npugraph_ex', fullgraph=True, dynamic=False)

    def inspect_call():
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            out = compiled(x, scale)
            torch.npu.synchronize()
        events = {event.key: event.count for event in profile.key_averages()}
        names = ('acl_graph_capture', 'acl_graph_replay', 'fx_run_eagerly')
        return out, {name: events.get(name, 0) for name in names}

    first_out, first_events = inspect_call()
    assert_hadamard_close(first_out, x, scale)
    del first_out
    if first_events.get('fx_run_eagerly') or not first_events.get('acl_graph_capture'):
        raise AssertionError(f'expected ACL graph capture on first call: {first_events}')

    x.add_(0.25)
    second_out, second_events = inspect_call()
    assert_hadamard_close(second_out, x, scale)
    del second_out
    if (
        second_events.get('fx_run_eagerly')
        or second_events.get('acl_graph_capture')
        or not second_events.get('acl_graph_replay')
    ):
        raise AssertionError(f'expected pure ACL graph replay on second call: {second_events}')


@pytest.mark.npu
def test_hadamard_transform_registration_and_fake(monkeypatch):
    device = get_device()
    x = torch.randn((1, 64, 128), dtype=torch.bfloat16, device=device)
    torch.library.opcheck(
        hadamard_transform,
        (x, 128**-0.5),
        test_utils=('test_schema', 'test_faketensor'),
    )
    module = sys.modules.get('cann_ops_tilelang.tensor.hadamard_transform')
    if module is None:
        raise AssertionError('hadamard_transform module must be loaded')

    def fail(*args, **kwargs):
        raise AssertionError('fake execution must not call implementation or device query')

    monkeypatch.setattr(module, '_hadamard_transform_impl', fail)
    monkeypatch.setattr(module, 'get_num_vector_cores', fail)
    monkeypatch.setattr(module, 'get_hadamard_simd128_paired_kernel', fail)
    with FakeTensorMode():
        fake_x = torch.empty((1, 64, 128), dtype=torch.bfloat16, device='npu')
        fake_out = hadamard_transform(fake_x, 128**-0.5)
        if fake_out.shape != fake_x.shape or fake_out.dtype != fake_x.dtype or fake_out.device != fake_x.device:
            raise AssertionError('fake output metadata mismatch')
        if fake_out.untyped_storage() is fake_x.untyped_storage():
            raise AssertionError('fake output must not alias input storage')


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
@torch.inference_mode()
def test_hadamard_transform_compile_core_config(monkeypatch):
    module = sys.modules.get('cann_ops_tilelang.tensor.hadamard_transform')
    if module is None:
        raise AssertionError('hadamard_transform module must be loaded')
    launched_cores = []

    def record_kernel(dtype, cores, rows, rank):
        launched_cores.append(cores)
        return get_hadamard_simd128_paired_kernel(dtype, cores, rows, rank)

    monkeypatch.setattr(module, 'get_hadamard_simd128_paired_kernel', record_kernel)
    monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
    try:
        reset_runtime_config()
        available = get_num_vector_cores()
        x = torch.randn((1, 64, 128), dtype=torch.bfloat16, device=get_device())
        compiled = torch.compile(hadamard_transform, backend='npugraph_ex', fullgraph=True, dynamic=False)

        out = compiled(x, 128**-0.5)
        assert_hadamard_close(out, x, 128**-0.5)
        del out
        expected_initial = min(available, 16)
        if not launched_cores or set(launched_cores) != {expected_initial}:
            raise AssertionError(f'expected initial cores {expected_initial}, got {launched_cores}')

        launched_cores.clear()
        set_num_ai_cores(1)
        out = compiled(x, 128**-0.5)
        assert_hadamard_close(out, x, 128**-0.5)
        del out
        if not launched_cores or set(launched_cores) != {2}:
            raise AssertionError(f'expected updated cores 2 after set_num_ai_cores(1), got {launched_cores}')

        monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '0')
        clear_runtime_caches()
        with pytest.raises(ValueError, match='OPS_TILELANG_NUM_VECTOR_CORES'):
            get_num_vector_cores()
    finally:
        monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        reset_runtime_config()


@pytest.mark.npu
@pytest.mark.benchmark
@pytest.mark.parametrize(
    'shape',
    [
        (4, 4096, 16, 128),
        (3, 4096, 16, 128),
        (2, 4096, 16, 128),
    ],
    ids=['4x4096x16x128', '3x4096x16x128', '2x4096x16x128'],
)
def test_hadamard_transform_benchmark(benchmark_timer, benchmark_record, shape):
    device = get_device()
    x = torch.randn(shape, dtype=torch.bfloat16, device=device)
    scale = 1.0 / math.sqrt(128)
    out = hadamard_transform(x, scale)
    time_us = benchmark_timer(lambda: hadamard_transform(x, scale))
    num_bytes = count_bytes(x, out)
    benchmark_record(
        kernel='hadamard_transform',
        operation='fwd',
        params={'shape': 'x'.join(map(str, shape)), 'dtype': 'bfloat16'},
        time_us=time_us,
        bandwidth_gbs=num_bytes / time_us / 1e3,
    )
