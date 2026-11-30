# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import math
import numbers
import struct
from fractions import Fraction

import torch

SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

_OUTPUT_ULP = {
    torch.float16: 2.0**-11,
    torch.bfloat16: 2.0**-8,
    torch.float32: 2.0**-24,
}

_OUTPUT_MIN_SUBNORMAL = {
    torch.float16: 2.0**-24,
    torch.bfloat16: 2.0**-133,
    torch.float32: 2.0**-149,
}

_OUTPUT_INF_THRESHOLD = {
    torch.float16: 65520.0,
    torch.bfloat16: float.fromhex('0x1.ffp+127'),
    torch.float32: float.fromhex('0x1.ffffffp+127'),
}


def _scale_fp32(scale):
    if isinstance(scale, bool) or not isinstance(scale, numbers.Real):
        raise TypeError('scale must be a real scalar')
    try:
        value = struct.unpack('f', struct.pack('f', float(scale)))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError('scale must be finite in float32') from exc
    if not math.isfinite(value):
        raise ValueError('scale must be finite in float32')
    return value


def _transform_fp64(work, scale):
    dim = work.shape[-1]
    result = work.clone()
    half = 1
    while half < dim:
        pairs = result.reshape(*work.shape[:-1], dim // (2 * half), 2, half)
        left = pairs[..., 0, :]
        right = pairs[..., 1, :]
        result = torch.cat((left + right, left - right), dim=-1)
        half *= 2
    return (result.reshape(work.shape) * scale).contiguous()


def hadamard_golden(x, scale=1.0):
    if not isinstance(x, torch.Tensor):
        raise TypeError('x must be a tensor')
    if x.ndim < 1:
        raise ValueError('x must have at least one dimension')
    if x.dtype not in SUPPORTED_DTYPES:
        raise TypeError('x must be float16, bfloat16 or float32')
    dim = x.shape[-1]
    if dim < 1 or dim > 32768 or dim & (dim - 1):
        raise ValueError('last dimension must be a power of two in [1, 32768]')
    if not x.is_contiguous():
        raise ValueError('x must be contiguous')
    value = _scale_fp32(scale)
    work = x.detach().to(device='cpu', dtype=torch.float64)
    if not bool(torch.isfinite(work).all()):
        raise ValueError('x must contain finite values')
    return _transform_fp64(work, value)


def _transform_int64_row(row_fp64):
    dim = row_fp64.shape[0]
    result = (row_fp64 * float(1 << 24)).to(torch.int64)
    half = 1
    while half < dim:
        pairs = result.reshape(dim // (2 * half), 2, half)
        left = pairs[:, 0, :]
        right = pairs[:, 1, :]
        result = torch.cat((left + right, left - right), dim=-1)
        half *= 2
    return result.reshape(dim)


def _refine_fp16_inf_mask(expected_inf, expected_neg, expected_fp64, x, scale_fp32):
    near = (expected_fp64.abs() >= 65519.0) & (expected_fp64.abs() <= 65521.0)
    if not bool(near.any()):
        return expected_inf, expected_neg
    dim = x.shape[-1]
    x_rows = x.detach().to(device='cpu', dtype=torch.float64).reshape(-1, dim)
    near_rows = near.reshape(-1, dim)
    inf_rows = expected_inf.reshape(-1, dim).clone()
    neg_rows = expected_neg.reshape(-1, dim).clone()
    scale_frac = Fraction(scale_fp32)
    row_indices = near_rows.any(dim=-1).nonzero(as_tuple=False).flatten().tolist()
    for ridx in row_indices:
        exact_row = _transform_int64_row(x_rows[ridx])
        col_indices = near_rows[ridx].nonzero(as_tuple=False).flatten().tolist()
        for cidx in col_indices:
            exact_val = Fraction(int(exact_row[cidx].item()), 1 << 24) * scale_frac
            inf_rows[ridx, cidx] = abs(exact_val) >= 65520
            neg_rows[ridx, cidx] = exact_val < 0
    return inf_rows.reshape(expected_inf.shape), neg_rows.reshape(expected_neg.shape)


def _check_inf_match(actual_cpu, expected_fp64, x, scale_fp32):
    threshold = _OUTPUT_INF_THRESHOLD.get(x.dtype)
    if threshold is None:
        raise TypeError('x must be float16, bfloat16 or float32')
    expected_inf = expected_fp64.abs() >= threshold
    expected_neg = expected_fp64 < 0
    if x.dtype == torch.float16:
        expected_inf, expected_neg = _refine_fp16_inf_mask(expected_inf, expected_neg, expected_fp64, x, scale_fp32)
    actual_inf = torch.isinf(actual_cpu)
    if not bool(expected_inf.any()) and not bool(actual_inf.any()):
        return ~expected_inf
    if not bool(torch.equal(expected_inf, actual_inf)):
        raise AssertionError('Inf position mismatch')
    if bool(expected_inf.any()):
        actual_neg = actual_cpu[expected_inf] < 0
        if not bool(torch.equal(actual_neg, expected_neg[expected_inf])):
            raise AssertionError('Inf sign mismatch')
    return ~expected_inf


def assert_hadamard_close(actual, x, scale=1.0):
    expected_fp64 = hadamard_golden(x, scale)
    actual_cpu = actual.detach().to(device='cpu')
    if actual_cpu.shape != expected_fp64.shape:
        raise AssertionError(f'shape mismatch: {tuple(actual_cpu.shape)} vs {tuple(expected_fp64.shape)}')
    if actual_cpu.dtype != x.dtype:
        raise AssertionError(f'dtype mismatch: {actual_cpu.dtype} vs {x.dtype}')
    if not actual_cpu.is_contiguous():
        raise AssertionError('output must be contiguous')
    if actual_cpu.numel() == 0:
        return
    if bool(torch.isnan(actual_cpu).any()):
        raise AssertionError('output contains NaN')

    scale_fp32 = _scale_fp32(scale)
    finite_mask = _check_inf_match(actual_cpu, expected_fp64, x, scale_fp32)
    if not bool(finite_mask.any()):
        return

    dim = x.shape[-1]
    levels = dim.bit_length() - 1
    unit = 2.0**-24
    gamma = (levels + 1) * unit / (1.0 - (levels + 1) * unit)
    x_abs_sum = x.detach().to(device='cpu', dtype=torch.float64).abs().sum(dim=-1, keepdim=True)
    arith_budget = gamma * abs(scale_fp32) * x_abs_sum
    ulp = _OUTPUT_ULP.get(x.dtype)
    min_subnormal = _OUTPUT_MIN_SUBNORMAL.get(x.dtype)
    if ulp is None or min_subnormal is None:
        raise TypeError('x must be float16, bfloat16 or float32')
    round_budget = ulp * expected_fp64.abs() + min_subnormal / 2.0
    tolerance = arith_budget + round_budget
    diff = (actual_cpu.to(torch.float64) - expected_fp64).abs()
    exceeded = (diff > tolerance) & finite_mask
    if bool(exceeded.any()):
        max_diff = float(diff[exceeded].max())
        max_tol = float(tolerance[exceeded].max())
        count = int(exceeded.sum())
        raise AssertionError(f'{count} elements exceeded budget (max_diff={max_diff:.6e}, tol={max_tol:.6e})')
