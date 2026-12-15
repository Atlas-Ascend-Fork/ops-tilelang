# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import math
from collections.abc import Sequence

import torch

SUPPORTED_OPS = ('sum', 'max', 'mean')
SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)

_MANTISSA_BITS = {
    torch.float16: 10,
    torch.bfloat16: 7,
    torch.float32: 23,
}
_MIN_NORMAL = {
    torch.float16: 2.0**-14,
    torch.bfloat16: 2.0**-126,
    torch.float32: 2.0**-126,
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
_FP32_U_ACC = 2.0**-24


def _is_strict_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _normalize_axis(axis, ndim: int) -> int:
    if isinstance(axis, bool) or not isinstance(axis, int):
        raise TypeError('dim elements must be ints')
    if axis < -ndim or axis >= ndim:
        raise IndexError(f'Dimension {axis} out of range for rank {ndim}')
    return axis + ndim if axis < 0 else axis


def normalize_dims(ndim: int, dim: Sequence[int] | None) -> tuple[int, ...]:
    if dim is None:
        return tuple(range(ndim))
    if isinstance(dim, (str, bytes, bytearray)) or not isinstance(dim, Sequence):
        raise TypeError('dim must be None or a sequence of ints')
    raw = tuple(dim)
    if not raw:
        return tuple(range(ndim))
    for item in raw:
        if not _is_strict_int(item):
            raise TypeError('dim elements must be ints')
    if ndim == 0:
        for axis in raw:
            if axis not in (0, -1):
                raise IndexError(f'Dimension {axis} out of range for 0-D tensor')
        if len(raw) > 1:
            raise ValueError('dim 0 appears multiple times')
        return ()
    axes = [_normalize_axis(axis, ndim) for axis in raw]
    if len(set(axes)) != len(axes):
        raise ValueError(f'duplicate dim in {raw}')
    return tuple(sorted(axes))


def _resolve_out_dtype(x, op: str, dtype):
    if op == 'max':
        if dtype is not None and dtype != x.dtype:
            raise ValueError('reduce_max does not support changing output dtype')
        return x.dtype
    if dtype is None:
        return x.dtype
    if not isinstance(dtype, torch.dtype) or dtype not in SUPPORTED_DTYPES:
        raise TypeError(f'Unsupported output dtype {dtype}')
    return dtype


def validate_reduce_ref(x, op: str, dim=None, keepdim: bool = False, dtype=None):
    if not isinstance(x, torch.Tensor):
        raise TypeError('x must be a torch.Tensor')
    if op not in SUPPORTED_OPS:
        raise ValueError(f'Unsupported op {op}')
    if x.dtype not in SUPPORTED_DTYPES:
        raise TypeError('x must be float16, bfloat16 or float32')
    if not x.is_contiguous():
        raise ValueError('x must be contiguous')
    if x.has_names():
        raise RuntimeError('Named tensors are not supported')
    if not isinstance(keepdim, bool):
        raise TypeError('keepdim must be bool')
    out_dtype = _resolve_out_dtype(x, op, dtype)
    norm_dims = normalize_dims(x.ndim, dim)
    dim_set = set(norm_dims)
    if keepdim:
        out_shape = tuple(1 if i in dim_set else int(s) for i, s in enumerate(x.shape))
    else:
        out_shape = tuple(int(s) for i, s in enumerate(x.shape) if i not in dim_set)
    out_numel = math.prod(out_shape) if out_shape else 1
    reduce_count = math.prod(int(x.shape[d]) for d in norm_dims) if norm_dims else 1
    if op == 'max' and reduce_count == 0 and out_numel > 0:
        raise ValueError('reduce_max cannot reduce over an empty dimension')
    return norm_dims, out_dtype, out_shape, reduce_count


def _unnamed_cpu_f64(x) -> torch.Tensor:
    return x.detach().to(device='cpu', dtype=torch.float64)


def reduce_golden(x, op: str, dim=None, keepdim: bool = False, dtype=None) -> torch.Tensor:
    norm_dims, _, out_shape, reduce_count = validate_reduce_ref(x, op, dim, keepdim, dtype)
    x64 = _unnamed_cpu_f64(x)
    if x64.ndim == 0:
        return (x64 + 0.0) if op != 'max' else x64.clone()
    if math.prod(out_shape) == 0:
        return torch.empty(out_shape, dtype=torch.float64)
    if reduce_count == 0:
        if op == 'sum':
            return torch.zeros(out_shape, dtype=torch.float64)
        return torch.full(out_shape, float('nan'), dtype=torch.float64)
    if reduce_count == 1:
        out = x64.reshape(out_shape)
        return (out + 0.0) if op != 'max' else out.clone()
    if op == 'sum':
        out = torch.sum(x64, dim=norm_dims, keepdim=keepdim)
    elif op == 'mean':
        out = torch.sum(x64, dim=norm_dims, keepdim=keepdim) / float(reduce_count)
    else:
        out = torch.amax(x64, dim=norm_dims, keepdim=keepdim)
        has_pos_zero = ((x64 == 0.0) & (~torch.signbit(x64))).any(dim=norm_dims, keepdim=keepdim)
        out = torch.where((out == 0.0) & has_pos_zero, torch.zeros_like(out), out)
    return out.contiguous()


def _compute_arith_budget(x, expected_fp64, op: str, norm_dims, keepdim: bool, reduce_count: int):
    if op == 'max' or x.ndim == 0 or reduce_count <= 1:
        return torch.zeros_like(expected_fp64)
    x64_abs = _unnamed_cpu_f64(x).abs()
    s_abs = torch.sum(x64_abs, dim=norm_dims, keepdim=keepdim)
    m_abs = s_abs if op == 'sum' else (s_abs / float(reduce_count))
    k_acc = 4 * math.ceil(math.sqrt(reduce_count)) + 8
    arith_budget = (k_acc * _FP32_U_ACC) * m_abs
    if op == 'mean':
        arith_budget = arith_budget + (2.0 * _FP32_U_ACC) * expected_fp64.abs()
    return arith_budget


def _bit_view(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype in (torch.float16, torch.bfloat16):
        return tensor.contiguous().view(torch.int16)
    return tensor.contiguous().view(torch.int32)


def _compute_round_budget(actual_cpu, expected_fp64, out_dtype, arith_budget):
    mbits = _MANTISSA_BITS.get(out_dtype)
    min_norm = _MIN_NORMAL.get(out_dtype)
    min_sub = _OUTPUT_MIN_SUBNORMAL.get(out_dtype)
    if mbits is None or min_norm is None or min_sub is None:
        raise TypeError(f'Unsupported output dtype {out_dtype}')
    abs_exp = expected_fp64.abs()
    actual_abs = actual_cpu.to(torch.float64).abs()
    up_ref = torch.minimum(abs_exp + arith_budget, actual_abs)
    ref_mag = torch.where(actual_abs > abs_exp, up_ref, abs_exp)
    clamped = torch.where(ref_mag >= min_norm, ref_mag, torch.full_like(ref_mag, min_norm))
    mant, exp = torch.frexp(clamped)
    down_pow2 = (actual_abs < abs_exp) & (mant == 0.5) & (ref_mag > min_norm)
    shift = torch.where(down_pow2, exp - mbits - 3, exp - mbits - 2)
    half_ulp = torch.ldexp(torch.ones_like(ref_mag), shift)
    min_half = torch.full_like(ref_mag, min_sub / 2.0)
    return torch.where(ref_mag >= min_norm, torch.maximum(half_ulp, min_half), min_half)


def _check_special_masks(actual_cpu, expected_fp64, out_dtype, arith_budget):
    expected_nan = torch.isnan(expected_fp64)
    actual_nan = torch.isnan(actual_cpu)
    if not bool(torch.equal(expected_nan, actual_nan)):
        raise AssertionError('NaN position mismatch')
    threshold = _OUTPUT_INF_THRESHOLD.get(out_dtype)
    if threshold is None:
        raise TypeError(f'Unsupported output dtype {out_dtype}')
    exp_pos_inf = torch.isposinf(expected_fp64)
    exp_neg_inf = torch.isneginf(expected_fp64)
    exp_fin = (~expected_nan) & (~exp_pos_inf) & (~exp_neg_inf)
    must_pos = exp_pos_inf | (exp_fin & ((expected_fp64 - arith_budget) >= threshold))
    allow_pos = exp_pos_inf | (exp_fin & ((expected_fp64 + arith_budget) >= threshold))
    must_neg = exp_neg_inf | (exp_fin & ((expected_fp64 + arith_budget) <= -threshold))
    allow_neg = exp_neg_inf | (exp_fin & ((expected_fp64 - arith_budget) <= -threshold))
    act_pos = torch.isposinf(actual_cpu)
    act_neg = torch.isneginf(actual_cpu)
    if bool(((must_pos & act_neg) | (must_neg & act_pos)).any()):
        raise AssertionError('Inf sign mismatch')
    if bool(((must_pos & ~act_pos) | (must_neg & ~act_neg)).any()):
        raise AssertionError('Inf position mismatch')
    if bool(((act_pos & ~allow_pos & allow_neg) | (act_neg & ~allow_neg & allow_pos)).any()):
        raise AssertionError('Inf sign mismatch')
    if bool(((act_pos & ~allow_pos) | (act_neg & ~allow_neg)).any()):
        raise AssertionError('Inf position mismatch')
    return (~expected_nan) & (~act_pos) & (~act_neg)


def assert_reduce_close(actual, x, op: str, dim=None, keepdim: bool = False, dtype=None) -> None:
    norm_dims, out_dtype, out_shape, reduce_count = validate_reduce_ref(x, op, dim, keepdim, dtype)
    if tuple(actual.shape) != out_shape:
        raise AssertionError(f'shape mismatch: {tuple(actual.shape)} vs {out_shape}')
    if actual.dtype != out_dtype:
        raise AssertionError(f'dtype mismatch: {actual.dtype} vs {out_dtype}')
    if not actual.is_contiguous():
        raise AssertionError('output must be contiguous')
    expected_fp64 = reduce_golden(x, op, dim, keepdim, dtype)
    actual_cpu = actual.detach().to(device='cpu')
    if actual_cpu.numel() == 0:
        return
    arith_budget = _compute_arith_budget(x, expected_fp64, op, norm_dims, keepdim, reduce_count)
    finite_mask = _check_special_masks(actual_cpu, expected_fp64, out_dtype, arith_budget)
    if not bool(finite_mask.any()):
        return
    if op == 'max' or x.ndim == 0 or reduce_count <= 1:
        expected_exact = expected_fp64[finite_mask].to(out_dtype)
        if not bool(torch.equal(_bit_view(actual_cpu[finite_mask]), _bit_view(expected_exact))):
            raise AssertionError('exact finite values must match')
        return
    tolerance = arith_budget + _compute_round_budget(actual_cpu, expected_fp64, out_dtype, arith_budget)
    diff = (actual_cpu.to(torch.float64) - expected_fp64).abs()
    exceeded = (diff > tolerance) & finite_mask
    if bool(exceeded.any()):
        max_diff = float(diff[exceeded].max())
        max_tol = float(tolerance[exceeded].max())
        count = int(exceeded.sum())
        raise AssertionError(f'{count} elements exceeded budget (max_diff={max_diff:.6e}, tol={max_tol:.6e})')
