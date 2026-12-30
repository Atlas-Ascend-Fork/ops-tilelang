# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

from __future__ import annotations

import math
import numbers
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import torch

_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_SUPPORTED_NORMS = (2.0, math.inf, 1.0)
_MAX_GRAD_NUMEL = (1 << 31) - 1
_FP32_MAX = 3.4028234663852886e38
_FP32_MAX_INT = ((1 << 24) - 1) << 104


@dataclass(frozen=True)
class ClipNormRefResult:
    total_norm_fp64: float
    total_norm_fp32: torch.Tensor
    clip_coef_fp32: float
    clipped_applied: bool
    clipped_grads: list[torch.Tensor]


def _f32_round(value: float) -> float:
    return struct.unpack('=f', struct.pack('=f', value))[0]


def _validate_grad_list(grads: Sequence[torch.Tensor]) -> list[torch.Tensor]:
    if not grads:
        raise ValueError('grads must contain at least one tensor.')
    grad_list = list(grads)
    first = grad_list[0]
    if not isinstance(first, torch.Tensor) or first.dtype not in _SUPPORTED_DTYPES:
        raise TypeError('grads must contain float32, bfloat16, or float16 tensors.')
    for grad in grad_list:
        if not isinstance(grad, torch.Tensor) or grad.dtype != first.dtype:
            raise TypeError('all grads must be tensors with matching dtype.')
        if grad.layout != torch.strided or not grad.is_contiguous() or grad.is_neg():
            raise ValueError('all grads must be contiguous strided tensors without negative view bits.')
        if grad.ndim > 8 or grad.numel() > _MAX_GRAD_NUMEL:
            raise ValueError('grad rank or numel exceeds supported bounds.')
    return grad_list


def _check_disjoint(tensors: Sequence[torch.Tensor]) -> None:
    spans: list[tuple[int, int]] = []
    for tensor in tensors:
        if tensor.nbytes > 0:
            start = tensor.data_ptr()
            spans.append((start, start + tensor.nbytes))
    spans.sort()
    for idx in range(1, len(spans)):
        if spans[idx - 1][1] > spans[idx][0]:
            raise ValueError('input tensors must have disjoint storage regions.')


def _int_to_fp32_exact(value: int) -> float:
    shift = max(0, value.bit_length() - 24)
    mantissa = round(Fraction(value, 1 << shift))
    return math.ldexp(float(mantissa), shift)


def _validate_nonneg_fp32_bound(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f'{name} must be a real host scalar.')
    if isinstance(value, numbers.Integral):
        ival = int(value)
        if ival < 0 or ival > _FP32_MAX_INT:
            raise ValueError(f'{name} must be in [0, FLT_MAX].')
        return _int_to_fp32_exact(ival)
    if value < 0:
        raise ValueError(f'{name} must be in [0, FLT_MAX].')
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f'{name} out of range.') from exc
    if not math.isfinite(fval) or fval < 0.0 or fval > _FP32_MAX:
        raise ValueError(f'{name} must be in [0, FLT_MAX].')
    out = _f32_round(fval)
    return 0.0 if out == 0.0 else out


def _validate_scalar(name: str, value: float, allow_inf: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f'{name} must be a real host scalar.')
    if value == 2.0:
        return 2.0
    if value == 1.0:
        return 1.0
    if allow_inf and value == math.inf:
        return math.inf
    raise ValueError(f'{name} must be valid.')


def _validate_norm_and_bounds(max_norm: float, eps: float) -> tuple[float, float]:
    return _validate_nonneg_fp32_bound('max_norm', max_norm), _validate_nonneg_fp32_bound('eps', eps)


def _compute_total_norm_fp64(grad_list: list[torch.Tensor], p: float) -> float:
    nonempty: list[torch.Tensor] = []
    for grad in grad_list:
        if grad.numel() > 0:
            clean = grad.detach().rename(None) if grad.has_names() else grad.detach()
            nonempty.append(clean.to(device='cpu', dtype=torch.float64).reshape(-1))
    if not nonempty:
        return 0.0
    has_inf = False
    max_abs = 0.0
    for flat in nonempty:
        if bool(torch.isnan(flat).any().item()):
            return math.nan
        if bool(torch.isinf(flat).any().item()):
            has_inf = True
        else:
            cur_max = float(flat.abs().max().item())
            if cur_max > max_abs:
                max_abs = cur_max
    if has_inf:
        return math.inf
    if max_abs == 0.0 or p == math.inf:
        return max_abs
    scale = math.ldexp(1.0, math.frexp(max_abs)[1])
    if p == 1.0:
        return scale * sum(float((flat.abs() / scale).sum().item()) for flat in nonempty)
    return scale * math.sqrt(sum(float(((flat / scale) ** 2).sum().item()) for flat in nonempty))


def _compute_clip_coef_fp32(total_norm_f32: float, max_norm_f32: float, eps_f32: float) -> tuple[float, bool]:
    if math.isnan(total_norm_f32):
        return math.nan, True
    if math.isinf(total_norm_f32):
        return 0.0, True
    denom = float(torch.tensor(total_norm_f32, dtype=torch.float32) + torch.tensor(eps_f32, dtype=torch.float32))
    eff_num = max_norm_f32
    eff_den = denom
    if not math.isfinite(denom):
        eff_den = _f32_round(_f32_round(total_norm_f32 * 0.5) + _f32_round(eps_f32 * 0.5))
        eff_num = _f32_round(max_norm_f32 * 0.5)
    if eff_den == 0.0 or eff_num >= eff_den:
        return 1.0, False
    coef32 = _f32_round(eff_num / eff_den)
    if coef32 >= 1.0:
        return 1.0, False
    return coef32, True


def _apply_scale_fp32(grad_list: list[torch.Tensor], clip_coef_f32: float, apply_scale: bool) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    coef_t = torch.tensor(clip_coef_f32, dtype=torch.float32)
    for grad in grad_list:
        clean = grad.detach().rename(None) if grad.has_names() else grad.detach()
        g_cpu = clean.to(device='cpu')
        if not apply_scale or g_cpu.numel() == 0:
            out.append(g_cpu.clone())
            continue
        out.append((g_cpu.to(torch.float32) * coef_t).to(g_cpu.dtype))
    return out


def grad_norm_ref(grads: Sequence[torch.Tensor], norm_type: float = 2.0) -> tuple[float, torch.Tensor]:
    grad_list = _validate_grad_list(grads)
    _check_disjoint(grad_list)
    p = _validate_scalar('norm_type', norm_type, True)
    if p not in _SUPPORTED_NORMS:
        raise ValueError('norm_type must be one of (2.0, inf, 1.0).')
    tn64 = _compute_total_norm_fp64(grad_list, p)
    return tn64, torch.tensor(tn64, dtype=torch.float32)


def grad_clip_with_norm_ref(
    grads: Sequence[torch.Tensor],
    max_norm: float,
    total_norm: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[float, bool, list[torch.Tensor]]:
    grad_list = _validate_grad_list(grads)
    mn, ep = _validate_norm_and_bounds(max_norm, eps)
    if not isinstance(total_norm, torch.Tensor) or total_norm.dtype != torch.float32:
        raise TypeError('total_norm must be a float32 tensor.')
    if total_norm.ndim > 1 or total_norm.numel() != 1:
        raise ValueError('total_norm must be 0D or shape (1,).')
    _check_disjoint([*grad_list, total_norm])
    tn32 = float(total_norm.detach().to(device='cpu', dtype=torch.float32).reshape(()).item())
    coef32, apply_scale = _compute_clip_coef_fp32(tn32, mn, ep)
    return coef32, apply_scale, _apply_scale_fp32(grad_list, coef32, apply_scale)


def grad_clip_norm_ref(
    grads: Sequence[torch.Tensor],
    max_norm: float,
    norm_type: float = 2.0,
    eps: float = 1e-6,
) -> ClipNormRefResult:
    grad_list = _validate_grad_list(grads)
    p = _validate_scalar('norm_type', norm_type, True)
    if p not in _SUPPORTED_NORMS:
        raise ValueError('norm_type must be one of (2.0, inf, 1.0).')
    mn, ep = _validate_norm_and_bounds(max_norm, eps)
    _check_disjoint(grad_list)
    tn64 = _compute_total_norm_fp64(grad_list, p)
    tn32 = torch.tensor(tn64, dtype=torch.float32)
    coef32, apply_scale = _compute_clip_coef_fp32(float(tn32.item()), mn, ep)
    clipped = _apply_scale_fp32(grad_list, coef32, apply_scale)
    return ClipNormRefResult(tn64, tn32, coef32, apply_scale, clipped)


def calc_rel_l2(actual: torch.Tensor, ref: torch.Tensor) -> float:
    a = actual.detach().to(device='cpu', dtype=torch.float64).reshape(-1)
    r = ref.detach().to(device='cpu', dtype=torch.float64).reshape(-1)
    diff = float(torch.linalg.vector_norm(a - r).item())
    denom = float(torch.linalg.vector_norm(r).item())
    return diff if denom == 0.0 else diff / denom
