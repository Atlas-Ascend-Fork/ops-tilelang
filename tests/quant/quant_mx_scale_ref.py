# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

from __future__ import annotations

import math
import numbers
import struct

import numpy as np
import torch

ELEM_DTYPE_SPECS = {
    'fp4_e1m2': (0, 1.75),
    'fp4_e2m1': (2, 6.0),
    'fp6_e2m3': (2, 7.5),
    'fp6_e3m2': (4, 28.0),
    'fp8_e4m3fn': (8, 448.0),
    'fp8_e5m2': (15, 57344.0),
    'none': (0, 1.0),
}
_SUPPORTED_INPUT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _supported_out_dtypes() -> tuple[torch.dtype, ...]:
    e8m0 = getattr(torch, 'float8_e8m0fnu', None)
    return (torch.uint8, e8m0) if e8m0 is not None else (torch.uint8,)


def _check_finite_f32(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f'{name} must be a real scalar')
    try:
        raw_val = float(value)
        f32_val = struct.unpack('<f', struct.pack('<f', raw_val))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError(f'{name} must fit in finite FP32, got {value!r}') from exc
    if not math.isfinite(raw_val) or not math.isfinite(f32_val):
        raise ValueError(f'{name} must be finite in FP32, got {value!r}')
    return f32_val


def _pack_cann_pair(scale_u8: torch.Tensor) -> torch.Tensor:
    num_blocks = scale_u8.shape[-1]
    if num_blocks == 0:
        return scale_u8.new_empty((*scale_u8.shape, 2), dtype=torch.uint8)
    if num_blocks % 2 == 1:
        pad = torch.zeros((*scale_u8.shape[:-1], 1), dtype=torch.uint8, device=scale_u8.device)
        work = torch.cat((scale_u8, pad), dim=-1)
    else:
        work = scale_u8
    return work.reshape(*scale_u8.shape[:-1], work.shape[-1] // 2, 2).contiguous()


def unpack_cann_pair(scale_pair: torch.Tensor, num_blocks: int) -> torch.Tensor:
    if scale_pair.dtype != torch.uint8:
        raise TypeError(f'Expected uint8 scale_pair, got {scale_pair.dtype}')
    if scale_pair.ndim < 2 or scale_pair.shape[-1] != 2:
        raise ValueError(f'Invalid cann_pair shape {tuple(scale_pair.shape)}')
    merged = scale_pair.reshape(*scale_pair.shape[:-2], scale_pair.shape[-2] * 2)
    return merged[..., :num_blocks].contiguous()


def _encode_rceil(amax_f32: np.ndarray, has_nonfinite: np.ndarray, q_max: float, clamp_min: float) -> np.ndarray:
    work = amax_f32.astype(np.float32, copy=True)
    if clamp_min > 0.0:
        finite = ~has_nonfinite
        work[finite] = np.maximum(work[finite], np.float32(clamp_min))
    with np.errstate(over='ignore', under='ignore', invalid='ignore'):
        quot = (work / np.float32(q_max)).astype(np.float32)
    s_u32 = quot.view(np.uint32)
    exp_s = ((s_u32 >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32)
    man_s = s_u32 & np.uint32(0x7FFFFF)
    out = np.zeros(amax_f32.shape, dtype=np.uint8)
    sub_mask = exp_s == 0
    out[sub_mask] = np.where(man_s[sub_mask] > np.uint32(0x400000), np.uint8(1), np.uint8(0))
    norm_mask = (exp_s >= 1) & (exp_s <= 253)
    out[norm_mask] = (exp_s[norm_mask] + (man_s[norm_mask] > 0).astype(np.int32)).astype(np.uint8)
    edge_mask = exp_s == 254
    out[edge_mask] = np.where(man_s[edge_mask] > 0, np.uint8(255), np.uint8(254))
    out[exp_s == 255] = np.uint8(255)
    out[has_nonfinite] = np.uint8(255)
    return out


def _encode_ocp_floor(amax_f32: np.ndarray, has_nonfinite: np.ndarray, emax: int) -> np.ndarray:
    a_u32 = amax_f32.astype(np.float32, copy=False).view(np.uint32)
    exp_a = ((a_u32 >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32)
    out = np.zeros(amax_f32.shape, dtype=np.uint8)
    norm_mask = (exp_a >= 1) & (exp_a <= 254)
    out[norm_mask] = np.clip(exp_a[norm_mask] - emax, 0, 254).astype(np.uint8)
    out[has_nonfinite] = np.uint8(255)
    return out


def _validate_golden_tensor(x: torch.Tensor, block_size: int) -> None:
    if not isinstance(x, torch.Tensor) or x.device.type != 'cpu':
        raise ValueError('quant_mx_scale_golden expects a CPU torch.Tensor')
    if x.ndim < 1 or x.dtype not in _SUPPORTED_INPUT_DTYPES:
        raise ValueError('x must be >= 1D bfloat16/float16/float32 tensor')
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size <= 0:
        raise ValueError('block_size must be a positive int')


def _validate_golden_floats(
    scale_alg: str,
    default_qmax: float,
    dst_type_max: float | None,
    clamp_min: float,
) -> tuple[float, float]:
    clamp_f = _check_finite_f32('clamp_min', clamp_min)
    if clamp_min < 0:
        raise ValueError('clamp_min must be non-negative')
    if scale_alg != 'rceil' and clamp_min > 0:
        raise ValueError("clamp_min > 0 requires scale_alg='rceil'")
    if dst_type_max is None:
        return default_qmax, clamp_f
    q_max = _check_finite_f32('dst_type_max', dst_type_max)
    if q_max <= 0.0:
        raise ValueError('dst_type_max must be positive')
    if scale_alg != 'rceil':
        raise ValueError("dst_type_max requires scale_alg='rceil'")
    return q_max, clamp_f


def _validate_golden_args(x, block_size, opts) -> tuple[int, float, float]:
    elem_dtype, scale_alg, dst_type_max, clamp_min, out_dtype, layout, allow_tail_pad = opts
    _validate_golden_tensor(x, block_size)
    spec = ELEM_DTYPE_SPECS.get(elem_dtype)
    if spec is None:
        raise ValueError(f'Unsupported elem_dtype={elem_dtype!r}')
    if scale_alg not in ('rceil', 'ocp_floor'):
        raise ValueError(f'Unsupported scale_alg={scale_alg!r}')
    if out_dtype not in _supported_out_dtypes() or layout not in ('compact', 'cann_pair'):
        raise ValueError('Unsupported out_dtype or layout')
    if not isinstance(allow_tail_pad, bool):
        raise TypeError('allow_tail_pad must be bool')
    emax, default_qmax = spec
    q_max, clamp_f = _validate_golden_floats(scale_alg, default_qmax, dst_type_max, clamp_min)
    return emax, q_max, clamp_f


def _block_amax_np(x_f32: np.ndarray, block_size: int) -> tuple[np.ndarray, np.ndarray]:
    last_dim = x_f32.shape[-1]
    if block_size >= last_dim:
        has_nan = np.isnan(x_f32).any(axis=-1, keepdims=True)
        has_inf = np.isinf(x_f32).any(axis=-1, keepdims=True)
        safe = np.where(np.isfinite(x_f32), np.abs(x_f32), np.float32(0.0))
        amax = safe.max(axis=-1, keepdims=True)
        return amax, has_nan | has_inf
    num_blocks = (last_dim + block_size - 1) // block_size
    pad_len = num_blocks * block_size - last_dim
    work = x_f32
    if pad_len > 0:
        pad_width = [(0, 0)] * (work.ndim - 1) + [(0, pad_len)]
        work = np.pad(work, pad_width, mode='constant', constant_values=np.float32(0.0))
    blocked = work.reshape((*work.shape[:-1], num_blocks, block_size))
    has_nan = np.isnan(blocked).any(axis=-1)
    has_inf = np.isinf(blocked).any(axis=-1)
    safe = np.where(np.isfinite(blocked), np.abs(blocked), np.float32(0.0))
    amax = safe.max(axis=-1)
    return amax, has_nan | has_inf


def quant_mx_scale_golden(
    tensor,
    block_size=32,
    *,
    scale_alg='rceil',
    elem_dtype='fp8_e4m3fn',
    clamp_min=0.0,
    dst_type_max=None,
    layout='compact',
    out_dtype=torch.uint8,
    allow_tail_pad=True,
) -> torch.Tensor:
    opts = (elem_dtype, scale_alg, dst_type_max, clamp_min, out_dtype, layout, allow_tail_pad)
    emax, q_max, clamp_f = _validate_golden_args(tensor, block_size, opts)
    last_dim = tensor.shape[-1]
    if not allow_tail_pad and (last_dim % block_size != 0):
        raise ValueError(f'last_dim={last_dim} is not divisible by block_size={block_size}')
    num_blocks = (last_dim + block_size - 1) // block_size
    if tensor.numel() == 0:
        compact_empty = torch.empty((*tensor.shape[:-1], num_blocks), dtype=torch.uint8)
        out_u8 = _pack_cann_pair(compact_empty) if layout == 'cann_pair' else compact_empty
        return out_u8 if out_dtype is torch.uint8 else out_u8.view(out_dtype)
    x_f32 = tensor.detach().contiguous().to(torch.float32).numpy()
    amax, has_nonfinite = _block_amax_np(x_f32, block_size)
    if scale_alg == 'rceil':
        u8_np = _encode_rceil(amax, has_nonfinite, q_max, clamp_f)
    else:
        u8_np = _encode_ocp_floor(amax, has_nonfinite, emax)
    out_u8 = torch.from_numpy(np.ascontiguousarray(u8_np))
    if layout == 'cann_pair':
        out_u8 = _pack_cann_pair(out_u8)
    return out_u8 if out_dtype is torch.uint8 else out_u8.view(out_dtype)


def assert_quant_mx_scale_exact(actual: torch.Tensor, expected: torch.Tensor, *, msg: str = '') -> None:
    if not actual.is_contiguous():
        raise AssertionError(f'{msg} actual output must be contiguous')
    if actual.dtype != expected.dtype:
        raise AssertionError(f'{msg} dtype mismatch: {actual.dtype} vs {expected.dtype}')
    if tuple(actual.shape) != tuple(expected.shape):
        raise AssertionError(f'{msg} shape mismatch: {tuple(actual.shape)} vs {tuple(expected.shape)}')
    a_u8 = actual.detach().cpu().view(torch.uint8)
    e_u8 = expected.detach().cpu().view(torch.uint8)
    a_nan = a_u8 == 255
    e_nan = e_u8 == 255
    if not bool(torch.equal(a_nan, e_nan)):
        diff_cnt = int((a_nan != e_nan).sum().item())
        raise AssertionError(f'{msg} NaN/0xFF position mismatch ({diff_cnt} elements)')
    diff_mask = a_u8 != e_u8
    if bool(diff_mask.any().item()):
        mismatch_count = int(diff_mask.sum().item())
        first_idx = int(diff_mask.reshape(-1).nonzero(as_tuple=False)[0].item())
        a_val = int(a_u8.reshape(-1)[first_idx].item())
        e_val = int(e_u8.reshape(-1)[first_idx].item())
        raise AssertionError(
            f'{msg} bit mismatch: {mismatch_count}/{a_u8.numel()} bytes differ '
            f'(first at flat {first_idx}: actual={a_val} vs expected={e_val})'
        )
