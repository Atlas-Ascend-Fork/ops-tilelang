# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

from __future__ import annotations

import logging
import math
import numbers
import struct
from functools import lru_cache
from typing import NamedTuple

import torch

from cann_ops_tilelang.config import (
    get_num_vector_cores,
    require_ascend,
    should_print_kernel_source,
)

from .quant_mx_scale_kernel import (
    get_quant_mx_scale_1core_kernel,
    get_quant_mx_scale_flat_kernel,
    get_quant_mx_scale_padded_2d_kernel,
    get_quant_mx_scale_simt_kernel,
)

_ELEM_DTYPE_SPECS = {
    'fp8_e4m3fn': (8, 448.0),
    'fp8_e5m2': (15, 57344.0),
    'fp4_e2m1': (2, 6.0),
    'fp4_e1m2': (0, 1.75),
    'fp6_e3m2': (4, 28.0),
    'fp6_e2m3': (2, 7.5),
    'none': (0, 1.0),
}
_DTYPE_NAMES = {
    torch.bfloat16: 'bfloat16',
    torch.float16: 'float16',
    torch.float32: 'float32',
}
_DTYPE_ELEM_BYTES = {
    torch.bfloat16: 2,
    torch.float16: 2,
    torch.float32: 4,
}
_SIMD_BLOCK_SIZES = frozenset((32, 64, 128))
_PADDED_2D_BUCKETS = frozenset((256, 512, 1024, 2048, 4096))
_QUANT_MX_SCALE_SCHEMA = (
    '(Tensor x, int block_size=32, *, str elem_dtype="fp8_e4m3fn", str scale_alg="rceil", '
    'float? dst_type_max=None, float clamp_min=0., ScalarType out_dtype=0, '
    'str layout="compact", bool allow_tail_pad=True) -> Tensor'
)


class _ScaleOptions(NamedTuple):
    elem_dtype: str = 'fp8_e4m3fn'
    scale_alg: str = 'rceil'
    dst_type_max: float | None = None
    clamp_min: float = 0.0
    out_dtype: torch.dtype = torch.uint8
    layout: str = 'compact'
    allow_tail_pad: bool = True


def _log_kernel_source(compiled) -> None:
    if should_print_kernel_source():
        logging.getLogger(__name__).info('%s', compiled.get_kernel_source())


def _supported_out_dtypes() -> tuple[torch.dtype, ...]:
    e8m0 = torch.float8_e8m0fnu if hasattr(torch, 'float8_e8m0fnu') else None
    if e8m0 is not None:
        return (torch.uint8, e8m0)
    return (torch.uint8,)


def _f32_bits(val: float) -> int:
    return struct.unpack('<I', struct.pack('<f', float(val)))[0]


@lru_cache(maxsize=256)
def _float_to_f32_checked(val: float) -> float:
    try:
        f32 = struct.unpack('<f', struct.pack('<f', val))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError(f'Scalar parameter must fit in finite FP32, got {val!r}') from exc
    if not math.isfinite(f32):
        raise ValueError(f'Scalar parameter must fit in finite FP32, got {val!r}')
    return f32


def _check_real_scalar(name: str, val: object) -> float:
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        raise TypeError(f'{name} must be a real scalar')
    try:
        raw_f = float(val)
    except OverflowError as exc:
        raise ValueError(f'{name} must be a finite FP32 value, got {val!r}') from exc
    if not math.isfinite(raw_f):
        raise ValueError(f'{name} must be a finite FP32 value, got {val!r}')
    return _float_to_f32_checked(raw_f)


def _unpack_pos_f32(bits: int) -> tuple[int, int]:
    exp_raw = (bits >> 23) & 0xFF
    if exp_raw == 0:
        sig = bits & 0x7FFFFF
        exp = -149
    else:
        sig = 0x800000 | (bits & 0x7FFFFF)
        exp = exp_raw - 150
    lz = 24 - sig.bit_length()
    return sig << lz, exp - lz + 23


def _f32_pos_div_bits(a_bits: int, q_sig: int, q_exp: int) -> int:
    if a_bits == 0:
        return 0
    if a_bits >= 0x7F800000:
        return 0x7F800000
    a_sig, a_exp = _unpack_pos_f32(a_bits)
    e_res = a_exp - q_exp
    if a_sig < q_sig:
        a_sig <<= 1
        e_res -= 1
    if e_res > 127:
        return 0x7F800000
    eb = e_res + 127
    if eb >= 1:
        q_int, rem = divmod(a_sig << 23, q_sig)
        twice_rem = rem << 1
        if twice_rem > q_sig or (twice_rem == q_sig and (q_int & 1)):
            q_int += 1
        if q_int == 0x1000000:
            q_int >>= 1
            eb += 1
        if eb >= 255:
            return 0x7F800000
        return (eb << 23) | (q_int & 0x7FFFFF)
    shift = 1 - eb
    if shift > 25:
        return 0
    num = a_sig << (23 - shift) if shift <= 23 else a_sig
    den = q_sig if shift <= 23 else (q_sig << (shift - 23))
    q_int, rem = divmod(num, den)
    twice_rem = rem << 1
    if twice_rem > den or (twice_rem == den and (q_int & 1)):
        q_int += 1
    if q_int == 0x800000:
        return 0x00800000
    return q_int


def _eval_rceil_bits(b: int, q_sig: int, q_exp: int) -> int:
    if b >= 0x7F800000:
        return 255
    sb = _f32_pos_div_bits(b, q_sig, q_exp)
    es = (sb >> 23) & 0xFF
    ms = sb & 0x7FFFFF
    if es == 0xFF:
        return 255
    if es == 0:
        return 1 if ms > 0x400000 else 0
    if es == 254:
        return 255 if ms > 0 else 254
    return es + (1 if ms > 0 else 0)


def _bisect_upper_code(limit_code: int, lo_init: int, q_sig: int, q_exp: int) -> int:
    if _eval_rceil_bits(0, q_sig, q_exp) > limit_code:
        return -1
    lo, hi = lo_init, 0x7F7FFFFF
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if _eval_rceil_bits(mid, q_sig, q_exp) <= limit_code:
            lo = mid
        else:
            hi = mid - 1
    return lo


@lru_cache(maxsize=256)
def _compute_int_encoder_params(
    scale_alg: str,
    elem_dtype: str,
    dst_type_max: float | None,
    clamp_min: float,
) -> tuple[tuple[int, int, int, int, int], bool]:
    spec = _ELEM_DTYPE_SPECS.get(elem_dtype)
    if spec is None:
        raise ValueError(f'Unsupported elem_dtype: {elem_dtype!r}')
    emax, default_qmax = spec
    if scale_alg == 'ocp_floor':
        t01 = ((emax << 23) | 0x7FFFFF) if emax <= 254 else 0x7F7FFFFF
        t12 = (((emax + 1) << 23) | 0x7FFFFF) if emax + 1 <= 254 else 0x7F7FFFFF
        return (0, 0, -emax, t01, t12), False
    q_max = float(default_qmax if dst_type_max is None else dst_type_max)
    qb = _f32_bits(q_max)
    q_sig, q_exp = _unpack_pos_f32(qb)
    mq = q_sig & 0x7FFFFF
    eq_eff = q_exp + 127
    add_const = 0x7FFFFF - mq
    exp_bias_add = 127 - eq_eff
    t01 = _bisect_upper_code(0, 0, q_sig, q_exp)
    t12 = _bisect_upper_code(1, max(0, t01), q_sig, q_exp)
    clamp_u32 = _f32_bits(clamp_min) if clamp_min > 0.0 else 0
    return (clamp_u32, add_const, exp_bias_add, t01, t12), q_max < 1.0


def _validate_float_bounds(
    scale_alg: str,
    dst_type_max: float | None,
    clamp_min: float,
) -> tuple[float | None, float]:
    if isinstance(clamp_min, float) and clamp_min == 0.0:
        clamp_f = 0.0
    else:
        clamp_f = _check_real_scalar('clamp_min', clamp_min)
        if clamp_min < 0:
            raise ValueError(f'clamp_min must be non-negative and finite, got {clamp_min!r}')
        if scale_alg != 'rceil' and clamp_min > 0:
            raise ValueError("clamp_min > 0 is only supported when scale_alg='rceil'")
    if dst_type_max is None:
        return None, clamp_f
    qmax_override = _check_real_scalar('dst_type_max', dst_type_max)
    if qmax_override <= 0.0:
        raise ValueError(f'dst_type_max must be positive and finite in FP32, got {dst_type_max!r}')
    if scale_alg != 'rceil':
        raise ValueError("dst_type_max is only supported when scale_alg='rceil'")
    return qmax_override, clamp_f


def _validate_scalar_options(block_size: int, opts: _ScaleOptions) -> tuple[float | None, float]:
    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise TypeError('block_size must be a positive integer')
    if block_size <= 0:
        raise ValueError(f'block_size must be positive, got {block_size}')
    if opts.elem_dtype not in _ELEM_DTYPE_SPECS:
        raise ValueError(f'Unsupported elem_dtype={opts.elem_dtype!r}')
    if opts.scale_alg not in ('rceil', 'ocp_floor'):
        raise ValueError(f'Unsupported scale_alg={opts.scale_alg!r}')
    if opts.out_dtype not in _supported_out_dtypes():
        raise TypeError(f'Unsupported out_dtype={opts.out_dtype}')
    if opts.layout not in ('compact', 'cann_pair'):
        raise ValueError(f'Unsupported layout={opts.layout!r}')
    if not isinstance(opts.allow_tail_pad, bool):
        raise TypeError('allow_tail_pad must be bool')
    return _validate_float_bounds(opts.scale_alg, opts.dst_type_max, opts.clamp_min)


def _check_tail_divisible(last_dim: int | torch.SymInt, block_size: int) -> None:
    if isinstance(last_dim, torch.SymInt):
        from torch.fx.experimental.symbolic_shapes import has_hint

        if not has_hint(last_dim):
            return
    if last_dim % block_size != 0:
        raise ValueError(f'last dimension {last_dim} must be divisible by block_size={block_size}')


def _validate_meta(
    x: torch.Tensor,
    block_size: int,
    opts: _ScaleOptions,
) -> tuple[tuple, int | torch.SymInt, int | torch.SymInt, float | None, float]:
    if not isinstance(x, torch.Tensor):
        raise TypeError('x must be a torch.Tensor')
    if x.device.type != 'npu':
        raise ValueError(f'quant_mx_scale requires an NPU tensor, got {x.device}')
    if x.ndim < 1:
        raise ValueError(f'x must have at least 1 dimension, got {x.ndim}')
    if x.dtype not in _DTYPE_NAMES:
        raise TypeError(f'x.dtype must be bfloat16, float16 or float32, got {x.dtype}')
    if x.layout != torch.strided or not x.is_contiguous():
        raise ValueError('x must be a contiguous strided tensor')
    if x.has_names():
        raise RuntimeError('Named tensors are not supported')
    qmax_override, clamp_f = _validate_scalar_options(block_size, opts)
    last_dim = x.shape[-1]
    if not opts.allow_tail_pad:
        _check_tail_divisible(last_dim, block_size)
    num_blocks_row = (last_dim + block_size - 1) // block_size
    if opts.layout == 'compact':
        return (*x.shape[:-1], num_blocks_row), num_blocks_row, num_blocks_row, qmax_override, clamp_f
    pair_cols = (num_blocks_row + 1) // 2
    return (*x.shape[:-1], pair_cols, 2), num_blocks_row, pair_cols * 2, qmax_override, clamp_f


def _launch_flat_simd(
    x: torch.Tensor,
    out_u8: torch.Tensor,
    dtype_str: str,
    block_size: int,
    cores: int,
    enc: tuple[int, int, int, int, int],
) -> None:
    elem_bytes = _DTYPE_ELEM_BYTES.get(x.dtype, 2)
    total_bytes = x.numel() * elem_bytes
    if total_bytes <= 65536:
        compiled = get_quant_mx_scale_1core_kernel(dtype_str, block_size)
    else:
        small_tile = 32 if (x.dtype is torch.float32 and block_size == 128) else 16
        tile_kib = 64 if total_bytes >= (16 << 20) else small_tile
        compiled = get_quant_mx_scale_flat_kernel(dtype_str, block_size, tile_kib, cores)
    _log_kernel_source(compiled)
    x_flat = x if x.ndim == 1 else x.reshape(-1)
    o_flat = out_u8 if out_u8.ndim == 1 else out_u8.reshape(-1)
    compiled(x_flat, o_flat, *enc)


def _launch_padded_2d_simd(
    x: torch.Tensor,
    out_u8: torch.Tensor,
    dtype_str: str,
    dims: tuple[int, int, int, int, int],
    cores: int,
    enc: tuple[int, int, int, int, int],
) -> None:
    num_rows, last_dim, block_size, num_blocks_row, out_row_bytes = dims
    d_ub = out_row_bytes * block_size
    compiled = get_quant_mx_scale_padded_2d_kernel(dtype_str, block_size, d_ub, 64, cores)
    _log_kernel_source(compiled)
    x_2d = x.reshape(num_rows, last_dim)
    o_2d = out_u8.reshape(num_rows, out_row_bytes)
    compiled(x_2d, o_2d, num_blocks_row, *enc)


def _launch_general_simt(
    x: torch.Tensor,
    out_u8: torch.Tensor,
    dims: tuple[int, int, int, int, int],
    need_sub_norm: bool,
    cores: int,
    enc: tuple[int, int, int, int, int],
) -> None:
    num_rows, last_dim, block_size, num_blocks_row, out_row_bytes = dims
    eff_block_size = last_dim if block_size > last_dim else block_size
    if x.dtype is torch.bfloat16:
        raw_mode = 'bf16_u16'
        x_bits = x.view(torch.uint16).reshape(num_rows, last_dim)
    elif x.dtype is torch.float16:
        raw_mode = 'fp16_u16'
        x_bits = x.view(torch.uint16).reshape(num_rows, last_dim)
    else:
        raw_mode = 'fp32_i32'
        x_bits = x.view(torch.int32).reshape(num_rows, last_dim)
    compiled = get_quant_mx_scale_simt_kernel(raw_mode, need_sub_norm, cores)
    _log_kernel_source(compiled)
    compiled(x_bits, out_u8.reshape(num_rows, out_row_bytes), eff_block_size, num_blocks_row, *enc)


def _dispatch_mx_scale(
    x: torch.Tensor,
    out_u8: torch.Tensor,
    block_size: int,
    row_spec: tuple[int, int],
    cores: int,
    enc_pair: tuple[tuple[int, int, int, int, int], bool],
) -> None:
    enc, need_sub_norm = enc_pair
    num_blocks_row, out_row_bytes = row_spec
    dtype_str = _DTYPE_NAMES.get(x.dtype, '')
    last_dim = int(x.shape[-1])
    can_flat_simd = last_dim % block_size == 0 and block_size in _SIMD_BLOCK_SIZES and out_row_bytes == num_blocks_row
    if can_flat_simd and not need_sub_norm:
        _launch_flat_simd(x, out_u8, dtype_str, block_size, cores, enc)
        return
    num_rows = x.numel() // last_dim
    dims = (num_rows, last_dim, block_size, num_blocks_row, out_row_bytes)
    d_ub = out_row_bytes * block_size
    if block_size in _SIMD_BLOCK_SIZES and not need_sub_norm and d_ub in _PADDED_2D_BUCKETS:
        _launch_padded_2d_simd(x, out_u8, dtype_str, dims, cores, enc)
        return
    _launch_general_simt(x, out_u8, dims, need_sub_norm, cores, enc)


def _quant_mx_scale_impl(x: torch.Tensor, block_size: int, opts: _ScaleOptions) -> torch.Tensor:
    out_shape, num_blocks_row, out_row_bytes, qmax_override, clamp_f = _validate_meta(x, block_size, opts)
    require_ascend()
    out_ret = torch.empty(out_shape, dtype=opts.out_dtype, device=x.device)
    if x.numel() == 0:
        return out_ret
    out_u8 = out_ret if opts.out_dtype is torch.uint8 else out_ret.view(torch.uint8)
    enc_pair = _compute_int_encoder_params(opts.scale_alg, opts.elem_dtype, qmax_override, clamp_f)
    row_spec = (int(num_blocks_row), int(out_row_bytes))
    _dispatch_mx_scale(x, out_u8, block_size, row_spec, get_num_vector_cores(), enc_pair)
    return out_ret


@torch.library.custom_op('cann_ops_tilelang::quant_mx_scale', mutates_args=(), schema=_QUANT_MX_SCALE_SCHEMA)
def quant_mx_scale(
    x: torch.Tensor,
    block_size: int = 32,
    *,
    elem_dtype: str = 'fp8_e4m3fn',
    scale_alg: str = 'rceil',
    dst_type_max: float | None = None,
    clamp_min: float = 0.0,
    out_dtype: torch.dtype = torch.uint8,
    layout: str = 'compact',
    allow_tail_pad: bool = True,
) -> torch.Tensor:
    opts = _ScaleOptions(elem_dtype, scale_alg, dst_type_max, clamp_min, out_dtype, layout, allow_tail_pad)
    return _quant_mx_scale_impl(x, block_size, opts)


@quant_mx_scale.register_fake
def _quant_mx_scale_fake(
    x,
    block_size=32,
    *,
    elem_dtype='fp8_e4m3fn',
    scale_alg='rceil',
    dst_type_max=None,
    clamp_min=0.0,
    out_dtype=torch.uint8,
    layout='compact',
    allow_tail_pad=True,
):
    opts = _ScaleOptions(elem_dtype, scale_alg, dst_type_max, clamp_min, out_dtype, layout, allow_tail_pad)
    out_shape, _, _, _, _ = _validate_meta(x, block_size, opts)
    return torch.empty(out_shape, dtype=out_dtype, device=x.device)
