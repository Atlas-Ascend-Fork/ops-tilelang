# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

from __future__ import annotations

import logging
import math
import struct
from collections.abc import Sequence

import torch

from cann_ops_tilelang.config import (
    get_num_vector_cores,
    require_ascend,
    should_print_kernel_source,
)

from .reduce_ops_kernel import (
    get_full_tensor_1core_kernel,
    get_full_tensor_multicore_kernel,
    get_last_dim_longrow_nosplit_kernel,
    get_last_dim_longrow_split_kernel,
    get_last_dim_multirow_kernel,
    get_last_dim_pack_r8_kernel,
    get_last_dim_vcg_shortrow_kernel,
    get_ors_simt_kernel,
    get_scale_exact_r_kernel,
    get_strided_aligned_kernel,
    get_strided_fullslice_kernel,
    get_strided_rowbatch_kernel,
    get_strided_splitr_kernel,
    get_tiny_last_dim_scalar_kernel,
)

_DTYPE_NAMES = {
    torch.float16: 'float16',
    torch.bfloat16: 'bfloat16',
    torch.float32: 'float32',
}
_DTYPE_BYTES = {
    'float16': 2,
    'bfloat16': 2,
    'float32': 4,
}
_PLAIN_NPU_FORMATS = frozenset((0, 2, 30, 35, 47))


def _log_kernel_source(compiled) -> None:
    if should_print_kernel_source():
        logging.getLogger(__name__).info('%s', compiled.get_kernel_source())


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_pow2(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _is_exact_fp32_int(value: int) -> bool:
    if value <= 0:
        return True
    tz = (value & -value).bit_length() - 1
    return (value >> tz) < (1 << 24)


def _exact_inv_split(count: int) -> tuple[float, float]:
    i_f32 = struct.unpack('f', struct.pack('f', 1.0 / count))[0]
    i_u32 = struct.unpack('I', struct.pack('f', i_f32))[0]
    i_hi = struct.unpack('f', struct.pack('I', i_u32 & 0xFFFFF000))[0]
    num, den = i_hi.as_integer_ratio()
    rem_f64 = (den - num * count) / (count * den)
    i_mid = struct.unpack('f', struct.pack('f', rem_f64))[0]
    return i_hi, i_mid


def _device_vector_cores(device_index: int) -> int:
    if device_index == torch.npu.current_device():
        return get_num_vector_cores()
    return get_num_vector_cores(device_index)


def _normalize_dims(ndim: int, dim: Sequence[int] | None) -> tuple[int, ...]:
    if dim is None:
        return tuple(range(ndim))
    if isinstance(dim, (str, bytes, bytearray)) or not isinstance(dim, Sequence):
        raise TypeError('dim must be None or a sequence of ints')
    raw_dims = tuple(dim)
    if not raw_dims:
        return tuple(range(ndim))
    for item in raw_dims:
        if not _is_strict_int(item):
            raise TypeError('dim elements must be ints')
    if ndim == 0:
        for axis in raw_dims:
            if axis not in (0, -1):
                raise IndexError(f'Dimension {axis} out of range for 0-D tensor')
        if len(raw_dims) > 1:
            raise ValueError('dim 0 appears multiple times')
        return ()
    seen: set[int] = set()
    normalized: list[int] = []
    for axis in raw_dims:
        if axis < -ndim or axis >= ndim:
            raise IndexError(f'Dimension {axis} out of range for tensor of rank {ndim}')
        norm = axis + ndim if axis < 0 else axis
        if norm in seen:
            raise ValueError(f'dim {norm} appears multiple times')
        seen.add(norm)
        normalized.append(norm)
    return tuple(sorted(normalized))


def _resolve_out_dtype(x: torch.Tensor, op: str, dtype: torch.dtype | None) -> torch.dtype:
    if op == 'max':
        if dtype is not None and dtype != x.dtype:
            raise ValueError('reduce_max does not support changing output dtype')
        return x.dtype
    if dtype is None:
        return x.dtype
    if not isinstance(dtype, torch.dtype) or dtype not in _DTYPE_NAMES:
        raise TypeError(f'Unsupported output dtype {dtype}')
    return dtype


def _compute_output_shape(shape: torch.Size, dim_set: set[int], keepdim: bool) -> tuple:
    if keepdim:
        return tuple(1 if idx in dim_set else size for idx, size in enumerate(shape))
    return tuple(size for idx, size in enumerate(shape) if idx not in dim_set)


def _validate_meta(
    x: torch.Tensor,
    op: str,
    dim: Sequence[int] | None,
    keepdim: bool,
    dtype: torch.dtype | None,
) -> tuple[tuple[int, ...], torch.dtype, tuple]:
    if not isinstance(x, torch.Tensor):
        raise TypeError('x must be a torch.Tensor')
    if x.device.type != 'npu':
        raise ValueError('x must be on an NPU')
    if x.dtype not in _DTYPE_NAMES:
        raise TypeError('x must be float16, bfloat16 or float32')
    if x.layout != torch.strided or not x.is_contiguous():
        raise ValueError('x must be a contiguous strided tensor')
    if x.has_names():
        raise RuntimeError('Named tensors are not supported')
    if not isinstance(keepdim, bool):
        raise TypeError('keepdim must be bool')
    out_dtype = _resolve_out_dtype(x, op, dtype)
    norm_dims = _normalize_dims(x.ndim, dim)
    out_shape = _compute_output_shape(x.shape, set(norm_dims), keepdim)
    return norm_dims, out_dtype, out_shape


def _validate_inputs(
    x: torch.Tensor,
    op: str,
    dim: Sequence[int] | None,
    keepdim: bool,
    dtype: torch.dtype | None,
) -> tuple[tuple[int, ...], torch.dtype, tuple[int, ...], int]:
    norm_dims, out_dtype, raw_shape = _validate_meta(x, op, dim, keepdim, dtype)
    out_shape = tuple(int(size) for size in raw_shape)
    out_numel = math.prod(out_shape) if out_shape else 1
    reduce_count = math.prod(int(x.shape[axis]) for axis in norm_dims) if norm_dims else 1
    if op == 'max' and reduce_count == 0 and out_numel > 0:
        raise ValueError('reduce_max cannot reduce over an empty dimension')
    return norm_dims, out_dtype, out_shape, reduce_count


def _fold_segments(shape: tuple[int, ...], dim_set: set[int]) -> list[tuple[bool, int]]:
    segs: list[tuple[bool, int]] = []
    for idx, size in enumerate(shape):
        if size == 1:
            continue
        is_red = idx in dim_set
        if segs and segs[-1][0] == is_red:
            segs[-1] = (is_red, segs[-1][1] * size)
        else:
            segs.append((is_red, size))
    return segs


def _is_aligned32(x: torch.Tensor, y: torch.Tensor) -> bool:
    if (x.data_ptr() & 31) != 0 or (y.data_ptr() & 31) != 0:
        return False
    if x.storage_offset() == 0 and y.storage_offset() == 0:
        return True
    return not torch.npu.is_current_stream_capturing()


def _run_ors_simt(x: torch.Tensor, y: torch.Tensor, op: str, dims: tuple[int, int, int], cores: int) -> None:
    o_dim, r_dim, s_dim = dims
    in_name = _DTYPE_NAMES.get(x.dtype, '')
    out_name = _DTYPE_NAMES.get(y.dtype, '')
    r_blk = max(32, math.isqrt(r_dim))
    n_blks = (r_dim + r_blk - 1) // r_blk
    compiled = get_ors_simt_kernel(op, in_name, out_name, cores)
    _log_kernel_source(compiled)
    compiled(x.view(o_dim, r_dim, s_dim), y.view(o_dim, s_dim), r_blk, n_blks, float(r_dim))


def _dispatch_full_tensor(x: torch.Tensor, y: torch.Tensor, op: str, n: int, cores: int) -> None:
    if not _is_aligned32(x, y):
        _run_ors_simt(x, y, op, (1, n, 1), 1)
        return
    in_name = _DTYPE_NAMES.get(x.dtype, '')
    out_name = _DTYPE_NAMES.get(y.dtype, '')
    if cores >= 2 and n >= 4096:
        compiled = get_full_tensor_multicore_kernel(op, in_name, out_name, cores)
        scratch = torch.empty((cores, 64), dtype=torch.float32, device=x.device)
        _log_kernel_source(compiled)
        compiled(x.view(n), scratch, y.view(1), float(n))
        return
    tile_n = 8192 if in_name == 'float32' else 16384
    n_tiles = max(1, (n + tile_n - 1) // tile_n)
    super_k = max(1, math.isqrt(n_tiles)) if n_tiles > 64 else (n_tiles + 1)
    compiled = get_full_tensor_1core_kernel(op, in_name, out_name)
    _log_kernel_source(compiled)
    compiled(x.view(n), y.view(1), super_k, float(n))


def _last_dim_vcg_eligible(in_name: str, m: int, r: int) -> bool:
    if m < 64:
        return False
    if in_name == 'float32':
        return (r & 63) == 0 and r <= 512
    return (r & 127) == 0 and r <= 1024


def _dispatch_last_dim_long(x: torch.Tensor, y: torch.Tensor, op: str, mr_dims: tuple[int, int], cores: int) -> None:
    m, r = mr_dims
    in_name = _DTYPE_NAMES.get(x.dtype, '')
    out_name = _DTYPE_NAMES.get(y.dtype, '')
    pow2_mean = op == 'mean' and _is_pow2(r)
    scale_val = (1.0 / r) if pow2_mean else float(r)
    tile_elems = 16384 if in_name == 'float32' else 32768
    num_tiles = (r + tile_elems - 1) // tile_elems
    rem_m = m % cores
    use_split = cores >= 2 and rem_m > 0 and r >= 16384
    split_groups = (cores // rem_m) if use_split else 0
    x_arg = x.view(m, r)
    y_arg = y.view(m)
    if split_groups >= 2:
        chunk_r = (((r + 127) // 128 + split_groups - 1) // split_groups) * 128
        compiled = get_last_dim_longrow_split_kernel(op, in_name, out_name, cores, pow2_mean, split_groups)
        scratch = torch.empty((cores * 64,), dtype=torch.float32, device=x.device)
        _log_kernel_source(compiled)
        compiled(x_arg, scratch, y_arg, num_tiles, scale_val, chunk_r)
        return
    compiled = get_last_dim_longrow_nosplit_kernel(op, in_name, out_name, cores, pow2_mean)
    _log_kernel_source(compiled)
    compiled(x_arg, y_arg, num_tiles, scale_val)


def _dispatch_last_dim_simd(x: torch.Tensor, y: torch.Tensor, op: str, mr_dims: tuple[int, int], cores: int) -> None:
    m, r = mr_dims
    in_name = _DTYPE_NAMES.get(x.dtype, '')
    out_name = _DTYPE_NAMES.get(y.dtype, '')
    pow2_mean = op == 'mean' and _is_pow2(r)
    scale_val = (1.0 / r) if pow2_mean else float(r)
    tile_elems = 16384 if in_name == 'float32' else 32768
    if _last_dim_vcg_eligible(in_name, m, r):
        bm = max(8, min(256, ((tile_elems // r) // 8) * 8))
        compiled = get_last_dim_vcg_shortrow_kernel(op, in_name, out_name, cores, pow2_mean)
        _log_kernel_source(compiled)
        compiled(x.view(m, r), y.view(m), bm, scale_val)
        return
    max_multirow_r = 4096 if in_name == 'float32' else 8192
    if r <= max_multirow_r:
        bm = max(1, min(256, tile_elems // r))
        compiled = get_last_dim_multirow_kernel(op, in_name, out_name, cores, pow2_mean)
        _log_kernel_source(compiled)
        compiled(x.view(m, r), y.view(m), bm, scale_val)
        return
    _dispatch_last_dim_long(x, y, op, mr_dims, cores)


def _dispatch_last_dim(x: torch.Tensor, y: torch.Tensor, op: str, mr_dims: tuple[int, int], cores: int) -> None:
    m, r = mr_dims
    in_name = _DTYPE_NAMES.get(x.dtype, '')
    out_name = _DTYPE_NAMES.get(y.dtype, '')
    aligned = _is_aligned32(x, y)
    tiny_fp32 = aligned and in_name == 'float32' and out_name == 'float32'
    if tiny_fp32 and m * r <= 1024 and m <= 256:
        compiled = get_tiny_last_dim_scalar_kernel(op, in_name, out_name)
        _log_kernel_source(compiled)
        compiled(x.view(m, r), y.view(m), float(r))
        return
    is_b16_r8 = aligned and in_name != 'float32' and r == 8
    if is_b16_r8 and m >= 64:
        compiled = get_last_dim_pack_r8_kernel(op, in_name, out_name, cores)
        _log_kernel_source(compiled)
        compiled(x.view(m, 8), y.view(m))
        return
    in_bytes = _DTYPE_BYTES.get(in_name, 0)
    if aligned and ((r * in_bytes) & 31) == 0:
        _dispatch_last_dim_simd(x, y, op, mr_dims, cores)
        return
    _run_ors_simt(x, y, op, (m, r, 1), cores)


def _dispatch_strided_splitr(x: torch.Tensor, y: torch.Tensor, op: str, rs_dims: tuple[int, int], cores: int) -> None:
    r, s = rs_dims
    in_name = _DTYPE_NAMES.get(x.dtype, '')
    out_name = _DTYPE_NAMES.get(y.dtype, '')
    splitr_tile = 16384 if in_name == 'float32' else 32768
    n_vec64 = (s + 63) // 64
    max_r_blk = 128 if in_name == 'float32' else 64
    r_blk = max(1, min(r, max_r_blk, splitr_tile // s))
    r_per = (r + cores - 1) // cores
    n_batches = max(1, (r_per + r_blk - 1) // r_blk)
    super_k = max(1, math.isqrt(n_batches)) if n_batches > 32 else (n_batches + 1)
    pow2_mean = op == 'mean' and _is_pow2(r)
    scale_val = (1.0 / r) if pow2_mean else float(r)
    compiled = get_strided_splitr_kernel(op, in_name, out_name, cores, pow2_mean)
    scratch = torch.empty((n_vec64, cores, 64), dtype=torch.float32, device=x.device)
    _log_kernel_source(compiled)
    compiled(x.view(r, s), scratch, y.view(s), r_blk, n_batches, super_k, scale_val)


def _dispatch_strided_fullslice(x_arg: torch.Tensor, y_arg: torch.Tensor, op: str, r: int, cores: int) -> None:
    in_name = _DTYPE_NAMES.get(x_arg.dtype, '')
    out_name = _DTYPE_NAMES.get(y_arg.dtype, '')
    pow2_mean = op == 'mean' and _is_pow2(r)
    scale_val = (1.0 / r) if pow2_mean else float(r)
    compiled = get_strided_fullslice_kernel(op, in_name, out_name, cores, pow2_mean)
    _log_kernel_source(compiled)
    compiled(x_arg, y_arg, scale_val)


def _dispatch_strided_rowbatch(
    x_arg: torch.Tensor, y_arg: torch.Tensor, op: str, rs: tuple[int, int], cores: int
) -> None:
    r, s = rs
    in_name = _DTYPE_NAMES.get(x_arg.dtype, '')
    out_name = _DTYPE_NAMES.get(y_arg.dtype, '')
    batch_tile = 8192 if in_name == 'float32' else 16384
    r_blk = max(1, min(r, 32, batch_tile // s))
    n_batches = max(1, (r + r_blk - 1) // r_blk)
    super_k = max(1, math.isqrt(n_batches)) if n_batches > 16 else (n_batches + 1)
    compiled = get_strided_rowbatch_kernel(op, in_name, out_name, cores)
    _log_kernel_source(compiled)
    compiled(x_arg, y_arg, r_blk, n_batches, super_k, float(r))


def _dispatch_strided(x: torch.Tensor, y: torch.Tensor, op: str, ors_dims: tuple[int, int, int], cores: int) -> None:
    o, r, s = ors_dims
    in_name = _DTYPE_NAMES.get(x.dtype, '')
    out_name = _DTYPE_NAMES.get(y.dtype, '')
    in_bytes = _DTYPE_BYTES.get(in_name, 0)
    out_bytes = _DTYPE_BYTES.get(out_name, 0)
    stride_aligned = ((s * in_bytes) & 31) == 0 and ((s * out_bytes) & 31) == 0
    if not _is_aligned32(x, y) or not stride_aligned:
        _run_ors_simt(x, y, op, ors_dims, cores)
        return
    can_split_r = cores >= 2 and o == 1
    if can_split_r and s <= 2048 and r >= 256:
        _dispatch_strided_splitr(x, y, op, (r, s), cores)
        return
    x_arg = x.view(o, r, s)
    y_arg = y.view(o, s)
    full_tile = 12288 if in_name == 'float32' else 24576
    max_full_s = 6144 if out_name == 'float32' else 8192
    if r <= 32 and r * s <= full_tile and s <= max_full_s:
        _dispatch_strided_fullslice(x_arg, y_arg, op, r, cores)
        return
    if s <= 2048:
        _dispatch_strided_rowbatch(x_arg, y_arg, op, (r, s), cores)
        return
    super_k = max(1, math.isqrt(r)) if r > 32 else (r + 1)
    compiled = get_strided_aligned_kernel(op, in_name, out_name, cores)
    _log_kernel_source(compiled)
    compiled(x_arg, y_arg, super_k, float(r))


def _dispatch_multiaxis(
    x: torch.Tensor,
    y: torch.Tensor,
    op: str,
    norm_dims: tuple[int, ...],
    cores: int,
) -> None:
    dim_set = set(norm_dims)
    kept_dims = tuple(axis for axis in range(x.ndim) if axis not in dim_set)
    x_perm = x.permute(kept_dims + norm_dims).contiguous()
    out_numel = y.numel()
    reduce_count = x.numel() // out_numel
    _dispatch_last_dim(x_perm, y, op, (out_numel, reduce_count), cores)


def _dispatch_segments(
    x: torch.Tensor,
    y: torch.Tensor,
    op: str,
    norm_dims: tuple[int, ...],
    cores: int,
) -> None:
    dim_set = set(norm_dims)
    segs = _fold_segments(tuple(int(size) for size in x.shape), dim_set)
    if len(segs) == 1 and segs[0][0]:
        _dispatch_full_tensor(x, y, op, segs[0][1], cores)
        return
    if len(segs) == 2 and not segs[0][0] and segs[1][0]:
        _dispatch_last_dim(x, y, op, (segs[0][1], segs[1][1]), cores)
        return
    if len(segs) == 2 and segs[0][0] and not segs[1][0]:
        _dispatch_strided(x, y, op, (1, segs[0][1], segs[1][1]), cores)
        return
    is_mid_strided = len(segs) == 3 and not segs[0][0]
    if is_mid_strided and segs[1][0] and not segs[2][0]:
        _dispatch_strided(x, y, op, (segs[0][1], segs[1][1], segs[2][1]), cores)
        return
    _dispatch_multiaxis(x, y, op, norm_dims, cores)


def _launch_reduce(
    x_raw: torch.Tensor,
    y: torch.Tensor,
    op: str,
    norm_dims: tuple[int, ...],
    reduce_count: int,
    cores: int,
) -> None:
    if op == 'mean' and not _is_exact_fp32_int(reduce_count):
        y_sum = torch.empty(y.shape, dtype=torch.float32, device=x_raw.device)
        _dispatch_segments(x_raw, y_sum, 'sum', norm_dims, cores)
        i_hi, i_mid = _exact_inv_split(reduce_count)
        out_name = _DTYPE_NAMES.get(y.dtype, '')
        scale_k = get_scale_exact_r_kernel(out_name)
        _log_kernel_source(scale_k)
        scale_k(y_sum.view(-1), y.view(-1), i_hi, i_mid)
        return
    _dispatch_segments(x_raw, y, op, norm_dims, cores)


def _validate_npu_format(tensor: torch.Tensor) -> None:
    npu_ops = getattr(torch.ops, 'npu', None)
    get_fmt = getattr(npu_ops, 'get_npu_format', None)
    if get_fmt is None:
        import torch_npu

        get_fmt = torch_npu.get_npu_format
    raw_fmt = get_fmt(tensor)
    if isinstance(raw_fmt, bool) or not isinstance(raw_fmt, int) or int(raw_fmt) not in _PLAIN_NPU_FORMATS:
        msg = f'x uses unsupported NPU physical format ({raw_fmt}); '
        raise ValueError(msg + 'convert to ND via torch_npu.npu_format_cast(x, 2) first')


def _reduce_impl(
    x: torch.Tensor,
    op: str,
    dim: Sequence[int] | None,
    keepdim: bool,
    dtype: torch.dtype | None,
) -> torch.Tensor:
    norm_dims, out_dtype, out_shape, reduce_count = _validate_inputs(x, op, dim, keepdim, dtype)
    require_ascend()
    x_raw = x.as_subclass(torch.Tensor) if x.__class__ is not torch.Tensor else x
    _validate_npu_format(x_raw)
    device = x.device
    y = torch.empty(out_shape, dtype=out_dtype, device=device)
    if y.numel() == 0:
        return y
    if reduce_count == 0:
        if op == 'sum':
            y.zero_()
        else:
            y.fill_(float('nan'))
        return y
    if x_raw.ndim == 0 or reduce_count == 1:
        src = x_raw.reshape(out_shape)
        if op != 'max' and x_raw.dtype != out_dtype:
            y.copy_(src.add(0.0))
        else:
            y.copy_(src)
            if op != 'max':
                y.add_(0.0)
        return y
    cores = _device_vector_cores(device.index)
    if device.index != torch.npu.current_device():
        with torch.npu.device(device):
            _launch_reduce(x_raw, y, op, norm_dims, reduce_count, cores)
        return y
    _launch_reduce(x_raw, y, op, norm_dims, reduce_count, cores)
    return y


def _reduce_fake_output(
    x: torch.Tensor,
    op: str,
    dim: Sequence[int] | None,
    keepdim: bool,
    dtype: torch.dtype | None,
) -> torch.Tensor:
    norm_dims, out_dtype, out_shape = _validate_meta(x, op, dim, keepdim, dtype)
    if op == 'max':
        has_zero_red = any(not isinstance(x.shape[a], torch.SymInt) and x.shape[a] == 0 for a in norm_dims)
        static_out = not any(isinstance(size, torch.SymInt) for size in out_shape)
        if has_zero_red and static_out and (math.prod(out_shape) if out_shape else 1) > 0:
            raise ValueError('reduce_max cannot reduce over an empty dimension')
    return torch.empty(out_shape, dtype=out_dtype, device=x.device)


def _reduce_sum_impl(
    x: torch.Tensor,
    dim: Sequence[int] | None = None,
    keepdim: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return _reduce_impl(x, 'sum', dim, keepdim, dtype)


def _reduce_max_impl(
    x: torch.Tensor,
    dim: Sequence[int] | None = None,
    keepdim: bool = False,
) -> torch.Tensor:
    return _reduce_impl(x, 'max', dim, keepdim, None)


def _reduce_mean_impl(
    x: torch.Tensor,
    dim: Sequence[int] | None = None,
    keepdim: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return _reduce_impl(x, 'mean', dim, keepdim, dtype)


@torch.library.custom_op('cann_ops_tilelang::reduce_sum', mutates_args=())
def reduce_sum(
    x: torch.Tensor,
    dim: Sequence[int] | None = None,
    keepdim: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return _reduce_sum_impl(x, dim, keepdim, dtype)


@reduce_sum.register_fake
def _reduce_sum_fake(
    x: torch.Tensor, dim: Sequence[int] | None = None, keepdim: bool = False, dtype: torch.dtype | None = None
) -> torch.Tensor:
    return _reduce_fake_output(x, 'sum', dim, keepdim, dtype)


@torch.library.custom_op('cann_ops_tilelang::reduce_max', mutates_args=())
def reduce_max(
    x: torch.Tensor,
    dim: Sequence[int] | None = None,
    keepdim: bool = False,
) -> torch.Tensor:
    return _reduce_max_impl(x, dim, keepdim)


@reduce_max.register_fake
def _reduce_max_fake(x: torch.Tensor, dim: Sequence[int] | None = None, keepdim: bool = False) -> torch.Tensor:
    return _reduce_fake_output(x, 'max', dim, keepdim, None)


@torch.library.custom_op('cann_ops_tilelang::reduce_mean', mutates_args=())
def reduce_mean(
    x: torch.Tensor,
    dim: Sequence[int] | None = None,
    keepdim: bool = False,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    return _reduce_mean_impl(x, dim, keepdim, dtype)


@reduce_mean.register_fake
def _reduce_mean_fake(
    x: torch.Tensor, dim: Sequence[int] | None = None, keepdim: bool = False, dtype: torch.dtype | None = None
) -> torch.Tensor:
    return _reduce_fake_output(x, 'mean', dim, keepdim, dtype)
