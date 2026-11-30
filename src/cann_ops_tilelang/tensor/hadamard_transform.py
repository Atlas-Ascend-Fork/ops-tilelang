# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

from __future__ import annotations

import logging
import math
import numbers
import struct
from functools import cache, lru_cache
from threading import Lock

import torch

from cann_ops_tilelang.config import (
    get_num_ai_cores,
    get_num_vector_cores,
    require_ascend,
    should_print_kernel_source,
)

from .hadamard_transform_kernel import (
    CUBE_MIN_BLOCKS_PER_CORE,
    CUBE_TILE_ROWS,
    get_hadamard_cube128_kernel,
    get_hadamard_generic_kernel,
    get_hadamard_simd128_paired_kernel,
    get_hadamard_simd128_shuffle_kernel,
)

_SIMD_TILE_ROWS = 16
_DTYPE_NAMES = {
    torch.float16: 'float16',
    torch.bfloat16: 'bfloat16',
    torch.float32: 'float32',
}

_CUBE_SIGNS: dict[int, tuple[torch.Tensor, torch.npu.Event | None, torch.npu.Stream | None]] = {}
_CUBE_SIGNS_LOCK = Lock()
_LOGGER = logging.getLogger(__name__)


def _log_kernel_source(compiled) -> None:
    if should_print_kernel_source():
        _LOGGER.info('%s', compiled.get_kernel_source())


def _scale_to_fp32(scale: float) -> float:
    try:
        value = struct.unpack('f', struct.pack('f', float(scale)))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError('scale must be finite in float32') from exc
    if not math.isfinite(value):
        raise ValueError('scale must be finite in float32')
    return value


@lru_cache(maxsize=32)
def _cached_float_scale(scale: float) -> float:
    return _scale_to_fp32(scale)


def _validated_scale(scale: float) -> float:
    if isinstance(scale, float):
        if scale == 0.0:
            return float(scale)
        return _cached_float_scale(scale)
    if isinstance(scale, bool) or not isinstance(scale, numbers.Real):
        raise TypeError('scale must be a real scalar')
    return _scale_to_fp32(scale)


def _validate_inputs(x: torch.Tensor, scale: float) -> tuple[str, float]:
    if not isinstance(x, torch.Tensor):
        raise TypeError('x must be a tensor')
    if x.ndim < 1:
        raise ValueError('x must have at least one dimension')
    dtype = _DTYPE_NAMES.get(x.dtype)
    if dtype is None:
        raise TypeError('x must be float16, bfloat16 or float32')
    dim = x.shape[-1]
    if dim < 1 or dim > 32768 or dim & (dim - 1):
        raise ValueError('last dimension must be a power of two in [1, 32768]')
    if not x.is_contiguous():
        raise ValueError('x must be contiguous')
    value = _validated_scale(scale)
    if x.device.type != 'npu':
        raise ValueError('x must be on an NPU')
    return dtype, value


def _device_vector_cores(device_index: int) -> int:
    if device_index == torch.npu.current_device():
        return get_num_vector_cores()
    return get_num_vector_cores(device_index)


def _device_cube_cores(device_index: int) -> int:
    if device_index == torch.npu.current_device():
        return get_num_ai_cores()
    return get_num_ai_cores(device_index)


def _uses_native_rank(x: torch.Tensor, shape: torch.Size) -> bool:
    if x.__class__ is not torch.Tensor:
        return False
    rank = len(shape)
    if rank not in (3, 4):
        return False
    width = shape[-1]
    if rank == 3:
        expected = (shape[1] * width, width, 1)
    else:
        row_stride = shape[2] * width
        expected = (shape[1] * row_stride, row_stride, width, 1)
    return x.stride() == expected


@cache
def _cpu_sign_matrix() -> torch.Tensor:
    rows = [struct.pack('=H', 0x3F80)]
    flip_sign = bytes.maketrans(b'\x3f\xbf', b'\xbf\x3f')
    for _ in range(7):
        rows = [row + row for row in rows] + [row + row.translate(flip_sign) for row in rows]
    storage = bytearray().join(rows)
    return torch.frombuffer(storage, dtype=torch.bfloat16).view(128, 128)


def _upload_sign_matrix(device: torch.device):
    stream = torch.npu.current_stream(device)
    signs = _cpu_sign_matrix().to(device, non_blocking=True)
    event = torch.npu.Event()
    event.record(stream)
    return signs, event, stream


def _cube_sign_matrix(device: torch.device) -> torch.Tensor:
    index = device.index
    entry = _CUBE_SIGNS.get(index)
    if entry is None:
        with _CUBE_SIGNS_LOCK:
            entry = _CUBE_SIGNS.get(index)
            if entry is None:
                entry = _upload_sign_matrix(device)
                _CUBE_SIGNS[index] = entry
    signs, ready, upload_stream = entry
    if ready is not None:
        if ready.query():
            _CUBE_SIGNS[index] = (signs, None, None)
        else:
            stream = torch.npu.current_stream(device)
            if stream != upload_stream:
                stream.wait_event(ready)
    return signs


def _can_use_cube(rows: int, large_rows: int, rank: int, elements: int, value: float) -> bool:
    if rank != 4 or rows < 2 * large_rows:
        return False
    if rows % CUBE_TILE_ROWS != 0 or elements >= 2**31:
        return False
    return 0 < abs(value) <= 1


def _run_cube(
    x: torch.Tensor,
    y: torch.Tensor,
    value: float,
    cores: int,
) -> bool:
    device = x.device
    index = device.index
    if x.data_ptr() % 32 or y.data_ptr() % 32 or torch.npu.current_device() != index:
        return False
    if torch.npu.is_current_stream_capturing():
        return False
    compiled = get_hadamard_cube128_kernel(cores)
    signs = _cube_sign_matrix(device)
    _log_kernel_source(compiled)
    compiled(x, signs, y, value)
    return True


def _select_bf16_simd_kernel(rows: int, cores: int, rank: int, vector_cores: int):
    large_rows = 64 * cores * _SIMD_TILE_ROWS
    if rows >= large_rows:
        return get_hadamard_simd128_paired_kernel('bfloat16', cores, 4 * _SIMD_TILE_ROWS, rank)
    if rows >= 32 * cores * _SIMD_TILE_ROWS:
        return get_hadamard_simd128_paired_kernel('bfloat16', cores, 2 * _SIMD_TILE_ROWS, rank)
    if 4 < rows <= 128:
        small_tile = 4 if rows <= 64 else 8
        small_cores = min(vector_cores, (rows + small_tile - 1) // small_tile)
        return get_hadamard_simd128_paired_kernel('bfloat16', small_cores, small_tile, rank)
    return get_hadamard_simd128_paired_kernel('bfloat16', cores, _SIMD_TILE_ROWS, rank)


def _run_native_simd(
    x: torch.Tensor,
    y: torch.Tensor,
    dtype: str,
    value: float,
    vector_cores: int,
) -> None:
    rank = x.ndim
    rows = x.numel() // 128
    cores = min(vector_cores, (rows + _SIMD_TILE_ROWS - 1) // _SIMD_TILE_ROWS)
    if dtype == 'bfloat16':
        large_rows = 64 * cores * _SIMD_TILE_ROWS
        if _can_use_cube(rows, large_rows, rank, x.numel(), value):
            cube_cores = min(_device_cube_cores(x.device.index), vector_cores // 2)
            min_rows = cube_cores * CUBE_MIN_BLOCKS_PER_CORE * CUBE_TILE_ROWS
            if cube_cores > 0 and rows >= min_rows and _run_cube(x, y, value, cube_cores):
                return
        compiled = _select_bf16_simd_kernel(rows, cores, rank, vector_cores)
    else:
        compiled = get_hadamard_simd128_shuffle_kernel(dtype, cores, _SIMD_TILE_ROWS, rank)
    _log_kernel_source(compiled)
    compiled(x, y, value)


def _hadamard_transform_impl(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    dtype, value = _validate_inputs(x, scale)
    require_ascend()
    y = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    elements = x.numel()
    if elements == 0:
        return y
    if value == 0.0:
        y.zero_()
        return y
    shape = x.shape
    dim = shape[-1]
    rows = elements // dim
    vector_cores = _device_vector_cores(x.device.index)
    if dim == 128 and dtype != 'float32':
        if _uses_native_rank(x, shape):
            _run_native_simd(x, y, dtype, value, vector_cores)
            return y
        cores = min(vector_cores, (rows + _SIMD_TILE_ROWS - 1) // _SIMD_TILE_ROWS)
        compiled = get_hadamard_simd128_shuffle_kernel(dtype, cores, _SIMD_TILE_ROWS, 2)
    else:
        cores = min(vector_cores, rows)
        compiled = get_hadamard_generic_kernel(dtype, dim, cores)
    _log_kernel_source(compiled)
    compiled(x.view(rows, dim), y.view(rows, dim), value)
    return y


@torch.library.custom_op('cann_ops_tilelang::hadamard_transform', mutates_args=())
def hadamard_transform(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return _hadamard_transform_impl(x, scale)


@hadamard_transform.register_fake
def _hadamard_transform_fake(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    _validate_inputs(x, scale)
    return torch.empty(x.shape, dtype=x.dtype, device=x.device)
