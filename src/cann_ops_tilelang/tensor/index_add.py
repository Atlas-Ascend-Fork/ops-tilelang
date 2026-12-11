# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import math

import torch

from cann_ops_tilelang.config import require_ascend

from .impl import indexing_common as ic
from .impl.index_add_fp16 import get_index_add_grouped_fp16_kernel
from .impl.index_add_radix import get_index_add_radix_sort_kernel
from .impl.index_add_sorted import (
    get_index_add_sorted_chunked_fp32_kernel,
    get_index_add_sorted_zero_atomic_lowp_kernel,
)
from .index_add_kernel import (
    DMA_MAX_BLOCK_BYTES,
    DMA_MIN_BYTES,
    get_index_add_atomic_1blk_kernel,
    get_index_add_atomic_mblk_kernel,
    get_index_add_grouped_general_kernel,
)

_SORT_THRESHOLD_FP32 = 4096
_RADIX_MAX_ROWS = 65536
_RADIX_MAX_M = 262144
_FP32_OVF_LIMIT = 3.4028235677973366e38
_INT_BOUNDS = {
    torch.int32: (-(1 << 31), (1 << 31) - 1),
    torch.int64: (-(1 << 63), (1 << 63) - 1),
}


def _validate_alpha(alpha: torch.types.Number, data_dtype: torch.dtype) -> float | int:
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)):
        raise TypeError('alpha must be an int or float')
    bounds = _INT_BOUNDS.get(data_dtype)
    if bounds is not None:
        if isinstance(alpha, float):
            if not math.isfinite(alpha) or not alpha.is_integer():
                raise ValueError(f'integer index_add requires integer alpha, got {alpha}')
            val = int(alpha)
        else:
            val = int(alpha)
        lo, hi = bounds
        if val < lo or val > hi:
            raise ValueError(f'alpha={val} out of range [{lo}, {hi}] for {data_dtype}')
        return val
    val = float(alpha)
    if math.isfinite(val) and abs(val) >= _FP32_OVF_LIMIT:
        raise ValueError(f'alpha={alpha} overflows float32 for {data_dtype}')
    return val


def _validate_index_add_shapes(
    self_tensor: torch.Tensor,
    source: torch.Tensor,
    axis: int,
    m: int,
) -> tuple[int, int, int]:
    if self_tensor.ndim == 0:
        if m != 1:
            raise ValueError(f'0D input requires index with 1 element, got {m}')
        return 1, 1, 1
    for i in range(self_tensor.ndim):
        if i == axis:
            if source.shape[i] != m:
                raise ValueError(f'source.shape[{axis}] ({source.shape[i]}) must match index length ({m})')
        elif source.shape[i] != self_tensor.shape[i]:
            raise ValueError(
                f'source.shape[{i}] ({source.shape[i]}) must match self.shape[{i}] ({self_tensor.shape[i]})'
            )
    return ic.compute_3d_dims(self_tensor.shape, axis)


def _validate_index_add(
    self_tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    source: torch.Tensor,
    alpha: torch.types.Number,
    inplace: bool,
    deterministic: bool,
) -> tuple[int, int, int, str, float | int]:
    ic.validate_npu_tensor(self_tensor, 'self_tensor', contiguous=True)
    ic.validate_npu_tensor(index, 'index', contiguous=True)
    ic.validate_npu_tensor(source, 'source', contiguous=True)
    ic.validate_same_device((self_tensor, index, source))
    if not isinstance(deterministic, bool):
        raise TypeError('deterministic must be a bool')
    if self_tensor.dtype not in ic.ACCUM_DTYPE_NAMES:
        raise TypeError(f'unsupported data dtype for index_add: {self_tensor.dtype}')
    if source.dtype != self_tensor.dtype:
        raise TypeError(f'source.dtype ({source.dtype}) must match self_tensor.dtype ({self_tensor.dtype})')
    index_dtype = ic.validate_index_dtype(index)
    alpha_cast = _validate_alpha(alpha, self_tensor.dtype)
    if self_tensor.ndim > 8:
        raise ValueError(f'index_add supports 0D..8D tensors, got ndim={self_tensor.ndim}')
    if source.ndim != self_tensor.ndim:
        raise ValueError(f'source and self_tensor must have the same rank: {source.ndim} vs {self_tensor.ndim}')
    if index.ndim > 1:
        raise ValueError(f'index must be 0D or 1D, got ndim={index.ndim}')
    axis = ic.normalize_dim(dim, self_tensor.ndim)
    m = int(index.numel())
    outer, axis_len, inner_elems = _validate_index_add_shapes(self_tensor, source, axis, m)
    if self_tensor.ndim > 0 and axis_len == 0 and m > 0:
        raise IndexError(f'index out of range for empty target axis dim={axis}')
    if inplace:
        ic.validate_storage_non_overlapping(self_tensor, (source, index))
    return outer, axis_len, inner_elems, index_dtype, alpha_cast


def _fast_sort_indices(
    index_1d: torch.Tensor,
    num_rows: int,
    index_dtype: str,
    cores: int,
    deterministic: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    m = int(index_1d.shape[0])
    radix_shapes_ok = num_rows <= _RADIX_MAX_ROWS and m <= _RADIX_MAX_M and (cores & 7) == 0
    if not ic.is_pto_target() and radix_shapes_ok:
        if num_rows <= 4096:
            radix, bits, n_sub = 64, 6, 64
        elif num_rows <= 16384:
            radix, bits, n_sub = 128, 7, 32
        else:
            radix, bits, n_sub = 256, 8, 32
        dev = index_1d.device
        hist = torch.empty((cores, radix), dtype=torch.int32, device=dev)
        tmp_dst = torch.empty((m,), dtype=index_1d.dtype, device=dev)
        tmp_perm = torch.empty((m,), dtype=torch.int64, device=dev)
        sorted_dst = torch.empty((m,), dtype=index_1d.dtype, device=dev)
        perm = torch.empty((m,), dtype=torch.int64, device=dev)
        kernel = get_index_add_radix_sort_kernel(radix, bits, index_dtype, cores, n_sub)
        ic.log_kernel_source(kernel)
        kernel(index_1d, hist, tmp_dst, tmp_perm, sorted_dst, perm)
        return sorted_dst, perm
    return torch.sort(index_1d, stable=deterministic)


def _is_aligned_2d(
    target: torch.Tensor,
    source: torch.Tensor,
    outer: int,
    inner_bytes: int,
    is_unit_alpha: bool,
) -> bool:
    if not is_unit_alpha or outer != 1 or target.ndim != 2:
        return False
    if inner_bytes < DMA_MIN_BYTES or (inner_bytes & 31) != 0:
        return False
    return ic.is_32b_aligned(target) and ic.is_32b_aligned(source)


def _try_launch_fast_2d(
    target: torch.Tensor,
    source: torch.Tensor,
    index_1d: torch.Tensor,
    axis_len: int,
    inner_elems: int,
    index_dtype: str,
    deterministic: bool,
    cores: int,
) -> bool:
    data_dtype = ic.ACCUM_DTYPE_NAMES.get(target.dtype)
    inner_bytes = inner_elems * target.element_size()
    m = int(index_1d.shape[0])
    aligned64 = (inner_elems & 63) == 0
    in_i32 = inner_elems < ic.INT32_LIMIT - 8192 and m < (ic.INT32_LIMIT >> 3) - 256
    allow_sorted = (not ic.is_pto_target()) and aligned64 and in_i32

    if allow_sorted and target.dtype == torch.bfloat16:
        sorted_dst, perm = _fast_sort_indices(index_1d, axis_len, index_dtype, cores, deterministic)
        kernel = get_index_add_sorted_zero_atomic_lowp_kernel(inner_elems, data_dtype, index_dtype, cores)
        ic.log_kernel_source(kernel)
        kernel(source, sorted_dst, perm, target)
        return True
    fp32_sort = (not deterministic) and target.dtype == torch.float32 and m > _SORT_THRESHOLD_FP32
    if allow_sorted and fp32_sort:
        sorted_dst, perm = _fast_sort_indices(index_1d, axis_len, index_dtype, cores, False)
        kernel = get_index_add_sorted_chunked_fp32_kernel(inner_elems, index_dtype, cores)
        ic.log_kernel_source(kernel)
        kernel(source, sorted_dst, perm, target)
        return True
    atomic_dtype = target.dtype in (torch.float32, torch.int32)
    can_prefetch = inner_bytes > DMA_MAX_BLOCK_BYTES or ic.is_32b_aligned(index_1d)
    if not deterministic and atomic_dtype and can_prefetch:
        block_cols = min(inner_elems, DMA_MAX_BLOCK_BYTES // 4)
        if inner_elems <= block_cols:
            kernel = get_index_add_atomic_1blk_kernel(inner_elems, data_dtype, index_dtype, cores)
        else:
            kernel = get_index_add_atomic_mblk_kernel(inner_elems, block_cols, data_dtype, index_dtype, cores)
        ic.log_kernel_source(kernel)
        kernel(source, index_1d, target)
        return True
    return False


def _launch_grouped_index_add(
    target: torch.Tensor,
    source: torch.Tensor,
    index_1d: torch.Tensor,
    dims: tuple[int, int, int],
    alpha_cast: float | int,
    cores: int,
) -> None:
    outer, axis_len, inner_elems = dims
    m = int(index_1d.shape[0])
    sorted_idx, perm = torch.sort(index_1d.to(torch.int64), stable=True)
    src_3d = source.reshape(outer, m, inner_elems)
    dst_3d = target.reshape(outer, axis_len, inner_elems)
    if target.dtype == torch.float16:
        kernel = get_index_add_grouped_fp16_kernel(cores)
        ic.log_kernel_source(kernel)
        kernel(src_3d, sorted_idx, perm, dst_3d, alpha_cast)
        return
    data_dtype = ic.ACCUM_DTYPE_NAMES.get(target.dtype)
    acc_dtype = 'float32' if target.dtype in ic.FLOAT_ACCUM_DTYPES else data_dtype
    kernel = get_index_add_grouped_general_kernel(data_dtype, acc_dtype, cores)
    ic.log_kernel_source(kernel)
    kernel(src_3d, sorted_idx, perm, dst_3d, alpha_cast)


def _index_add_impl(
    self_tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    source: torch.Tensor,
    alpha: torch.types.Number,
    inplace: bool,
    deterministic: bool,
) -> torch.Tensor:
    outer, axis_len, inner_elems, index_dtype, alpha_cast = _validate_index_add(
        self_tensor, dim, index, source, alpha, inplace, deterministic
    )
    require_ascend()
    ic.validate_npu_formats((('self_tensor', self_tensor), ('index', index), ('source', source)))
    if inplace:
        ic.validate_runtime_non_overlapping(self_tensor, (source, index), skip_same_storage=True)
    cores = ic.device_vector_cores(self_tensor.device)
    with torch.npu.device(self_tensor.device):
        target = self_tensor if inplace else self_tensor.clone(memory_format=torch.contiguous_format)
        m = int(index.numel())
        if m == 0 or target.numel() == 0:
            return target

        index_1d = index.reshape(m) if index.ndim != 1 else index
        inner_bytes = inner_elems * target.element_size()
        is_unit_alpha = alpha_cast == 1 if target.dtype in ic.INT_ACCUM_DTYPES else alpha_cast == 1.0

        is_axis0 = dim in (0, -2)
        aligned_2d = is_axis0 and _is_aligned_2d(target, source, outer, inner_bytes, is_unit_alpha)
        if aligned_2d and _try_launch_fast_2d(
            target, source, index_1d, axis_len, inner_elems, index_dtype, deterministic, cores
        ):
            return target

        _launch_grouped_index_add(target, source, index_1d, (outer, axis_len, inner_elems), alpha_cast, cores)
        return target


@torch.library.custom_op('cann_ops_tilelang::index_add', mutates_args=())
def index_add(
    self_tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    source: torch.Tensor,
    alpha: torch.types.Number = 1.0,
    deterministic: bool = False,
) -> torch.Tensor:
    return _index_add_impl(self_tensor, dim, index, source, alpha, False, deterministic)


@index_add.register_fake
def _index_add_fake(self_tensor, dim, index, source, alpha=1.0, deterministic=False):
    _validate_index_add(self_tensor, dim, index, source, alpha, False, deterministic)
    return torch.empty_like(self_tensor, memory_format=torch.contiguous_format)


@torch.library.custom_op('cann_ops_tilelang::index_add_inplace', mutates_args=('self_tensor',))
def index_add_inplace(
    self_tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    source: torch.Tensor,
    alpha: torch.types.Number = 1.0,
    deterministic: bool = False,
) -> None:
    _index_add_impl(self_tensor, dim, index, source, alpha, True, deterministic)


@index_add_inplace.register_fake
def _index_add_inplace_fake(self_tensor, dim, index, source, alpha=1.0, deterministic=False):
    _validate_index_add(self_tensor, dim, index, source, alpha, True, deterministic)
