# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import torch

from cann_ops_tilelang.config import require_ascend

from .impl import indexing_common as ic
from .index_select_kernel import (
    DMA_MAX_BLOCK_BYTES,
    DMA_MIN_BYTES,
    NARROW_MAX_BYTES,
    get_index_select_dma_batched_kernel,
    get_index_select_dma_wide_kernel,
    get_index_select_narrow_native_kernel,
    get_index_select_simt_general_kernel,
)


def _validate_index_select(
    x: torch.Tensor,
    dim: int,
    index: torch.Tensor,
) -> tuple[tuple[int, ...], int, tuple[int, int, int], str]:
    ic.validate_npu_tensor(x, 'x', contiguous=True)
    ic.validate_npu_tensor(index, 'index', contiguous=True)
    ic.validate_same_device((x, index))
    if x.dtype not in ic.INDEX_SELECT_DTYPES:
        raise TypeError(f'unsupported data dtype for index_select: {x.dtype}')
    index_dtype = ic.validate_index_dtype(index)
    if x.ndim > 8:
        raise ValueError(f'index_select supports 0D..8D tensors, got ndim={x.ndim}')
    if index.ndim > 1:
        raise ValueError(f'index must be 0D or 1D, got ndim={index.ndim}')
    axis = ic.normalize_dim(dim, x.ndim)
    m = int(index.numel())
    if x.ndim == 0:
        if m != 1:
            raise ValueError(f'0D input requires index with 1 element, got {m}')
        return (), 0, (1, 1, 1), index_dtype
    out_shape = tuple(m if i == axis else int(s) for i, s in enumerate(x.shape))
    outer, axis_len, inner_elems = ic.compute_3d_dims(x.shape, axis)
    if axis_len == 0 and m > 0:
        raise IndexError(f'index out of range for empty target axis dim={axis}')
    return out_shape, axis, (outer, axis_len, inner_elems), index_dtype


def _can_use_dma_row(
    x: torch.Tensor,
    result: torch.Tensor,
    outer: int,
    inner_bytes: int,
) -> bool:
    if outer != 1 or inner_bytes < DMA_MIN_BYTES or (inner_bytes & 31) != 0:
        return False
    return ic.is_32b_aligned(x) and ic.is_32b_aligned(result)


def _can_use_narrow(
    x: torch.Tensor,
    index_1d: torch.Tensor,
    result: torch.Tensor,
    axis: int,
    outer: int,
    inner_bytes: int,
) -> bool:
    if axis != 0 or outer != 1 or x.ndim != 2:
        return False
    if x.dtype not in ic.NATIVE_DTYPE_NAMES or inner_bytes > NARROW_MAX_BYTES:
        return False
    if int(index_1d.shape[0]) * max(inner_bytes, index_1d.element_size(), 2) >= ic.INT32_LIMIT:
        return False
    return ic.is_32b_aligned(result) and ic.is_32b_aligned(index_1d)


def _launch_dma_row(
    x: torch.Tensor,
    index_1d: torch.Tensor,
    result: torch.Tensor,
    axis: int,
    dims: tuple[int, int],
    index_dtype: str,
    cores: int,
) -> None:
    axis_len, inner_elems = dims
    native_dtype = ic.NATIVE_DTYPE_NAMES.get(x.dtype)
    use_native = axis == 0 and x.ndim == 2 and native_dtype is not None
    inner_bytes = inner_elems * x.element_size()
    if use_native and ic.is_32b_aligned(index_1d):
        elem_sz = x.element_size()
        if inner_bytes <= DMA_MAX_BLOCK_BYTES:
            kernel = get_index_select_dma_batched_kernel(
                inner_elems, elem_sz, native_dtype, index_dtype, cores, index_1d.shape[0] >= 512
            )
        else:
            kernel = get_index_select_dma_wide_kernel(inner_elems, elem_sz, native_dtype, index_dtype, cores)
        ic.log_kernel_source(kernel)
        kernel(x, index_1d, result)
        return
    x_bytes = ic.view_as_int8(x, (axis_len, inner_elems))
    out_bytes = ic.view_as_int8(result, (index_1d.shape[0], inner_elems))
    kernel = get_index_select_dma_wide_kernel(inner_bytes, 1, 'int8', index_dtype, cores)
    ic.log_kernel_source(kernel)
    kernel(x_bytes, index_1d, out_bytes)


def _index_select_impl(x: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
    out_shape, axis, dims, index_dtype = _validate_index_select(x, dim, index)
    outer, axis_len, inner_elems = dims
    require_ascend()
    ic.validate_npu_formats((('x', x), ('index', index)))
    cores = ic.device_vector_cores(x.device)
    with torch.npu.device(x.device):
        result = torch.empty(out_shape, dtype=x.dtype, device=x.device)
        if result.numel() == 0:
            return result
        m = int(index.numel())
        index_1d = index.reshape(m) if index.ndim != 1 else index
        inner_bytes = inner_elems * x.element_size()

        if _can_use_dma_row(x, result, outer, inner_bytes):
            _launch_dma_row(x, index_1d, result, axis, (axis_len, inner_elems), index_dtype, cores)
            return result
        if _can_use_narrow(x, index_1d, result, axis, outer, inner_bytes):
            native_dtype = ic.NATIVE_DTYPE_NAMES.get(x.dtype)
            kernel = get_index_select_narrow_native_kernel(
                inner_elems, x.element_size(), native_dtype, index_dtype, cores
            )
            ic.log_kernel_source(kernel)
            kernel(x, index_1d, result)
            return result
        x_bytes = ic.view_as_int8(x, (outer, axis_len, inner_elems))
        out_bytes = ic.view_as_int8(result, (outer, m, inner_elems))
        kernel = get_index_select_simt_general_kernel(index_dtype, cores)
        ic.log_kernel_source(kernel)
        kernel(x_bytes, index_1d, out_bytes)
        return result


@torch.library.custom_op('cann_ops_tilelang::index_select', mutates_args=())
def index_select(x: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
    return _index_select_impl(x, dim, index)


@index_select.register_fake
def _index_select_fake(x, dim, index):
    out_shape = _validate_index_select(x, dim, index)[0]
    return torch.empty(out_shape, dtype=x.dtype, device=x.device)
