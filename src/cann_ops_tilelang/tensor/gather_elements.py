# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import torch

from cann_ops_tilelang.config import require_ascend

from .gather_elements_kernel import (
    get_gather_elements_2d_coreseq_kernel,
    get_gather_elements_2d_k1_ilp4_kernel,
    get_gather_elements_2d_k1_kernel,
)
from .impl import indexing_common as ic
from .impl.elementwise_3d import get_elementwise_3d_flat_kernel


def _validate_gather_elements(
    x: torch.Tensor,
    dim: int,
    index: torch.Tensor,
) -> tuple[int, str]:
    ic.validate_npu_tensor(x, 'x', contiguous=False)
    ic.validate_npu_tensor(index, 'index', contiguous=False)
    ic.validate_same_device((x, index))
    if x.dtype not in ic.RAW_DTYPE_INFO:
        raise TypeError(f'unsupported data dtype for gather_elements: {x.dtype}')
    index_dtype = ic.validate_index_dtype(index)
    if x.ndim > 8:
        raise ValueError(f'gather_elements supports 0D..8D tensors, got ndim={x.ndim}')
    if x.ndim != index.ndim:
        raise ValueError(f'x and index must have the same rank: {x.ndim} vs {index.ndim}')
    axis = ic.normalize_dim(dim, x.ndim)
    for j in range(x.ndim):
        if j != axis and index.shape[j] > x.shape[j]:
            raise ValueError(f'index.shape[{j}] ({index.shape[j]}) must be <= x.shape[{j}] ({x.shape[j]})')
    if x.ndim > 0 and x.shape[axis] == 0 and index.numel() > 0:
        raise IndexError(f'index out of range for empty target axis dim={axis}')
    return axis, index_dtype


def _tier_cores(total: int, max_cores: int) -> int:
    if total <= 256:
        return 1
    if total <= 1024:
        return min(4, max_cores)
    if total <= 4096:
        return min(16, max_cores)
    return max_cores


def _can_use_fast_2d(x: torch.Tensor, index: torch.Tensor, axis: int) -> bool:
    if x.ndim != 2 or axis != 1 or x.shape[0] != index.shape[0]:
        return False
    if not x.is_contiguous() or not index.is_contiguous():
        return False
    total = int(index.numel())
    if total <= 0 or total >= ic.MAGIC_LIMIT or x.shape[1] >= ic.INT32_LIMIT:
        return False
    return x.dtype in ic.NATIVE_DTYPE_NAMES and x.shape[1] > 0


def _can_use_ub_io(total: int, elem_bytes: int, index: torch.Tensor, output: torch.Tensor) -> bool:
    if total <= 32768 or ((total * elem_bytes) & 31) != 0 or ((total * index.element_size()) & 31) != 0:
        return False
    return ic.is_32b_aligned(index) and ic.is_32b_aligned(output)


def _launch_fast_2d(
    x: torch.Tensor,
    index: torch.Tensor,
    output: torch.Tensor,
    index_dtype: str,
    max_cores: int,
) -> None:
    data_dtype = ic.NATIVE_DTYPE_NAMES.get(x.dtype)
    idx_axis = int(index.shape[1])
    total = int(index.numel())
    cores = _tier_cores(total, max_cores)
    can_ilp4 = data_dtype in ic.PTO_SIMT_LOCAL_DTYPES

    if idx_axis == 1:
        if total > 4096 and can_ilp4:
            kernel = get_gather_elements_2d_k1_ilp4_kernel(data_dtype, index_dtype, cores, 256)
        else:
            kernel = get_gather_elements_2d_k1_kernel(data_dtype, index_dtype, cores, 256)
        ic.log_kernel_source(kernel)
        kernel(x, index, output)
        return

    mul, shift = ic.magic_div(idx_axis)
    idx_1d = index.reshape(total)
    out_1d = output.reshape(total)
    if _can_use_ub_io(total, x.element_size(), index, output):
        kernel = get_gather_elements_2d_coreseq_kernel('ub_io', data_dtype, index_dtype, cores, 512, shift)
    elif total > 32768 and can_ilp4:
        kernel = get_gather_elements_2d_coreseq_kernel('ilp4', data_dtype, index_dtype, cores, 256, shift)
    else:
        threads = 512 if total > 4096 else 256
        kernel = get_gather_elements_2d_coreseq_kernel('plain', data_dtype, index_dtype, cores, threads, shift)
    ic.log_kernel_source(kernel)
    kernel(x, idx_1d, out_1d, mul)


def _gather_elements_impl(x: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
    axis, index_dtype = _validate_gather_elements(x, dim, index)
    require_ascend()
    ic.validate_npu_formats((('x', x), ('index', index)))
    cores = ic.device_vector_cores(x.device)
    with torch.npu.device(x.device):
        output = torch.empty(index.shape, dtype=x.dtype, device=x.device)
        if index.numel() == 0:
            return output
        if x.ndim == 0:
            output.copy_(x)
            return output

        if _can_use_fast_2d(x, index, axis):
            _launch_fast_2d(x, index, output, index_dtype, cores)
            return output

        need_prefix = any(j != axis and index.shape[j] < x.shape[j] for j in range(x.ndim))
        x_work = x
        if need_prefix:
            slices = tuple(slice(None) if j == axis else slice(0, index.shape[j]) for j in range(x.ndim))
            x_work = x[slices]
        if not x_work.is_contiguous():
            x_work = x_work.contiguous()
        idx_work = index if index.is_contiguous() else index.contiguous()

        x_axis = int(x_work.shape[axis])
        idx_axis = int(idx_work.shape[axis])
        inner = ic.compute_inner_elems(idx_work.shape, axis)
        raw_torch_dtype, raw_dtype_str, _ = ic.RAW_DTYPE_INFO.get(x.dtype)
        x_1d = ic.view_raw(x_work, raw_torch_dtype).reshape(-1)
        idx_1d = idx_work.reshape(-1)
        out_1d = ic.view_raw(output, raw_torch_dtype).reshape(-1)

        kernel = get_elementwise_3d_flat_kernel('gather', raw_dtype_str, index_dtype, cores)
        ic.log_kernel_source(kernel)
        kernel(x_1d, idx_1d, out_1d, x_axis, idx_axis, inner)
        return output


@torch.library.custom_op('cann_ops_tilelang::gather_elements', mutates_args=())
def gather_elements(x: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
    return _gather_elements_impl(x, dim, index)


@gather_elements.register_fake
def _gather_elements_fake(x, dim, index):
    _validate_gather_elements(x, dim, index)
    return torch.empty(index.shape, dtype=x.dtype, device=x.device)
