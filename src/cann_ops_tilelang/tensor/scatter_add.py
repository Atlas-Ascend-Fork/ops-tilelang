# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import math

import torch

from .impl import indexing_common as ic
from .impl.elementwise_3d import get_elementwise_3d_flat_kernel
from .impl.index_add_fp16 import get_scatter_add_grouped_fp16_kernel
from .impl.scatter_add_hist import get_scatter_add_2d_ub_hist_kernel
from .scatter_add_kernel import (
    get_scatter_add_2d_coreseq_ilp4_kernel,
    get_scatter_add_2d_row_noatomic_kernel,
    get_scatter_add_det_fiber_3d_kernel,
)

_FAST_DATA_DTYPES = {
    torch.float32: 'float32',
    torch.int32: 'int32',
    torch.int64: 'int64',
}


def _validate_scatter_add(
    self_tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src: torch.Tensor,
    inplace: bool,
    deterministic: bool,
) -> tuple[int, str]:
    if not isinstance(deterministic, bool):
        raise TypeError('deterministic must be a bool')
    return ic.validate_scatter_common(self_tensor, dim, index, src, ic.ACCUM_DTYPE_NAMES, inplace)


def _can_use_ub_hist(
    out_tensor: torch.Tensor,
    index: torch.Tensor,
    src: torch.Tensor,
    deterministic: bool,
    cores: int,
) -> int:
    if deterministic or out_tensor.dtype != torch.float32:
        return 0
    outer, dst_axis = out_tensor.shape
    idx_axis = index.shape[1]
    if outer <= 0 or outer > 18 or dst_axis > 1024:
        return 0
    if idx_axis < 4096 or (idx_axis & 7) != 0:
        return 0
    if not ic.is_32b_aligned(index) or not ic.is_32b_aligned(src):
        return 0
    splits = 3 if outer >= 12 else (4 if outer >= 8 else 6)
    if cores < outer * splits:
        return 0
    return splits


def _try_launch_fast_2d(
    out_tensor: torch.Tensor,
    index: torch.Tensor,
    src: torch.Tensor,
    index_dtype: str,
    deterministic: bool,
    cores: int,
) -> bool:
    data_dtype = _FAST_DATA_DTYPES.get(out_tensor.dtype)
    splits = _can_use_ub_hist(out_tensor, index, src, deterministic, cores)
    if splits > 0:
        max_rows = cores // splits
        kernel = get_scatter_add_2d_ub_hist_kernel(index_dtype, splits, max_rows)
        ic.log_kernel_source(kernel)
        kernel(out_tensor, index, src)
        return True
    if deterministic or data_dtype == 'int64':
        kernel = get_scatter_add_2d_row_noatomic_kernel(data_dtype, index_dtype, cores, 512)
        ic.log_kernel_source(kernel)
        kernel(out_tensor, index, src)
        return True
    total = int(index.numel())
    if total < ic.MAGIC_LIMIT and out_tensor.shape[1] < ic.INT32_LIMIT:
        mul, shift = ic.magic_div(int(index.shape[1]))
        kernel = get_scatter_add_2d_coreseq_ilp4_kernel(data_dtype, index_dtype, cores, 256, shift)
        ic.log_kernel_source(kernel)
        kernel(out_tensor, index.reshape(total), src.reshape(total), mul)
        return True
    return False


def _scatter_add_fp16_exact(
    out_work: torch.Tensor,
    idx_work: torch.Tensor,
    src_work: torch.Tensor,
    dims: tuple[int, int, int, int],
    cores: int,
) -> None:
    outer, dst_axis, idx_axis, inner = dims
    num_fibers = outer * inner
    if inner == 1:
        out_2d = out_work.reshape(num_fibers, dst_axis)
        idx_2d = idx_work.reshape(num_fibers, idx_axis)
        src_2d = src_work.reshape(num_fibers, idx_axis)
    else:
        out_2d = out_work.reshape(outer, dst_axis, inner).permute(0, 2, 1).contiguous().reshape(num_fibers, dst_axis)
        idx_2d = idx_work.reshape(outer, idx_axis, inner).permute(0, 2, 1).contiguous().reshape(num_fibers, idx_axis)
        src_2d = src_work.reshape(outer, idx_axis, inner).permute(0, 2, 1).contiguous().reshape(num_fibers, idx_axis)
    sorted_idx, perm = torch.sort(idx_2d.to(torch.int64), dim=1, stable=True)
    kernel = get_scatter_add_grouped_fp16_kernel(cores)
    ic.log_kernel_source(kernel)
    kernel(out_2d, sorted_idx, perm, src_2d)
    if inner > 1:
        restored = out_2d.reshape(outer, inner, dst_axis).permute(0, 2, 1)
        out_work.copy_(restored.reshape(out_work.shape))


def _launch_general_scatter_add(
    out_work: torch.Tensor,
    idx_work: torch.Tensor,
    src_work: torch.Tensor,
    dims: tuple[int, int, int, int],
    index_dtype: str,
    deterministic: bool,
    cores: int,
) -> None:
    outer, dst_axis, idx_axis, inner = dims
    if out_work.dtype == torch.float16:
        _scatter_add_fp16_exact(out_work, idx_work, src_work, dims, cores)
        return
    is_bf16 = out_work.dtype == torch.bfloat16
    acc_work = out_work.to(torch.float32) if is_bf16 else out_work
    src_exec = src_work.to(torch.float32) if is_bf16 else src_work
    exec_dtype = 'float32' if is_bf16 else ic.ACCUM_DTYPE_NAMES.get(out_work.dtype)
    if deterministic or exec_dtype == 'int64':
        kernel = get_scatter_add_det_fiber_3d_kernel(exec_dtype, index_dtype, cores)
        ic.log_kernel_source(kernel)
        kernel(acc_work.reshape(-1), idx_work.reshape(-1), src_exec.reshape(-1), outer, dst_axis, idx_axis, inner)
    else:
        kernel = get_elementwise_3d_flat_kernel('scatter_add', exec_dtype, index_dtype, cores)
        ic.log_kernel_source(kernel)
        kernel(acc_work.reshape(-1), idx_work.reshape(-1), src_exec.reshape(-1), dst_axis, idx_axis, inner)
    if is_bf16:
        out_work.copy_(acc_work.to(out_work.dtype))


def _scatter_add_impl(
    self_tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src: torch.Tensor,
    inplace: bool,
    deterministic: bool,
) -> torch.Tensor:
    axis, index_dtype = _validate_scatter_add(self_tensor, dim, index, src, inplace, deterministic)
    cores = ic.check_ascend_and_overlap(self_tensor, (index, src), inplace)
    with torch.npu.device(self_tensor.device):
        out_tensor = self_tensor if inplace else self_tensor.clone(memory_format=torch.contiguous_format)
        if index.numel() == 0:
            return out_tensor
        if self_tensor.ndim == 0:
            out_tensor.add_(src)
            return out_tensor

        fast_2d = out_tensor.dtype in _FAST_DATA_DTYPES and ic.is_contiguous_2d_last_dim(out_tensor, index, src, axis)
        if fast_2d and _try_launch_fast_2d(out_tensor, index, src, index_dtype, deterministic, cores):
            return out_tensor

        out_work, idx_work, src_work, writeback = ic.prepare_scatter_views(out_tensor, index, src, axis)
        outer = math.prod(idx_work.shape[:axis]) if axis > 0 else 1
        dst_axis = int(out_work.shape[axis])
        idx_axis = int(idx_work.shape[axis])
        inner = ic.compute_inner_elems(idx_work.shape, axis)
        _launch_general_scatter_add(
            out_work, idx_work, src_work, (outer, dst_axis, idx_axis, inner), index_dtype, deterministic, cores
        )
        if writeback is not None:
            writeback.copy_(out_work)
        return out_tensor


@torch.library.custom_op('cann_ops_tilelang::scatter_add', mutates_args=())
def scatter_add(
    self_tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src: torch.Tensor,
    deterministic: bool = False,
) -> torch.Tensor:
    return _scatter_add_impl(self_tensor, dim, index, src, False, deterministic)


@scatter_add.register_fake
def _scatter_add_fake(self_tensor, dim, index, src, deterministic=False):
    _validate_scatter_add(self_tensor, dim, index, src, False, deterministic)
    return torch.empty_like(self_tensor, memory_format=torch.contiguous_format)


@torch.library.custom_op('cann_ops_tilelang::scatter_add_inplace', mutates_args=('self_tensor',))
def scatter_add_inplace(
    self_tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src: torch.Tensor,
    deterministic: bool = False,
) -> None:
    _scatter_add_impl(self_tensor, dim, index, src, True, deterministic)


@scatter_add_inplace.register_fake
def _scatter_add_inplace_fake(self_tensor, dim, index, src, deterministic=False):
    _validate_scatter_add(self_tensor, dim, index, src, True, deterministic)
