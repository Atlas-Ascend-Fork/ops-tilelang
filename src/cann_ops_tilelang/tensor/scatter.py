# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import torch

from .impl import indexing_common as ic
from .impl.elementwise_3d import get_elementwise_3d_flat_kernel
from .impl.scatter_ub import get_scatter_2d_ub_kernel
from .scatter_kernel import get_scatter_2d_row_simt_kernel

_PINGPONG_EXACT_IDX = (512, 1024, 2048)
_UB_SLOT_CAP = 106496

_UB_RAW_INFO = {
    1: (torch.int8, 'int8'),
    2: (torch.bfloat16, 'bfloat16'),
    4: (torch.int32, 'int32'),
}


def _validate_scatter(
    self_tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src: torch.Tensor,
    inplace: bool,
) -> tuple[int, str]:
    return ic.validate_scatter_common(self_tensor, dim, index, src, ic.RAW_DTYPE_INFO, inplace)


def _can_use_ub_2d(
    out_tensor: torch.Tensor,
    index: torch.Tensor,
    src: torch.Tensor,
    elem_bytes: int,
    idx_bytes: int,
) -> bool:
    if elem_bytes not in _UB_RAW_INFO:
        return False
    outer, dst_axis = out_tensor.shape
    idx_axis = index.shape[1]
    max_row_bytes = 8192 if elem_bytes == 1 else 16384
    row_bytes = dst_axis * elem_bytes
    if outer < 56 or row_bytes > max_row_bytes or (row_bytes & 31) != 0:
        return False
    if ((idx_axis * elem_bytes) & 31) != 0 or ((idx_axis * idx_bytes) & 31) != 0:
        return False
    if idx_axis * idx_bytes > 2097120:
        return False
    return ic.is_32b_aligned(out_tensor) and ic.is_32b_aligned(index) and ic.is_32b_aligned(src)


def _launch_fast_2d(
    out_tensor: torch.Tensor,
    index: torch.Tensor,
    src: torch.Tensor,
    index_dtype: str,
    cores: int,
) -> None:
    raw_torch_dtype, raw_dtype_str, elem_bytes = ic.RAW_DTYPE_INFO.get(out_tensor.dtype)
    idx_bytes = 4 if index_dtype == 'int32' else 8
    idx_axis = int(index.shape[1])

    if _can_use_ub_2d(out_tensor, index, src, elem_bytes, idx_bytes):
        ub_torch_dtype, ub_dtype_str = _UB_RAW_INFO.get(elem_bytes)
        max_row_bytes = 8192 if elem_bytes == 1 else 16384
        row_cap = max_row_bytes // elem_bytes
        per_row_ub = max_row_bytes + idx_axis * (elem_bytes + idx_bytes)
        pp_cap = 3 if idx_axis >= 2048 else 4
        pp_batch = min(pp_cap, _UB_SLOT_CAP // per_row_ub)
        can_pp = (not ic.is_pto_target()) and idx_axis in _PINGPONG_EXACT_IDX and pp_batch >= 2
        if can_pp:
            kernel = get_scatter_2d_ub_kernel(
                'pingpong', ub_dtype_str, index_dtype, row_cap, pp_batch, idx_axis, cores, 512
            )
            ic.log_kernel_source(kernel)
            kernel(ic.view_raw(out_tensor, ub_torch_dtype), index, ic.view_raw(src, ub_torch_dtype))
            return
        if idx_axis >= 256:
            idx_chunk = 512 if idx_axis == 512 else 1024
            chunk_per_row = max_row_bytes + idx_chunk * (elem_bytes + idx_bytes)
            chunk_batch = min(4, _UB_SLOT_CAP // chunk_per_row)
            if chunk_batch >= 1:
                kernel = get_scatter_2d_ub_kernel(
                    'chunk', ub_dtype_str, index_dtype, row_cap, chunk_batch, idx_chunk, cores, 512
                )
                ic.log_kernel_source(kernel)
                kernel(ic.view_raw(out_tensor, ub_torch_dtype), index, ic.view_raw(src, ub_torch_dtype))
                return

    kernel = get_scatter_2d_row_simt_kernel(raw_dtype_str, index_dtype, cores, 512)
    ic.log_kernel_source(kernel)
    kernel(ic.view_raw(out_tensor, raw_torch_dtype), index, ic.view_raw(src, raw_torch_dtype))


def _scatter_impl(
    self_tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src: torch.Tensor,
    inplace: bool,
) -> torch.Tensor:
    axis, index_dtype = _validate_scatter(self_tensor, dim, index, src, inplace)
    cores = ic.check_ascend_and_overlap(self_tensor, (index, src), inplace)
    with torch.npu.device(self_tensor.device):
        out_tensor = self_tensor if inplace else self_tensor.clone(memory_format=torch.contiguous_format)
        if index.numel() == 0:
            return out_tensor
        if self_tensor.ndim == 0:
            out_tensor.copy_(src)
            return out_tensor

        if ic.is_contiguous_2d_last_dim(out_tensor, index, src, axis):
            _launch_fast_2d(out_tensor, index, src, index_dtype, cores)
            return out_tensor

        out_work, idx_work, src_work, writeback = ic.prepare_scatter_views(out_tensor, index, src, axis)
        dst_axis = int(out_work.shape[axis])
        idx_axis = int(idx_work.shape[axis])
        inner = ic.compute_inner_elems(idx_work.shape, axis)
        raw_torch_dtype, raw_dtype_str, _ = ic.RAW_DTYPE_INFO.get(out_tensor.dtype)

        kernel = get_elementwise_3d_flat_kernel('scatter', raw_dtype_str, index_dtype, cores)
        ic.log_kernel_source(kernel)
        kernel(
            ic.view_raw(out_work, raw_torch_dtype).reshape(-1),
            idx_work.reshape(-1),
            ic.view_raw(src_work, raw_torch_dtype).reshape(-1),
            dst_axis,
            idx_axis,
            inner,
        )
        if writeback is not None:
            writeback.copy_(out_work)
        return out_tensor


@torch.library.custom_op('cann_ops_tilelang::scatter', mutates_args=())
def scatter(
    self_tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src: torch.Tensor,
) -> torch.Tensor:
    return _scatter_impl(self_tensor, dim, index, src, False)


@scatter.register_fake
def _scatter_fake(self_tensor, dim, index, src):
    _validate_scatter(self_tensor, dim, index, src, False)
    return torch.empty_like(self_tensor, memory_format=torch.contiguous_format)


@torch.library.custom_op('cann_ops_tilelang::scatter_inplace', mutates_args=('self_tensor',))
def scatter_inplace(
    self_tensor: torch.Tensor,
    dim: int,
    index: torch.Tensor,
    src: torch.Tensor,
) -> None:
    _scatter_impl(self_tensor, dim, index, src, True)


@scatter_inplace.register_fake
def _scatter_inplace_fake(self_tensor, dim, index, src):
    _validate_scatter(self_tensor, dim, index, src, True)
