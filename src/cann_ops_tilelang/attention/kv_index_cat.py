# MIT License
#
# Copyright (c) 2026 ops-tilelang contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import torch

from cann_ops_tilelang.attention.kv_index_cat_kernel import _kv_index_cat_tl_ascend
from cann_ops_tilelang.config import get_num_vector_cores, require_ascend


def _validate_index_tensor(tensor: torch.Tensor, name: str, cols_name: str) -> tuple[int, int]:
    if tensor.ndim != 2:
        raise ValueError(f'{name} must be a 2D tensor, got shape {tuple(tensor.shape)}.')
    if tensor.dtype != torch.int32:
        raise TypeError(f'{name} must have dtype torch.int32, got {tensor.dtype}.')
    if not tensor.is_contiguous():
        raise ValueError(f'{name} must be contiguous.')
    rows, cols = tensor.shape
    if min(rows, cols) <= 0:
        raise ValueError(f'{name} must have positive shape (total_q, {cols_name}), got {tuple(tensor.shape)}.')
    return rows, cols


def _validate_kv_index_cat_inputs(kv_index, kv_ca_index) -> tuple[int, int, int]:
    total_q, window_size = _validate_index_tensor(kv_index, 'kv_index', 'window_size')
    ca_total_q, topk_tokens = _validate_index_tensor(kv_ca_index, 'kv_ca_index', 'topk_tokens')
    if ca_total_q != total_q:
        raise ValueError(f'both inputs must have the same total_q, got {total_q} and {ca_total_q}.')
    if kv_index.device != kv_ca_index.device:
        raise ValueError(f'both inputs must be on the same device, got {kv_index.device} and {kv_ca_index.device}.')
    if kv_index.device.type != 'npu':
        raise ValueError(f'input tensors must be on an NPU, got {kv_index.device}.')
    if kv_index.stride(0) % 4 != 0:
        raise ValueError(f'window_size must be aligned to 4 elements, got {kv_index.stride(0)}.')
    return total_q, window_size, topk_tokens


def _kv_index_cat_impl(
    kv_index: torch.Tensor, kv_ca_index: torch.Tensor, total_k_swa: int, total_k: int
) -> torch.Tensor:
    require_ascend()
    total_q, window_size, topk_tokens = _validate_kv_index_cat_inputs(kv_index, kv_ca_index)
    out_shape = window_size + topk_tokens
    out_stride = (out_shape + 3) // 4 * 4
    out = torch.empty((total_q, out_stride), dtype=kv_index.dtype, device=kv_index.device)[:, :out_shape]
    kernel = _kv_index_cat_tl_ascend('int32', window_size, topk_tokens, out_stride, get_num_vector_cores())
    kernel(
        kv_index,
        kv_ca_index,
        out[:, :window_size],
        out[:, window_size : window_size + topk_tokens],
        total_k_swa,
        total_k,
    )
    return out


@torch.library.custom_op('cann_ops_tilelang::kv_index_cat', mutates_args=())
def kv_index_cat(kv_index: torch.Tensor, kv_ca_index: torch.Tensor, total_k_swa: int, total_k: int) -> torch.Tensor:
    """
    Args:
        kv_index: [total_q, window_size], int32
        kv_ca_index: [total_q, topk_tokens], int32
        total_k_swa: scalar int32
        total_k: scalar int32

    Returns:
        out: [total_q, window_size + topk_tokens], int32
    """
    return _kv_index_cat_impl(
        kv_index,
        kv_ca_index,
        total_k_swa,
        total_k,
    )


@kv_index_cat.register_fake
def _kv_index_cat_fake(kv_index, kv_ca_index, total_k_swa, total_k):
    total_q, window_size, topk_tokens = _validate_kv_index_cat_inputs(kv_index, kv_ca_index)
    out_shape = window_size + topk_tokens
    out_stride = (out_shape + 3) // 4 * 4
    return torch.empty((total_q, out_stride), dtype=kv_index.dtype, device=kv_index.device)[:, :out_shape]
