# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Public interface for the vocab-parallel embedding gradient reduce on Ascend."""

from __future__ import annotations

import logging

import torch

from cann_ops_tilelang.config import get_num_vector_cores, require_ascend, should_print_kernel_source

from .embedding_grad_reduce_kernel import get_embedding_grad_reduce_kernel

_DTYPE_NAMES = {
    torch.bfloat16: 'bfloat16',
    torch.float16: 'float16',
    torch.float32: 'float32',
}
_IDS_DTYPE_NAMES = {
    torch.int32: 'int32',
    torch.int64: 'int64',
}
_INT32_MAX = 2**31 - 1


def _check_int(name: str, value: int | None, *, allow_none: bool = False) -> None:
    """Reject bools and non-integers for one scalar argument. The dispatcher already coerces bools for the
    registered op; the guard covers direct calls to the implementation.
    """
    if value is None and allow_none:
        return
    expected = 'an integer or None' if allow_none else 'an integer'
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f'{name} must be {expected}, got {type(value).__name__}.')


def _resolve_row_count(
    num_weights: int | None,
    vocab_start_index: int,
    vocab_end_index: int | None,
) -> int:
    """Resolve how many table rows this rank owns."""
    if num_weights is None:
        if vocab_end_index is not None:
            num_weights = vocab_end_index - vocab_start_index
        else:
            raise ValueError('pass num_weights (rows owned by this rank) or vocab_end_index.')
    if num_weights <= 0:
        raise ValueError(f'num_weights must be positive, got {num_weights}.')
    return num_weights


def _resolve_vocab_range(
    vocab_start_index: int,
    vocab_end_index: int | None,
    num_weights: int,
) -> tuple[int, int]:
    """Resolve the half-open row range this rank owns, checking it fits int32."""
    if vocab_start_index < 0:
        raise ValueError(f'vocab_start_index must be non-negative, got {vocab_start_index}.')
    if vocab_start_index > _INT32_MAX:
        raise ValueError(f'vocab_start_index must fit in int32, got {vocab_start_index}.')
    if vocab_end_index is None:
        vocab_end_index = vocab_start_index + num_weights
    if vocab_end_index <= vocab_start_index:
        raise ValueError(
            f'vocab_end_index must be greater than vocab_start_index, got [{vocab_start_index}, {vocab_end_index}).'
        )
    if vocab_end_index > _INT32_MAX:
        raise ValueError(
            f'vocab_end_index must fit in int32, got {vocab_end_index}; split the table across more ranks.'
        )
    if vocab_end_index - vocab_start_index != num_weights:
        raise ValueError(
            f'num_weights={num_weights} must equal vocab_end_index - '
            f'vocab_start_index={vocab_end_index - vocab_start_index}.'
        )
    return vocab_start_index, vocab_end_index


def _resolve_shard(
    num_weights: int | None,
    vocab_start_index: int,
    vocab_end_index: int | None,
) -> tuple[int, int]:
    """Resolve the row range this rank owns."""
    _check_int('num_weights', num_weights, allow_none=True)
    _check_int('vocab_start_index', vocab_start_index)
    _check_int('vocab_end_index', vocab_end_index, allow_none=True)
    rows = _resolve_row_count(num_weights, vocab_start_index, vocab_end_index)
    return _resolve_vocab_range(vocab_start_index, vocab_end_index, rows)


def _validate_metadata(
    grad_output: torch.Tensor,
    indices: torch.Tensor,
    padding_idx: int,
) -> int:
    """Validate tensor metadata only, so the fake path can reuse it."""
    if not isinstance(grad_output, torch.Tensor):
        raise TypeError('grad_output must be a torch.Tensor.')
    if not isinstance(indices, torch.Tensor):
        raise TypeError('indices must be a torch.Tensor.')
    if isinstance(padding_idx, bool) or not isinstance(padding_idx, int):
        raise TypeError(f'padding_idx must be an integer, got {type(padding_idx).__name__}.')
    if padding_idx < -1 or padding_idx > _INT32_MAX:
        raise ValueError(f'padding_idx must be -1 or a non-negative int32, got {padding_idx}.')
    if indices.device.type != 'npu':
        raise ValueError(f'indices must be on an NPU, got {indices.device}.')
    if grad_output.device.type != 'npu':
        raise ValueError(f'grad_output must be on an NPU, got {grad_output.device}.')
    if indices.device != grad_output.device:
        raise ValueError('indices and grad_output must be on the same NPU device.')
    if grad_output.ndim < 1:
        raise ValueError('grad_output must have at least one dimension.')
    hidden_size = int(grad_output.shape[-1])
    if hidden_size <= 0:
        raise ValueError('grad_output must have a non-empty hidden dimension.')
    if grad_output.dtype not in _DTYPE_NAMES:
        raise TypeError(
            f'grad_output must use torch.bfloat16, torch.float16 or torch.float32, got {grad_output.dtype}.'
        )
    if indices.dtype not in _IDS_DTYPE_NAMES:
        raise TypeError(f'indices must use torch.int32 or torch.int64, got {indices.dtype}.')
    if not grad_output.is_contiguous():
        raise ValueError('grad_output must be row-major contiguous.')
    if not indices.is_contiguous():
        raise ValueError('indices must be contiguous; gather or reshape them upstream.')
    if indices.numel() > _INT32_MAX:
        raise ValueError(f'token count must fit in int32, got {indices.numel()}.')
    if grad_output.numel() // hidden_size != indices.numel():
        raise ValueError(
            f'indices has {indices.numel()} entries but grad_output has {grad_output.numel() // hidden_size} rows.'
        )
    return hidden_size


def _check_nd_format(grad_output: torch.Tensor) -> None:
    """The kernel reads rows in row-major order; a non-ND NPU format would silently scramble them."""
    import torch_npu

    fmt = torch_npu.get_npu_format(grad_output)
    # ``get_npu_format`` returns a ``torch_npu.Format`` member here; older builds returned the plain name.
    if getattr(fmt, 'name', str(fmt)) != 'ND':
        raise ValueError(f'grad_output must be in ND format, got {fmt}; cast it back with torch_npu.npu_format_cast.')


def _embedding_grad_reduce_impl(
    grad_output: torch.Tensor,
    indices: torch.Tensor,
    num_weights: int | None,
    padding_idx: int,
    vocab_start_index: int,
    vocab_end_index: int | None,
) -> torch.Tensor:
    hidden_size = _validate_metadata(grad_output, indices, padding_idx)
    vocab_start, vocab_end = _resolve_shard(num_weights, vocab_start_index, vocab_end_index)
    require_ascend()
    with torch.npu.device(grad_output.device):
        _check_nd_format(grad_output)
        num_rows = vocab_end - vocab_start
        # No ids to accumulate: the kernel would only zero the table, so return it without a workspace or a launch.
        if indices.numel() == 0:
            return torch.zeros(num_rows, hidden_size, dtype=grad_output.dtype, device=grad_output.device)
        output = torch.empty(num_rows, hidden_size, dtype=grad_output.dtype, device=grad_output.device)
        # fp32 accumulation table for repeated rows (a row hit once never touches it); an fp32 table already has
        # the accumulation dtype, so ``output`` serves as the workspace.
        if grad_output.dtype == torch.float32:
            workspace = output
        else:
            workspace = torch.empty(num_rows, hidden_size, dtype=torch.float32, device=grad_output.device)
        num_cores = get_num_vector_cores()
        kernel = get_embedding_grad_reduce_kernel(
            num_rows,
            hidden_size,
            _DTYPE_NAMES[grad_output.dtype],
            _IDS_DTYPE_NAMES[indices.dtype],
            num_cores,
        )
        if should_print_kernel_source():
            logging.getLogger(__name__).info('%s', kernel.get_kernel_source())
        kernel(
            indices.reshape(-1),
            grad_output.reshape(-1, hidden_size),
            workspace,
            output,
            vocab_start,
            vocab_end,
            padding_idx,
        )
        return output


@torch.library.custom_op('cann_ops_tilelang::embedding_grad_reduce', mutates_args=())
def embedding_grad_reduce(
    grad_output: torch.Tensor,
    indices: torch.Tensor,
    num_weights: int | None = None,
    padding_idx: int = -1,
    vocab_start_index: int = 0,
    vocab_end_index: int | None = None,
) -> torch.Tensor:
    """Vocab-parallel ``embedding_dense_backward``: accumulate ``grad_output`` into the rows named by ``indices``,
    using fp32 for multi-hit accumulation and a native add for same-slice pairs.
    See ``docs/embedding_grad_reduce/README.md`` for the contract and limits.
    """
    return _embedding_grad_reduce_impl(
        grad_output, indices, num_weights, padding_idx, vocab_start_index, vocab_end_index
    )


@embedding_grad_reduce.register_fake
def _embedding_grad_reduce_fake(
    grad_output, indices, num_weights=None, padding_idx=-1, vocab_start_index=0, vocab_end_index=None
):
    hidden_size = _validate_metadata(grad_output, indices, padding_idx)
    vocab_start, vocab_end = _resolve_shard(num_weights, vocab_start_index, vocab_end_index)
    return torch.empty((vocab_end - vocab_start, hidden_size), dtype=grad_output.dtype, device=grad_output.device)
