# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Public interface for vocab-parallel embedding lookup on Ascend."""

from __future__ import annotations

import logging

import torch

from cann_ops_tilelang.config import get_num_vector_cores, require_ascend, should_print_kernel_source

from .embedding_lookup_kernel import get_embedding_lookup_kernel

_LOGGER = logging.getLogger(__name__)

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


def _resolve_vocab_range(
    vocab_start_index: int,
    vocab_end_index: int | None,
    shard_rows: int,
) -> tuple[int, int]:
    if vocab_start_index < 0:
        raise ValueError(f'vocab_start_index must be non-negative, got {vocab_start_index}.')
    if vocab_start_index > _INT32_MAX:
        raise ValueError(f'vocab_start_index must fit in int32, got {vocab_start_index}.')
    if vocab_end_index is None:
        vocab_end_index = vocab_start_index + shard_rows
    if vocab_end_index <= vocab_start_index:
        raise ValueError(
            f'vocab_end_index must be greater than vocab_start_index, got [{vocab_start_index}, {vocab_end_index}).'
        )
    if vocab_end_index > _INT32_MAX:
        raise ValueError(
            f'vocab_end_index must fit in int32, got {vocab_end_index}; split the table across more ranks.'
        )
    if vocab_end_index - vocab_start_index != shard_rows:
        raise ValueError(
            f'weight.shape[0]={shard_rows} must equal vocab_end_index - '
            f'vocab_start_index={vocab_end_index - vocab_start_index}.'
        )
    return vocab_start_index, vocab_end_index


def _validate_inputs(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    vocab_start_index: int,
    vocab_end_index: int | None,
    *,
    check_format: bool = True,
) -> tuple[int, int]:
    """Validate metadata and the shard range; returns the resolved range.

    ``check_format`` queries the NPU storage format, which fake tensors do not support; the fake
    registration passes ``False`` because it never reads ``weight``.
    """
    if not isinstance(input_ids, torch.Tensor):
        raise TypeError('input_ids must be a torch.Tensor.')
    if not isinstance(weight, torch.Tensor):
        raise TypeError('weight must be a torch.Tensor.')
    if input_ids.device.type != 'npu':
        raise ValueError(f'input_ids must be on an NPU, got {input_ids.device}.')
    if weight.device.type != 'npu':
        raise ValueError(f'weight must be on an NPU, got {weight.device}.')
    if input_ids.device != weight.device:
        raise ValueError('input_ids and weight must be on the same NPU device.')
    if weight.ndim != 2:
        raise ValueError(f'weight must be two-dimensional, got {weight.ndim} dimensions.')
    if weight.shape[0] <= 0:
        raise ValueError('weight must contain at least one vocabulary row.')
    if weight.shape[1] <= 0:
        raise ValueError('weight must have a non-empty hidden dimension.')
    if weight.dtype not in _DTYPE_NAMES:
        raise TypeError(f'weight must use torch.bfloat16, torch.float16 or torch.float32, got {weight.dtype}.')
    if input_ids.dtype not in _IDS_DTYPE_NAMES:
        raise TypeError(f'input_ids must use torch.int32 or torch.int64, got {input_ids.dtype}.')
    if not input_ids.is_contiguous():
        raise ValueError('input_ids must be contiguous; gather or reshape them upstream.')
    if not weight.is_contiguous():
        raise ValueError('weight must be row-major contiguous.')
    if check_format:
        _check_weight_format(weight)
    return _resolve_vocab_range(vocab_start_index, vocab_end_index, weight.shape[0])


def _check_weight_format(weight: torch.Tensor) -> None:
    """Reject non-ND storage: shape, stride and ``is_contiguous`` stay ND-like after a format cast, so
    FRACTAL_NZ weights pass the metadata checks while the kernel reads the blocked layout as rows.
    This queries torch_npu, which fake tensors do not support; it runs on the real path before the kernel.
    """
    import torch_npu

    npu_format = torch_npu.get_npu_format(weight)
    if npu_format != torch_npu.Format.ND:
        raise ValueError(f'weight must use the ND NPU format, got {npu_format}; convert it to ND before calling.')


def _make_kernel(input_ids: torch.Tensor, weight: torch.Tensor):
    shard_rows, hidden_size = weight.shape
    return get_embedding_lookup_kernel(
        input_ids.numel(),
        shard_rows,
        hidden_size,
        _DTYPE_NAMES[weight.dtype],
        _IDS_DTYPE_NAMES[input_ids.dtype],
        get_num_vector_cores(),
    )


def _embedding_lookup_impl(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    vocab_start_index: int,
    vocab_end_index: int | None,
) -> torch.Tensor:
    vocab_start, vocab_end = _validate_inputs(input_ids, weight, vocab_start_index, vocab_end_index)
    require_ascend()
    hidden_size = weight.shape[1]
    output = torch.empty(
        tuple(input_ids.shape) + (hidden_size,),
        dtype=weight.dtype,
        device=weight.device,
    )
    if input_ids.numel() == 0:
        return output

    kernel = _make_kernel(input_ids, weight)
    if should_print_kernel_source():
        _LOGGER.info('%s', kernel.get_kernel_source())
    kernel(input_ids.reshape(-1), weight, output.view(-1, hidden_size), vocab_start, vocab_end)
    return output


@torch.library.custom_op('cann_ops_tilelang::embedding_lookup', mutates_args=())
def embedding_lookup(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    vocab_start_index: int = 0,
    vocab_end_index: int | None = None,
) -> torch.Tensor:
    """Gather rows of ``weight`` for ids in ``[vocab_start_index, vocab_end_index)``.

    Ids outside the range produce zero rows; summing per-rank outputs restores
    the full-table lookup. With a compatible torch_npu, supports inference with
    ``torch.compile(..., backend='npugraph_ex', fullgraph=True, dynamic=False)``
    through the registered custom operator. No autograd formula is registered.
    """
    return _embedding_lookup_impl(input_ids, weight, vocab_start_index, vocab_end_index)


@embedding_lookup.register_fake
def _embedding_lookup_fake(input_ids, weight, vocab_start_index=0, vocab_end_index=None):
    _validate_inputs(input_ids, weight, vocab_start_index, vocab_end_index, check_format=False)
    return torch.empty(
        tuple(input_ids.shape) + (weight.shape[1],),
        dtype=weight.dtype,
        device=weight.device,
    )
