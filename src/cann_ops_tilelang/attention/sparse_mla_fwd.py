# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.
"""Public interface for the sparse MLA forward operator on Ascend NPU Platform."""

from __future__ import annotations

import logging

import torch

from cann_ops_tilelang.attention.sparse_mla_fwd_kernel import (
    D_QK,
    D_V,
    derive_num_blocks,
    get_sparse_mla_fwd_kernel,
)
from cann_ops_tilelang.config import require_ascend, should_print_kernel_source

logger = logging.getLogger(__name__)

_DEFAULT_SM_SCALE = (1.0 / D_QK) ** 0.5


def _validate_tensors(q: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor) -> None:
    if not isinstance(q, torch.Tensor) or not isinstance(kv, torch.Tensor) or not isinstance(indices, torch.Tensor):
        raise TypeError('q, kv and indices must be torch.Tensor instances.')
    if q.device.type != 'npu' or kv.device.type != 'npu' or indices.device.type != 'npu':
        raise ValueError(f'q, kv and indices must be NPU tensors, got {q.device}, {kv.device} and {indices.device}.')
    if q.device != kv.device or q.device != indices.device:
        raise ValueError('q, kv and indices must be on the same NPU device.')
    if q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16:
        raise TypeError(f'q and kv must use torch.bfloat16, got {q.dtype} and {kv.dtype}.')
    if indices.dtype != torch.int32:
        raise TypeError(f'indices must use torch.int32, got {indices.dtype}.')
    if q.ndim != 4 or kv.ndim != 4 or indices.ndim != 4:
        raise ValueError(f'q, kv and indices must be four-dimensional, got {q.ndim}, {kv.ndim} and {indices.ndim}.')
    if q.shape[3] != D_QK or kv.shape[3] != D_QK:
        raise ValueError(f'q and kv must have a last dimension of {D_QK}, got {q.shape[3]} and {kv.shape[3]}.')
    if not q.is_contiguous() or not kv.is_contiguous() or not indices.is_contiguous():
        raise ValueError('q, kv and indices must be contiguous.')


def _validate_shapes(q: torch.Tensor, kv: torch.Tensor, indices: torch.Tensor) -> None:
    heads = q.shape[2]
    kv_group, topk = kv.shape[2], indices.shape[3]
    if q.shape[0] != kv.shape[0] or q.shape[0] != indices.shape[0]:
        raise ValueError(f'batch dims must agree: q={q.shape[0]}, kv={kv.shape[0]}, indices={indices.shape[0]}.')
    if q.shape[1] != indices.shape[1]:
        raise ValueError(f'seq_len dims must agree: q={q.shape[1]}, indices={indices.shape[1]}.')
    if kv.shape[2] != indices.shape[2]:
        raise ValueError(f'kv_group dims must agree: kv={kv.shape[2]}, indices={indices.shape[2]}.')
    if kv_group < 1:
        raise ValueError(f'kv_group ({kv_group}) must be positive.')
    if topk < 64 or topk % 64 != 0:
        raise ValueError(f'topk ({topk}) must be a positive multiple of 64.')
    if heads % kv_group != 0:
        raise ValueError(f'heads ({heads}) must be divisible by kv_group ({kv_group}).')
    head_kv = heads // kv_group
    if head_kv not in (16, 32, 64) and head_kv % 64 != 0:
        raise ValueError(
            f'unsupported heads/kv_group ratio {head_kv}: for head_kv <= 64 use one of 16/32/64; '
            'larger values must be multiples of 64.'
        )


def _sparse_mla_fwd_impl(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    _validate_tensors(q, kv, indices)
    _validate_shapes(q, kv, indices)
    require_ascend()
    scale = _DEFAULT_SM_SCALE if sm_scale is None else float(sm_scale)

    batch, seq_len, heads = q.shape[0], q.shape[1], q.shape[2]
    out = torch.empty((batch, seq_len, heads, D_V), dtype=torch.bfloat16, device=q.device)
    lse = torch.empty((batch, seq_len, heads), dtype=torch.float32, device=q.device)
    if out.numel() == 0:
        return out, lse
    if kv.shape[1] < 1:
        raise ValueError('seq_len_kv must be positive for non-empty queries.')

    kernel = get_sparse_mla_fwd_kernel(
        batch,
        seq_len,
        kv.shape[1],
        heads,
        indices.shape[3],
        kv_group=kv.shape[2],
        sm_scale=scale,
        num_blocks=derive_num_blocks(heads, kv.shape[2], batch, seq_len),
    )
    if should_print_kernel_source():
        logger.info('sparse_mla_fwd kernel source:\n%s', kernel.get_kernel_source())
    kernel(q, kv, indices, out.view(-1, D_V), lse.view(-1))
    return out, lse


@torch.library.custom_op('cann_ops_tilelang::sparse_mla_fwd', mutates_args=())
def sparse_mla_fwd(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the sparse MLA forward (DeepSeek v3.2 DSA) on Ascend.

    See ``docs/sparse_mla_fwd/README.md`` for the full contract: ``q`` is
    ``[batch, seq_len, heads, 576]`` BF16, ``kv`` is
    ``[batch, seq_len_kv, kv_group, 576]`` BF16 and ``indices`` is
    ``[batch, seq_len, kv_group, topk]`` int32 with ``topk`` a multiple of
    64. Returns ``(out, lse)`` where ``out`` is
    ``[batch, seq_len, heads, 512]`` BF16 and ``lse`` is
    ``[batch, seq_len, heads]`` FP32; both are freshly allocated by this
    operator and never alias the inputs. ``sm_scale=None`` resolves to
    ``576 ** -0.5``.

    With a compatible torch_npu, supports fixed-shape inference with
    ``torch.compile(..., backend='npugraph_ex', fullgraph=True, dynamic=False)``.
    The compiled path uses an opaque custom operator with a metadata-only fake
    implementation; tracing does not compile or launch the TileLang kernel.
    No autograd formula is registered for this operator.
    """
    return _sparse_mla_fwd_impl(q, kv, indices, sm_scale)


@sparse_mla_fwd.register_fake
def _sparse_mla_fwd_fake(q, kv, indices, sm_scale=None):
    _validate_tensors(q, kv, indices)
    _validate_shapes(q, kv, indices)
    batch, seq_len, heads = q.shape[0], q.shape[1], q.shape[2]
    out = q.new_empty((batch, seq_len, heads, D_V), dtype=torch.bfloat16)
    lse = q.new_empty((batch, seq_len, heads), dtype=torch.float32)
    if out.numel() and kv.shape[1] < 1:
        raise ValueError('seq_len_kv must be positive for non-empty queries.')
    return out, lse
