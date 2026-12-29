# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""PyTorch reference and data helpers for the FP8 lightning indexer.

The reference is deliberately written in plain PyTorch and evaluates the
mathematical contract directly in float32. Query rows are processed in chunks
so that the ``[chunk, H, SKV]`` intermediate stays small even for
DeepSeek-V3.2 prefill shapes (S x SKV = 16384 x 16384).
"""

from __future__ import annotations

import torch


def _check_reference_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor | None,
    cu_seqlen_ke: torch.Tensor | None,
) -> None:
    if q.dim() != 3:
        raise ValueError(f'q must be [S, H, D], got shape {tuple(q.shape)}')
    if k.dim() != 2:
        raise ValueError(f'k must be [SKV, D], got shape {tuple(k.shape)}')
    seq_len, num_heads, head_dim = q.shape
    if tuple(k.shape) != (k.shape[0], head_dim):
        raise ValueError(f'k last dim must be D={head_dim}, got {tuple(k.shape)}')
    kv_len = k.shape[0]
    if tuple(k_scale.shape) != (kv_len,):
        raise ValueError(f'k_scale must be [{kv_len}], got {tuple(k_scale.shape)}')
    if tuple(weights.shape) != (seq_len, num_heads):
        raise ValueError(f'weights must be [{seq_len}, {num_heads}], got {tuple(weights.shape)}')
    for name, tensor in (('cu_seqlen_ks', cu_seqlen_ks), ('cu_seqlen_ke', cu_seqlen_ke)):
        if tensor is not None and tuple(tensor.shape) != (seq_len,):
            raise ValueError(f'{name} must be [{seq_len}], got {tuple(tensor.shape)}')


def lightning_indexer_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor | None = None,
    cu_seqlen_ke: torch.Tensor | None = None,
    *,
    query_chunk: int = 64,
) -> torch.Tensor:
    """Evaluate the lightning-indexer logits in float32.

    Args:
        q: ``[S, H, D]`` quantized query tensor (FP8 or floating point).
        k: ``[SKV, D]`` quantized key tensor (FP8 or floating point).
        k_scale: ``[SKV]`` dequantization scale, one per KV token.
        weights: ``[S, H]`` per-head weights. DeepSeek-V3.2 folds the query
            dequantization scale, ``softmax_scale`` and ``n_heads**-0.5`` into
            this tensor before calling the indexer.
        cu_seqlen_ks: optional ``[S]`` int32 inclusive lower bound of the
            visible KV window for every query row. Values are clamped to
            ``[0, SKV]`` like the operator does.
        cu_seqlen_ke: optional ``[S]`` int32 exclusive upper bound.
        query_chunk: number of query rows evaluated per einsum.

    Returns:
        ``[S, SKV]`` float32 logits with ``-inf`` outside each query window.
        The result lives on the same device as ``q``.
    """
    _check_reference_inputs(q, k, k_scale, weights, cu_seqlen_ks, cu_seqlen_ke)
    if query_chunk <= 0:
        raise ValueError(f'query_chunk must be positive, got {query_chunk}')

    seq_len, num_heads, _ = q.shape
    kv_len = k.shape[0]
    device = q.device

    q_f = q.to(torch.float32)
    k_f = k.to(torch.float32)
    out = torch.empty((seq_len, kv_len), dtype=torch.float32, device=device)

    if cu_seqlen_ks is None:
        ks = torch.zeros(seq_len, dtype=torch.int64, device=device)
    else:
        ks = cu_seqlen_ks.to(torch.int64).clamp(0, kv_len)
    if cu_seqlen_ke is None:
        ke = torch.full((seq_len,), kv_len, dtype=torch.int64, device=device)
    else:
        ke = cu_seqlen_ke.to(torch.int64).clamp(0, kv_len)

    positions = torch.arange(kv_len, dtype=torch.int64, device=device)
    for start in range(0, seq_len, query_chunk):
        end = min(start + query_chunk, seq_len)
        # [chunk, H, SKV] -> weighted ReLU sum over heads -> [chunk, SKV]
        score = torch.einsum('shd,nd->shn', q_f[start:end], k_f)
        logits = (score.relu() * weights[start:end].unsqueeze(-1)).sum(dim=1)
        logits = logits * k_scale.unsqueeze(0)
        visible = (positions.unsqueeze(0) >= ks[start:end].unsqueeze(1)) & (
            positions.unsqueeze(0) < ke[start:end].unsqueeze(1)
        )
        out[start:end] = logits.masked_fill(~visible, float('-inf'))

    return out


def quantize_k_per_token(x: torch.Tensor, use_ue8m0: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``[SKV, D]`` keys to FP8 E4M3 with one scale per token.

    Mirrors ``per_custom_dims_cast_to_fp8(x, dims=(0,), ...)`` from the
    DeepSeek-V3.2 reference: ``sf = amax(|x|, dim=-1) / 448``, optionally
    rounded up to a power of two (UE8M0), then ``x_fp8 = x / sf``.
    """
    if x.dim() != 2:
        raise ValueError(f'x must be [SKV, D], got {tuple(x.shape)}')
    amax = x.abs().float().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    scale = amax / 448.0
    if use_ue8m0:
        scale = torch.exp2(torch.ceil(torch.log2(scale)))
    q = (x.float() / scale).to(torch.float8_e4m3fn)
    return q, scale.squeeze(-1)
