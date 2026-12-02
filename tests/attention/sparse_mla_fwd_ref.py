# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.
"""Pure PyTorch references for the sparse MLA forward operator.

Serves only as a correctness oracle for tests; must not be imported by runtime
code. Adapted from ``dsa_sparse_attention_ascend950/test_sparse_mla_fwd.py``
(itself adapted from the CUDA example ``tilelang/examples/deepseek_v32``).
"""

import torch


def make_sparse_mla_indices(
    batch: int,
    seq_len: int,
    kv_group: int,
    topk: int,
    seq_len_kv: int,
    device: torch.device,
    seed: int = 0,
) -> torch.Tensor:
    """CUDA-reference index generator: causal-valid prefix (boundary inclusive), SKV padding tail."""
    torch.random.manual_seed(seed)
    indices = torch.full((batch, seq_len, kv_group, topk), seq_len_kv, dtype=torch.int32, device=device)
    for b in range(batch):
        for t in range(seq_len):
            for g in range(kv_group):
                sel = torch.randperm(min(t + 1, seq_len_kv))[:topk]
                indices[b, t, g, : len(sel)] = sel
    return indices


def sparse_mla_fwd_ref(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Float32 reference (scatter-mask semantics) returning (O, Lse)."""
    q = q.float()
    kv = kv.float()
    indices = indices.transpose(1, 2)
    b, sq, h, dim_qk = q.shape
    _, sk, g, _ = kv.shape

    dim = 512
    k = kv
    v = kv[..., :dim]

    device = q.device
    causal = torch.arange(0, sq, dtype=torch.int32, device=device).view(-1, 1) >= torch.arange(
        0, sk, dtype=torch.int32, device=device
    ).view(1, -1)
    mask = q.new_zeros(b, g, sq, sk + 1, dtype=torch.bool).scatter(3, indices.long(), 1)
    mask = mask[..., :-1]
    mask = mask & causal.view(1, 1, sq, sk)
    mask = mask.view(b, g, 1, sq, sk)

    scale = dim_qk**-0.5 if sm_scale is None else sm_scale
    q4 = q.view(b, sq, g, -1, dim_qk)
    score = torch.einsum('bmghd,bngd->bghmn', q4, k).masked_fill(~mask, float('-inf'))
    lse = torch.logsumexp(score * scale, dim=-1)  # [b, g, h_index, sq]
    p = torch.softmax(score * scale, dim=-1)
    o = torch.einsum('bghmn,bngd->bmghd', p.type(v.dtype), v).reshape(b, sq, h, dim)
    return o.to(torch.bfloat16), lse.permute(0, 3, 1, 2).reshape(b, sq, h)


def sparse_mla_fwd_ref_per_slot(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    sm_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-slot reference: softmax over the topk gathered slots themselves.

    The kernel counts duplicate indices once per slot, while
    :func:`sparse_mla_fwd_ref` collapses duplicates through its scatter mask.
    The two agree for duplicate-free (randperm) inputs; duplicate-index inputs
    follow per-slot semantics, validated with this reference. Invalid slots
    (out-of-range padding, negative fillers or future positions) are gathered
    through a clamp for memory safety and masked out of the softmax, matching
    the kernel contract.
    """
    q = q.float()
    kv = kv.float()
    b, sq, h, dim_qk = q.shape
    _, sk, g, _ = kv.shape
    _, _, _, topk = indices.shape
    dim = 512

    idx = indices.transpose(1, 2).long()  # [b, g, sq, topk]
    idx_gather = idx.clamp(0, sk - 1)  # memory-safe rows for invalid slots
    kv_g = (
        kv.permute(0, 2, 1, 3)
        .gather(2, idx_gather.reshape(b, g, sq * topk, 1).expand(b, g, sq * topk, dim_qk))
        .view(b, g, sq, topk, dim_qk)
    )
    q4 = q.view(b, sq, g, -1, dim_qk).permute(0, 2, 3, 1, 4)  # [b, g, hi, sq, d]

    scale = dim_qk**-0.5 if sm_scale is None else sm_scale
    score = torch.einsum('bghsd,bgstd->bghst', q4, kv_g) * scale  # [b,g,hi,sq,topk]
    valid = (
        (idx.unsqueeze(2) <= torch.arange(sq, device=q.device).view(1, 1, 1, sq, 1))
        & (idx.unsqueeze(2) < sk)
        & (idx.unsqueeze(2) >= 0)
    )
    score = score.masked_fill(~valid, float('-inf'))
    lse = torch.logsumexp(score, dim=-1)  # [b, g, hi, sq]
    p = torch.softmax(score, dim=-1)
    o = torch.einsum('bghst,bgstd->bghsd', p, kv_g[..., :dim])
    o = o.permute(0, 3, 1, 2, 4).reshape(b, sq, h, dim)
    return o.to(torch.bfloat16), lse.permute(0, 3, 1, 2).reshape(b, sq, h)
