# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Reference implementation of the vocab-parallel embedding gradient reduce: fp32 accumulation cast to
``grad_output.dtype`` once, the kernel's precision contract. Test oracle only; the runtime package never imports it.
"""

import torch


def embedding_grad_reduce_ref(
    grad_output: torch.Tensor,
    indices: torch.Tensor,
    num_weights: int | None = None,
    padding_idx: int = -1,
    vocab_start_index: int = 0,
    vocab_end_index: int | None = None,
) -> torch.Tensor:
    hidden_size = int(grad_output.shape[-1])
    if num_weights is None and vocab_end_index is not None:
        num_weights = vocab_end_index - vocab_start_index
    if num_weights is None:
        raise ValueError('pass num_weights or vocab_end_index.')
    if vocab_end_index is None:
        vocab_end_index = vocab_start_index + num_weights
    flat_ids = indices.reshape(-1)
    flat_grad = grad_output.reshape(-1, hidden_size).float()
    valid = (flat_ids >= vocab_start_index) & (flat_ids < vocab_end_index)
    if padding_idx >= 0:
        valid &= flat_ids != padding_idx
    local = (flat_ids - vocab_start_index).masked_fill(~valid, 0).to(torch.int64)
    out = torch.zeros(num_weights, hidden_size, dtype=torch.float32, device=flat_grad.device)
    out.index_add_(0, local[valid], flat_grad[valid])
    return out.to(grad_output.dtype)
