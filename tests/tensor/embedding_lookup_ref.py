# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Device-independent PyTorch reference for vocab-parallel embedding lookup."""

import torch


def embedding_lookup_ref(
    input_ids: torch.Tensor,
    weight: torch.Tensor,
    vocab_start_index: int = 0,
    vocab_end_index: int | None = None,
) -> torch.Tensor:
    """Gather table rows; ids outside the local vocabulary range yield zeros."""
    if vocab_end_index is None:
        vocab_end_index = vocab_start_index + weight.shape[0]
    mask = (input_ids >= vocab_start_index) & (input_ids < vocab_end_index)
    local_ids = (input_ids - vocab_start_index).masked_fill(~mask, 0)
    out = torch.nn.functional.embedding(local_ids, weight)
    # ``where`` (not multiply) keeps missed rows at +0.0 so the reference is
    # bit-exact against the kernel's zero fill.
    return torch.where(mask.unsqueeze(-1), out, torch.zeros((), dtype=weight.dtype, device=weight.device))
