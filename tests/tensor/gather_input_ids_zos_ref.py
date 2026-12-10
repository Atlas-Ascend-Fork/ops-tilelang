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

"""PyTorch reference for gathering ZOS input token IDs."""

import torch


def gather_input_ids_zos_ref(
    fresh_tokens: torch.Tensor,
    prev_sampled_token_ids: torch.Tensor,
    prev_predict_token_ids: torch.Tensor,
    remap: torch.Tensor,
    seqlens_q: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    out_input_ids: torch.Tensor,
    *,
    max_seqlen_q: int,
) -> None:
    """PyTorch reference for ZOS input token gathering."""
    n_seq = fresh_tokens.shape[0]
    if n_seq == 0 or out_input_ids.numel() == 0:
        return
    token_idx = torch.arange(max_seqlen_q, device=fresh_tokens.device, dtype=torch.int32)
    valid_mask = token_idx.unsqueeze(0) < seqlens_q.unsqueeze(1)

    q_base = torch.zeros(n_seq, device=fresh_tokens.device, dtype=torch.int32)
    if n_seq > 1:
        q_base[1:] = cu_seqlens_q[:-1]
    out_indices = q_base.unsqueeze(1) + token_idx.unsqueeze(0)

    values = fresh_tokens.clone()
    old_rows = remap >= 0
    previous_rows = remap[old_rows].long()
    values[old_rows, 0] = prev_sampled_token_ids[previous_rows]
    if max_seqlen_q > 1:
        values[old_rows, 1:] = prev_predict_token_ids[previous_rows]

    flat_indices = out_indices.reshape(-1).long()
    flat_valid = valid_mask.reshape(-1)
    out_input_ids.scatter_(0, flat_indices[flat_valid], values.reshape(-1)[flat_valid])
