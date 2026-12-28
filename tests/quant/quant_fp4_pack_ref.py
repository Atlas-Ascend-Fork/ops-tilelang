# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import torch


def quant_fp4_pack_ref(x: torch.Tensor) -> torch.Tensor:
    """Keep the low nibble of each code, with the even code in the low half of the output byte."""
    even = x[..., ::2] & 0x0F
    odd = x[..., 1::2] & 0x0F
    return even | (odd << 4)
