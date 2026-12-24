# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

from torch import _foreach_add_, _foreach_mul_


def muon_update_ref(var, update, lr, weight_decay):
    """Single-entry bucket from torchtitan-npu DistributedMuon.update_bucket_params."""
    # The bucket key stores floats. Negating integer zero directly would lose the sign of alpha.
    lr, weight_decay = float(lr), float(weight_decay)
    params = [var.clone()]
    if weight_decay != 0.0:
        _foreach_mul_(params, 1.0 - weight_decay * lr)
    _foreach_add_(params, [update], alpha=-lr)
    return params[0]
