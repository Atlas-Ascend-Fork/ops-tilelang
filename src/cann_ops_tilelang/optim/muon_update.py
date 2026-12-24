# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import logging

import torch

from cann_ops_tilelang.config import get_num_vector_cores, require_ascend, should_print_kernel_source

from .muon_update_kernel import get_muon_update_kernel

_LOGGER = logging.getLogger(__name__)
_DTYPES = {torch.float32: 'float32', torch.bfloat16: 'bfloat16'}


def _validate_metadata(var, update, lr, weight_decay):
    if var.dtype not in _DTYPES or update.dtype != var.dtype:
        raise TypeError('var and update must have matching float32 or bfloat16 dtype')
    if not 1 <= var.ndim <= 8 or update.shape != var.shape:
        raise ValueError('var and update must share a rank 1..8 shape')
    for tensor in (var, update):
        if tensor.layout != torch.strided or not tensor.is_contiguous() or tensor.is_neg():
            raise ValueError('expected contiguous dense tensors without negative view bits')
    if (
        var.untyped_storage() is update.untyped_storage()
        and abs(var.storage_offset() - update.storage_offset()) < var.numel()
    ):
        raise ValueError('var and update must not overlap')
    for value in (lr, weight_decay):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError('lr and weight_decay must be real host scalars')
    retain = 1.0 - float(weight_decay) * float(lr)
    limit = torch.finfo(torch.float32).max
    if not (0 <= lr <= limit and 0 <= weight_decay <= limit and abs(retain) <= limit):
        raise ValueError('lr and weight_decay must be nonnegative and all factors finite in float32')
    return retain


# A float schema would coerce bool and zero-dimensional tensors before validation.
@torch.library.custom_op(
    'cann_ops_tilelang::muon_update',
    mutates_args=('var',),
    schema='(Tensor(a!) var, Tensor update, Scalar lr, Scalar weight_decay) -> ()',
)
def muon_update(var: torch.Tensor, update: torch.Tensor, lr: float, weight_decay: float) -> None:
    """Apply a precomputed Muon update in place on contiguous ND tensors on the current NPU."""
    retain = _validate_metadata(var, update, lr, weight_decay)
    require_ascend()

    if var.numel() == 0:
        return
    if abs(var.data_ptr() - update.data_ptr()) < var.nbytes:
        raise ValueError('var and update must not overlap')
    cores = get_num_vector_cores()
    # Use smaller tiles when each core has at most three 16 KiB chunks to process.
    tile_bytes = 16 * 1024 if var.nbytes <= cores * 3 * 16 * 1024 else 24 * 1024
    kernel = get_muon_update_kernel(_DTYPES[var.dtype], cores, tile_bytes // var.element_size())
    if should_print_kernel_source():
        _LOGGER.info('%s', kernel.get_kernel_source())
    kernel(var.view(-1), update.view(-1), float(lr), retain)


@muon_update.register_fake
def _muon_update_fake(var, update, lr, weight_decay):
    _validate_metadata(var, update, lr, weight_decay)
