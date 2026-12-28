# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Pack adjacent four-bit codes into bytes without floating-point conversion."""

import logging

import torch

from cann_ops_tilelang.config import get_num_vector_cores, require_ascend, should_print_kernel_source

from .quant_fp4_pack_kernel import get_quant_fp4_pack_kernel, select_schedule

_LOGGER = logging.getLogger(__name__)


def _validate_metadata(x: torch.Tensor) -> tuple[int, ...]:
    if not isinstance(x, torch.Tensor):
        raise TypeError('x must be a torch.Tensor')
    if x.dtype != torch.uint8:
        raise TypeError('expected uint8 codes')
    if x.ndim == 0 or x.layout != torch.strided or not x.is_contiguous():
        raise ValueError('x must be a contiguous strided tensor with at least one dimension')
    if x.is_neg():
        raise ValueError('x must not have the negative view bit set')
    width = x.shape[-1]
    if width % 2:
        raise ValueError('packing requires an even last dimension')
    return (*x.shape[:-1], width // 2)


def _empty_output(x: torch.Tensor) -> torch.Tensor:
    return torch.empty(_validate_metadata(x), dtype=torch.uint8, device=x.device)


def _quant_fp4_pack_impl(x: torch.Tensor) -> torch.Tensor:
    require_ascend()
    out = _empty_output(x)
    if not x.numel():
        return out

    # A pair never spans two rows. A dynamic pair count lets different shapes
    # share one compiled kernel per schedule.
    pairs = out.numel()
    cores = get_num_vector_cores()
    tile, stages = select_schedule(pairs, cores)
    kernel = get_quant_fp4_pack_kernel(num_cores=cores, tile=tile, stages=stages)
    if should_print_kernel_source():
        _LOGGER.warning('%s', kernel.get_kernel_source())
    src = x.view(pairs, 2)
    dst = out.view(pairs, 1)
    # Global offsets are int64. Limit the persistent loop's int32 tile counter
    # even when the caller requests just one core.
    limit = (2**31 - 1) * tile
    if pairs <= limit:
        kernel(src, dst)
    else:
        for start in range(0, pairs, limit):
            end = start + limit
            kernel(src[start:end], dst[start:end])
    return out


@torch.library.custom_op('cann_ops_tilelang::quant_fp4_pack', mutates_args=())
def quant_fp4_pack(x: torch.Tensor) -> torch.Tensor:
    """Pack the low nibbles of uint8 codes [..., 2K] into uint8 bytes [..., K], even code first."""
    return _quant_fp4_pack_impl(x)


@quant_fp4_pack.register_fake
def _quant_fp4_pack_fake(x):
    return _empty_output(x)
