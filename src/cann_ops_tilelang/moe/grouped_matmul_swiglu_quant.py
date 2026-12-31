# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import logging

import torch

from cann_ops_tilelang.config import require_ascend, should_print_kernel_source

from .grouped_matmul_swiglu_quant_kernel import get_grouped_matmul_swiglu_quant_kernels

logger = logging.getLogger(__name__)


def _group_ends(group_list, m):
    ends = group_list.tolist()
    if (ends[-1] if ends else 0) != m:
        raise ValueError('group_list must cover all m rows')
    for a, b in zip([0] + ends[:-1], ends, strict=False):
        if b < a:
            raise ValueError('group_list must be non-decreasing')
    return ends


def _validate_inputs(x, weight, weight_scale, x_scale):
    if x.dim() != 2 or weight.dim() != 3:
        raise ValueError('x must be 2D [m, k], weight must be 3D [experts, k, n]')
    m, k = x.shape
    experts, weight_k, n = weight.shape
    if m and not experts:
        raise ValueError('non-empty inputs require at least one expert')
    if weight_k != k:
        raise ValueError(f'k mismatch: x has {k}, weight has {weight_k}')
    if k < 32 or n <= 0 or n % 32:
        raise ValueError('k must be at least 32 and n a positive multiple of 32')
    if weight_scale.shape != (experts, n):
        raise ValueError(f'weight_scale must have shape [{experts}, {n}]')
    if x.dtype != torch.int8 or weight.dtype != torch.int8:
        raise ValueError('x and weight must be int8')
    if weight_scale.dtype != torch.float32 or x_scale.dtype != torch.float32:
        raise ValueError('scales must be float32')
    if not all(t.is_contiguous() for t in (x, weight, weight_scale, x_scale)):
        raise ValueError('inputs must be contiguous')
    if x_scale.numel() != m:
        raise ValueError(f'x_scale must have {m} elements')
    return m, k, experts, n


def _validate_groups(groups, experts):
    if groups.ndim != 1 or groups.dtype not in (torch.int32, torch.int64):
        raise ValueError('group_list must be a vector of integers')
    if groups.numel() != experts:
        raise ValueError(f'group_list must have {experts} entries')


@torch.library.custom_op('cann_ops_tilelang::grouped_matmul_swiglu_quant', mutates_args=())
def grouped_matmul_swiglu_quant(
    x: torch.Tensor, weight: torch.Tensor, weight_scale: torch.Tensor, x_scale: torch.Tensor, group_list: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use a vector of cumulative expert row ends to group the input rows."""
    return _grouped_matmul_swiglu_quant_impl(x, weight, weight_scale, x_scale, group_list)


def _outputs(x, m, n):
    return x.new_empty((m, n // 2), dtype=torch.int8), x.new_empty((m,), dtype=torch.float32)


@grouped_matmul_swiglu_quant.register_fake
def _grouped_matmul_swiglu_quant_fake(x, weight, weight_scale, x_scale, group_list):
    m, _, experts, n = _validate_inputs(x, weight, weight_scale, x_scale)
    _validate_groups(group_list, experts)
    return _outputs(x, m, n)


def _grouped_matmul_swiglu_quant_impl(x, weight, weight_scale, x_scale, group_list):
    require_ascend()
    for tensor in (x, weight, weight_scale, x_scale):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError('expected tensor inputs')
    m, k, experts, n = _validate_inputs(x, weight, weight_scale, x_scale)
    _validate_groups(group_list, experts)
    capturing = torch.npu.is_current_stream_capturing()
    ends = None if capturing else _group_ends(group_list, m)
    y, ysc = _outputs(x, m, n)
    if m == 0:
        return y, ysc
    out_cols = n // 2
    groups = group_list.to(device=x.device).contiguous()
    group_dtype = str(groups.dtype).removeprefix('torch.')
    main, requantize, tiles, blocks = get_grouped_matmul_swiglu_quant_kernels(m, k, n, experts, ends, group_dtype)
    args = (x, weight, weight_scale, x_scale.view(m), groups)
    if should_print_kernel_source():
        for kernel in (main, requantize):
            if kernel is not None:
                logger.info('grouped_matmul_swiglu_quant kernel source:\n%s', kernel.get_kernel_source())
    extra = (blocks,) if blocks else ()
    if requantize is None:
        main(*args, y, ysc, *extra)
    else:
        act = torch.empty((m, out_cols), dtype=torch.float32, device=x.device)
        pmax = torch.empty((tiles, m), dtype=torch.float32, device=x.device)
        main(*args, act, pmax, *extra)
        requantize(act, pmax, groups, y, ysc)
    return y, ysc
