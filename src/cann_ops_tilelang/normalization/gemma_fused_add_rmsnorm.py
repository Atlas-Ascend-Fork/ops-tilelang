# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Public interface for the Gemma fused add + RMSNorm operator."""

from __future__ import annotations

import logging
import math
import struct

import torch

from cann_ops_tilelang.config import get_num_vector_cores, require_ascend, should_print_kernel_source

from .gemma_fused_add_rmsnorm_kernel import (
    _DTYPE_BYTES,
    derive_tiling,
    get_gemma_fused_add_rmsnorm_kernel,
    pad_to_vector_lanes,
)

_LOGGER = logging.getLogger(__name__)
_MIN_NORMAL_FLOAT32 = 1.1754943508222875e-38

_TORCH_TO_TL = {
    torch.float32: 'float32',
    torch.float16: 'float16',
    torch.bfloat16: 'bfloat16',
}


def _validate_gemma_fused_add_rmsnorm(
    input_tensor: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float
) -> None:
    if input_tensor.dim() != 2:
        raise ValueError(f'input_tensor must be 2D [M, D], got shape {tuple(input_tensor.shape)}')
    d = input_tensor.shape[1]
    if input_tensor.dtype not in _TORCH_TO_TL:
        raise ValueError(f'unsupported dtype {input_tensor.dtype}; expected float32 / float16 / bfloat16')
    if residual.shape != input_tensor.shape or residual.dtype != input_tensor.dtype:
        raise ValueError('residual must match input_tensor shape and dtype')
    if weight.shape != (d,) or weight.dtype != input_tensor.dtype:
        raise ValueError(f'weight must have shape ({d},) and dtype {input_tensor.dtype}')
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise ValueError(f'eps must be a finite positive number, got {eps}')
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError(f'eps must be a finite positive number, got {eps}')
    try:
        eps_f32 = struct.unpack('f', struct.pack('f', float(eps)))[0]
    except OverflowError as error:
        raise ValueError(f'eps must be a finite positive float32 number, got {eps}') from error
    if not math.isfinite(eps_f32) or eps_f32 < _MIN_NORMAL_FLOAT32:
        raise ValueError(f'eps must be a finite positive float32 number, got {eps}')


def _gemma_fused_add_rmsnorm_impl(
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> None:
    _validate_gemma_fused_add_rmsnorm(input_tensor, residual, weight, eps)
    require_ascend()
    m, d = input_tensor.shape
    if m == 0 or d == 0:
        return
    # The kernel needs contiguous memory; non-contiguous tensors are copied in and written back.
    x = input_tensor if input_tensor.is_contiguous() else input_tensor.contiguous()
    res = residual if residual.is_contiguous() else residual.contiguous()
    w = weight if weight.is_contiguous() else weight.contiguous()
    num_cores = get_num_vector_cores()
    bm_ub, num_stages = derive_tiling(pad_to_vector_lanes(d), _DTYPE_BYTES[_TORCH_TO_TL[x.dtype]])
    block_m = min(bm_ub, max(1, -(-m // num_cores)))
    kernel = get_gemma_fused_add_rmsnorm_kernel(m, d, _TORCH_TO_TL[x.dtype], eps, block_m, num_stages, num_cores)
    if should_print_kernel_source():
        _LOGGER.info('%s', kernel.get_kernel_source())
    kernel(x, res, w)
    if x is not input_tensor:
        input_tensor.copy_(x)
    if res is not residual:
        residual.copy_(res)


@torch.library.custom_op('cann_ops_tilelang::gemma_fused_add_rmsnorm', mutates_args=('input_tensor', 'residual'))
def gemma_fused_add_rmsnorm(
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    """Gemma-style fused residual add and RMSNorm, applied in place.

    Per row of the inputs::

        summed       = fp32(input_tensor) + fp32(residual)
        residual     <- cast_T(summed)
        input_tensor <- cast_T(summed * rsqrt(mean(summed * summed) + eps) * (1 + fp32(weight)))

    Args:
        input_tensor: ``[M, D]`` NPU tensor with dtype float32, float16 or bfloat16.
        residual: tensor matching ``input_tensor`` in shape and dtype.
        weight: ``[D]`` tensor matching ``input_tensor`` in dtype; raw weight, without +1.
        eps: positive finite stabilization term applied after the mean square is divided by ``D``.

    ``M`` and ``D`` may be any non-negative integers. When either is zero the
    call returns immediately without launching the kernel. Arbitrary strides are
    accepted: non-contiguous tensors are copied to contiguous storage for the
    kernel and the results are copied back afterwards.

    Both ``input_tensor`` and ``residual`` are mutated and ``None`` is returned.

    With a compatible torch_npu runtime, the operator can be captured by
    ``torch.compile(..., backend='npugraph_ex', fullgraph=True, dynamic=False)``.
    The compiled path keeps the operator opaque through its fake implementation,
    so tracing never compiles or launches the TileLang kernel. Shapes specialize
    at compilation time. No autograd formula is registered for this operator.
    """
    _gemma_fused_add_rmsnorm_impl(input_tensor, residual, weight, eps)


@gemma_fused_add_rmsnorm.register_fake
def _gemma_fused_add_rmsnorm_fake(input_tensor, residual, weight, eps=1e-6) -> None:
    _validate_gemma_fused_add_rmsnorm(input_tensor, residual, weight, eps)
