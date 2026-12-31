# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import logging

import torch

from cann_ops_tilelang.config import get_num_ai_cores, require_ascend, should_print_kernel_source

from .weight_quant_batch_matmul_kernel import get_weight_quant_batch_matmul_kernel

logger = logging.getLogger(__name__)

_DTYPES = ('float16', 'bfloat16')


def _prepare_columns(x, antiquant_scale, antiquant_offset, bias, n, dtype):
    if antiquant_scale.numel() != n:
        raise ValueError(f'antiquant_scale must have {n} elements')
    if str(antiquant_scale.dtype).replace('torch.', '') != dtype:
        raise ValueError('antiquant_scale dtype must match x')
    scale = antiquant_scale.reshape(n)
    has_offset = antiquant_offset is not None
    has_bias = bias is not None
    offset = scale
    if has_offset:
        if antiquant_offset.numel() != n:
            raise ValueError(f'antiquant_offset must have {n} elements')
        if str(antiquant_offset.dtype).replace('torch.', '') != dtype:
            raise ValueError('antiquant_offset dtype must match x')
        offset = antiquant_offset.reshape(n)
    # The no-bias specialization never reads this argument. Match the scale view's dtype.
    bias_arg, bias_dtype = scale, dtype
    if has_bias:
        bias_dtype = 'float16' if dtype == 'float16' else 'float32'
        if bias.numel() != n:
            raise ValueError(f'bias must have {n} elements')
        got = str(bias.dtype).replace('torch.', '')
        if got != bias_dtype:
            raise ValueError(f'bias dtype must be {bias_dtype} for x={dtype}, got {got}')
        bias_arg = bias.reshape(n)
    return scale, offset, bias_arg, bias_dtype


def _validate_inputs(x, weight, antiquant_scale, antiquant_offset, bias):
    inputs = [x, weight, antiquant_scale]
    if antiquant_offset is not None:
        inputs.append(antiquant_offset)
    if bias is not None:
        inputs.append(bias)
    for tensor in inputs:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError('expected tensor inputs')
    dtype = str(x.dtype).replace('torch.', '')
    if dtype not in _DTYPES:
        raise ValueError(f'unsupported dtype {dtype}, expect float16/bfloat16')
    if x.ndim != 2 or weight.ndim != 2:
        raise ValueError('x and weight must be matrices')
    if not all(t.is_contiguous() for t in inputs):
        raise ValueError('inputs must be contiguous')
    return dtype


@torch.library.custom_op('cann_ops_tilelang::weight_quant_batch_matmul', mutates_args=())
def weight_quant_batch_matmul(
    x: torch.Tensor,
    weight: torch.Tensor,
    antiquant_scale: torch.Tensor,
    antiquant_offset: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize int8 weights per column and multiply, optionally adding bias."""
    return _weight_quant_batch_matmul_impl(x, weight, antiquant_scale, antiquant_offset, bias)


def _prepare_inputs(x, weight, antiquant_scale, antiquant_offset, bias):
    dtype = _validate_inputs(x, weight, antiquant_scale, antiquant_offset, bias)
    m, k = x.shape
    weight_k, n = weight.shape
    if k != weight_k:
        raise ValueError(f'x k={k} != weight k={weight_k}')
    if str(weight.dtype).replace('torch.', '') != 'int8':
        raise ValueError('weight must be int8')
    columns = _prepare_columns(x, antiquant_scale, antiquant_offset, bias, n, dtype)
    valid_columns = n > 0 and n % 64 == 0
    valid_inner = k > 0 and k % 256 == 0
    if not valid_columns or not valid_inner or m > 128:
        raise ValueError(f'unsupported shape m={m}, k={k}, n={n}')
    return dtype, columns


@weight_quant_batch_matmul.register_fake
def _weight_quant_batch_matmul_fake(x, weight, antiquant_scale, antiquant_offset=None, bias=None):
    _prepare_inputs(x, weight, antiquant_scale, antiquant_offset, bias)
    return x.new_empty((x.shape[0], weight.shape[1]))


def _weight_quant_batch_matmul_impl(x, weight, antiquant_scale, antiquant_offset, bias):
    require_ascend()
    dtype, columns = _prepare_inputs(x, weight, antiquant_scale, antiquant_offset, bias)
    scale, offset, bias_arg, bias_dtype = columns
    m, k = x.shape
    n = weight.shape[1]
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    if m == 0:
        return y
    kernel = get_weight_quant_batch_matmul_kernel(
        dtype,
        bias_dtype,
        m,
        n,
        k,
        antiquant_offset is not None,
        bias is not None,
        get_num_ai_cores(),
    )
    if should_print_kernel_source():
        logger.info('weight_quant_batch_matmul kernel source:\n%s', kernel.get_kernel_source())
    kernel(x, weight, scale, offset, bias_arg, y)
    return y
