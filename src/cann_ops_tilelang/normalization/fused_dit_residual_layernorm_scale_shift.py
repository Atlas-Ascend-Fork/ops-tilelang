# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Fused DiT residual + LayerNorm + adaLN scale/shift for Ascend 950.

Semantics (per row of ``[batch, seqlen, 3072]``, FP32 math, BF16 outputs):

.. code-block:: text

    residual_out = residual + input_tensor * input_scale   # residual / input_scale optional
    norm_out     = LayerNorm(residual_out) * (1 + scale + scale_bias) + (shift + shift_bias)

``fused_dit_residual_layernorm_scale_shift`` returns BF16 outputs.
``fused_dit_residual_layernorm_scale_shift_quant`` additionally supports NVFP4
(E2M1 + E4M3 per-16 block scales) or MXFP8 (E4M3 + E8M0 per-32 block scales)
quantized ``norm_out`` (int32 packed) and returns the 128x4 swizzled scale
factors, following the reference operator layout.
"""

import logging
import math
import struct
from typing import NamedTuple

import torch

from cann_ops_tilelang.config import get_num_vector_cores, require_ascend, should_print_kernel_source

from .fused_dit_residual_layernorm_scale_shift_kernel import (
    OUTPUT_BF16,
    OUTPUT_MXFP8,
    OUTPUT_NVFP4,
    get_fused_dit_residual_layernorm_scale_shift_kernel,
)

_SUPPORTED_HIDDEN_DIM = 3072

_LOGGER = logging.getLogger(__name__)
_MIN_NORMAL_FLOAT32 = 1.1754943508222875e-38


def _select_output_format(use_nvfp4: bool, use_mxfp8: bool) -> int:
    if use_nvfp4 and use_mxfp8:
        raise ValueError('NVFP4 and MXFP8 outputs cannot be requested together')
    if use_nvfp4:
        return OUTPUT_NVFP4
    if use_mxfp8:
        return OUTPUT_MXFP8
    return OUTPUT_BF16


def _expect_tensor(value, name: str) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f'{name} must be a torch.Tensor, got {type(value).__name__}')


def _check_scale_shift(tensor: torch.Tensor, input_tensor: torch.Tensor, name: str) -> None:
    """Validate a scale/shift tensor: 2D or 3D, last stride 1, row stride d or 6 * d."""
    hidden = input_tensor.shape[2]
    if tensor.ndim not in (2, 3):
        raise ValueError(f'{name} rank must be 2 or 3, got {tensor.ndim}')
    if tensor.shape[-1] != hidden:
        raise ValueError(f'{name} width must equal hidden size {hidden}, got {tensor.shape[-1]}')
    if tensor.dtype is not torch.bfloat16:
        raise ValueError(f'{name} dtype must be torch.bfloat16, got {tensor.dtype}')
    if tensor.ndim == 3:
        expected_prefix = (input_tensor.shape[0], input_tensor.shape[1])
        if tuple(tensor.shape[:2]) != expected_prefix:
            raise ValueError(f'{name} leading shape must be {expected_prefix}, got {tuple(tensor.shape[:2])}')
    else:
        if input_tensor.shape[0] != 1 or tensor.shape[0] != input_tensor.shape[1]:
            raise ValueError(
                f'2D {name} shape {tuple(tensor.shape)} is only valid for batch 1 and {input_tensor.shape[1]} rows'
            )
    if tensor.numel() == 0:
        return
    if tensor.stride(-1) != 1:
        raise ValueError(f'{name} last-dimension stride must be 1, got {tensor.stride(-1)}')
    row_stride = tensor.stride(1) if tensor.ndim == 3 else tensor.stride(0)
    if row_stride not in (hidden, 6 * hidden):
        raise ValueError(f'{name} row stride must be {hidden} or {6 * hidden}, got {row_stride}')
    if tensor.ndim == 3 and tensor.shape[0] > 1 and tensor.shape[1] > 0:
        batch_stride = tensor.shape[1] * row_stride
        if tensor.stride(0) != batch_stride:
            raise ValueError(f'{name} batch stride must be {batch_stride}, got {tensor.stride(0)}')


def _check_bias(tensor: torch.Tensor | None, input_tensor: torch.Tensor, name: str) -> None:
    if tensor is None:
        return
    hidden = input_tensor.shape[2]
    if tensor.ndim not in (1, 2):
        raise ValueError(f'{name} rank must be 1 or 2, got {tensor.ndim}')
    if tensor.shape[-1] != hidden:
        raise ValueError(f'{name} width must equal hidden size {hidden}, got {tensor.shape[-1]}')
    if tensor.dtype is not torch.float32:
        raise ValueError(f'{name} dtype must be torch.float32, got {tensor.dtype}')


def _check_scale_tensor(tensor: torch.Tensor | None, name: str) -> None:
    if tensor is None:
        return
    if tuple(tensor.shape) != (1,):
        raise ValueError(f'{name} shape must be (1,), got {tuple(tensor.shape)}')
    if tensor.dtype is not torch.float32:
        raise ValueError(f'{name} dtype must be torch.float32, got {tensor.dtype}')


def _check_epsilon(epsilon: float) -> None:
    if isinstance(epsilon, bool) or not isinstance(epsilon, (int, float)):
        raise ValueError(f'epsilon must be a finite positive scalar, got {epsilon}')
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError(f'epsilon must be a finite positive scalar, got {epsilon}')
    try:
        epsilon_f32 = struct.unpack('f', struct.pack('f', float(epsilon)))[0]
    except OverflowError as error:
        raise ValueError(f'epsilon must be a finite positive float32 scalar, got {epsilon}') from error
    if not math.isfinite(epsilon_f32) or epsilon_f32 < _MIN_NORMAL_FLOAT32:
        raise ValueError(f'epsilon must be a finite positive float32 scalar, got {epsilon}')


def _check_size_limits(batch: int, seqlen: int, hidden_dim: int) -> None:
    if batch > 2**31 - 1:
        raise ValueError(f'batch size exceeds int32 range: {batch}')
    if seqlen > 2**31 - 1:
        raise ValueError(f'sequence length exceeds int32 range: {seqlen}')
    if batch * seqlen > 2**31 - 1:
        raise ValueError(f'row count exceeds int32 range: {batch * seqlen}')
    if batch * seqlen * hidden_dim > 2**31 - 1:
        raise ValueError(f'element count exceeds int32 range: {batch * seqlen * hidden_dim}')
    if seqlen * 6 * hidden_dim > 2**31 - 1:
        raise ValueError(f'scale/shift row span exceeds int32 range: {seqlen * 6 * hidden_dim}')


def _check_input_tensor(input_tensor: torch.Tensor) -> None:
    _expect_tensor(input_tensor, 'input_tensor')
    if input_tensor.dtype is not torch.bfloat16:
        raise ValueError(f'input_tensor dtype must be torch.bfloat16, got {input_tensor.dtype}')
    if not input_tensor.is_contiguous():
        raise ValueError('input_tensor layout must be contiguous')
    if input_tensor.ndim != 3:
        raise ValueError(f'input_tensor rank must be 3 [batch, seqlen, hidden], got {input_tensor.ndim}')
    hidden_dim = input_tensor.shape[2]
    if hidden_dim != _SUPPORTED_HIDDEN_DIM:
        raise ValueError(f'unsupported hidden size {hidden_dim}; only {_SUPPORTED_HIDDEN_DIM} is supported')
    batch = input_tensor.shape[0]
    seqlen = input_tensor.shape[1]
    _check_size_limits(batch, seqlen, hidden_dim)


def _check_residual_tensor(residual: torch.Tensor | None, input_tensor: torch.Tensor) -> None:
    if residual is None:
        return
    _expect_tensor(residual, 'residual')
    if tuple(residual.shape) != tuple(input_tensor.shape):
        raise ValueError(
            f'residual shape {tuple(residual.shape)} differs from input_tensor shape {tuple(input_tensor.shape)}'
        )
    if residual.dtype is not torch.bfloat16:
        raise ValueError(f'residual dtype must be torch.bfloat16, got {residual.dtype}')
    if not residual.is_contiguous():
        raise ValueError('residual layout must be contiguous')


def _check_operator_inputs(
    input_tensor: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    residual: torch.Tensor | None,
    scale_bias: torch.Tensor | None,
    shift_bias: torch.Tensor | None,
    epsilon: float,
    use_nvfp4: bool,
    use_mxfp8: bool,
    scaling_factors: tuple[torch.Tensor | None, torch.Tensor | None],
) -> int:
    """Metadata-only validation shared by real and fake implementations."""
    output_format = _select_output_format(use_nvfp4, use_mxfp8)
    global_scaling_factor, input_global_scaling_factor = scaling_factors
    _check_epsilon(epsilon)
    _check_input_tensor(input_tensor)
    _check_residual_tensor(residual, input_tensor)
    _expect_tensor(scale, 'scale')
    _expect_tensor(shift, 'shift')
    _check_scale_shift(scale, input_tensor, 'scale')
    _check_scale_shift(shift, input_tensor, 'shift')
    _check_bias(scale_bias, input_tensor, 'scale_bias')
    _check_bias(shift_bias, input_tensor, 'shift_bias')
    if use_nvfp4 and global_scaling_factor is None:
        raise ValueError('NVFP4 output needs global_scaling_factor')
    _check_scale_tensor(global_scaling_factor, 'global_scaling_factor')
    _check_scale_tensor(input_global_scaling_factor, 'input_global_scaling_factor')
    return output_format


class _CommonInputs(NamedTuple):
    input_tensor: torch.Tensor
    scale: torch.Tensor
    shift: torch.Tensor
    residual: torch.Tensor | None
    scale_bias: torch.Tensor | None
    shift_bias: torch.Tensor | None


def _validate_common(
    common: _CommonInputs,
    epsilon: float,
    use_nvfp4: bool,
    use_mxfp8: bool,
    scaling_factors: tuple[torch.Tensor | None, torch.Tensor | None],
) -> int:
    return _check_operator_inputs(
        common.input_tensor,
        common.scale,
        common.shift,
        common.residual,
        common.scale_bias,
        common.shift_bias,
        epsilon,
        use_nvfp4,
        use_mxfp8,
        scaling_factors,
    )


def _allocate_outputs(
    input_tensor: torch.Tensor, output_format: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    batch, seqlen, hidden = input_tensor.shape
    device = input_tensor.device
    residual_out = torch.empty_like(input_tensor)
    if output_format == OUTPUT_BF16:
        norm_out = torch.empty((batch, seqlen, hidden), dtype=torch.bfloat16, device=device)
        return residual_out, norm_out, torch.empty(0, dtype=torch.uint8, device=device)
    m_tiles = (seqlen + 127) // 128
    if output_format == OUTPUT_NVFP4:
        packed_cols = hidden // 8
        k_tiles = (hidden + 63) // 64
    else:
        packed_cols = hidden // 4
        k_tiles = (hidden + 127) // 128
    norm_out = torch.empty((batch, seqlen, packed_cols), dtype=torch.int32, device=device)
    sf_out = torch.empty((batch, m_tiles, k_tiles, 32, 4, 4), dtype=torch.uint8, device=device)
    return residual_out, norm_out, sf_out


class _ScaleShiftArgs(NamedTuple):
    scale: torch.Tensor
    shift: torch.Tensor
    scale_stride_s: int
    shift_stride_s: int


def _normalize_scale_shift(scale: torch.Tensor, shift: torch.Tensor) -> _ScaleShiftArgs:
    scale_arg = scale.unsqueeze(0) if scale.ndim == 2 else scale
    shift_arg = shift.unsqueeze(0) if shift.ndim == 2 else shift
    scale_stride_s = scale.stride(1) if scale.ndim == 3 else scale.stride(0)
    shift_stride_s = shift.stride(1) if shift.ndim == 3 else shift.stride(0)
    return _ScaleShiftArgs(scale_arg, shift_arg, scale_stride_s, shift_stride_s)


def _prepare_quant_outputs(norm_out, sf_out, batch_size, num_rows, output_format, device):
    if output_format == OUTPUT_BF16:
        num_m_tiles = (num_rows + 127) // 128
        norm_out_arg = norm_out
        sf_out_arg = torch.empty(batch_size, num_m_tiles, 1, 32, 4, dtype=torch.int32, device=device)
    elif output_format == OUTPUT_MXFP8:
        norm_out_arg = norm_out.view(torch.float8_e4m3fn)
        sf_out_arg = sf_out.view(torch.int32).squeeze(-1)
    else:
        norm_out_arg = norm_out.view(torch.int8)
        sf_out_arg = sf_out.view(torch.int32).squeeze(-1)
    return norm_out_arg, sf_out_arg


def _launch(
    input_tensor: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    residual: torch.Tensor | None,
    scale_bias: torch.Tensor | None,
    shift_bias: torch.Tensor | None,
    epsilon: float,
    output_format: int,
    global_scaling_factor: torch.Tensor | None,
    input_global_scaling_factor: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    require_ascend()
    residual_out, norm_out, sf_out = _allocate_outputs(input_tensor, output_format)
    if input_tensor.numel() == 0:
        return residual_out, norm_out, sf_out
    device = input_tensor.device
    d = _SUPPORTED_HIDDEN_DIM
    batch_size, num_rows, _ = input_tensor.shape
    scale_arg, shift_arg, scale_stride_s, shift_stride_s = _normalize_scale_shift(scale, shift)
    kernel = get_fused_dit_residual_layernorm_scale_shift_kernel(
        d,
        residual is not None,
        input_global_scaling_factor is not None,
        output_format,
        scale_stride_s,
        shift_stride_s,
        get_num_vector_cores(),
        scale_bias is not None,
        shift_bias is not None,
    )
    if should_print_kernel_source():
        _LOGGER.info('%s', kernel.get_kernel_source())
    empty_bias = torch.empty(d, dtype=torch.float32, device=device)
    empty_scale = torch.empty(1, dtype=torch.float32, device=device)
    scale_bias_arg = scale_bias.reshape(d) if scale_bias is not None else empty_bias
    shift_bias_arg = shift_bias.reshape(d) if shift_bias is not None else empty_bias
    global_scale_arg = global_scaling_factor.reshape(1) if global_scaling_factor is not None else empty_scale
    input_scale_arg = input_global_scaling_factor.reshape(1) if input_global_scaling_factor is not None else empty_scale
    norm_out_arg, sf_out_arg_i32 = _prepare_quant_outputs(norm_out, sf_out, batch_size, num_rows, output_format, device)
    res_arg = residual if residual is not None else input_tensor
    kernel(
        input_tensor,
        res_arg,
        scale_arg,
        shift_arg,
        scale_bias_arg,
        shift_bias_arg,
        residual_out,
        norm_out_arg,
        sf_out_arg_i32,
        float(epsilon),
        global_scale_arg,
        input_scale_arg,
    )
    return residual_out, norm_out, sf_out


_FUSED_DIT_LN_SCHEMA = (
    '(Tensor input_tensor, Tensor scale, Tensor shift, Tensor? residual=None, '
    'Tensor? scale_bias=None, Tensor? shift_bias=None, float epsilon=1e-06, '
    'Tensor? input_global_scaling_factor=None) -> (Tensor, Tensor)'
)

_FUSED_DIT_LN_QUANT_SCHEMA = (
    '(Tensor input_tensor, Tensor scale, Tensor shift, Tensor? residual=None, '
    'Tensor? scale_bias=None, Tensor? shift_bias=None, float epsilon=1e-06, '
    'bool use_nvfp4=False, bool use_mxfp8=False, Tensor? global_scaling_factor=None, '
    'Tensor? input_global_scaling_factor=None) -> (Tensor, Tensor, Tensor)'
)


@torch.library.custom_op(
    'cann_ops_tilelang::fused_dit_residual_layernorm_scale_shift',
    mutates_args=(),
    schema=_FUSED_DIT_LN_SCHEMA,
)
def fused_dit_residual_layernorm_scale_shift(
    input_tensor: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    residual: torch.Tensor | None = None,
    scale_bias: torch.Tensor | None = None,
    shift_bias: torch.Tensor | None = None,
    epsilon: float = 1e-6,
    input_global_scaling_factor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused residual + LayerNorm + adaLN scale/shift for DiT self-attention (BF16).

    ``residual_out = residual + input_tensor * input_global_scaling_factor`` (optional terms)
    and ``norm_out = LayerNorm(residual_out) * (1 + scale + scale_bias) + (shift + shift_bias)``.
    ``scale``/``shift`` accept contiguous row stride ``d`` or the WAN
    ``temb.chunk(6, dim=2)`` stride ``6 * d``. ``input_tensor``/``residual`` are
    ``[batch, seqlen, 3072]`` BF16 contiguous; ``scale_bias``/``shift_bias`` are
    optional FP32 ``[3072]`` or ``[1, 3072]``; ``input_global_scaling_factor`` is
    optional FP32 ``(1,)``. Returns ``(residual_out, norm_out)`` in BF16.
    """
    common = _CommonInputs(input_tensor, scale, shift, residual, scale_bias, shift_bias)
    output_format = _validate_common(common, epsilon, False, False, (None, input_global_scaling_factor))
    residual_out, norm_out, _ = _launch(
        input_tensor,
        scale,
        shift,
        residual,
        scale_bias,
        shift_bias,
        epsilon,
        output_format,
        None,
        input_global_scaling_factor,
    )
    return residual_out, norm_out


# fmt: off
@fused_dit_residual_layernorm_scale_shift.register_fake
def _fused_dit_residual_layernorm_scale_shift_fake(
    input_tensor: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor,
    residual: torch.Tensor | None = None, scale_bias: torch.Tensor | None = None,
    shift_bias: torch.Tensor | None = None, epsilon: float = 1e-6,
    input_global_scaling_factor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # fmt: on
    common = _CommonInputs(input_tensor, scale, shift, residual, scale_bias, shift_bias)
    output_format = _validate_common(common, epsilon, False, False, (None, input_global_scaling_factor))
    residual_out, norm_out, _ = _allocate_outputs(input_tensor, output_format)
    return residual_out, norm_out


class _QuantArgs(NamedTuple):
    residual: torch.Tensor | None
    scale_bias: torch.Tensor | None
    shift_bias: torch.Tensor | None
    epsilon: float
    use_nvfp4: bool
    use_mxfp8: bool
    global_scaling_factor: torch.Tensor | None
    input_global_scaling_factor: torch.Tensor | None


_QUANT_ARG_DEFAULTS = (None, None, None, 1e-6, False, False, None, None)


def _validate_quant(input_tensor, scale, shift, args):
    offset = len(args)
    values = tuple(args) + _QUANT_ARG_DEFAULTS[offset:]
    parsed = _QuantArgs(*values)
    common = _CommonInputs(input_tensor, scale, shift, parsed.residual, parsed.scale_bias, parsed.shift_bias)
    scaling = (parsed.global_scaling_factor, parsed.input_global_scaling_factor)
    output_format = _validate_common(common, parsed.epsilon, parsed.use_nvfp4, parsed.use_mxfp8, scaling)
    return parsed, output_format


@torch.library.custom_op(
    'cann_ops_tilelang::fused_dit_residual_layernorm_scale_shift_quant',
    mutates_args=(),
    schema=_FUSED_DIT_LN_QUANT_SCHEMA,
)
def fused_dit_residual_layernorm_scale_shift_quant(
    input_tensor: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *args,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused residual + LayerNorm + adaLN scale/shift with MXFP8 / NVFP4 output.

    ``residual_out`` is BF16; ``norm_out`` is the quantized LayerNorm result
    packed into int32 (NVFP4 ``[b, s, d // 8]``, MXFP8 ``[b, s, d // 4]``);
    ``sf_out`` holds the 128x4 swizzled uint8 block scale factors. ``use_nvfp4``
    and ``use_mxfp8`` are mutually exclusive; NVFP4 requires
    ``global_scaling_factor`` FP32 ``(1,)``.
    """
    parsed, output_format = _validate_quant(input_tensor, scale, shift, args)
    return _launch(
        input_tensor,
        scale,
        shift,
        parsed.residual,
        parsed.scale_bias,
        parsed.shift_bias,
        parsed.epsilon,
        output_format,
        parsed.global_scaling_factor,
        parsed.input_global_scaling_factor,
    )


@fused_dit_residual_layernorm_scale_shift_quant.register_fake
def _fused_dit_residual_layernorm_scale_shift_quant_fake(
    input_tensor: torch.Tensor,
    scale: torch.Tensor,
    shift: torch.Tensor,
    *args,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    _, output_format = _validate_quant(input_tensor, scale, shift, args)
    return _allocate_outputs(input_tensor, output_format)
