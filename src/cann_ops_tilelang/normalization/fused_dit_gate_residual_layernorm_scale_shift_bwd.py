# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.
"""Backward of the fused DiT gate residual LayerNorm with dynamic scale and shift."""

from __future__ import annotations

import logging
import math
import struct
from typing import NamedTuple

import torch

from cann_ops_tilelang.config import get_num_vector_cores, require_ascend, should_print_kernel_source

from .fused_dit_gate_residual_layernorm_scale_shift_bwd_kernel import (
    _plan_num_stages,
    get_fused_dit_gate_residual_layernorm_scale_shift_bwd_kernel,
    max_hidden_size,
)

_LOGGER = logging.getLogger(__name__)
_MIN_NORMAL_FLOAT32 = 1.1754943508222875e-38
_OPT_ARG_DEFAULTS = (None, None, None, 1e-6)

_SCHEMA = (
    '(Tensor grad_norm_out, Tensor grad_residual_out, Tensor x, Tensor residual, '
    'Tensor gate, Tensor scale, Tensor shift, Tensor? gate_bias=None, '
    'Tensor? scale_bias=None, Tensor? shift_bias=None, float eps=1e-6) '
    '-> (Tensor, Tensor, Tensor, Tensor, Tensor, Tensor?, Tensor?, Tensor?)'
)


class _Gradients(NamedTuple):
    """Gradients produced by the operator, in the order they are returned."""

    grad_input: torch.Tensor
    grad_residual: torch.Tensor
    grad_gate: torch.Tensor
    grad_scale: torch.Tensor
    grad_shift: torch.Tensor
    grad_gate_bias: torch.Tensor | None
    grad_scale_bias: torch.Tensor | None
    grad_shift_bias: torch.Tensor | None


def _complete_args(args: tuple) -> tuple:
    if len(args) > len(_OPT_ARG_DEFAULTS):
        raise TypeError(f'expected at most {len(_OPT_ARG_DEFAULTS)} optional arguments, got {len(args)}.')
    offset = len(args)
    return args + _OPT_ARG_DEFAULTS[offset:]


def _check_tensor(name: str, tensor: torch.Tensor, dtype: torch.dtype) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f'{name} must be a torch.Tensor.')
    if tensor.dtype != dtype:
        raise TypeError(f'{name} must use {dtype}, got {tensor.dtype}.')


def _check_row_tensor(name: str, tensor: torch.Tensor, x: torch.Tensor) -> None:
    _check_tensor(name, tensor, torch.bfloat16)
    if tensor.ndim != 3:
        raise ValueError(f'{name} must be 3D [batch, num_rows, hidden], got {tensor.ndim}D.')
    if tensor.shape != x.shape:
        raise ValueError(f'{name} must have shape {tuple(x.shape)}, got {tuple(tensor.shape)}.')
    if not tensor.is_contiguous():
        raise ValueError(f'{name} must be contiguous.')


def _check_modulation(name: str, tensor: torch.Tensor, x: torch.Tensor) -> None:
    """Validate ``gate`` / ``scale`` / ``shift``: bf16 rows viewed with a shared row stride.

    Both the WAN ``temb.chunk(6, dim=2)[i].squeeze(2)`` view (row stride ``6 * hidden``) and an
    ordinary contiguous tensor (row stride ``hidden``) are accepted. The batch stride must be
    ``num_rows * row stride`` so the rows can be flattened into a ``(rows, hidden)`` view.
    """
    _check_tensor(name, tensor, torch.bfloat16)
    if tensor.ndim != 3:
        raise ValueError(f'{name} must be 3D [batch, num_rows, hidden], got {tensor.ndim}D.')
    if tensor.shape != x.shape:
        raise ValueError(f'{name} must have shape {tuple(x.shape)}, got {tuple(tensor.shape)}.')
    if tensor.stride(-1) != 1:
        raise ValueError(f'{name} must have unit last stride, got {tensor.stride(-1)}.')
    if tensor.stride(1) < x.shape[2]:
        raise ValueError(f'{name} row stride must be at least {x.shape[2]}, got {tensor.stride(1)}.')
    if tensor.shape[0] > 1 and tensor.shape[1] > 0 and tensor.stride(0) != tensor.shape[1] * tensor.stride(1):
        raise ValueError(f'{name} batch stride must be num_rows * row stride.')


def _check_bias(name: str, tensor: torch.Tensor | None, x: torch.Tensor) -> None:
    if tensor is None:
        return
    _check_tensor(name, tensor, torch.float32)
    hidden = x.shape[2]
    if tuple(tensor.shape) not in ((hidden,), (1, hidden)):
        raise ValueError(f'{name} must have shape ({hidden},) or (1, {hidden}), got {tuple(tensor.shape)}.')
    if not tensor.is_contiguous():
        raise ValueError(f'{name} must be contiguous.')


def _check_eps(eps: float) -> None:
    if isinstance(eps, bool) or not isinstance(eps, (int, float)):
        raise ValueError(f'eps must be a finite positive number, got {eps}.')
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError(f'eps must be a finite positive number, got {eps}.')
    try:
        eps_f32 = struct.unpack('f', struct.pack('f', float(eps)))[0]
    except OverflowError as error:
        raise ValueError(f'eps must be a finite positive float32 number, got {eps}.') from error
    if not math.isfinite(eps_f32) or eps_f32 < _MIN_NORMAL_FLOAT32:
        raise ValueError(f'eps must be a finite positive float32 number, got {eps}.')


def _validate_inputs(*args) -> None:
    """Metadata-only validation shared by the real and fake implementations."""
    grad_norm_out, grad_residual_out, x, residual, gate, scale, shift, gate_bias, scale_bias, shift_bias, eps = args
    if not isinstance(x, torch.Tensor):
        raise TypeError('x must be a torch.Tensor.')
    if x.ndim != 3:
        raise ValueError(f'x must be 3D [batch, num_rows, hidden], got {x.ndim}D.')
    hidden = x.shape[2]
    if hidden == 0 or hidden % 64 != 0:
        raise ValueError(f'hidden must be a positive multiple of 64, got {hidden}.')
    num_biases = sum(bias is not None for bias in (gate_bias, scale_bias, shift_bias))
    if hidden > max_hidden_size(num_biases):
        raise ValueError(
            f'hidden must not exceed {max_hidden_size(num_biases)} with {num_biases} biases, got {hidden}.'
        )
    if x.shape[0] > 0 and x.shape[1] > 0 and x.shape[0] * x.shape[1] > 2**31 - 1:
        raise ValueError(f'batch * num_rows must fit in int32, got {x.shape[0] * x.shape[1]}.')
    _check_row_tensor('x', x, x)
    _check_row_tensor('grad_norm_out', grad_norm_out, x)
    _check_row_tensor('grad_residual_out', grad_residual_out, x)
    _check_row_tensor('residual', residual, x)
    _check_modulation('gate', gate, x)
    _check_modulation('scale', scale, x)
    _check_modulation('shift', shift, x)
    if not (gate.stride() == scale.stride() == shift.stride()):
        raise ValueError(
            f'gate, scale and shift must share the same strides, '
            f'got {gate.stride()}, {scale.stride()} and {shift.stride()}.'
        )
    _check_bias('gate_bias', gate_bias, x)
    _check_bias('scale_bias', scale_bias, x)
    _check_bias('shift_bias', shift_bias, x)
    _check_eps(eps)


def _allocate_outputs(
    x: torch.Tensor,
    gate_bias: torch.Tensor | None,
    scale_bias: torch.Tensor | None,
    shift_bias: torch.Tensor | None,
) -> _Gradients:
    """Allocate the row gradients and optional bias gradients."""
    return _Gradients(
        grad_input=torch.empty(x.shape, dtype=x.dtype, device=x.device),
        grad_residual=torch.empty(x.shape, dtype=x.dtype, device=x.device),
        grad_gate=torch.empty(x.shape, dtype=x.dtype, device=x.device),
        grad_scale=torch.empty(x.shape, dtype=x.dtype, device=x.device),
        grad_shift=torch.empty(x.shape, dtype=x.dtype, device=x.device),
        grad_gate_bias=None if gate_bias is None else torch.empty_like(gate_bias, dtype=torch.float32),
        grad_scale_bias=None if scale_bias is None else torch.empty_like(scale_bias, dtype=torch.float32),
        grad_shift_bias=None if shift_bias is None else torch.empty_like(shift_bias, dtype=torch.float32),
    )


def _launch_row_grad_kernel(inputs: tuple, grads: _Gradients, partials, placeholder, num_cores, num_rows) -> None:
    grad_norm_out, grad_residual_out, x, residual, gate, scale, shift, gate_bias, scale_bias, shift_bias, eps = inputs
    del shift
    hidden = x.shape[2]
    num_biases = int(gate_bias is not None) + int(scale_bias is not None) + int(shift_bias is not None)
    num_stages = _plan_num_stages(hidden, num_biases)
    kernel = get_fused_dit_gate_residual_layernorm_scale_shift_bwd_kernel(
        hidden=hidden,
        gss_row_stride=gate.stride(1),
        has_gate_bias=gate_bias is not None,
        has_scale_bias=scale_bias is not None,
        has_shift_bias=shift_bias is not None,
        eps=float(eps),
        num_cores=num_cores,
        num_stages=num_stages,
    )
    if should_print_kernel_source():
        _LOGGER.info('%s', kernel.get_kernel_source())
    rows = (num_rows, hidden)
    gate_2d = gate.as_strided(rows, (gate.stride(1), 1), gate.storage_offset())
    scale_2d = scale.as_strided(rows, (gate.stride(1), 1), scale.storage_offset())
    gate_bias_flat = placeholder if gate_bias is None else gate_bias.reshape(hidden)
    scale_bias_flat = placeholder if scale_bias is None else scale_bias.reshape(hidden)
    kernel(
        grad_norm_out.view(rows),
        grad_residual_out.view(rows),
        x.view(rows),
        residual.view(rows),
        gate_2d,
        scale_2d,
        gate_bias_flat,
        scale_bias_flat,
        partials,
        grads.grad_input.view(rows),
        grads.grad_residual.view(rows),
        grads.grad_gate.view(rows),
        grads.grad_scale.view(rows),
        grads.grad_shift.view(rows),
        placeholder if grads.grad_gate_bias is None else grads.grad_gate_bias.reshape(hidden),
        placeholder if grads.grad_scale_bias is None else grads.grad_scale_bias.reshape(hidden),
        placeholder if grads.grad_shift_bias is None else grads.grad_shift_bias.reshape(hidden),
    )


def _launch_scale_shift_backward_kernels(inputs: tuple, grads: _Gradients) -> None:
    """Launch the single backward kernel.

    The kernel computes row gradients, writes per-core fp32 bias-gradient partials, syncs
    all cores, and reduces the partials in a fixed core order inside the same kernel.
    """
    x = inputs[2]
    batch, rows_per_batch, hidden = x.shape
    num_rows = batch * rows_per_batch
    num_cores = get_num_vector_cores()
    partials = torch.empty((num_cores, 3, hidden), dtype=torch.float32, device=x.device)
    placeholder = torch.empty((hidden,), dtype=torch.float32, device=x.device)
    _launch_row_grad_kernel(inputs, grads, partials, placeholder, num_cores, num_rows)


def _run_scale_shift_backward(*args) -> _Gradients:
    """Validate, allocate the outputs and launch the kernels on an Ascend NPU."""
    require_ascend()
    _validate_inputs(*args)
    x = args[2]
    grads = _allocate_outputs(x, args[7], args[8], args[9])
    _launch_scale_shift_backward_kernels(args, grads)
    return grads


@torch.library.custom_op(
    'cann_ops_tilelang::fused_dit_gate_residual_layernorm_scale_shift_bwd',
    mutates_args=(),
    schema=_SCHEMA,
)
def fused_dit_gate_residual_layernorm_scale_shift_bwd(
    grad_norm_out, grad_residual_out, x, residual, gate, scale, shift, *args
) -> _Gradients:
    """Backward of ``fused_dit_gate_residual_layernorm_scale_shift``.

    Returns ``(grad_input, grad_residual, grad_gate, grad_scale, grad_shift,
    grad_gate_bias, grad_scale_bias, grad_shift_bias)``.
    """
    optional = _complete_args(args)
    return _run_scale_shift_backward(grad_norm_out, grad_residual_out, x, residual, gate, scale, shift, *optional)


@fused_dit_gate_residual_layernorm_scale_shift_bwd.register_fake
def _fused_dit_gate_residual_layernorm_scale_shift_bwd_fake(
    grad_norm_out, grad_residual_out, x, residual, gate, scale, shift, *args
) -> _Gradients:
    completed = (grad_norm_out, grad_residual_out, x, residual, gate, scale, shift, *_complete_args(args))
    _validate_inputs(*completed)
    return _allocate_outputs(x, completed[7], completed[8], completed[9])
