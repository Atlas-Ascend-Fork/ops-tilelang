# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Explicit BF16 backward for the DiT gated residual LayerNorm.

All tensor inputs use ND physical format; FRACTAL_NZ is not supported.
Device consistency is checked by TileLang, without operator-level switching.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch

from cann_ops_tilelang.config import get_num_vector_cores, require_ascend, should_print_kernel_source

from .fused_dit_gate_residual_layernorm import (
    _flatten_gate_bias,
    _validate_dit_ln_inputs,
)
from .fused_dit_gate_residual_layernorm_bwd_kernel import (
    MAX_DIT_BWD_HIDDEN,
    get_dit_bwd_parameter_outputs_kernel,
    get_dit_bwd_workspace_kernel,
    get_fused_dit_gate_residual_layernorm_gamma_beta_bwd_kernel,
)

_LOGGER = logging.getLogger(__name__)


def _dit_ln_check_grad_output(grad, input_tensor, name) -> None:
    if not isinstance(grad, torch.Tensor):
        raise ValueError(f'{name} must be a torch.Tensor.')
    if tuple(grad.shape) != tuple(input_tensor.shape):
        raise ValueError(f'{name} shape {tuple(grad.shape)} must match input_tensor shape {tuple(input_tensor.shape)}.')
    if grad.dtype != torch.bfloat16:
        raise ValueError(f'{name} must be bfloat16, got {grad.dtype}.')
    if not grad.is_contiguous():
        raise ValueError(f'{name} must be contiguous.')
    if grad.stride(-1) != 1:
        raise ValueError(f'{name} must have unit stride on the last dimension.')


class _BackwardInputs(NamedTuple):
    input_tensor: torch.Tensor
    residual: torch.Tensor
    gate: torch.Tensor
    gamma: torch.Tensor
    beta: torch.Tensor
    gate_bias: torch.Tensor | None
    input_scale: torch.Tensor | None
    hidden: int


def _validate_dit_ln_bwd_inputs(grad_residual_out, grad_norm_out, forward_inputs, gate_bias, input_scale):
    """Validate gradients and the forward input group shared by real/fake execution."""
    input_tensor, residual, gate, gamma, beta = forward_inputs
    d = _validate_dit_ln_inputs(
        input_tensor, residual, gate, gamma, beta, gate_bias, input_global_scaling_factor=input_scale
    )
    if d > MAX_DIT_BWD_HIDDEN:
        raise ValueError(f'backward hidden must be at most {MAX_DIT_BWD_HIDDEN}, got {d}')
    _dit_ln_check_grad_output(grad_residual_out, input_tensor, 'grad_residual_out')
    _dit_ln_check_grad_output(grad_norm_out, input_tensor, 'grad_norm_out')
    return _BackwardInputs(input_tensor, residual, gate, gamma, beta, gate_bias, input_scale, d)


class _BackwardOutputs(NamedTuple):
    grad_input: torch.Tensor
    grad_residual: torch.Tensor
    grad_gate: torch.Tensor
    grad_gate_bias: torch.Tensor | None
    grad_gamma: torch.Tensor
    grad_beta: torch.Tensor


def _dit_ln_bwd_alloc(input_tensor, gate_bias):
    device = input_tensor.device
    d = input_tensor.shape[2]
    grad_input = torch.empty(tuple(input_tensor.shape), dtype=torch.bfloat16, device=device)
    grad_residual = torch.empty_like(grad_input)
    grad_gate = torch.empty_like(grad_input)
    grad_gamma = torch.empty((d,), dtype=torch.float32, device=device)
    grad_beta = torch.empty((d,), dtype=torch.float32, device=device)
    grad_gate_bias = (
        None if gate_bias is None else torch.empty(tuple(gate_bias.shape), dtype=torch.float32, device=device)
    )
    return _BackwardOutputs(grad_input, grad_residual, grad_gate, grad_gate_bias, grad_gamma, grad_beta)


def _get_dit_ln_bwd_kernel(inputs, epsilon, grad_residual_out, grad_norm_out):
    d = inputs.hidden
    # Match the flattened launch views, including unused singleton strides.
    return get_fused_dit_gate_residual_layernorm_gamma_beta_bwd_kernel(
        d,
        float(epsilon),
        inputs.gate_bias is not None,
        input_stride_s=inputs.input_tensor.view(-1, d).stride(0),
        residual_stride_s=inputs.residual.view(-1, d).stride(0),
        gate_stride_s=inputs.gate.stride(1),
        grad_residual_out_stride_s=grad_residual_out.view(-1, d).stride(0),
        grad_norm_out_stride_s=grad_norm_out.view(-1, d).stride(0),
        num_cores=get_num_vector_cores(),
        has_input_scale=inputs.input_scale is not None,
    )


def _prepare_dit_ln_bwd_workspaces(inputs):
    d = inputs.hidden
    params = torch.empty((2 * d + 1,), dtype=torch.float32, device=inputs.input_tensor.device)
    grad_params = torch.empty((3, d), dtype=torch.float32, device=inputs.input_tensor.device)
    bias = _flatten_gate_bias(inputs.gate_bias, d)
    scale = inputs.gamma[:1] if inputs.input_scale is None else inputs.input_scale.reshape(1)
    get_dit_bwd_workspace_kernel(d, bias is not None, inputs.input_scale is not None)(
        inputs.gamma, inputs.gamma if bias is None else bias, scale, params, grad_params
    )
    return params, grad_params


def _launch_dit_ln_bwd(grad_residual_out, grad_norm_out, inputs, outputs, epsilon):
    d = inputs.hidden
    rows = inputs.input_tensor.shape[0] * inputs.input_tensor.shape[1]
    gate = inputs.gate
    gate_2d = gate.as_strided((rows, d), (gate.stride(1), 1), gate.storage_offset())
    params, grad_params = _prepare_dit_ln_bwd_workspaces(inputs)
    kernel = _get_dit_ln_bwd_kernel(inputs, epsilon, grad_residual_out, grad_norm_out)
    if should_print_kernel_source() and hasattr(kernel, 'get_kernel_source'):
        _LOGGER.info('%s', kernel.get_kernel_source())
    kernel(
        grad_residual_out.view(rows, d),
        grad_norm_out.view(rows, d),
        inputs.input_tensor.view(rows, d),
        inputs.residual.view(rows, d),
        gate_2d,
        params,
        outputs.grad_input.view(rows, d),
        outputs.grad_residual.view(rows, d),
        outputs.grad_gate.view(rows, d),
        grad_params,
    )
    _write_bwd_parameter_outputs(grad_params, outputs, has_rows=True)


def _write_bwd_parameter_outputs(grad_params, outputs, *, has_rows):
    # Return independent storages; only the first bias row receives a gradient.
    d = outputs.grad_gamma.numel()
    bias = outputs.grad_gate_bias
    bias_size = 0 if bias is None else bias.numel()
    get_dit_bwd_parameter_outputs_kernel(d, bias_size, has_rows)(
        grad_params,
        outputs.grad_gamma,
        outputs.grad_beta,
        outputs.grad_gamma if bias is None else bias.view(-1),
    )


class _BackwardArguments(NamedTuple):
    grad_residual_out: torch.Tensor
    grad_norm_out: torch.Tensor
    input_tensor: torch.Tensor
    residual: torch.Tensor
    gate: torch.Tensor
    gamma: torch.Tensor
    beta: torch.Tensor
    gate_bias: torch.Tensor | None
    epsilon: float
    input_global_scaling_factor: torch.Tensor | None


def _fused_dit_gate_residual_layernorm_gamma_beta_bwd_impl(arguments: _BackwardArguments):
    require_ascend()
    inputs = _validate_dit_ln_bwd_inputs(
        arguments.grad_residual_out,
        arguments.grad_norm_out,
        (arguments.input_tensor, arguments.residual, arguments.gate, arguments.gamma, arguments.beta),
        arguments.gate_bias,
        arguments.input_global_scaling_factor,
    )
    outputs = _dit_ln_bwd_alloc(
        arguments.input_tensor,
        arguments.gate_bias,
    )
    if arguments.input_tensor.numel():
        _launch_dit_ln_bwd(arguments.grad_residual_out, arguments.grad_norm_out, inputs, outputs, arguments.epsilon)
    else:
        workspace = torch.empty((3, inputs.hidden), dtype=torch.float32, device=arguments.input_tensor.device)
        _write_bwd_parameter_outputs(workspace, outputs, has_rows=False)
    return tuple(outputs)


_FUSED_DIT_LN_BWD_SCHEMA = (
    '(Tensor grad_residual_out, Tensor grad_norm_out, Tensor input_tensor, Tensor residual, '
    'Tensor gate, Tensor gamma, Tensor beta, Tensor? gate_bias=None, float epsilon=1e-6, '
    'Tensor? input_global_scaling_factor=None) -> (Tensor, Tensor, Tensor, Tensor?, Tensor, Tensor)'
)


@torch.library.custom_op(
    'cann_ops_tilelang::fused_dit_gate_residual_layernorm_gamma_beta_bwd',
    mutates_args=(),
    schema=_FUSED_DIT_LN_BWD_SCHEMA,
)
def fused_dit_gate_residual_layernorm_gamma_beta_bwd(
    grad_residual_out: torch.Tensor,
    grad_norm_out: torch.Tensor,
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    gate_bias: torch.Tensor | None = None,
    epsilon: float = 1e-6,
    input_global_scaling_factor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, torch.Tensor]:
    """Backward of ``fused_dit_gate_residual_layernorm_gamma_beta`` (BF16 path).

    Given the BF16 forward outputs' gradients ``grad_residual_out`` and
    ``grad_norm_out``, recomputes the FP32 gated residual and LayerNorm statistics
    and returns the six gradients listed below. The BF16 cast of ``residual_out``
    is treated as straight-through; LayerNorm gradients follow the FP32 normalized
    path. This is an explicit backward interface; it does not register automatic
    autograd for the forward op or implement quantized backward. The forward
    reference is FlashInfer commit f8da1147e7090b0b5afad27f3617c37b5677b786;
    the derivatives are implemented for the Ascend BF16 forward semantics.

    Inputs
    ------
    grad_residual_out, grad_norm_out : Tensor
        ``[batch, seqlen, d]``, ``bfloat16``, contiguous; gradients of the forward
        ``residual_out`` and ``norm_out``.
    input_tensor, residual, gate, gamma, beta, gate_bias, epsilon, input_global_scaling_factor
        The same base input validation as
        ``fused_dit_gate_residual_layernorm_gamma_beta``. ``input_global_scaling_factor``
        is treated as a non-trainable constant in this backward op. Hidden must
        be a positive multiple of 64, at most 3072 for this whole-row implementation. ``gate_bias``
        accepts the same shapes as forward (first ``d`` elements used).

    Returns (gradients)
    ------------------
    grad_input, grad_residual, grad_gate : Tensor
        ``[batch, seqlen, d]``, ``bfloat16`` (computed in FP32, cast to BF16).
    grad_gate_bias : Tensor, optional
        ``float32`` with the same shape as ``gate_bias`` when provided, else ``None``
        (unused trailing elements for shapes with more than ``d`` elements are zero).
    grad_gamma, grad_beta : Tensor
        ``[d]``, ``float32`` accumulated over all rows in FP32.
    """
    return _fused_dit_gate_residual_layernorm_gamma_beta_bwd_impl(
        _BackwardArguments(
            grad_residual_out,
            grad_norm_out,
            input_tensor,
            residual,
            gate,
            gamma,
            beta,
            gate_bias,
            epsilon,
            input_global_scaling_factor,
        )
    )


@fused_dit_gate_residual_layernorm_gamma_beta_bwd.register_fake
def _fused_dit_gate_residual_layernorm_gamma_beta_bwd_fake(
    grad_residual_out,
    grad_norm_out,
    input_tensor,
    residual,
    gate,
    gamma,
    beta,
    gate_bias=None,
    epsilon=1e-6,
    input_global_scaling_factor=None,
):
    del epsilon
    _validate_dit_ln_bwd_inputs(
        grad_residual_out,
        grad_norm_out,
        (input_tensor, residual, gate, gamma, beta),
        gate_bias,
        input_global_scaling_factor,
    )
    return tuple(_dit_ln_bwd_alloc(input_tensor, gate_bias))
