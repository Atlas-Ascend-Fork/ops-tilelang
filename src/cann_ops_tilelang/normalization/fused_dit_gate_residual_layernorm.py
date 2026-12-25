# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Public Ascend interface for the fused DiT gated residual LayerNorm.

Compatibility / scope (vs FlashInfer ``fused_dit_gate_residual_layernorm_gamma_beta``):
- This is an Ascend design, not a drop-in replacement: the main op outputs BF16
  (residual_out, norm_out); the quantized variant ``..._quant`` is a separate
  op returning three tensors ``(residual_out, norm_out, sf_out)`` (FlashInfer
  returns two with ``sf_out`` as an out-parameter).
- Supported hidden dims: multiples of 64 for BF16, multiples of 128 for the
  quantized variant (broader than FlashInfer's fixed WAN 3072).

Reference: FlashInfer ``fused_dit_gate_residual_layernorm_gamma_beta`` (BF16 path).

Registered as a ``torch.library.custom_op`` so it can be captured by the
``npugraph_ex`` backend (ACL Graph) with a metadata-only fake implementation.
The compiled public op exposes only the functional (return-value) path.

All tensor inputs use ND physical format; FRACTAL_NZ is not supported.
The operator does not switch devices or move inputs between devices;
TileLang handles device consistency checks at kernel launch.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import torch

from cann_ops_tilelang.config import (
    get_num_vector_cores,
    require_ascend,
    should_print_kernel_source,
)

from .fused_dit_gate_residual_layernorm_kernel import (
    get_dit_bias_workspace_kernel,
    get_dit_default_scale_kernel,
    get_dit_scale_workspace_kernel,
    get_fused_dit_gate_residual_layernorm_gamma_beta_kernel,
    get_fused_dit_gate_residual_layernorm_gamma_beta_quant_mxfp8_kernel,
    get_fused_dit_gate_residual_layernorm_gamma_beta_quant_nvfp4_kernel,
)

_LOGGER = logging.getLogger(__name__)


def _resolve_input_scale(tensor: torch.Tensor | None, device) -> torch.Tensor:
    if tensor is not None:
        return tensor.reshape(1)
    workspace = torch.empty((1,), dtype=torch.float32, device=device)
    get_dit_default_scale_kernel()(workspace)
    return workspace


def _flatten_gate_bias(gate_bias: torch.Tensor | None, d: int) -> torch.Tensor | None:
    # Only the first row participates; preserve support for strided bias inputs.
    if gate_bias is None:
        return None
    flat = gate_bias[0] if gate_bias.ndim == 2 else gate_bias
    if flat.stride(0) == 1:
        return flat
    workspace = torch.empty((d,), dtype=torch.float32, device=gate_bias.device)
    get_dit_bias_workspace_kernel(d, flat.stride(0))(flat, workspace)
    return workspace


def _dit_ln_check_dtype(tensor, expected, name) -> None:
    if tensor.dtype != expected:
        raise ValueError(f'{name}: expected dtype {expected}, received {tensor.dtype}.')


def _dit_ln_check_shape(actual, expected, name) -> None:
    if tuple(actual) != tuple(expected):
        raise ValueError(f'{name}: expected shape {tuple(expected)}, received {tuple(actual)}.')


def _dit_ln_check_unit_stride(tensor, name) -> None:
    if tensor.stride(-1) != 1:
        raise ValueError(f'{name} must have unit stride on the last dimension.')


def _dit_ln_check_common_inputs(input_tensor, residual, use_nvfp4, use_mxfp8) -> int:
    """Validate dtype, strides, shape and hidden dimension; assume ND format."""
    _dit_ln_check_dtype(input_tensor, torch.bfloat16, 'input_tensor')
    if not input_tensor.is_contiguous():
        raise ValueError('input_tensor must be contiguous.')
    if input_tensor.ndim != 3:
        raise ValueError(f'input_tensor must be 3D [batch, seqlen, d], got {input_tensor.ndim}D.')
    shape = tuple(input_tensor.shape)
    d = shape[2]
    if d <= 0 or d % 64 != 0:
        raise ValueError(f'the hidden dimension must be a positive multiple of 64, got {d}.')
    if (use_nvfp4 or use_mxfp8) and d % 128 != 0:
        raise ValueError(f'quantized output requires the hidden dimension to be a multiple of 128, got {d}.')
    if input_tensor.shape[0] > 2**31 - 1:
        raise ValueError(f'batch_size must fit in int32, got {input_tensor.shape[0]}.')
    if input_tensor.shape[1] > 2**31 - 1:
        raise ValueError(f'num_rows must fit in int32, got {input_tensor.shape[1]}.')

    _dit_ln_check_shape(residual.shape, shape, 'residual')
    _dit_ln_check_dtype(residual, torch.bfloat16, 'residual')
    if not residual.is_contiguous():
        raise ValueError('residual must be contiguous.')
    _dit_ln_check_unit_stride(residual, 'residual')
    return d


def _dit_ln_check_strided_tensor(tensor, input_tensor, name) -> None:
    """gate/scale/shift: 3D, bf16, unit last stride, row stride d (contiguous) or 6*d (WAN)."""
    d = input_tensor.shape[2]
    _dit_ln_check_shape(tensor.shape, input_tensor.shape, name)
    _dit_ln_check_dtype(tensor, torch.bfloat16, name)
    _dit_ln_check_unit_stride(tensor, name)
    # d: contiguous (npugraph_ex materializes graph inputs contiguously);
    # 6*d: WAN temb.chunk(6, dim=2) view. Reject any other row stride.
    if tensor.stride(1) not in (d, 6 * d):
        raise ValueError(
            f'{name} row stride must be {d} (contiguous) or {6 * d} (6 * hidden_dim, WAN '
            f'temb.chunk(6, dim=2)); got {tensor.stride(1)}.'
        )
    if tensor.shape[0] > 1 and tensor.shape[1] > 0 and tensor.stride(0) != tensor.shape[1] * tensor.stride(1):
        raise ValueError(
            f'{name} batch stride must equal seqlen * row stride '
            f'({tensor.shape[1] * tensor.stride(1)}), got {tensor.stride(0)}.'
        )


def _dit_ln_check_bias_tensor(tensor, input_tensor, name) -> None:
    if tensor is not None:
        d = input_tensor.shape[2]
        if tensor.ndim not in (1, 2):
            raise ValueError(f'{name} must be a vector or a matrix, received rank {tensor.ndim}.')
        _dit_ln_check_shape(tensor.shape[-1:], (d,), f'{name} last dimension')
        if tensor.numel() < d:
            raise ValueError(f'{name} must contain at least {d} elements, got shape {tuple(tensor.shape)}.')
        _dit_ln_check_dtype(tensor, torch.float32, name)


def _dit_ln_check_scaling_factor(tensor, name) -> None:
    if tensor is not None:
        _dit_ln_check_shape(tensor.shape, (1,), name)
        _dit_ln_check_dtype(tensor, torch.float32, name)


def _sf_grid(seqlen: int, d: int, block: int) -> tuple[int, int, int]:
    num_col_vecs = d // block
    num_m_tiles = (seqlen + 127) // 128
    num_k_tiles = (num_col_vecs + 3) // 4
    return num_m_tiles, num_k_tiles, num_m_tiles * num_k_tiles * 512


def _sf_word_view(sf_out: torch.Tensor) -> torch.Tensor:
    """View the swizzled uint8 SF grid as strided uint32 words for DMA stores.

    The layout ``(b, m_tiles, k_tiles, 32, 4, 4)`` uint8 is exactly
    ``(b, m_tiles, k_tiles, 32, 4)`` uint32; each row's k-tile words are
    contiguous 4-byte bursts spaced 512 bytes apart, which the MTE3 strided
    copy in the kernel writes in one descriptor.
    """
    b, num_m_tiles, num_k_tiles = sf_out.shape[:3]
    words = sf_out.view(torch.uint32).reshape(-1)
    strides = (num_m_tiles * num_k_tiles * 128, num_k_tiles * 128, 128, 4, 1)
    return words.as_strided((b, num_m_tiles, num_k_tiles, 32, 4), strides)


def _prepare_outputs(input_tensor, *, use_nvfp4=False, use_mxfp8=False, global_scaling_factor=None):
    """Allocate DIT-LN outputs (functional counterpart of FlashInfer `_dit_ln_prepare_outputs`).

    Mirrors FlashInfer's structure: derive ``norm_shape``/``norm_dtype``/whether an
    ``sf_out`` grid is needed from the output format, then a single allocation path.
    Returns ``(residual_out, norm_out, sf_out)``; ``sf_out`` is an empty uint8 tensor
    for BF16. ``global_scaling_factor`` does not affect allocation (the kernel scale
    is prepared by the caller); accepted for signature parity.
    """
    del global_scaling_factor
    b, s, d = input_tensor.shape
    device = input_tensor.device
    residual_out = torch.empty((b, s, d), dtype=torch.bfloat16, device=device)
    if use_nvfp4:
        norm_shape, norm_dtype, sf_block = (b, s, d // 8), torch.int32, 16
    elif use_mxfp8:
        norm_shape, norm_dtype, sf_block = (b, s, d // 4), torch.int32, 32
    else:
        norm_shape, norm_dtype, sf_block = (b, s, d), torch.bfloat16, None
    norm_out = torch.empty(norm_shape, dtype=norm_dtype, device=device)
    if sf_block is None:
        sf_out = torch.empty(0, dtype=torch.uint8, device=device)
    else:
        num_m_tiles, num_k_tiles, _ = _sf_grid(s, d, sf_block)
        sf_out = torch.empty((b, num_m_tiles, num_k_tiles, 32, 4, 4), dtype=torch.uint8, device=device)
    return residual_out, norm_out, sf_out


def _validate_dit_ln_inputs(
    input_tensor,
    residual,
    gate,
    gamma,
    beta,
    gate_bias,
    *,
    input_global_scaling_factor=None,
    global_scaling_factor=None,
    use_nvfp4=False,
    use_mxfp8=False,
) -> int:
    """Single validation entry for DIT gated-residual LayerNorm inputs.

    Metadata-only (safe inside the Dynamo/fake path). Internally split like
    FlashInfer's ``_dit_ln_check_*`` helpers; the custom op and its fake both call
    this so their validation can never diverge.
    """
    d = _dit_ln_check_common_inputs(input_tensor, residual, use_nvfp4, use_mxfp8)
    _dit_ln_check_strided_tensor(gate, input_tensor, 'gate')
    _dit_ln_check_bias_tensor(gate_bias, input_tensor, 'gate_bias')

    for name, parameter in (('gamma', gamma), ('beta', beta)):
        _dit_ln_check_shape(parameter.shape, (d,), name)
        _dit_ln_check_dtype(parameter, torch.float32, name)
        _dit_ln_check_unit_stride(parameter, name)

    if use_nvfp4 and global_scaling_factor is None:
        raise ValueError('global_scaling_factor is required for NVFP4 output.')
    _dit_ln_check_scaling_factor(input_global_scaling_factor, 'input_global_scaling_factor')
    _dit_ln_check_scaling_factor(global_scaling_factor, 'global_scaling_factor')

    return d


def _fused_dit_gate_residual_layernorm_gamma_beta_impl(
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    gate_bias: torch.Tensor | None,
    epsilon: float,
    input_global_scaling_factor: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    require_ascend()
    d = _validate_dit_ln_inputs(
        input_tensor,
        residual,
        gate,
        gamma,
        beta,
        gate_bias,
        input_global_scaling_factor=input_global_scaling_factor,
    )
    residual_out, norm_out, _ = _prepare_outputs(input_tensor)
    if input_tensor.numel() == 0:
        return residual_out, norm_out
    gate_bias = _flatten_gate_bias(gate_bias, d)
    iscale = _resolve_input_scale(input_global_scaling_factor, input_tensor.device)

    # ``gate_bias`` slot is required by the prim_func ABI; when absent the kernel
    # never reads it, so reuse ``gamma`` as a same-shaped placeholder.
    has_gate_bias = gate_bias is not None
    kernel = get_fused_dit_gate_residual_layernorm_gamma_beta_kernel(
        d,
        'bfloat16',
        has_gate_bias,
        float(epsilon),
        input_stride_s=input_tensor.stride(1),
        residual_stride_s=residual.stride(1),
        gate_stride_s=gate.stride(1),
        residual_out_stride_s=residual_out.stride(1),
        norm_out_stride_s=norm_out.stride(1),
        num_cores=get_num_vector_cores(),
    )
    if should_print_kernel_source() and hasattr(kernel, 'get_kernel_source'):
        _LOGGER.info('%s', kernel.get_kernel_source())
    kernel(
        input_tensor,
        residual,
        gate,
        gate_bias if has_gate_bias else gamma,
        gamma,
        beta,
        iscale,
        residual_out,
        norm_out,
    )
    return residual_out, norm_out


_FUSED_DIT_LN_SCHEMA = (
    '(Tensor input_tensor, Tensor residual, Tensor gate, Tensor gamma, Tensor beta, '
    'Tensor? gate_bias=None, float epsilon=1e-6, '
    'Tensor? input_global_scaling_factor=None) -> (Tensor, Tensor)'
)


@torch.library.custom_op(
    'cann_ops_tilelang::fused_dit_gate_residual_layernorm_gamma_beta',
    mutates_args=(),
    schema=_FUSED_DIT_LN_SCHEMA,
)
def fused_dit_gate_residual_layernorm_gamma_beta(
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    gate_bias: torch.Tensor | None = None,
    epsilon: float = 1e-6,
    input_global_scaling_factor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused gate + residual + LayerNorm(gamma, beta) for DiT self-attention.

    Per row of ``[batch, seqlen, d]`` (FP32 math, BF16 outputs):

    .. code-block:: text

        residual_out = residual + input_tensor * (gate + gate_bias)   # * input_global_scaling_factor if given
        norm_out     = LayerNorm(residual_out, gamma, beta)     # two-pass variance

    Inputs
    ------
    input_tensor : Tensor
        ``[batch, seqlen, d]``, ``bfloat16``, contiguous; ``d % 64 == 0``.
    residual : Tensor
        Same shape/dtype/layout as ``input_tensor``; ``bfloat16``, contiguous.
    gate : Tensor
        ``[batch, seqlen, d]``, ``bfloat16``; unit last stride; row stride must be
        ``d`` (contiguous) or ``6 * d`` (WAN ``temb.chunk(6, dim=2)`` view).
    gamma : Tensor
        LayerNorm weight ``[d]``, ``float32``.
    beta : Tensor
        LayerNorm bias ``[d]``, ``float32``.
    gate_bias : Tensor, optional
        ``[d]`` / ``[1, d]`` (or any ``(K, d)``; first ``d`` used), ``float32``;
        ``None`` means 0.
    epsilon : float
        LayerNorm epsilon (default 1e-6).
    input_global_scaling_factor : Tensor, optional
        Shape ``(1,)``, ``float32``; multiplies the gated input_tensor term before the
        residual add (FlashInfer semantics). ``None`` behaves as ``1.0`` exactly.

    Returns (outputs)
    -----------------
    residual_out : Tensor
        ``[batch, seqlen, d]``, ``bfloat16`` -- the gated residual.
    norm_out : Tensor
        ``[batch, seqlen, d]``, ``bfloat16`` -- the LayerNorm output.
    """
    return _fused_dit_gate_residual_layernorm_gamma_beta_impl(
        input_tensor, residual, gate, gamma, beta, gate_bias, epsilon, input_global_scaling_factor
    )


@fused_dit_gate_residual_layernorm_gamma_beta.register_fake
def _fused_dit_gate_residual_layernorm_gamma_beta_fake(
    input_tensor: torch.Tensor,
    residual: torch.Tensor,
    gate: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    gate_bias: torch.Tensor | None = None,
    epsilon: float = 1e-6,
    input_global_scaling_factor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    del epsilon
    _validate_dit_ln_inputs(
        input_tensor,
        residual,
        gate,
        gamma,
        beta,
        gate_bias,
        input_global_scaling_factor=input_global_scaling_factor,
    )
    residual_out, norm_out, _ = _prepare_outputs(input_tensor)
    return residual_out, norm_out


def _dit_ln_check_output_format(use_nvfp4: bool, use_mxfp8: bool) -> None:
    """Require exactly one of ``use_nvfp4`` / ``use_mxfp8`` (cf. FlashInfer)."""
    if use_nvfp4 and use_mxfp8:
        raise ValueError('use_nvfp4 and use_mxfp8 are mutually exclusive.')
    if not (use_nvfp4 or use_mxfp8):
        raise ValueError('select one of use_mxfp8/use_nvfp4.')


def _validate_quant(
    input_tensor, residual, gate, gamma, beta, gate_bias, use_nvfp4, use_mxfp8, gsf, input_global_scaling_factor
) -> int:
    _dit_ln_check_output_format(use_nvfp4, use_mxfp8)  # mutual-exclusion + format selection
    return _validate_dit_ln_inputs(
        input_tensor,
        residual,
        gate,
        gamma,
        beta,
        gate_bias,
        input_global_scaling_factor=input_global_scaling_factor,
        global_scaling_factor=gsf,
        use_nvfp4=use_nvfp4,
        use_mxfp8=use_mxfp8,
    )


def _fused_dit_gate_residual_layernorm_gamma_beta_quant_nvfp4_impl(
    input_tensor, residual, gate, gamma, beta, gate_bias, epsilon, gsf, input_global_scaling_factor
):
    batch, seqlen, d = input_tensor.shape
    gsf = gsf.reshape(1)
    residual_out, norm_out, sf_out = _prepare_outputs(input_tensor, use_nvfp4=True)
    if input_tensor.numel() == 0:
        return residual_out, norm_out, sf_out
    gate_bias_flat = _flatten_gate_bias(gate_bias, d)
    scales = torch.empty((2,), dtype=torch.float32, device=input_tensor.device)
    iscale = gamma[:1] if input_global_scaling_factor is None else input_global_scaling_factor.reshape(1)
    get_dit_scale_workspace_kernel(input_global_scaling_factor is not None)(iscale, gsf, scales)
    rows = batch * seqlen
    input_2d = input_tensor.view(rows, d)
    residual_2d = residual.view(rows, d)
    gate_2d = gate.as_strided((rows, d), (gate.stride(1), 1), gate.storage_offset())
    residual_out_2d = residual_out.view(rows, d)
    norm_2d = norm_out.view(torch.int8).view(rows, d // 2)
    # Singleton dimensions can have unused strides that change on flattening.
    has_gate_bias = gate_bias_flat is not None
    kernel = get_fused_dit_gate_residual_layernorm_gamma_beta_quant_nvfp4_kernel(
        d,
        float(epsilon),
        has_gate_bias,
        input_stride_s=input_2d.stride(0),
        residual_stride_s=residual_2d.stride(0),
        gate_stride_s=gate_2d.stride(0),
        residual_out_stride_s=residual_out_2d.stride(0),
        num_cores=get_num_vector_cores(),
    )
    if should_print_kernel_source() and hasattr(kernel, 'get_kernel_source'):
        _LOGGER.info('%s', kernel.get_kernel_source())
    kernel(
        input_2d,
        residual_2d,
        gate_2d,
        gate_bias_flat if has_gate_bias else gamma,
        gamma,
        beta,
        scales,
        residual_out_2d,
        norm_2d,
        _sf_word_view(sf_out),
    )
    return residual_out, norm_out, sf_out


def _fused_dit_gate_residual_layernorm_gamma_beta_quant_mxfp8_impl(
    input_tensor, residual, gate, gamma, beta, gate_bias, epsilon, input_global_scaling_factor
):
    batch, seqlen, d = input_tensor.shape
    residual_out, norm_out, sf_out = _prepare_outputs(input_tensor, use_mxfp8=True)
    if input_tensor.numel() == 0:
        return residual_out, norm_out, sf_out
    gate_bias_flat = _flatten_gate_bias(gate_bias, d)
    norm_u8 = norm_out.view(torch.uint8)
    has_gate_bias = gate_bias_flat is not None
    iscale = _resolve_input_scale(input_global_scaling_factor, input_tensor.device)
    kernel = get_fused_dit_gate_residual_layernorm_gamma_beta_quant_mxfp8_kernel(
        d,
        float(epsilon),
        has_gate_bias,
        input_stride_s=input_tensor.stride(1),
        residual_stride_s=residual.stride(1),
        gate_stride_s=gate.stride(1),
        residual_out_stride_s=residual_out.stride(1),
        norm_out_stride_s=norm_u8.stride(1),
        num_cores=get_num_vector_cores(),
    )
    if should_print_kernel_source() and hasattr(kernel, 'get_kernel_source'):
        _LOGGER.info('%s', kernel.get_kernel_source())
    kernel(
        input_tensor,
        residual,
        gate,
        gate_bias_flat if has_gate_bias else gamma,
        gamma,
        beta,
        iscale,
        residual_out,
        norm_u8,
        _sf_word_view(sf_out),
    )
    return residual_out, norm_out, sf_out


class _QuantArguments(NamedTuple):
    input_tensor: torch.Tensor
    residual: torch.Tensor
    gate: torch.Tensor
    gamma: torch.Tensor
    beta: torch.Tensor
    gate_bias: torch.Tensor | None = None
    epsilon: float = 1e-6
    use_nvfp4: bool = False
    use_mxfp8: bool = False
    global_scaling_factor: torch.Tensor | None = None
    input_global_scaling_factor: torch.Tensor | None = None


def _fused_dit_gate_residual_layernorm_gamma_beta_quant_impl(arguments: _QuantArguments):
    (
        input_tensor,
        residual,
        gate,
        gamma,
        beta,
        gate_bias,
        epsilon,
        use_nvfp4,
        use_mxfp8,
        gsf,
        input_global_scaling_factor,
    ) = arguments
    require_ascend()
    _validate_quant(
        input_tensor, residual, gate, gamma, beta, gate_bias, use_nvfp4, use_mxfp8, gsf, input_global_scaling_factor
    )
    if use_nvfp4:
        return _fused_dit_gate_residual_layernorm_gamma_beta_quant_nvfp4_impl(
            input_tensor, residual, gate, gamma, beta, gate_bias, epsilon, gsf, input_global_scaling_factor
        )
    return _fused_dit_gate_residual_layernorm_gamma_beta_quant_mxfp8_impl(
        input_tensor, residual, gate, gamma, beta, gate_bias, epsilon, input_global_scaling_factor
    )


_QUANT_SCHEMA = (
    '(Tensor input_tensor, Tensor residual, Tensor gate, Tensor gamma, Tensor beta, '
    'Tensor? gate_bias=None, float epsilon=1e-6, bool use_nvfp4=False, '
    'bool use_mxfp8=False, Tensor? global_scaling_factor=None, '
    'Tensor? input_global_scaling_factor=None) -> (Tensor, Tensor, Tensor)'
)


@torch.library.custom_op(
    'cann_ops_tilelang::fused_dit_gate_residual_layernorm_gamma_beta_quant',
    mutates_args=(),
    schema=_QUANT_SCHEMA,
)
def fused_dit_gate_residual_layernorm_gamma_beta_quant(
    *args, **kwargs
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused gate + residual + LayerNorm with MXFP8 / NVFP4 quantized output.

    ``residual_out`` is BF16; ``norm_out`` is the quantized LayerNorm result packed
    into int32; ``sf_out`` holds the 128x4 swizzled block scale factors (FlashInfer
    ``FP8Converter`` / ``FP4Converter`` semantics).

    Inputs
    ------
    input_tensor, residual, gate, gamma, beta, gate_bias, epsilon, input_global_scaling_factor
        Same contract as ``fused_dit_gate_residual_layernorm_gamma_beta`` (see there).
    use_mxfp8 : bool
        Quantize to MXFP8: E4M3 values, per-32 UE8M0 block scale.
    use_nvfp4 : bool
        Quantize to NVFP4: E2M1 values, per-16 E4M3 block scale + global scale.
        ``use_mxfp8`` and ``use_nvfp4`` are mutually exclusive (pick one).
    global_scaling_factor : Tensor, optional
        Shape ``(1,)``, ``float32``; required for NVFP4, unused for MXFP8.

    Returns (outputs)
    -----------------
    residual_out : Tensor
        ``[batch, seqlen, d]``, ``bfloat16``.
    norm_out : Tensor
        Packed ``int32``. MXFP8: ``[batch, seqlen, d // 4]`` (E4M3 bytes);
        NVFP4: ``[batch, seqlen, d // 8]`` (E2M1 nibbles, CUDA byte order).
    sf_out : Tensor
        ``uint8`` ``[batch, ceil(seqlen / 128), num_k_tiles, 32, 4, 4]`` where
        ``num_k_tiles = d // 128`` (MXFP8, per-32) or ``d // 64`` (NVFP4, per-16).
    """
    return _fused_dit_gate_residual_layernorm_gamma_beta_quant_impl(_QuantArguments(*args, **kwargs))


@fused_dit_gate_residual_layernorm_gamma_beta_quant.register_fake
def _fused_dit_gate_residual_layernorm_gamma_beta_quant_fake(*args, **kwargs):
    arguments = _QuantArguments(*args, **kwargs)
    (
        input_tensor,
        residual,
        gate,
        gamma,
        beta,
        gate_bias,
        _,
        use_nvfp4,
        use_mxfp8,
        global_scaling_factor,
        input_global_scaling_factor,
    ) = arguments
    _validate_quant(
        input_tensor,
        residual,
        gate,
        gamma,
        beta,
        gate_bias,
        use_nvfp4,
        use_mxfp8,
        global_scaling_factor,
        input_global_scaling_factor,
    )
    return _prepare_outputs(input_tensor, use_nvfp4=use_nvfp4, use_mxfp8=use_mxfp8)
