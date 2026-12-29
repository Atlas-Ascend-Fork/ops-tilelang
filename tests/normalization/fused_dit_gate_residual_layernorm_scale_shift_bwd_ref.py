# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.
"""Pure PyTorch reference for ``fused_dit_gate_residual_layernorm_scale_shift_bwd``.

Reference only: imported by tests, never by runtime code.
"""

import torch

HIDDEN_DIM = 3072


def _make_modulation(generator, batch_size, num_rows, hidden, strided):
    def randn_bf16(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, generator=generator)

    if strided:
        return {'temb': randn_bf16(batch_size, num_rows, 6, hidden)}
    return {
        'temb': None,
        'gate_direct': randn_bf16(batch_size, num_rows, hidden),
        'scale_direct': randn_bf16(batch_size, num_rows, hidden),
        'shift_direct': randn_bf16(batch_size, num_rows, hidden),
    }


def _make_bias(generator, bias_shape, enabled):
    if not enabled:
        return None
    return torch.randn(*bias_shape, dtype=torch.float32, generator=generator)


def make_scale_shift_inputs(
    batch_size: int,
    num_rows: int,
    *,
    hidden: int = HIDDEN_DIM,
    with_gate_bias: bool = True,
    with_scale_bias: bool = True,
    with_shift_bias: bool = True,
    strided: bool = True,
    bias_2d: bool = False,
    device: str | torch.device = 'cpu',
    seed: int = 0,
) -> dict[str, torch.Tensor | None]:
    """Build WAN-style inputs on ``device``.

    With ``strided=True``, ``gate`` / ``scale`` / ``shift`` are the ``temb.chunk(6, dim=2)`` views
    (row stride ``6 * hidden``). The base tensors are created on the CPU with a seeded generator
    and moved to ``device`` before the views are taken, so the views keep their strides.
    """
    generator = torch.Generator(device='cpu')
    generator.manual_seed(seed)

    def randn(*shape, dtype=torch.bfloat16):
        return torch.randn(*shape, dtype=dtype, generator=generator)

    bias_shape = (1, hidden) if bias_2d else (hidden,)
    base = {
        'grad_norm_out': randn(batch_size, num_rows, hidden),
        'grad_residual_out': randn(batch_size, num_rows, hidden),
        'input': randn(batch_size, num_rows, hidden),
        'residual': randn(batch_size, num_rows, hidden),
        'gate_bias': _make_bias(generator, bias_shape, with_gate_bias),
        'scale_bias': _make_bias(generator, bias_shape, with_scale_bias),
        'shift_bias': _make_bias(generator, bias_shape, with_shift_bias),
    }
    base.update(_make_modulation(generator, batch_size, num_rows, hidden, strided))
    if str(device) != 'cpu':
        base = {name: value.to(device) if value is not None else None for name, value in base.items()}
    if strided:
        temb_chunks = base['temb'].chunk(6, dim=2)
        gate = temb_chunks[2].squeeze(2)
        scale = temb_chunks[4].squeeze(2)
        shift = temb_chunks[3].squeeze(2)
    else:
        gate = base['gate_direct']
        scale = base['scale_direct']
        shift = base['shift_direct']
    return {
        'grad_norm_out': base['grad_norm_out'],
        'grad_residual_out': base['grad_residual_out'],
        'input': base['input'],
        'residual': base['residual'],
        'temb': base['temb'],
        'gate': gate,
        'scale': scale,
        'shift': shift,
        'gate_bias': base['gate_bias'],
        'scale_bias': base['scale_bias'],
        'shift_bias': base['shift_bias'],
    }


def fused_dit_gate_residual_layernorm_scale_shift_bwd_ref(
    grad_norm: torch.Tensor,
    grad_residual: torch.Tensor,
    input_tensor: torch.Tensor,
    residual_tensor: torch.Tensor,
    gate_tensor: torch.Tensor,
    scale_tensor: torch.Tensor,
    shift_tensor: torch.Tensor,
    *,
    gate_bias: torch.Tensor | None = None,
    scale_bias: torch.Tensor | None = None,
    shift_bias: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> dict[str, torch.Tensor | None]:
    """Return the fp32 autograd gradients of the forward, computed on the CPU.

    Forward (bf16 casts treated as identity)::

        g = gate + gate_bias; s = scale + scale_bias; sh = shift + shift_bias
        r = x * g + residual
        residual_out = r
        norm_out = (r - mean) / sqrt(var + eps) * (1 + s) + sh
    """
    with torch.inference_mode(False):

        def leaf(tensor):
            return None if tensor is None else tensor.detach().float().cpu().clone().requires_grad_(True)

        gn = grad_norm.detach().float().cpu()
        gro = grad_residual.detach().float().cpu()
        x_leaf = leaf(input_tensor)
        residual_leaf = leaf(residual_tensor)
        gate_leaf = leaf(gate_tensor)
        scale_leaf = leaf(scale_tensor)
        shift_leaf = leaf(shift_tensor)
        gate_bias_leaf = leaf(gate_bias)
        scale_bias_leaf = leaf(scale_bias)
        shift_bias_leaf = leaf(shift_bias)

        g = gate_leaf if gate_bias_leaf is None else gate_leaf + gate_bias_leaf
        s = scale_leaf if scale_bias_leaf is None else scale_leaf + scale_bias_leaf
        sh = shift_leaf if shift_bias_leaf is None else shift_leaf + shift_bias_leaf
        r = x_leaf * g + residual_leaf
        mean = r.mean(dim=-1, keepdim=True)
        var = ((r - mean) ** 2).mean(dim=-1, keepdim=True)
        xhat = (r - mean) * torch.rsqrt(var + eps)
        norm_out = xhat * (1 + s) + sh

        loss = (norm_out * gn).sum() + (r * gro).sum()
        named = (
            ('grad_input', x_leaf),
            ('grad_residual', residual_leaf),
            ('grad_gate', gate_leaf),
            ('grad_scale', scale_leaf),
            ('grad_shift', shift_leaf),
            ('grad_gate_bias', gate_bias_leaf),
            ('grad_scale_bias', scale_bias_leaf),
            ('grad_shift_bias', shift_bias_leaf),
        )
        active = [(name, tensor) for name, tensor in named if tensor is not None]
        grads = torch.autograd.grad(loss, [tensor for _, tensor in active], allow_unused=True)
        result: dict[str, torch.Tensor | None] = dict.fromkeys(name for name, _ in named)
        for (name, _), grad in zip(active, grads, strict=True):
            result[name] = grad
        return result
