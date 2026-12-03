"""Public interface for fused Mixture-of-Experts routing."""

from __future__ import annotations

import math
from typing import NamedTuple

import torch

from cann_ops_tilelang.config import get_num_vector_cores, require_ascend, should_print_kernel_source

from .moe_topk_gate_kernel import get_moe_topk_gate_kernel
from .scoring import ScoringFunc


def _check_npu_tensor(
    name: str,
    tensor: torch.Tensor,
    *,
    dtype: torch.dtype,
    device: torch.device,
    ndim: int,
    contiguous: bool = True,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f'{name} must be a torch.Tensor.')
    if tensor.device.type != 'npu':
        raise ValueError(f'{name} must be an NPU tensor, got {tensor.device}.')
    if tensor.device != device:
        raise ValueError(f'{name} must be on {device}, got {tensor.device}.')
    if tensor.dtype != dtype:
        raise TypeError(f'{name} must use {dtype}, got {tensor.dtype}.')
    if tensor.ndim != ndim:
        raise ValueError(f'{name} must have {ndim} dimensions, got {tensor.ndim}.')
    if contiguous and not tensor.is_contiguous():
        raise ValueError(f'{name} must be contiguous.')


# Scalar schemas preserve the original strict bool/int/real argument validation.
_ROUTING_SCALARS_SCHEMA = (
    'Tensor logits, Scalar num_topk, Scalar use_shared_as_routed, Scalar num_shared_experts, '
    'Scalar routed_scaling_factor, Scalar ep_rank, '
)
_ROUTING_OPTIONAL_SCHEMA = (
    "str scoring_func='identity', Tensor? mask=None, Tensor? bias=None, Tensor? image_bias=None, "
    'Tensor? image_token_mask=None, Tensor? fix_routing_mask=None, Tensor? to_physical_map=None, '
    'Tensor? logical_count=None, Tensor? force_random=None'
)


class _RoutingArguments(NamedTuple):
    logits: torch.Tensor
    num_topk: int
    use_shared_as_routed: bool
    num_shared_experts: int
    routed_scaling_factor: float
    ep_rank: int
    scoring_func: str = 'identity'
    mask: torch.Tensor | None = None
    bias: torch.Tensor | None = None
    image_bias: torch.Tensor | None = None
    image_token_mask: torch.Tensor | None = None
    fix_routing_mask: torch.Tensor | None = None
    to_physical_map: torch.Tensor | None = None
    logical_count: torch.Tensor | None = None
    force_random: torch.Tensor | None = None
    unmapped_topk_idx: torch.Tensor | None = None


class _RoutingConfig(NamedTuple):
    num_shared_experts: int
    scoring_type: int
    output_shape: tuple[int, int]


def _validate_routing_scalars(
    logits, num_topk, use_shared_as_routed, num_shared_experts, routed_scaling_factor, ep_rank, scoring_func
):
    if not isinstance(logits, torch.Tensor):
        raise TypeError('logits must be a torch.Tensor.')
    if not isinstance(num_topk, int) or isinstance(num_topk, bool):
        raise TypeError(f'num_topk must be an int, got {type(num_topk).__name__}.')
    if not isinstance(use_shared_as_routed, bool):
        raise TypeError('use_shared_as_routed must be a bool.')
    if not isinstance(num_shared_experts, int) or isinstance(num_shared_experts, bool):
        raise TypeError(f'num_shared_experts must be an int, got {type(num_shared_experts).__name__}.')
    if not isinstance(routed_scaling_factor, (int, float)) or isinstance(routed_scaling_factor, bool):
        raise TypeError('routed_scaling_factor must be a real number.')
    if not math.isfinite(routed_scaling_factor):
        raise ValueError('routed_scaling_factor must be finite.')
    if not isinstance(ep_rank, int) or isinstance(ep_rank, bool):
        raise TypeError(f'ep_rank must be an int, got {type(ep_rank).__name__}.')
    if ep_rank < 0:
        raise ValueError(f'ep_rank must be non-negative, got {ep_rank}.')
    if not isinstance(scoring_func, str):
        raise TypeError('scoring_func must be a string.')


def _validate_shared_experts(num_topk, use_shared_as_routed, num_shared_experts, num_routed_experts):
    if use_shared_as_routed:
        if num_shared_experts not in (1, 2):
            raise ValueError(f'num_shared_experts must be 1 or 2, got {num_shared_experts}.')
        if num_topk % num_shared_experts != 0:
            raise ValueError('num_topk must be divisible by num_shared_experts.')
        routed_group_size = num_topk // num_shared_experts
        if num_routed_experts % routed_group_size != 0:
            raise ValueError('num_routed_experts must be divisible by num_topk // num_shared_experts.')
    else:
        num_shared_experts = 0

    return num_shared_experts


def _validate_routing_bias(bias, image_bias, image_token_mask, device, num_tokens, num_routed_experts):
    if bias is not None:
        _check_npu_tensor('bias', bias, dtype=torch.float32, device=device, ndim=1)
        if bias.shape != (num_routed_experts,):
            raise ValueError(f'bias must have shape {(num_routed_experts,)}, got {tuple(bias.shape)}.')

    has_image_token_mask = image_token_mask is not None
    if has_image_token_mask != (image_bias is not None):
        raise ValueError('image_bias and image_token_mask must be both provided or both None.')
    if image_bias is not None and image_token_mask is not None:
        _check_npu_tensor('image_bias', image_bias, dtype=torch.float32, device=device, ndim=1)
        _check_npu_tensor('image_token_mask', image_token_mask, dtype=torch.bool, device=device, ndim=1)
        if image_bias.shape != (num_routed_experts,):
            raise ValueError(f'image_bias must have shape {(num_routed_experts,)}, got {tuple(image_bias.shape)}.')
        if image_token_mask.shape != (num_tokens,):
            raise ValueError(f'image_token_mask must have shape {(num_tokens,)}, got {tuple(image_token_mask.shape)}.')


def _validate_routing_masks(mask, force_random, device, num_tokens):
    if mask is not None:
        _check_npu_tensor('mask', mask, dtype=torch.bool, device=device, ndim=1)
        if mask.shape != (num_tokens,):
            raise ValueError(f'mask must have shape {(num_tokens,)}, got {tuple(mask.shape)}.')
    if force_random is not None:
        _check_npu_tensor('force_random', force_random, dtype=torch.bool, device=device, ndim=1)
        if force_random.shape != (num_tokens,):
            raise ValueError(f'force_random must have shape {(num_tokens,)}, got {tuple(force_random.shape)}.')


def _validate_routing_mapping(to_physical_map, logical_count, device, num_routed_experts, num_shared_experts):
    if (to_physical_map is None) != (logical_count is None):
        raise ValueError('to_physical_map and logical_count must be both provided or both None.')
    num_logical_experts = num_routed_experts + num_shared_experts
    if to_physical_map is not None and logical_count is not None:
        _check_npu_tensor('to_physical_map', to_physical_map, dtype=torch.int32, device=device, ndim=2)
        _check_npu_tensor('logical_count', logical_count, dtype=torch.int32, device=device, ndim=1)
        if to_physical_map.shape[0] != num_logical_experts or to_physical_map.shape[1] <= 0:
            raise ValueError(
                'to_physical_map must have shape '
                f'({num_logical_experts}, num_duplicate_experts), got {tuple(to_physical_map.shape)}.'
            )
        if logical_count.shape != (num_logical_experts,):
            raise ValueError(
                f'logical_count must have shape {(num_logical_experts,)}, got {tuple(logical_count.shape)}.'
            )


def _validate_unmapped_routing(unmapped_topk_idx, fix_routing_mask, device, num_tokens, num_topk):
    if unmapped_topk_idx is not None:
        _check_npu_tensor(
            'unmapped_topk_idx',
            unmapped_topk_idx,
            dtype=torch.int64,
            device=device,
            ndim=2,
            contiguous=False,
        )
        if unmapped_topk_idx.shape != (num_tokens, num_topk):
            raise ValueError(
                f'unmapped_topk_idx must have shape {(num_tokens, num_topk)}, got {tuple(unmapped_topk_idx.shape)}.'
            )
        if unmapped_topk_idx.stride(1) != 1:
            raise ValueError('unmapped_topk_idx must have a last-dimension stride of 1.')
    if fix_routing_mask is not None:
        if unmapped_topk_idx is None:
            raise ValueError('fix_routing_mask requires unmapped_topk_idx.')
        _check_npu_tensor('fix_routing_mask', fix_routing_mask, dtype=torch.bool, device=device, ndim=1)
        if fix_routing_mask.shape != (num_tokens,):
            raise ValueError(f'fix_routing_mask must have shape {(num_tokens,)}, got {tuple(fix_routing_mask.shape)}.')


def _validate_moe_topk_gate(args):
    _validate_routing_scalars(*args[:7])
    device = args.logits.device
    _check_npu_tensor('logits', args.logits, dtype=torch.float32, device=device, ndim=2)
    num_tokens, num_experts = args.logits.shape
    if args.num_topk <= 0 or args.num_topk > min(32, num_experts):
        raise ValueError(f'num_topk must be in [1, min(32, {num_experts})], got {args.num_topk}.')
    shared = _validate_shared_experts(args.num_topk, args.use_shared_as_routed, args.num_shared_experts, num_experts)
    _validate_routing_bias(args.bias, args.image_bias, args.image_token_mask, device, num_tokens, num_experts)
    _validate_routing_masks(args.mask, args.force_random, device, num_tokens)
    _validate_routing_mapping(args.to_physical_map, args.logical_count, device, num_experts, shared)
    _validate_unmapped_routing(args.unmapped_topk_idx, args.fix_routing_mask, device, num_tokens, args.num_topk)
    return _RoutingConfig(shared, ScoringFunc.from_str(args.scoring_func).value, (num_tokens, args.num_topk + shared))


def _allocate_routing_outputs(args, routing):
    return (
        torch.empty(routing.output_shape, dtype=torch.int64, device=args.logits.device),
        torch.empty(routing.output_shape, dtype=torch.float32, device=args.logits.device),
    )


def _moe_topk_gate_impl(args):
    require_ascend()
    routing = _validate_moe_topk_gate(args)
    topk_idx, topk_weights = _allocate_routing_outputs(args, routing)
    if args.logits.shape[0] == 0:
        return topk_idx, topk_weights
    kernel = get_moe_topk_gate_kernel(
        routing.scoring_type,
        args.num_topk,
        args.logits.shape[1],
        args.mask is not None,
        args.fix_routing_mask is not None,
        args.unmapped_topk_idx is not None,
        args.to_physical_map is not None,
        args.bias is not None,
        args.image_token_mask is not None,
        args.force_random is not None,
        num_cores=get_num_vector_cores(),
    )
    if should_print_kernel_source():
        print(kernel.get_kernel_source())
    kernel(
        args.logits,
        args.bias,
        args.image_bias,
        args.image_token_mask,
        args.mask,
        args.fix_routing_mask,
        args.to_physical_map,
        args.logical_count,
        topk_idx,
        args.unmapped_topk_idx,
        topk_weights,
        args.force_random,
        routing.num_shared_experts,
        float(args.routed_scaling_factor),
        args.ep_rank,
    )
    return topk_idx, topk_weights


def _fake_routing_outputs(args):
    routing = _validate_moe_topk_gate(args)
    return _allocate_routing_outputs(args, routing)


# The mutable schema places its required output buffer before the optional fields.
# Bind it into the shared named arguments without changing either public schema.
def _bind_unmapped_routing_arguments(
    logits,
    num_topk,
    use_shared_as_routed,
    num_shared_experts,
    routed_scaling_factor,
    ep_rank,
    unmapped_topk_idx,
    *args,
    **kwargs,
):
    return _RoutingArguments(
        logits,
        num_topk,
        use_shared_as_routed,
        num_shared_experts,
        routed_scaling_factor,
        ep_rank,
        *args,
        unmapped_topk_idx=unmapped_topk_idx,
        **kwargs,
    )


@torch.library.custom_op(
    'cann_ops_tilelang::moe_topk_gate',
    mutates_args=(),
    schema='(' + _ROUTING_SCALARS_SCHEMA + _ROUTING_OPTIONAL_SCHEMA + ') -> (Tensor, Tensor)',
)
def moe_topk_gate(*args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute stable top-k expert routing on Ascend."""
    return _moe_topk_gate_impl(_RoutingArguments(*args, **kwargs))


@moe_topk_gate.register_fake
def _moe_topk_gate_fake(*args, **kwargs):
    return _fake_routing_outputs(_RoutingArguments(*args, **kwargs))


@torch.library.custom_op(
    'cann_ops_tilelang::moe_topk_gate_with_unmapped_topk_idx',
    mutates_args=('unmapped_topk_idx',),
    schema='('
    + _ROUTING_SCALARS_SCHEMA
    + 'Tensor(a!) unmapped_topk_idx, '
    + _ROUTING_OPTIONAL_SCHEMA
    + ') -> (Tensor, Tensor)',
)
def moe_topk_gate_with_unmapped_topk_idx(*args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute stable top-k expert routing on Ascend. Update the supplied logical indices."""
    return _moe_topk_gate_impl(_bind_unmapped_routing_arguments(*args, **kwargs))


@moe_topk_gate_with_unmapped_topk_idx.register_fake
def _moe_topk_gate_with_unmapped_topk_idx_fake(*args, **kwargs):
    return _fake_routing_outputs(_bind_unmapped_routing_arguments(*args, **kwargs))
