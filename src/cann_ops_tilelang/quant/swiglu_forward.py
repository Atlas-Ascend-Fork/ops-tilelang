from typing import NamedTuple

import torch
from tilelang.ascend import language as T

from cann_ops_tilelang.config import (
    get_amax_clamp_for_quant,
    get_num_vector_cores,
    get_token_alignment,
    require_ascend,
    should_print_kernel_source,
)

from .common import (
    alloc_scaling_factors,
    cast_epilogue,
    get_cast_output_config_impl,
    get_physical_hidden,
)
from .swiglu_forward_kernel import (
    get_swiglu_forward_and_per_token_cast_kernel,
    get_swiglu_forward_kernel,
)
from .types import QuantTensor


class _SwigluForwardArguments(NamedTuple):
    x: torch.Tensor
    fmt: str
    num_per_channels: int | None
    clamped_count: torch.Tensor | None
    psum_num_tokens_per_expert: torch.Tensor | None = None
    topk_weights: torch.Tensor | None = None
    routed_scaling_factor: float | None = None
    use_tma_aligned_col_major_sf: bool = False
    round_sf: bool = False
    use_packed_ue8m0: bool = False
    clamp_value: float | None = None


def _make_swiglu_forward_arguments(
    x, fmt, psum_num_tokens_per_expert, topk_weights, routed_scaling_factor, clamp_value, clamped_count
):
    """Build the shared eager/fake arguments for unquantized output."""
    assert fmt in ('fp32', 'bf16'), 'swiglu_forward only supports fp32 or bf16 output'
    return _SwigluForwardArguments(
        x=x,
        fmt=fmt,
        num_per_channels=None,
        clamped_count=clamped_count,
        psum_num_tokens_per_expert=psum_num_tokens_per_expert,
        topk_weights=topk_weights,
        routed_scaling_factor=routed_scaling_factor,
        clamp_value=clamp_value,
    )


def _make_swiglu_forward_cast_arguments(
    x,
    fmt,
    num_per_channels,
    psum_num_tokens_per_expert=None,
    topk_weights=None,
    routed_scaling_factor=None,
    use_tma_aligned_col_major_sf=False,
    round_sf=False,
    use_packed_ue8m0=False,
    clamp_value=None,
):
    """Bind the shared eager/fake quantization options and their defaults."""
    return _SwigluForwardArguments(
        x=x,
        fmt=fmt,
        num_per_channels=num_per_channels,
        clamped_count=None,
        psum_num_tokens_per_expert=psum_num_tokens_per_expert,
        topk_weights=topk_weights,
        routed_scaling_factor=routed_scaling_factor,
        use_tma_aligned_col_major_sf=use_tma_aligned_col_major_sf,
        round_sf=round_sf,
        use_packed_ue8m0=use_packed_ue8m0,
        clamp_value=clamp_value,
    )


def _validate_swiglu_forward(arguments: _SwigluForwardArguments, clamp_min_value: float | None = None):
    if arguments.x.device.type != 'npu':
        raise ValueError(f'x must be an NPU tensor, got {arguments.x.device}.')
    assert arguments.x.dim() == 2 and arguments.x.is_contiguous()
    num_expanded_tokens, hidden = arguments.x.shape
    assert hidden % 2 == 0
    hidden = hidden // 2
    if arguments.psum_num_tokens_per_expert is not None:
        assert arguments.psum_num_tokens_per_expert.dim() == 1
    num_experts = (
        arguments.psum_num_tokens_per_expert.shape[0] if arguments.psum_num_tokens_per_expert is not None else 0
    )

    if arguments.clamped_count is not None:
        assert arguments.clamp_value is not None
        assert arguments.clamped_count.dim() == 1
        assert arguments.clamped_count.shape[0] == 4

    if arguments.routed_scaling_factor is not None:
        assert arguments.topk_weights is not None, 'routed_scaling_factor requires topk_weights'

    # Swiglu forward : hidden -> hidden // 2
    assert (arguments.fmt, arguments.num_per_channels) in [
        ('e4m3', 128),
        ('e4m3', 32),
        ('e2m1', 128),
        ('e2m1', 32),
        ('bf16', None),
        ('fp32', None),
    ]

    options = (arguments.use_tma_aligned_col_major_sf, arguments.round_sf, arguments.use_packed_ue8m0)
    sf_block = (1, arguments.num_per_channels if arguments.num_per_channels is not None else 1)
    out_config = get_cast_output_config_impl(arguments.fmt, sf_block, *options, clamp_min_value)
    return num_expanded_tokens, hidden, num_experts, out_config


def _alloc_swiglu_forward_outputs(x, hidden, out_config):
    num_expanded_tokens = x.shape[0]
    out = torch.empty(
        (num_expanded_tokens, get_physical_hidden(hidden, out_config.torch_dtype)),
        dtype=out_config.torch_dtype,
        device=x.device,
    )
    out_sf = (
        alloc_scaling_factors((num_expanded_tokens, hidden), out_config, device=x.device)
        if out_config.with_sf
        else None
    )

    return out, out_sf


def _swiglu_forward_and_per_token_cast_impl(arguments: _SwigluForwardArguments) -> QuantTensor | torch.Tensor:
    require_ascend()
    clamp_min_value = get_amax_clamp_for_quant(arguments.fmt) if arguments.fmt in ('e4m3', 'e2m1') else None
    num_expanded_tokens, hidden, num_experts, out_config = _validate_swiglu_forward(arguments, clamp_min_value)

    get_kernel = get_swiglu_forward_and_per_token_cast_kernel if out_config.with_sf else get_swiglu_forward_kernel
    kernel = get_kernel(
        hidden,
        num_experts,
        get_token_alignment(),
        arguments.topk_weights is not None,
        arguments.routed_scaling_factor is not None,
        arguments.clamp_value,
        arguments.clamped_count is not None,
        in_dtype=T.dtype(arguments.x.dtype),
        out_config=out_config,
        num_cores=get_num_vector_cores(),
    )

    if should_print_kernel_source():
        print(kernel.get_kernel_source())

    out, out_sf = _alloc_swiglu_forward_outputs(arguments.x, hidden, out_config)

    if num_expanded_tokens > 0:
        kernel_routed_scaling_factor = (
            arguments.routed_scaling_factor if arguments.routed_scaling_factor is not None else 1.0
        )
        kernel(
            arguments.x,
            out,
            out_sf,
            arguments.psum_num_tokens_per_expert,
            arguments.topk_weights,
            kernel_routed_scaling_factor,
            arguments.clamped_count,
        )

    if out_config.with_sf:
        out_sf = cast_epilogue(out_sf, out_config)
        return out, out_sf
    else:
        return out


@torch.library.custom_op('cann_ops_tilelang::swiglu_forward_and_per_token_cast', mutates_args=())
def swiglu_forward_and_per_token_cast(
    x: torch.Tensor,
    fmt: str,
    num_per_channels: int,
    psum_num_tokens_per_expert: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    routed_scaling_factor: float | None = None,
    use_tma_aligned_col_major_sf: bool = False,
    round_sf: bool = False,
    use_packed_ue8m0: bool = False,
    clamp_value: float | None = None,
) -> QuantTensor:
    """Fuse SwiGLU forward"""
    arguments = _make_swiglu_forward_cast_arguments(
        x,
        fmt,
        num_per_channels,
        psum_num_tokens_per_expert,
        topk_weights,
        routed_scaling_factor,
        use_tma_aligned_col_major_sf,
        round_sf,
        use_packed_ue8m0,
        clamp_value,
    )
    return _swiglu_forward_and_per_token_cast_impl(arguments)


def _swiglu_forward_and_per_token_cast_with_clamped_count_impl(arguments: _SwigluForwardArguments) -> QuantTensor:
    return _swiglu_forward_and_per_token_cast_impl(arguments)


@torch.library.custom_op(
    'cann_ops_tilelang::swiglu_forward_and_per_token_cast_with_clamped_count',
    mutates_args=('clamped_count',),
    schema=(
        '(Tensor x, str fmt, SymInt num_per_channels, Tensor(a3!) clamped_count, Tensor? '
        'psum_num_tokens_per_expert=None, Tensor? topk_weights=None, float? routed_scaling_factor=None, '
        'bool use_tma_aligned_col_major_sf=False, bool round_sf=False, bool use_packed_ue8m0=False, '
        'float? clamp_value=None) -> (Tensor, Tensor)'
    ),
)
def swiglu_forward_and_per_token_cast_with_clamped_count(
    x: torch.Tensor,
    fmt: str,
    num_per_channels: int,
    clamped_count: torch.Tensor,
    *args,
    **kwargs,
) -> QuantTensor:
    """Fuse SwiGLU forward"""
    # The full schema retains all seven optional arguments and their defaults.
    arguments = _SwigluForwardArguments(x, fmt, num_per_channels, clamped_count, *args, **kwargs)
    return _swiglu_forward_and_per_token_cast_with_clamped_count_impl(arguments)


@torch.library.custom_op('cann_ops_tilelang::swiglu_forward', mutates_args=())
def swiglu_forward(
    x: torch.Tensor,
    fmt: str,
    psum_num_tokens_per_expert: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    routed_scaling_factor: float | None = None,
    clamp_value: float | None = None,
) -> torch.Tensor:
    return _swiglu_forward_impl(
        x, fmt, psum_num_tokens_per_expert, topk_weights, routed_scaling_factor, clamp_value, None
    )


def _swiglu_forward_with_clamped_count_impl(
    x: torch.Tensor,
    fmt: str,
    clamped_count: torch.Tensor,
    psum_num_tokens_per_expert: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    routed_scaling_factor: float | None = None,
    clamp_value: float | None = None,
) -> torch.Tensor:
    return _swiglu_forward_impl(
        x, fmt, psum_num_tokens_per_expert, topk_weights, routed_scaling_factor, clamp_value, clamped_count
    )


@torch.library.custom_op('cann_ops_tilelang::swiglu_forward_with_clamped_count', mutates_args=('clamped_count',))
def swiglu_forward_with_clamped_count(
    x: torch.Tensor,
    fmt: str,
    clamped_count: torch.Tensor,
    psum_num_tokens_per_expert: torch.Tensor | None = None,
    topk_weights: torch.Tensor | None = None,
    routed_scaling_factor: float | None = None,
    clamp_value: float | None = None,
) -> torch.Tensor:
    return _swiglu_forward_with_clamped_count_impl(
        x, fmt, clamped_count, psum_num_tokens_per_expert, topk_weights, routed_scaling_factor, clamp_value
    )


def _swiglu_forward_impl(
    x, fmt, psum_num_tokens_per_expert, topk_weights, routed_scaling_factor, clamp_value, clamped_count
):
    arguments = _make_swiglu_forward_arguments(
        x, fmt, psum_num_tokens_per_expert, topk_weights, routed_scaling_factor, clamp_value, clamped_count
    )
    return _swiglu_forward_and_per_token_cast_impl(arguments)


def _fake_swiglu_forward_outputs(arguments: _SwigluForwardArguments):
    # Clamp affects values only; output metadata does not require runtime tuning queries.
    _, hidden, _, config = _validate_swiglu_forward(arguments)
    out, scale = _alloc_swiglu_forward_outputs(arguments.x, hidden, config)
    return (out, cast_epilogue(scale, config)) if config.with_sf else out


@swiglu_forward.register_fake
def _swiglu_forward_fake(
    x,
    fmt,
    psum_num_tokens_per_expert=None,
    topk_weights=None,
    routed_scaling_factor=None,
    clamp_value=None,
    clamped_count=None,
):
    arguments = _make_swiglu_forward_arguments(
        x, fmt, psum_num_tokens_per_expert, topk_weights, routed_scaling_factor, clamp_value, clamped_count
    )
    return _fake_swiglu_forward_outputs(arguments)


@swiglu_forward_and_per_token_cast.register_fake
def _swiglu_forward_and_per_token_cast_fake(*args, **kwargs):
    arguments = _make_swiglu_forward_cast_arguments(*args, **kwargs)
    return _fake_swiglu_forward_outputs(arguments)


@swiglu_forward_with_clamped_count.register_fake
def _swiglu_forward_with_clamped_count_fake(
    x,
    fmt,
    clamped_count,
    psum_num_tokens_per_expert=None,
    topk_weights=None,
    routed_scaling_factor=None,
    clamp_value=None,
):
    return _swiglu_forward_fake(
        x, fmt, psum_num_tokens_per_expert, topk_weights, routed_scaling_factor, clamp_value, clamped_count
    )


@swiglu_forward_and_per_token_cast_with_clamped_count.register_fake
def _swiglu_forward_and_per_token_cast_with_clamped_count_fake(
    x,
    fmt,
    num_per_channels,
    clamped_count,
    *args,
    **kwargs,
):
    arguments = _SwigluForwardArguments(x, fmt, num_per_channels, clamped_count, *args, **kwargs)
    return _fake_swiglu_forward_outputs(arguments)
