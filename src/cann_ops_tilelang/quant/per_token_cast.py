from typing import NamedTuple

import torch

from cann_ops_tilelang.config import (
    get_amax_clamp_for_quant,
    get_num_vector_cores,
    require_ascend,
    should_print_kernel_source,
)

from .common import (
    CastInputConfig,
    CastOutputConfig,
    alloc_scaling_factors,
    cast_epilogue,
    get_cast_input_and_config,
    get_cast_output_config_impl,
    get_logical_hidden,
    get_physical_hidden,
)
from .per_token_cast_kernel import get_per_token_cast_kernel_asc, tall_prequant_tile_pays
from .types import QuantTensor


class _ScaleOptions(NamedTuple):
    use_tma_aligned_col_major_sf: bool
    round_sf: bool
    use_packed_ue8m0: bool


class _PreparedCast(NamedTuple):
    x: torch.Tensor
    x_sf: torch.Tensor | None
    in_config: CastInputConfig
    out_config: CastOutputConfig
    num_tokens: int
    hidden: int


def _validate_per_token_cast(
    x: torch.Tensor | QuantTensor,
    fmt: str,
    num_per_channels: int,
    x_block_size: tuple[int, int] | None,
    scale_options: _ScaleOptions,
    clamp_min_value: float | None = None,
) -> _PreparedCast:
    """Validate metadata without environment probes, JIT or device execution."""
    assert fmt in ('e4m3', 'e2m1')

    x_block_size = None if x_block_size is None else tuple(x_block_size)
    x, x_sf, in_config = get_cast_input_and_config(x, x_block_size)
    if x.device.type != 'npu':
        raise ValueError(f'x must be an NPU tensor, got {x.device}.')
    out_config = get_cast_output_config_impl(
        fmt,
        (1, num_per_channels),
        scale_options.use_tma_aligned_col_major_sf,
        scale_options.round_sf,
        scale_options.use_packed_ue8m0,
        clamp_min_value,
    )

    assert x.dim() == 2
    assert x.stride(1) == 1
    num_tokens, hidden = x.shape
    hidden = get_logical_hidden(hidden, x.dtype)
    assert num_per_channels in (16, 32, 64, 128) or (num_per_channels == hidden and hidden % 64 == 0)
    return _PreparedCast(x, x_sf, in_config, out_config, num_tokens, hidden)


def _per_token_cast_impl(
    x: torch.Tensor | QuantTensor,
    fmt: str,
    num_per_channels: int,
    scale_options: _ScaleOptions,
    x_block_size: tuple[int, int] | None = None,
    sf_only: bool = False,
    stochastic_cast: bool = False,
    sf: torch.Tensor | None = None,
    x_sf: torch.Tensor | None = None,
) -> torch.Tensor | QuantTensor:
    require_ascend()
    x = x if x_sf is None else (x, x_sf)
    x, x_sf, in_config, out_config, num_tokens, hidden = _validate_per_token_cast(
        x,
        fmt,
        num_per_channels,
        x_block_size,
        scale_options,
        get_amax_clamp_for_quant(fmt),
    )
    num_cores = get_num_vector_cores()

    # The kernel is built for a hidden size but not for a token count, so
    # the tile-shape question it cannot answer is answered here.
    kernel = get_per_token_cast_kernel_asc(
        hidden=hidden,
        token_stride=get_logical_hidden(x.stride(0), x.dtype),
        in_config=in_config,
        out_config=out_config,
        sf_only=sf_only,
        cast_only=sf is not None,
        stochastic_cast=stochastic_cast,
        small_batch=not tall_prequant_tile_pays(num_tokens, hidden, num_cores),
        num_cores=num_cores,
    )

    if should_print_kernel_source():
        print(kernel.get_kernel_source())

    out_x = torch.empty(
        (num_tokens, get_physical_hidden(hidden, out_config.torch_dtype)),
        dtype=out_config.torch_dtype,
        device=x.device,
    )
    out_sf = (
        sf
        if sf is not None
        else alloc_scaling_factors(
            (num_tokens, hidden),
            out_config=out_config,
            device=x.device,
        )
    )

    if num_tokens > 0:
        kernel(x, x_sf, out_x, out_sf)

    # Cast-only does not return SF. Avoid unnecessary dtype views of the
    # read-only caller buffer, especially empty inputs rebuilt by graph capture.
    if sf is not None and not sf_only:
        return out_x
    out_sf = cast_epilogue(out_sf, out_config)

    if sf_only:
        return out_sf
    return out_x, out_sf


def _allocate_cast_data(prepared):
    return torch.empty(
        (prepared.num_tokens, get_physical_hidden(prepared.hidden, prepared.out_config.torch_dtype)),
        dtype=prepared.out_config.torch_dtype,
        device=prepared.x.device,
    )


def _allocate_cast_scale(prepared):
    scale = alloc_scaling_factors((prepared.num_tokens, prepared.hidden), prepared.out_config, prepared.x.device)
    return cast_epilogue(scale, prepared.out_config)


@torch.library.custom_op('cann_ops_tilelang::per_token_cast', mutates_args=())
def per_token_cast(
    x: torch.Tensor,
    x_sf: torch.Tensor | None,
    fmt: str,
    num_per_channels: int,
    x_block_size: list[int] | None = None,
    use_tma_aligned_col_major_sf: bool = False,
    round_sf: bool = False,
    use_packed_ue8m0: bool = False,
    stochastic_cast: bool = False,
) -> QuantTensor:
    """Cast a matrix to FP8/FP4 with per-token (row-wise) scaling factors.

    Args:
        x: Input 2D tensor, or the data tensor of a pre-quantized input.
        x_sf: Input scaling factors for pre-quantized x; None for an unquantized input.
        fmt: Target quantized format (``'e4m3'`` or ``'e2m1'``).
        num_per_channels: Number of channels in each scaling block.
        x_block_size: Input scaling block size for pre-quantized inputs.
        use_tma_aligned_col_major_sf: Whether to use TMA-aligned column-major sf factors.
        round_sf: Whether to round scaling factors to powers of two.
        use_packed_ue8m0: Whether to use packed UE8M0 format for sf factors.
        stochastic_cast: Whether to use stochastic rounding for the narrowing cast.

    Returns:
        A tuple ``(out, out_sf)`` with quantized output and sf factors.

    The compile path uses custom operators with metadata-only fake implementations.
    Kernel math and stochastic rounding are unchanged. Use fixed-shape npugraph_ex
    execution in inference_mode; no autograd formula is registered.
    """
    scale_options = _ScaleOptions(use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0)
    return _per_token_cast_impl(
        x,
        fmt,
        num_per_channels,
        scale_options,
        x_block_size=x_block_size,
        stochastic_cast=stochastic_cast,
        x_sf=x_sf,
    )


@per_token_cast.register_fake
def _per_token_cast_fake(
    x,
    x_sf,
    fmt,
    num_per_channels,
    x_block_size=None,
    use_tma_aligned_col_major_sf=False,
    round_sf=False,
    use_packed_ue8m0=False,
    stochastic_cast=False,
):
    scale_options = _ScaleOptions(use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0)
    prepared = _validate_per_token_cast(
        x if x_sf is None else (x, x_sf), fmt, num_per_channels, x_block_size, scale_options
    )
    return _allocate_cast_data(prepared), _allocate_cast_scale(prepared)


def _per_token_cast_with_sf_only_impl(x, fmt, num_per_channels, scale_options):
    return _per_token_cast_impl(x, fmt, num_per_channels, scale_options, sf_only=True)


@torch.library.custom_op('cann_ops_tilelang::per_token_cast_with_sf_only', mutates_args=())
def per_token_cast_with_sf_only(
    x: torch.Tensor,
    fmt: str,
    num_per_channels: int,
    use_tma_aligned_col_major_sf: bool = False,
    round_sf: bool = False,
    use_packed_ue8m0: bool = False,
) -> torch.Tensor:
    """Return only the per-token scaling factors for an FP8/FP4 cast.

    Fixed-shape inference graph execution is supported with npugraph_ex.
    """
    scale_options = _ScaleOptions(use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0)
    return _per_token_cast_with_sf_only_impl(x, fmt, num_per_channels, scale_options)


@per_token_cast_with_sf_only.register_fake
def _per_token_cast_with_sf_only_fake(
    x,
    fmt,
    num_per_channels,
    use_tma_aligned_col_major_sf=False,
    round_sf=False,
    use_packed_ue8m0=False,
):
    scale_options = _ScaleOptions(use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0)
    prepared = _validate_per_token_cast(x, fmt, num_per_channels, None, scale_options)
    return _allocate_cast_scale(prepared)


def _per_token_cast_with_precomputed_sf_impl(x, fmt, num_per_channels, sf, scale_options):
    return _per_token_cast_impl(x, fmt, num_per_channels, scale_options, sf=sf)


@torch.library.custom_op('cann_ops_tilelang::per_token_cast_with_precomputed_sf', mutates_args=())
def per_token_cast_with_precomputed_sf(
    x: torch.Tensor,
    fmt: str,
    num_per_channels: int,
    sf: torch.Tensor,
    use_tma_aligned_col_major_sf: bool = False,
    round_sf: bool = False,
    use_packed_ue8m0: bool = False,
) -> torch.Tensor:
    """Cast with caller-provided per-token scaling factors.

    The supplied sf remains read-only.
    sf uses the raw kernel layout: transpose a TMA-aligned public scale tensor
    first, then view packed UE8M0 storage as uint8 when packing is enabled.
    Fixed-shape inference graph execution is supported with npugraph_ex.
    """
    scale_options = _ScaleOptions(use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0)
    return _per_token_cast_with_precomputed_sf_impl(x, fmt, num_per_channels, sf, scale_options)


@per_token_cast_with_precomputed_sf.register_fake
def _per_token_cast_with_precomputed_sf_fake(
    x,
    fmt,
    num_per_channels,
    sf,
    use_tma_aligned_col_major_sf=False,
    round_sf=False,
    use_packed_ue8m0=False,
):
    scale_options = _ScaleOptions(use_tma_aligned_col_major_sf, round_sf, use_packed_ue8m0)
    prepared = _validate_per_token_cast(x, fmt, num_per_channels, None, scale_options)
    return _allocate_cast_data(prepared)
