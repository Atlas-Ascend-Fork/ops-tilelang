"""Public Ascend interfaces for fused normalization operators."""

from __future__ import annotations

import torch
from tilelang.ascend import language as T

from cann_ops_tilelang.config import get_num_vector_cores, require_ascend

from .norm_kernel import _norm_fwd_tl_ascend


def _launch_norm_kernel(
    tensor_args: tuple[torch.Tensor | None, ...],
    flags: list[int],
    scalars: list[float],
) -> None:
    require_ascend()
    x, out, weight, bias, residual, residual_out, x2, sf, out_origin = tensor_args
    kernel_fwd = _norm_kernel_for_launch(tensor_args, flags, scalars)
    kernel_fwd(
        x,
        out,
        weight,
        bias if bias is not None else weight,
        residual if residual is not None else x,
        residual_out if residual_out is not None else x,
        x2 if x2 is not None else x,
        sf if sf is not None else x,
        out_origin if out_origin is not None else x,
    )


def _norm_kernel_for_launch(
    tensor_args: tuple[torch.Tensor | None, ...],
    flags: list[int],
    scalars: list[float],
):
    x, out, _, bias, residual, residual_out, x2, _, out_origin = tensor_args
    (
        is_rms_norm,
        down_cast_before_norm,
        return_origin_out,
        do_fp8_cast,
        num_per_channels,
        round_sf,
        use_packed_ue8m0,
        out_dtype_code,
    ) = flags
    eps, out_scale, x_scale = scalars
    dtype_str = 'float' if x.dtype == torch.float else 'bfloat16'
    out_dtype_str = ('float', 'bfloat16', T.float8_e4m3fn)[out_dtype_code]
    return _norm_fwd_tl_ascend(
        x.shape[-1],
        dtype_str,
        T.float8_e4m3fn if do_fp8_cast else out_dtype_str,
        residual is not None,
        residual_out is not None,
        bias is not None,
        bool(is_rms_norm),
        eps,
        out_scale,
        bool(down_cast_before_norm),
        bool(return_origin_out),
        x2 is not None,
        x_scale,
        x_stride_s=x.stride(1),
        y_stride_s=out.stride(1),
        residual_stride_s=residual.stride(1) if residual is not None else x.stride(1),
        residual_out_stride_s=residual_out.stride(1) if residual_out is not None else x.stride(1),
        x2_stride_s=x2.stride(1) if x2 is not None else x.stride(1),
        y_origin_stride_s=out_origin.stride(1) if out_origin is not None else x.stride(1),
        do_fp8_cast=bool(do_fp8_cast),
        num_per_channels=num_per_channels,
        round_sf=bool(round_sf),
        use_packed_ue8m0=bool(use_packed_ue8m0),
        num_cores=get_num_vector_cores(),
    )


def _validate_norm_tensors(x, weight, residual, bias, x2, x_scale) -> None:
    if x2 is not None and x_scale is not None:
        raise ValueError('x2 and x_scale are mutually exclusive.')
    if x.device.type != 'npu':
        raise ValueError(f'x must be an NPU tensor, got {x.device}.')
    for name, tensor in (
        ('weight', weight),
        ('residual', residual),
        ('bias', bias),
        ('x2', x2),
    ):
        if tensor is not None and tensor.device != x.device:
            raise ValueError(f'{name} must be on {x.device}, got {tensor.device}.')
    batch, seq_len, hidden_dim = x.shape
    if hidden_dim <= 0 or hidden_dim % 64 != 0:
        raise ValueError(f'the hidden dimension must be a positive multiple of 64, got {hidden_dim}.')
    assert x.stride(-1) == 1
    assert weight.shape == (hidden_dim,), f'{weight.shape=} {hidden_dim=}'
    assert weight.stride(-1) == 1
    if residual is not None:
        assert residual.shape == (batch, seq_len, hidden_dim) and residual.stride(-1) == 1
    if bias is not None:
        assert bias.shape == (hidden_dim,) and bias.stride(-1) == 1
        assert bias.dtype == weight.dtype
    if x2 is not None:
        assert x2.shape == x.shape and x2.stride() == x.stride()
        assert x2.dtype == x.dtype


def _validate_norm_fp8(hidden_dim: int, do_fp8_cast: bool, num_per_channels: int) -> None:
    if do_fp8_cast:
        if num_per_channels not in (32, 128):
            raise ValueError(f'num_per_channels must be 32 or 128 for FP8 output, got {num_per_channels}.')
        if hidden_dim % num_per_channels != 0:
            raise ValueError(
                f'the hidden dimension ({hidden_dim}) must be divisible by num_per_channels ({num_per_channels}).'
            )


def _allocate_norm_scale(x, num_per_channels, use_tma_aligned_col_major_sf, use_packed_ue8m0):
    batch, seq_len, hidden_dim = x.shape
    groups = hidden_dim // num_per_channels
    if use_packed_ue8m0:
        raw = torch.empty((batch, (groups + 1) // 2, seq_len), dtype=torch.int16, device=x.device)
        pointer = raw.view(torch.uint8).as_strided((batch * ((groups + 1) // 2), 2 * seq_len), (2 * seq_len, 1))
        return raw.transpose(1, 2), pointer
    if use_tma_aligned_col_major_sf:
        col_stride = (seq_len + 3) // 4 * 4
        scale = torch.empty((batch, col_stride, groups), dtype=torch.float32, device=x.device)
        scale = torch.as_strided(scale, scale.shape, (groups * col_stride, 1, col_stride))
        scale = scale[:, :seq_len, :]
        return scale, scale
    scale = torch.empty((batch, seq_len, groups), dtype=torch.float32, device=x.device)
    return scale, scale


def _norm_output_dtype_code(x_dtype: torch.dtype, out_dtype: torch.dtype | None, do_fp8_cast: bool) -> int:
    if x_dtype not in (torch.float, torch.bfloat16):
        raise AssertionError('Unsupported dtype')
    selected = x_dtype if out_dtype is None else out_dtype
    if selected == torch.float:
        return 0
    if selected == torch.bfloat16:
        return 1
    if selected == torch.float8_e4m3fn and do_fp8_cast:
        return 2
    raise AssertionError('Unsupported dtype')


def _allocate_norm_buffers(
    x,
    out_dtype,
    residual,
    residual_dtype,
    return_origin_out,
    do_fp8_cast,
    num_per_channels,
    use_tma_aligned_col_major_sf,
    use_packed_ue8m0,
):
    out = torch.empty_like(x, dtype=x.dtype if out_dtype is None else out_dtype)
    residual_out = (
        torch.empty(x.shape, device=x.device, dtype=x.dtype if residual_dtype is None else residual_dtype)
        if residual is not None
        else None
    )
    origin = torch.empty_like(x) if return_origin_out else None
    scale, scale_pointer = (
        _allocate_norm_scale(x, num_per_channels, use_tma_aligned_col_major_sf, use_packed_ue8m0)
        if do_fp8_cast
        else (None, None)
    )
    return out, scale, origin, residual_out, scale_pointer


def _norm_flags(
    is_rms_norm,
    down_cast_before_norm,
    return_origin_out,
    do_fp8_cast,
    num_per_channels,
    round_sf,
    use_packed_ue8m0,
    out_dtype_code,
) -> list[int]:
    return [
        int(is_rms_norm),
        int(down_cast_before_norm),
        int(return_origin_out),
        int(do_fp8_cast),
        num_per_channels if do_fp8_cast else 1,
        int(round_sf),
        int(use_packed_ue8m0),
        out_dtype_code,
    ]


def _norm_fn_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    out_scale: float = 1.0,
    out_dtype: torch.dtype | None = None,
    residual_dtype: torch.dtype | None = None,
    is_rms_norm: bool = True,
    down_cast_before_norm: bool = False,
    # optional fused input update; only one of x2 and x_scale may be provided
    x2: torch.Tensor | None = None,
    x_scale: float | None = None,
    # optional FP8 cast
    do_fp8_cast: bool = False,
    num_per_channels: int = 0,
    use_tma_aligned_col_major_sf: bool = False,
    round_sf: bool = False,
    use_packed_ue8m0: bool = False,
    return_origin_out: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    _validate_norm_tensors(x, weight, residual, bias, x2, x_scale)
    assert not use_packed_ue8m0 or use_tma_aligned_col_major_sf
    if residual is not None:
        residual_dtype = residual.dtype
    if residual_dtype is not None:
        assert x.dtype == residual_dtype
    _validate_norm_fp8(x.shape[-1], do_fp8_cast, num_per_channels)
    out, sf, out_origin, residual_out, scale_pointer = _allocate_norm_buffers(
        x,
        out_dtype,
        residual,
        residual_dtype,
        return_origin_out,
        do_fp8_cast,
        num_per_channels,
        use_tma_aligned_col_major_sf,
        use_packed_ue8m0,
    )
    flags = _norm_flags(
        is_rms_norm,
        down_cast_before_norm,
        return_origin_out,
        do_fp8_cast,
        num_per_channels,
        round_sf,
        use_packed_ue8m0,
        _norm_output_dtype_code(x.dtype, out_dtype, do_fp8_cast),
    )
    _launch_norm_kernel(
        (x, out, weight, bias, residual, residual_out, x2, scale_pointer, out_origin),
        flags,
        [eps, out_scale, 1.0 if x_scale is None else x_scale],
    )
    return out, sf, out_origin, residual_out


_NORM_SCHEMA = (
    '(Tensor x, Tensor weight, float eps, Tensor? residual=None, Tensor? bias=None, '
    'float out_scale=1., ScalarType? out_dtype=None, ScalarType? residual_dtype=None, '
    'bool is_rms_norm=True, bool down_cast_before_norm=False, Tensor? x2=None, '
    'float? x_scale=None, bool do_fp8_cast=False, int num_per_channels=0, '
    'bool use_tma_aligned_col_major_sf=False, bool round_sf=False, '
    'bool use_packed_ue8m0=False, bool return_origin_out=False) '
    '-> (Tensor, Tensor?, Tensor?, Tensor?)'
)


@torch.library.custom_op('cann_ops_tilelang::norm_fn', mutates_args=(), schema=_NORM_SCHEMA)
def norm_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    residual: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    out_scale: float = 1.0,
    out_dtype: torch.dtype | None = None,
    residual_dtype: torch.dtype | None = None,
    is_rms_norm: bool = True,
    down_cast_before_norm: bool = False,
    x2: torch.Tensor | None = None,
    x_scale: float | None = None,
    do_fp8_cast: bool = False,
    num_per_channels: int = 0,
    use_tma_aligned_col_major_sf: bool = False,
    round_sf: bool = False,
    use_packed_ue8m0: bool = False,
    return_origin_out: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Return normalized output, optional scales, pre-cast output and residual sum."""
    return _norm_fn_impl(
        x,
        weight,
        eps,
        residual,
        bias,
        out_scale,
        out_dtype,
        residual_dtype,
        is_rms_norm,
        down_cast_before_norm,
        x2,
        x_scale,
        do_fp8_cast,
        num_per_channels,
        use_tma_aligned_col_major_sf,
        round_sf,
        use_packed_ue8m0,
        return_origin_out,
    )


@norm_fn.register_fake
def _norm_fn_fake(
    x,
    weight,
    eps,
    residual=None,
    bias=None,
    out_scale=1.0,
    out_dtype=None,
    residual_dtype=None,
    is_rms_norm=True,
    down_cast_before_norm=False,
    x2=None,
    x_scale=None,
    do_fp8_cast=False,
    num_per_channels=0,
    use_tma_aligned_col_major_sf=False,
    round_sf=False,
    use_packed_ue8m0=False,
    return_origin_out=False,
):
    del eps, out_scale, is_rms_norm, down_cast_before_norm, round_sf
    _validate_norm_tensors(x, weight, residual, bias, x2, x_scale)
    assert not use_packed_ue8m0 or use_tma_aligned_col_major_sf
    _validate_norm_fp8(x.shape[-1], do_fp8_cast, num_per_channels)
    out, sf, origin, residual_sum, _ = _allocate_norm_buffers(
        x,
        out_dtype,
        residual,
        residual_dtype,
        return_origin_out,
        do_fp8_cast,
        num_per_channels,
        use_tma_aligned_col_major_sf,
        use_packed_ue8m0,
    )
    return out, sf, origin, residual_sum


def _validate_layer_norm_tensors(x, weight, bias, residual, x2, x_scale) -> None:
    if x.ndim not in (2, 3) or x.stride(-1) != 1:
        raise ValueError('x must be a 2D or 3D tensor with unit last stride.')
    if x2 is not None and x_scale is not None:
        raise ValueError('x2 and x_scale are mutually exclusive.')
    if x2 is not None and (x2.shape, x2.stride(), x2.dtype) != (x.shape, x.stride(), x.dtype):
        raise ValueError('x2 must match x shape, strides and dtype.')
    if weight.shape != (x.shape[-1],) or not weight.is_contiguous():
        raise ValueError('weight must be a contiguous vector matching the hidden dimension.')
    if bias is not None and (bias.shape != weight.shape or not bias.is_contiguous()):
        raise ValueError('bias must be a contiguous vector matching weight.')
    if residual is not None and (residual.shape != x.shape or residual.stride(-1) != 1):
        raise ValueError('residual must match x shape and have unit last stride.')


def _validate_layer_norm_options(
    residual,
    bias,
    fmt,
    num_per_channels,
    use_tma_aligned_col_major_sf,
    use_packed_ue8m0,
    down_cast_before_norm,
    out_scale,
) -> None:
    if down_cast_before_norm and residual is None:
        raise ValueError('down_cast_before_norm requires residual.')
    if (fmt == '') != (num_per_channels == 0):
        raise ValueError('fmt and num_per_channels must be specified together.')
    if out_scale != 1.0 and bias is not None:
        raise ValueError('out_scale requires bias=None.')
    if use_packed_ue8m0 and not use_tma_aligned_col_major_sf:
        raise ValueError('packed UE8M0 scales require aligned column-major layout.')


def _validate_layer_norm_inputs(
    x,
    weight,
    bias,
    residual,
    x2,
    x_scale,
    fmt,
    num_per_channels,
    use_tma_aligned_col_major_sf,
    use_packed_ue8m0,
    down_cast_before_norm,
    out_scale,
) -> None:
    _validate_layer_norm_tensors(x, weight, bias, residual, x2, x_scale)
    _validate_layer_norm_options(
        residual,
        bias,
        fmt,
        num_per_channels,
        use_tma_aligned_col_major_sf,
        use_packed_ue8m0,
        down_cast_before_norm,
        out_scale,
    )


def _expand_layer_inputs(x, x2, residual):
    original_shape = x.shape
    if x.ndim == 2:
        x = x.view(1, *original_shape)
        if x2 is not None:
            x2 = x2.view(1, *original_shape)
        if residual is not None:
            residual = residual.view(1, *original_shape)
    return original_shape, x, x2, residual


def _finish_layer_outputs(output, scale, origin, residual_sum, shape, return_bf16, do_fp8_cast, fake=False):
    output = output.view(*shape)
    if scale is not None and len(shape) == 2:
        scale = scale[0]
    source = origin if do_fp8_cast else output
    out_bf16 = None
    if return_bf16:
        out_bf16 = (
            torch.empty_like(source, dtype=torch.bfloat16).view(*shape)
            if fake
            else source.to(torch.bfloat16).clone().view(*shape)
        )
    residual_sum = residual_sum.view(*shape) if residual_sum is not None else None
    return output, scale, out_bf16, residual_sum


def _layer_norm_fn_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    eps: float = 1e-6,
    is_rms_norm: bool = False,
    fmt: str = '',
    num_per_channels: int = 0,
    use_tma_aligned_col_major_sf: bool = False,
    round_sf: bool = False,
    use_packed_ue8m0: bool = False,
    return_bf16: bool = False,
    out_scale: float = 1.0,
    down_cast_before_norm: bool = False,
    x2: torch.Tensor | None = None,
    x_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    _validate_layer_norm_inputs(
        x,
        weight,
        bias,
        residual,
        x2,
        x_scale,
        fmt,
        num_per_channels,
        use_tma_aligned_col_major_sf,
        use_packed_ue8m0,
        down_cast_before_norm,
        out_scale,
    )
    original_shape, x, x2, residual = _expand_layer_inputs(x, x2, residual)
    do_fp8_cast = bool(fmt)
    output, scale, origin, residual_sum = _norm_fn_impl(
        x,
        weight,
        eps,
        residual=residual,
        bias=bias,
        out_scale=out_scale,
        out_dtype=torch.float8_e4m3fn if do_fp8_cast else x.dtype,
        residual_dtype=residual.dtype if residual is not None else None,
        is_rms_norm=is_rms_norm,
        down_cast_before_norm=down_cast_before_norm,
        x2=x2,
        x_scale=x_scale,
        do_fp8_cast=do_fp8_cast,
        num_per_channels=num_per_channels,
        use_tma_aligned_col_major_sf=use_tma_aligned_col_major_sf,
        round_sf=round_sf,
        use_packed_ue8m0=use_packed_ue8m0,
        return_origin_out=return_bf16,
    )
    return _finish_layer_outputs(output, scale, origin, residual_sum, original_shape, return_bf16, do_fp8_cast)


_LAYER_NORM_SCHEMA = (
    '(Tensor x, Tensor weight, Tensor? bias=None, Tensor? residual=None, '
    'float eps=1e-6, bool is_rms_norm=False, str fmt="", int num_per_channels=0, '
    'bool use_tma_aligned_col_major_sf=False, bool round_sf=False, '
    'bool use_packed_ue8m0=False, bool return_bf16=False, float out_scale=1., '
    'bool down_cast_before_norm=False, Tensor? x2=None, float? x_scale=None) '
    '-> (Tensor, Tensor?, Tensor?, Tensor?)'
)


@torch.library.custom_op('cann_ops_tilelang::layer_norm_fn', mutates_args=(), schema=_LAYER_NORM_SCHEMA)
def layer_norm_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
    eps: float = 1e-6,
    is_rms_norm: bool = False,
    fmt: str = '',
    num_per_channels: int = 0,
    use_tma_aligned_col_major_sf: bool = False,
    round_sf: bool = False,
    use_packed_ue8m0: bool = False,
    return_bf16: bool = False,
    out_scale: float = 1.0,
    down_cast_before_norm: bool = False,
    x2: torch.Tensor | None = None,
    x_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Return normalized output, optional FP8 scales, BF16 output and residual sum."""
    return _layer_norm_fn_impl(
        x,
        weight,
        bias,
        residual,
        eps,
        is_rms_norm,
        fmt,
        num_per_channels,
        use_tma_aligned_col_major_sf,
        round_sf,
        use_packed_ue8m0,
        return_bf16,
        out_scale,
        down_cast_before_norm,
        x2,
        x_scale,
    )


@layer_norm_fn.register_fake
def _layer_norm_fn_fake(
    x,
    weight,
    bias=None,
    residual=None,
    eps=1e-6,
    is_rms_norm=False,
    fmt='',
    num_per_channels=0,
    use_tma_aligned_col_major_sf=False,
    round_sf=False,
    use_packed_ue8m0=False,
    return_bf16=False,
    out_scale=1.0,
    down_cast_before_norm=False,
    x2=None,
    x_scale=None,
):
    _validate_layer_norm_inputs(
        x,
        weight,
        bias,
        residual,
        x2,
        x_scale,
        fmt,
        num_per_channels,
        use_tma_aligned_col_major_sf,
        use_packed_ue8m0,
        down_cast_before_norm,
        out_scale,
    )
    original_shape, x, x2, residual = _expand_layer_inputs(x, x2, residual)
    output, scale, origin, residual_sum = _norm_fn_fake(
        x,
        weight,
        eps,
        residual,
        bias,
        out_scale,
        torch.float8_e4m3fn if fmt else x.dtype,
        residual.dtype if residual is not None else None,
        is_rms_norm,
        down_cast_before_norm,
        x2,
        x_scale,
        bool(fmt),
        num_per_channels,
        use_tma_aligned_col_major_sf,
        round_sf,
        use_packed_ue8m0,
        return_bf16,
    )
    return _finish_layer_outputs(output, scale, origin, residual_sum, original_shape, return_bf16, bool(fmt), fake=True)
