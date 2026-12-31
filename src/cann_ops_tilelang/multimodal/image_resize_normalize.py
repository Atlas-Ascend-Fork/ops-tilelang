# MIT License
#
# Copyright (c) 2026 ops-tilelang contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Public interface for fused NCHW bilinear resize and normalization."""

import logging

import torch

from cann_ops_tilelang.config import get_num_vector_cores, require_ascend, should_print_kernel_source

_logger = logging.getLogger(__name__)


def _validate_input_tensors(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor) -> None:
    for name, value in (('x', x), ('mean', mean), ('std', std)):
        if not isinstance(value, torch.Tensor):
            raise TypeError(f'{name} must be a torch.Tensor.')
        if value.layout != torch.strided:
            raise ValueError(f'{name} must have strided layout.')
        if value.dtype != x.dtype:
            raise TypeError('All inputs must have the same dtype.')
        if value.requires_grad:
            raise ValueError('image_resize_normalize supports inference tensors only.')
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise TypeError('Only float16, bfloat16 and float32 are supported.')
    if x.ndim != 4:
        raise ValueError('x must have shape (B, C, H, W).')


def _validate_resize_args(out_h: int, out_w: int, align_corners: bool) -> None:
    for name, value in (('out_h', out_h), ('out_w', out_w)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f'{name} must be an integer.')
        if value <= 0:
            raise ValueError(f'{name} must be positive.')
    if not isinstance(align_corners, bool):
        raise TypeError('align_corners must be a bool.')


def _validate_shapes(
    x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, out_h: int, out_w: int
) -> tuple[int, int, int, int]:
    batch, channels, height, width = x.shape
    if not 1 <= channels <= 64 or height <= 0 or width <= 0:
        raise ValueError('Require 1 <= C <= 64 and positive H, W.')
    if mean.shape != (channels,) or std.shape != (channels,):
        raise ValueError('mean and std must have shape (C,).')
    if x.dtype != torch.float32 and width > 65536:
        raise ValueError('16-bit gather indices require W <= 65536.')
    if max(x.numel(), batch * channels * out_h * out_w) > 2**31 - 1:
        raise ValueError('Input and output sizes must fit signed 32-bit indexing.')
    return batch, channels, height, width


def _validate_shared_memory_budget(x: torch.Tensor, channels: int, width: int, out_h: int, out_w: int) -> None:
    # Conservative bound on statically allocated shared buffers, including
    # per-buffer alignment. Leave room for backend-generated temporaries.
    element_size = x.element_size()
    chunk = 64 if element_size == 4 else 128
    width_pad = (width * element_size + 31) // 32 * 32 // element_size
    ow_pad = (out_w + chunk - 1) // chunk * chunk
    oh_pad = (out_h + chunk - 1) // chunk * chunk
    shared_bytes = (
        4 * width_pad * element_size
        + 2 * ow_pad * element_size
        + 2 * ow_pad * element_size
        + 4 * (ow_pad + oh_pad)
        + 2 * channels * element_size
        + 8 * channels
        + 10 * 32
    )
    if shared_bytes > 128 * 1024:
        raise ValueError('Shape exceeds the conservative 128 KiB shared-buffer budget.')


def _validate_metadata(x, mean, std, out_h, out_w, align_corners):
    _validate_input_tensors(x, mean, std)
    _validate_resize_args(out_h, out_w, align_corners)
    batch, channels, _, width = _validate_shapes(x, mean, std, out_h, out_w)
    _validate_shared_memory_budget(x, channels, width, out_h, out_w)
    return batch, channels, out_h, out_w


def _image_resize_normalize_impl(x, mean, std, out_h, out_w, align_corners):
    shape = _validate_metadata(x, mean, std, out_h, out_w, align_corners)
    require_ascend()
    result = torch.empty(shape, device=x.device, dtype=x.dtype)
    batch, channels, height, width = x.shape
    if batch == 0:
        return result
    from .image_resize_normalize_kernel import get_image_resize_normalize_kernel

    kernel, spatial_input = get_image_resize_normalize_kernel(
        batch,
        channels,
        height,
        width,
        out_h,
        out_w,
        str(x.dtype).removeprefix('torch.'),
        align_corners,
        get_num_vector_cores(),
    )
    if should_print_kernel_source():
        _logger.info('Generated ImageResizeNormalize kernel source:\n%s', kernel.get_kernel_source())
    data = x.contiguous()
    data = data.view(batch * channels, height, width) if spatial_input else data.view(-1)
    kernel(data, mean.contiguous(), std.contiguous(), result.view(-1))
    return result


# Scalar keeps the Python types intact until validation (e.g. reject True as a size).
@torch.library.custom_op(
    'cann_ops_tilelang::image_resize_normalize',
    mutates_args=(),
    schema=(
        '(Tensor x, Tensor mean, Tensor std, Scalar out_h=224, Scalar out_w=224, Scalar align_corners=False) -> Tensor'
    ),
)
def image_resize_normalize(
    x: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    out_h: int = 224,
    out_w: int = 224,
    align_corners: bool = False,
) -> torch.Tensor:
    """Bilinearly resize NCHW images and normalize each channel in FP32.

    Supply ND tensors on the current NPU, with one common dtype (FP16, BF16
    or FP32). The channel vectors have shape (C,), with 1 <= C <= 64.
    Returns a new contiguous tensor of shape (B, C, out_h, out_w) in x.dtype.
    Noncontiguous inputs are copied. Empty batches do not launch a kernel.
    For fixed-shape graph inference use torch.compile with backend='npugraph_ex'.
    No autograd formula is registered.
    """
    return _image_resize_normalize_impl(x, mean, std, out_h, out_w, align_corners)


@image_resize_normalize.register_fake
def _image_resize_normalize_fake(x, mean, std, out_h=224, out_w=224, align_corners=False):
    shape = _validate_metadata(x, mean, std, out_h, out_w, align_corners)
    return torch.empty(shape, device=x.device, dtype=x.dtype)
