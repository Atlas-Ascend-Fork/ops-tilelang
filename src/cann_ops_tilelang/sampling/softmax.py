"""Softmax operators for Ascend."""

import torch

from cann_ops_tilelang.config import get_num_vector_cores, require_ascend, should_print_kernel_source

from .softmax_kernel import _softmax_tl_ascend, get_block_size

_SUPPORTED_DTYPES = (torch.float16, torch.bfloat16, torch.float32)


def _validate_softmax(x: torch.Tensor) -> None:
    if not isinstance(x, torch.Tensor):
        raise TypeError('x must be a torch.Tensor.')
    if x.device.type != 'npu':
        raise ValueError(f'x must be on an NPU, got {x.device}.')
    if x.dtype not in _SUPPORTED_DTYPES:
        raise TypeError(f'x must have one of {_SUPPORTED_DTYPES}, got {x.dtype}.')
    if x.ndim != 2 or x.stride(1) != 1:
        raise ValueError('x must be a two-dimensional tensor contiguous in its last dimension.')
    if x.shape[1] <= 0:
        raise ValueError('x must have a non-empty vocabulary dimension.')


def _run_softmax(
    x: torch.Tensor,
    *,
    do_softmax: bool,
    do_logsoftmax: bool,
    inplace_softmax: bool = False,
    inplace_logsoftmax: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    require_ascend()
    _validate_softmax(x)
    softmax_out = (
        (x if inplace_softmax else torch.empty_like(x, memory_format=torch.contiguous_format)) if do_softmax else None
    )
    logsoftmax_out = (
        (x if inplace_logsoftmax else torch.empty_like(x, memory_format=torch.contiguous_format))
        if do_logsoftmax
        else None
    )
    if x.shape[0] == 0:
        return softmax_out, logsoftmax_out

    kernel = _softmax_tl_ascend(
        vocab_size=x.shape[1],
        vocab_block_size=get_block_size(x.shape[1]),
        dtype=x.dtype,
        do_softmax=do_softmax,
        do_logsoftmax=do_logsoftmax,
        inplace_softmax=inplace_softmax,
        inplace_logsoftmax=inplace_logsoftmax,
        num_cores=get_num_vector_cores(),
    )
    if should_print_kernel_source():
        print(kernel.get_kernel_source())
    # In-place kernels write logits directly; their packed output arguments are unused.
    kernel(x, None if inplace_softmax else softmax_out, None if inplace_logsoftmax else logsoftmax_out)
    return softmax_out, logsoftmax_out


def _softmax_impl(x: torch.Tensor) -> torch.Tensor:
    output, _ = _run_softmax(x, do_softmax=True, do_logsoftmax=False)
    assert output is not None
    return output


@torch.library.custom_op('cann_ops_tilelang::softmax', mutates_args=())
def softmax(x: torch.Tensor) -> torch.Tensor:
    """Compute softmax along the last dimension."""
    return _softmax_impl(x)


@softmax.register_fake
def _softmax_fake(x):
    _validate_softmax(x)
    return torch.empty_like(x, memory_format=torch.contiguous_format)


def _log_softmax_impl(x: torch.Tensor) -> torch.Tensor:
    _, output = _run_softmax(x, do_softmax=False, do_logsoftmax=True)
    assert output is not None
    return output


@torch.library.custom_op('cann_ops_tilelang::log_softmax', mutates_args=())
def log_softmax(x: torch.Tensor) -> torch.Tensor:
    """Compute log-softmax along the last dimension."""
    return _log_softmax_impl(x)


@log_softmax.register_fake
def _log_softmax_fake(x):
    return _softmax_fake(x)


def _softmax_and_logsoftmax_impl(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    softmax_out, logsoftmax_out = _run_softmax(x, do_softmax=True, do_logsoftmax=True)
    assert softmax_out is not None and logsoftmax_out is not None
    return softmax_out, logsoftmax_out


@torch.library.custom_op('cann_ops_tilelang::softmax_and_logsoftmax', mutates_args=())
def softmax_and_logsoftmax(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute softmax and log-softmax with one kernel launch."""
    return _softmax_and_logsoftmax_impl(x)


@softmax_and_logsoftmax.register_fake
def _softmax_and_logsoftmax_fake(x):
    _validate_softmax(x)
    return (
        torch.empty_like(x, memory_format=torch.contiguous_format),
        torch.empty_like(x, memory_format=torch.contiguous_format),
    )


def _softmax_inplace_impl(x: torch.Tensor) -> None:
    _run_softmax(x, do_softmax=True, do_logsoftmax=False, inplace_softmax=True)


@torch.library.custom_op('cann_ops_tilelang::softmax_inplace', mutates_args=('x',))
def softmax_inplace(x: torch.Tensor) -> None:
    """Compute softmax along the last dimension in place and return None."""
    _softmax_inplace_impl(x)


@softmax_inplace.register_fake
def _softmax_inplace_fake(x):
    _validate_softmax(x)


def _log_softmax_inplace_impl(x: torch.Tensor) -> None:
    _run_softmax(x, do_softmax=False, do_logsoftmax=True, inplace_logsoftmax=True)


@torch.library.custom_op('cann_ops_tilelang::log_softmax_inplace', mutates_args=('x',))
def log_softmax_inplace(x: torch.Tensor) -> None:
    """Compute log-softmax along the last dimension in place and return None."""
    _log_softmax_inplace_impl(x)


@log_softmax_inplace.register_fake
def _log_softmax_inplace_fake(x):
    _validate_softmax(x)
