# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT

"""Dynamic AMP after backward, using a sticky flag across gradient groups."""

import logging
import math
import struct
from functools import lru_cache
from itertools import pairwise

import torch

from cann_ops_tilelang.config import get_num_vector_cores, require_ascend, should_print_kernel_source

from .loss_scale_kernel import (
    get_amp_update_scale_kernel,
    get_unscale_list_kernel,
    get_unscale_scalar_kernel,
    get_unscale_vector_kernel,
)

_DTYPES = {torch.float16: 'float16', torch.bfloat16: 'bfloat16', torch.float32: 'float32'}
_LIST_TILES_16 = (16384, 8192, 4096, 1024, 256, 64)
_LIST_TILES_32 = (8192, 4096, 1024, 256, 64)
_MAX_GRAD_NUMEL = 2**31 - 1


def _check_fake_disjoint(tensors):
    """Detect overlapping views of the same storage during FakeTensor tracing."""
    by_storage: dict[torch.UntypedStorage, list[tuple[int, int]]] = {}
    for tensor in tensors:
        length = tensor.nbytes
        offset = tensor.storage_offset()
        if not isinstance(length, int) or not isinstance(offset, int) or not length:
            continue
        storage_key = tensor.untyped_storage()
        start = offset * tensor.element_size()
        end = start + length
        spans = by_storage.setdefault(storage_key, [])
        for prev_start, prev_end in spans:
            if start < prev_end and prev_start < end:
                raise ValueError('AMP gradients and state tensors must have disjoint storage regions.')
        spans.append((start, end))


def _check_byte_ranges(spans, tensors):
    for tensor in tensors:
        size = tensor.nbytes
        if size:
            start = tensor.data_ptr()
            spans.append((start, start + size))
    spans.sort()
    for previous, current in pairwise(spans):
        if previous[1] > current[0]:
            raise ValueError('AMP gradients and state tensors must have disjoint storage regions.')


def _check_disjoint(tensors):
    _check_byte_ranges([], tensors)


def _unscale_states(found_inf, inv_scale, scale, tracker):
    device = found_inf.device
    for tensor in (found_inf, inv_scale):
        _check_tensor(tensor, device, torch.float32)
        if tensor.numel() != 1:
            raise ValueError('found_inf and inv_scale must each contain one element.')
    if scale is None and tracker is None:
        return (found_inf, inv_scale)
    if scale is None or tracker is None:
        raise ValueError('Pass scale and tracker together to protect both during unscale.')
    _check_tensor(scale, device, torch.float32)
    _check_tensor(tracker, device, torch.int32)
    if scale.shape != (1,) or tracker.shape != (1,):
        raise ValueError('AMP state tensors must have shape (1,).')
    return (found_inf, inv_scale, scale, tracker)


def _checked_gradient_sizes(grads, device):
    if not 1 <= len(grads) <= 256:
        raise ValueError('Expected 1 to 256 gradient tensors.')
    dtype = grads[0].dtype
    if dtype not in _DTYPES:
        raise TypeError('Gradients must use FP16, BF16 or FP32.')
    if device.type != 'npu':
        raise ValueError('All arguments must reside on the same NPU.')
    sizes = []
    for grad in grads:
        same_device_and_dtype = grad.device == device and grad.dtype == dtype
        if not same_device_and_dtype or grad.layout != torch.strided or not grad.is_contiguous():
            _check_tensor(grad, device, dtype)
        size = grad.numel()
        if size > _MAX_GRAD_NUMEL:
            raise ValueError(f'Each gradient tensor must contain at most {_MAX_GRAD_NUMEL} elements.')
        sizes.append(size)
    return sizes


def _is_plain_gradient(grad):
    # Packing creates a single storage view and would bypass per-slice subclass behavior.
    return isinstance(grad, torch.Tensor) and grad.__class__ is torch.Tensor


def _packed_gradient(grads, sizes, states):
    """Coalesce only consecutive slices of one flat NPU storage, inside custom_op."""
    first = grads[0]
    if not _is_plain_gradient(first) or first.data_ptr() & 31:
        return None
    storage = first.untyped_storage()
    offset = first.storage_offset()
    end = offset
    for grad, size in zip(grads, sizes, strict=True):
        if not size or not _is_plain_gradient(grad) or grad.untyped_storage() is not storage:
            return None
        if grad.storage_offset() != end:
            return None
        end += size
    total = end - offset
    if total > _MAX_GRAD_NUMEL:
        return None
    packed = first.as_strided((total,), (1,), offset)
    _check_byte_ranges([], (packed, *states))
    return _DTYPES[first.dtype], [packed], [total], [True]


def _prepare_unscale(grads, found_inf, inv_scale, scale, tracker):
    sizes = _checked_gradient_sizes(grads, found_inf.device)
    states = _unscale_states(found_inf, inv_scale, scale, tracker)
    # A second slice starting at zero cannot follow a nonempty first slice in the same storage.
    if len(grads) > 1 and _is_plain_gradient(grads[1]) and grads[1].storage_offset():
        packed = _packed_gradient(grads, sizes, states)
        if packed is not None:
            return packed
    element_size = grads[0].element_size()
    spans, flat, aligned = [], [], []
    for grad, size in zip(grads, sizes, strict=True):
        if size:
            start = grad.data_ptr()
            spans.append((start, start + size * element_size))
            flat.append(grad)
            aligned.append((start & 31) == 0)
    _check_byte_ranges(spans, states)
    if len(flat) != len(sizes):
        sizes = [size for size in sizes if size]
    flat = [g if g.ndim == 1 else g.view(-1) for g in flat]
    return _DTYPES[grads[0].dtype], flat, sizes, aligned


def _check_tensor(tensor, device, dtype):
    if device.type != 'npu' or tensor.device != device:
        raise ValueError('All arguments must reside on the same NPU.')
    if tensor.dtype != dtype:
        raise TypeError(f'Expected {dtype}, got {tensor.dtype}.')
    if tensor.layout != torch.strided or not tensor.is_contiguous():
        raise ValueError('Expected a contiguous strided tensor.')


def _validate_grads(grads, found_inf, inv_scale):
    _checked_gradient_sizes(grads, found_inf.device)
    _unscale_states(found_inf, inv_scale, None, None)


def _run_amp_kernel(kernel, *args):
    if should_print_kernel_source():
        logging.getLogger(__name__).warning('%s', kernel.get_kernel_source())
    kernel(*args)


def _uniform_tile(size, count, candidates, cores):
    for tile in candidates:
        if size % tile:
            continue
        widest = candidates[0]
        if tile != 256 or size < 64 * tile or count * (size // widest) < cores:
            return tile
        if size % widest <= tile:
            return widest
        # A wide exact tile keeps the row tail off the SIMT path.
        for wide in range(widest - 64, widest // 2 - 1, -64):
            if size % wide == 0:
                return wide
        return next(wide for wide in candidates if size % wide <= tile)
    return next(tile for tile in candidates if tile <= size and size % tile <= 256)


def _select_list_tile(sizes, dtype, cores):
    first = sizes[0]
    candidates = _LIST_TILES_32 if dtype == 'float32' else _LIST_TILES_16
    if first >= 64 and all(s == first for s in sizes[1:]):
        return _uniform_tile(first, len(sizes), candidates, cores)
    max_size = max(sizes)
    if max_size < 64:
        return 64
    # Prefer the largest high-throughput tile (>= 1024) that saturates cores while bounding tails.
    for tile in candidates:
        if not 1024 <= tile <= max_size:
            continue
        if sum(s // tile for s in sizes) >= cores and max(s % tile for s in sizes) <= 1024:
            return tile
    # Both candidate lists end at 64, so a remainder under 64 is always possible here.
    return next(tile for tile in candidates if tile <= max_size and max(s % tile for s in sizes) <= 256)


@lru_cache(maxsize=128)
def _list_plan(sizes, dtype, cores):
    # Only immutable geometry is reusable; storage ranges are checked on every call.
    tile = _select_list_tile(sizes, dtype, cores)
    first = sizes[0]
    uniform = first >= 64 and sizes.count(first) == len(sizes)
    if uniform:
        blocks, tail = divmod(first, tile)
        active = min(cores, len(sizes) * max(blocks, int(bool(tail))))
    else:
        blocks = sum(size // tile for size in sizes)
        tails = sum(size % tile != 0 for size in sizes)
        active = min(cores, max(blocks, tails, 1))
    return tile, active, uniform and first == tile and len(sizes) <= 2 * active, uniform


def _launch_list_batch(batch, batch_sizes, inv_1d, flag_1d, dtype, cores):
    count = len(batch)
    first = batch_sizes[0]
    tile, active, single_tile, is_uniform = _list_plan(tuple(batch_sizes), dtype, cores)
    split_bulk = first > 4096 and first % 64 == 0
    if is_uniform and tile == 64 and split_bulk:
        full = (first // 4096) * 4096
        _launch_list_batch([g[:full] for g in batch], [full] * len(batch), inv_1d, flag_1d, dtype, cores)
        rem = first - full
        _launch_list_batch([g[full:] for g in batch], [rem] * len(batch), inv_1d, flag_1d, dtype, cores)
        return
    kernel = get_unscale_list_kernel(count, tile, dtype, active, single_tile, is_uniform)
    _run_amp_kernel(kernel, inv_1d, flag_1d, *batch)


def _launch_single_unscale(tensor, size, is_aligned, dtype, inv_1d, flag_1d, cores):
    """Dispatch one non-empty gradient tensor to the aligned vector or scalar fallback kernel."""
    active = min(cores, (size + 255) // 256)
    if is_aligned and size >= 256:
        _run_amp_kernel(get_unscale_vector_kernel(dtype, active), inv_1d, flag_1d, tensor)
    else:
        _run_amp_kernel(get_unscale_scalar_kernel(dtype, active), tensor, inv_1d, flag_1d)


def _unscale_dense_precomputed(flat, sizes, aligned, dtype, flag, inverse):
    total = len(flat)
    if not total:
        return
    cores = get_num_vector_cores()
    inv_1d = inverse if inverse.ndim == 1 else inverse.view(-1)
    flag_1d = flag if flag.ndim == 1 else flag.view(-1)

    if total == 1:
        _launch_single_unscale(flat[0], sizes[0], aligned[0], dtype, inv_1d, flag_1d, cores)
        return

    if total <= 64 and all(aligned):
        _launch_list_batch(flat, sizes, inv_1d, flag_1d, dtype, cores)
        return

    # Batch consecutive 32B-aligned tensors (uniform or mixed-length) in chunks of up to 64
    # through get_unscale_list_kernel. Singletons and unaligned tensors use _launch_single_unscale.
    idx = 0
    while idx < total:
        if not aligned[idx]:
            _launch_single_unscale(flat[idx], sizes[idx], False, dtype, inv_1d, flag_1d, cores)
            idx += 1
            continue
        end = idx + 1
        while end < total and aligned[end]:
            end += 1
        for start in range(idx, end, 64):
            stop = min(start + 64, end)
            if stop - start == 1:
                _launch_single_unscale(flat[start], sizes[start], True, dtype, inv_1d, flag_1d, cores)
            else:
                _launch_list_batch(flat[start:stop], sizes[start:stop], inv_1d, flag_1d, dtype, cores)
        idx = end


@torch.library.custom_op('cann_ops_tilelang::amp_unscale', mutates_args=('grads', 'found_inf'))
def amp_unscale(
    grads: list[torch.Tensor],
    found_inf: torch.Tensor,
    inv_scale: torch.Tensor,
    scale: torch.Tensor | None = None,
    tracker: torch.Tensor | None = None,
) -> None:
    """Unscale disjoint contiguous ND gradients in place. A nonfinite input sets found_inf to one."""
    if found_inf.device.type != 'npu':
        raise ValueError('All arguments must reside on the same NPU.')
    require_ascend()
    dtype_name, flat, sizes, aligned = _prepare_unscale(grads, found_inf, inv_scale, scale, tracker)
    _unscale_dense_precomputed(flat, sizes, aligned, dtype_name, found_inf, inv_scale)


@amp_unscale.register_fake
def _amp_unscale_fake(grads, found_inf, inv_scale, scale=None, tracker=None):
    _checked_gradient_sizes(grads, found_inf.device)
    states = _unscale_states(found_inf, inv_scale, scale, tracker)
    _check_fake_disjoint((*grads, *states))


def _validate_update_parameters(growth_factor, backoff_factor, growth_interval):
    for name, value in (('growth_factor', growth_factor), ('backoff_factor', backoff_factor)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f'{name} must be a real number (excluding bool).')
    if isinstance(growth_interval, bool) or not isinstance(growth_interval, int):
        raise TypeError('growth_interval must be an integer (excluding bool).')
    if not 1 <= growth_interval <= 2**31 - 1:
        raise ValueError('growth_interval must be in [1, INT32_MAX].')
    return float(growth_factor), float(backoff_factor)


def _factor_bits(value: float) -> int:
    try:
        packed = struct.pack('=f', value)
    except OverflowError:
        packed = struct.pack('=f', math.copysign(math.inf, value))
    return struct.unpack('=i', packed)[0]


def _validate_state(scale, tracker, found_inf):
    if scale.dtype not in _DTYPES:
        raise TypeError('scale must use FP16, BF16 or FP32.')
    device = scale.device
    for tensor, dtype in ((scale, scale.dtype), (tracker, torch.int32), (found_inf, scale.dtype)):
        _check_tensor(tensor, device, dtype)
        if tensor.shape != (1,):
            raise ValueError('AMP state tensors must have shape (1,).')


# Preserve the caller's scalar types until validation; float and SymInt schemas coerce bool.
@torch.library.custom_op(
    'cann_ops_tilelang::amp_update_scale',
    mutates_args=(),
    schema='(Tensor scale, Tensor tracker, Tensor found_inf, Scalar growth_factor, '
    'Scalar backoff_factor, Scalar growth_interval) -> (Tensor, Tensor)',
)
def amp_update_scale(
    scale: torch.Tensor,
    tracker: torch.Tensor,
    found_inf: torch.Tensor,
    growth_factor: float,
    backoff_factor: float,
    growth_interval: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return new scale and tracker from contiguous ND inputs, retaining the old scale on FP32 growth overflow."""
    if scale.device.type != 'npu':
        raise ValueError('All arguments must reside on the same NPU.')
    require_ascend()
    growth_factor, backoff_factor = _validate_update_parameters(growth_factor, backoff_factor, growth_interval)
    _validate_state(scale, tracker, found_inf)
    states = (scale, tracker, found_inf)
    _check_disjoint(states)
    new_scale = torch.empty_like(scale)
    new_tracker = torch.empty_like(tracker)
    kernel = get_amp_update_scale_kernel(_DTYPES[scale.dtype])
    _run_amp_kernel(
        kernel,
        scale,
        tracker,
        found_inf,
        new_scale,
        new_tracker,
        _factor_bits(growth_factor),
        _factor_bits(backoff_factor),
        growth_interval,
    )
    return new_scale, new_tracker


@amp_update_scale.register_fake
def _amp_update_scale_fake(scale, tracker, found_inf, growth_factor, backoff_factor, growth_interval):
    _validate_update_parameters(growth_factor, backoff_factor, growth_interval)
    _validate_state(scale, tracker, found_inf)
    _check_fake_disjoint((scale, tracker, found_inf))
    return torch.empty_like(scale), torch.empty_like(tracker)
