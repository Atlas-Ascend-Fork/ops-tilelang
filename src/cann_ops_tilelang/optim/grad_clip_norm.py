# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

from __future__ import annotations

import functools
import logging
import math
import numbers
import struct
from collections.abc import Sequence
from dataclasses import dataclass

import torch

from cann_ops_tilelang.config import (
    get_num_vector_cores,
    require_ascend,
    should_print_kernel_source,
)

from .grad_clip_norm_kernel import (
    TINY_MAX_BYTES,
    get_fused_single_kernel,
    get_list_fused_var_kernel,
    get_list_stage1_var_kernel,
    get_list_stage2_var_kernel,
    get_stage1_single_kernel,
    get_stage2_single_kernel,
    get_stage15_from_norm_kernel,
    get_stage15_merge_kernel,
    get_tiny_single_kernel,
)

_DTYPE_NAMES = {
    torch.float32: 'float32',
    torch.bfloat16: 'bfloat16',
    torch.float16: 'float16',
}
_MAX_GRAD_NUMEL = (1 << 31) - 1
_FLT_MAX = 3.4028234663852886e38
_FLT_MAX_INT = ((1 << 24) - 1) << 104
_LIST_BUCKETS = (8, 16, 32, 64, 128)
_SINGLE_KERNEL_LIST_CAP = 128
_PARTIAL_STRIDE = 16
_SINGLE_CORE_ELEMS = 256
_CTRL_LEN = 8

_GRAD_CLIP_NORM_SCHEMA = '(Tensor(a!)[] grads, Scalar max_norm, Scalar norm_type=2.0, Scalar eps=1e-6) -> Tensor'
_GRAD_CLIP_NORM_SINGLE_SCHEMA = '(Tensor(a!) grad, Scalar max_norm, Scalar norm_type=2.0, Scalar eps=1e-6) -> Tensor'
_GRAD_NORM_SCHEMA = '(Tensor[] grads, Scalar norm_type=2.0) -> Tensor'
_GRAD_CLIP_WITH_NORM_SCHEMA = '(Tensor(a!)[] grads, Scalar max_norm, Tensor total_norm, Scalar eps=1e-6) -> ()'
_GRAD_CLIP_WITH_NORM_SINGLE_SCHEMA = '(Tensor(a!) grad, Scalar max_norm, Tensor total_norm, Scalar eps=1e-6) -> ()'
_GRAD_CLIP_PREPARE_CTRL_SCHEMA = '(Tensor[] grads, Scalar max_norm, Tensor total_norm, Scalar eps=1e-6) -> Tensor'
_GRAD_CLIP_APPLY_CTRL_SCHEMA = '(Tensor(a!) grad, Tensor ctrl) -> ()'


@dataclass
class _CoalesceRun:
    tensor: torch.Tensor
    ptr: int
    end: int
    count: int
    slices: int
    plain: bool
    storage_ptr: int = -1
    storage_nbytes: int = 0


def _launch_kernel(kernel, *args) -> None:
    if should_print_kernel_source():
        logging.getLogger(__name__).info('%s', kernel.get_kernel_source())
    kernel(*args)


def _warn_multi_kernel(api_name: str, slice_count: int, kernel_count: int) -> None:
    logging.getLogger(__name__).warning(
        '%s: %d non-empty uncoalesced gradient slices exceed single-kernel cap (%d), '
        'launching %d kernels; pass <= %d tensors or pack into contiguous buffers for a '
        'single kernel launch.',
        api_name,
        slice_count,
        _SINGLE_KERNEL_LIST_CAP,
        kernel_count,
        _SINGLE_KERNEL_LIST_CAP,
    )


def _check_same_device(
    ref_device: torch.device,
    grads: Sequence[torch.Tensor],
    extra: torch.Tensor | None = None,
) -> None:
    for grad in grads:
        if grad.device != ref_device:
            raise ValueError(f'All tensors must reside on device {ref_device}, got {grad.device}.')
    if extra is not None and extra.device != ref_device:
        raise ValueError(f'All tensors must reside on device {ref_device}, got {extra.device}.')


def _bucket_cap(count: int, buckets: tuple[int, ...]) -> int:
    for cap in buckets:
        if count <= cap:
            return cap
    return buckets[-1]


def _int_to_fp32_exact(value: int) -> float:
    bl = value.bit_length()
    if bl <= 24:
        return float(value)
    shift = bl - 24
    hi, rem = divmod(value, 1 << shift)
    half = 1 << (shift - 1)
    if rem > half or (rem == half and (hi & 1) != 0):
        hi += 1
    return math.ldexp(float(hi), shift)


def _validate_nonneg_finite_fp32(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f'{name} must be a real host scalar.')
    if isinstance(value, numbers.Integral):
        ival = int(value)
        if ival < 0 or ival > _FLT_MAX_INT:
            raise ValueError(f'{name} must be in [0, FLT_MAX].')
        return _int_to_fp32_exact(ival)
    if value < 0:
        raise ValueError(f'{name} must be in [0, FLT_MAX].')
    try:
        fval = float(value)
    except OverflowError as exc:
        raise ValueError(f'{name} must be in [0, FLT_MAX].') from exc
    if math.isnan(fval):
        raise ValueError(f'{name} must not be NaN.')
    if not math.isfinite(fval):
        raise ValueError(f'{name} must be finite.')
    if fval < 0.0 or fval > _FLT_MAX:
        raise ValueError(f'{name} must be in [0, FLT_MAX].')
    out = struct.unpack('=f', struct.pack('=f', fval))[0]
    return 0.0 if out == 0.0 else out


def _validate_norm_type(norm_type: float) -> str:
    if isinstance(norm_type, bool) or not isinstance(norm_type, numbers.Real):
        raise TypeError('norm_type must be a real host scalar.')
    if norm_type == 2.0:
        return 'l2'
    if norm_type == math.inf:
        return 'linf'
    if norm_type == 1.0:
        return 'l1'
    raise ValueError('norm_type must be one of (2.0, inf, 1.0).')


def _validate_ctrl_tensor(ctrl: torch.Tensor, check_ptr: bool) -> None:
    if not isinstance(ctrl, torch.Tensor):
        raise TypeError('ctrl must be a torch.Tensor.')
    if ctrl.dtype != torch.float32:
        raise TypeError('ctrl must be float32.')
    if ctrl.layout != torch.strided or not ctrl.is_contiguous():
        raise ValueError('ctrl must be a contiguous strided ND tensor.')
    if ctrl.is_neg():
        raise ValueError('ctrl must not have a lazy negation bit.')
    if ctrl.ndim != 1 or ctrl.shape[0] != _CTRL_LEN:
        raise ValueError('ctrl must be a 1D tensor of length 8.')
    if check_ptr and (ctrl.data_ptr() & 3) != 0:
        raise ValueError('ctrl storage pointer must be 4-byte naturally aligned.')


def _validate_scalar_tensor_meta(tensor: torch.Tensor, name: str) -> None:
    if tensor.dtype != torch.float32:
        raise TypeError(f'{name} must be float32.')
    if tensor.layout != torch.strided or not tensor.is_contiguous():
        raise ValueError(f'{name} must be a contiguous strided ND tensor.')
    if tensor.is_neg():
        raise ValueError(f'{name} must not have a lazy negation bit.')
    if tensor.ndim > 1 or tensor.numel() != 1:
        raise ValueError(f'{name} must be 0D or shape (1,).')


def _validate_grad_meta(grad: torch.Tensor, expected_dtype: torch.dtype, idx: int) -> None:
    if grad.dtype != expected_dtype:
        raise TypeError(f'grads[{idx}] dtype must match grads[0] dtype.')
    if grad.layout != torch.strided or not grad.is_contiguous():
        raise ValueError(f'grads[{idx}] must be a contiguous strided ND tensor.')
    if grad.is_neg():
        raise ValueError(f'grads[{idx}] must not have a lazy negation bit.')
    if grad.ndim > 8:
        raise ValueError(f'grads[{idx}] ndim exceeds maximum 8.')


def _check_concrete_spans(spans: list[tuple[int, int]]) -> None:
    if len(spans) <= 1:
        return
    prev_end = spans[0][1]
    monotonic = True
    for start, end in spans[1:]:
        if start < prev_end:
            monotonic = False
            break
        prev_end = end
    if monotonic:
        return
    spans.sort()
    cur_end = spans[0][1]
    for start, end in spans[1:]:
        if cur_end > start:
            raise ValueError('Input gradients and norm tensors must have disjoint storage regions.')
        cur_end = end


def _check_sym_against_spans(
    sym_spans: list[tuple[object, object]],
    conc_spans: list[tuple[int, int]],
    statically_known_true,
) -> None:
    msg = 'Input gradients and norm tensors must have disjoint storage regions.'
    for idx, (sa, ea) in enumerate(sym_spans):
        next_idx = idx + 1
        for sb, eb in sym_spans[next_idx:]:
            if statically_known_true(sa < eb) and statically_known_true(sb < ea):
                raise ValueError(msg)
        for cb, ce in conc_spans:
            if statically_known_true(sa < ce) and statically_known_true(cb < ea):
                raise ValueError(msg)


def _check_fake_disjoint(tensors: Sequence[torch.Tensor]) -> None:
    from torch.fx.experimental.symbolic_shapes import statically_known_true

    concrete_map: dict[object, list[tuple[int, int]]] = {}
    symbolic_map: dict[object, list[tuple[object, object]]] = {}
    for tensor in tensors:
        count = tensor.numel()
        if statically_known_true(count == 0):
            continue
        elem_size = tensor.element_size()
        start = tensor.storage_offset() * elem_size
        end = start + count * elem_size
        storage = tensor.untyped_storage()
        if isinstance(start, int) and isinstance(end, int):
            concrete_map.setdefault(storage, []).append((start, end))
        else:
            symbolic_map.setdefault(storage, []).append((start, end))
    for spans in concrete_map.values():
        _check_concrete_spans(spans)
    for storage, sym_spans in symbolic_map.items():
        _check_sym_against_spans(sym_spans, concrete_map.get(storage, []), statically_known_true)


def _validate_fake_grads(grads: Sequence[torch.Tensor], extra: torch.Tensor | None) -> torch.device:
    if not grads:
        raise ValueError('grads must contain at least one tensor.')
    first = grads[0]
    if _DTYPE_NAMES.get(first.dtype) is None:
        raise TypeError('grads dtype must be float32, bfloat16, or float16.')
    nonempty: list[torch.Tensor] = []
    for idx, grad in enumerate(grads):
        _validate_grad_meta(grad, first.dtype, idx)
        count = grad.numel()
        if isinstance(count, int) and count > _MAX_GRAD_NUMEL:
            raise ValueError('grad numel exceeds INT32_MAX.')
        nonempty.append(grad)
    if len(grads) > 1 or extra is not None:
        _check_same_device(first.device, grads, extra)
    if extra is not None:
        nonempty.append(extra)
    _check_fake_disjoint(nonempty)
    return first.device


def _is_plain_unnamed(tensor: torch.Tensor) -> bool:
    if isinstance(tensor, torch.nn.Parameter) or tensor.has_names():
        return False
    return not torch.overrides.has_torch_function_unary(tensor)


def _flatten_grad(tensor: torch.Tensor) -> torch.Tensor:
    base = tensor.rename(None) if tensor.has_names() else tensor
    return base if base.ndim == 1 else base.flatten()


def _flush_coalesce_run(run: _CoalesceRun, slices: list[torch.Tensor]) -> None:
    if run.slices > 1:
        flat = run.tensor.as_strided((run.count,), (1,), run.tensor.storage_offset())
    else:
        flat = _flatten_grad(run.tensor)
    slices.append(flat)


def _try_extend_run(run: _CoalesceRun, grad: torch.Tensor, ptr: int, count: int, elem_size: int) -> bool:
    if ptr != run.end or not run.plain or not _is_plain_unnamed(grad):
        return False
    if run.count + count > _MAX_GRAD_NUMEL:
        return False
    if run.storage_ptr < 0:
        storage = run.tensor.untyped_storage()
        run.storage_ptr = storage.data_ptr()
        run.storage_nbytes = storage.nbytes()
    if grad.untyped_storage().data_ptr() != run.storage_ptr:
        return False
    if (run.tensor.storage_offset() + run.count + count) * elem_size > run.storage_nbytes:
        return False
    run.end = ptr + count * elem_size
    run.count += count
    run.slices += 1
    return True


def _coalesce_items(
    items: list[tuple[torch.Tensor, int, int, int]],
    elem_size: int,
) -> list[torch.Tensor]:
    capturing = bool(torch.npu.is_current_stream_capturing()) if len(items) > 1 else False
    slices: list[torch.Tensor] = []
    run: _CoalesceRun | None = None
    for grad, ptr, end, count in items:
        if not capturing and run is not None and _try_extend_run(run, grad, ptr, count, elem_size):
            continue
        if run is not None:
            _flush_coalesce_run(run, slices)
        run = _CoalesceRun(grad, ptr, end, count, 1, _is_plain_unnamed(grad))
    if run is not None:
        _flush_coalesce_run(run, slices)
    return slices


def _validate_and_decompose(
    grads: Sequence[torch.Tensor],
    extra: torch.Tensor | None,
) -> tuple[str, torch.device, list[torch.Tensor]]:
    if not grads:
        raise ValueError('grads must contain at least one tensor.')
    first = grads[0]
    dtype_name = _DTYPE_NAMES.get(first.dtype)
    if dtype_name is None:
        raise TypeError('grads dtype must be float32, bfloat16, or float16.')
    elem_size = 4 if first.dtype is torch.float32 else 2
    items: list[tuple[torch.Tensor, int, int, int]] = []
    spans: list[tuple[int, int]] = []
    for idx, grad in enumerate(grads):
        _validate_grad_meta(grad, first.dtype, idx)
        count = grad.numel()
        if count > _MAX_GRAD_NUMEL:
            raise ValueError('grad numel exceeds INT32_MAX.')
        if count == 0:
            continue
        ptr = grad.data_ptr()
        if (ptr % elem_size) != 0:
            raise ValueError('Input gradient storage pointer must be naturally aligned to element size.')
        end = ptr + count * elem_size
        spans.append((ptr, end))
        items.append((grad, ptr, end, count))
    if len(grads) > 1 or extra is not None:
        _check_same_device(first.device, grads, extra)
    if extra is not None and extra.nbytes > 0:
        xptr = extra.data_ptr()
        spans.append((xptr, xptr + extra.nbytes))
    _check_concrete_spans(spans)
    return dtype_name, first.device, _coalesce_items(items, elem_size)


def _pad_batch(batch: list[torch.Tensor], cap: int) -> list[torch.Tensor]:
    if len(batch) == cap:
        return batch
    return batch + [batch[0]] * (cap - len(batch))


def _alloc_workspace(device: torch.device, n_slots: int) -> tuple[torch.Tensor, torch.Tensor]:
    req_len = max(1, n_slots) * _PARTIAL_STRIDE
    return (
        torch.empty((req_len,), dtype=torch.int32, device=device),
        torch.empty((_CTRL_LEN,), dtype=torch.float32, device=device),
    )


def _chunk_batches(items: list[torch.Tensor]) -> list[list[torch.Tensor]]:
    result: list[list[torch.Tensor]] = []
    step = _SINGLE_KERNEL_LIST_CAP
    for start in range(0, len(items), step):
        stop = start + step
        result.append(items[start:stop])
    return result


def _dispatch_stage2_batches(
    dtype_name: str,
    batches: list[list[torch.Tensor]],
    ctrl_or_norm: torch.Tensor,
    cores: int,
    from_norm_tensor: bool,
    max_norm: float,
    eps: float,
) -> None:
    for batch in reversed(batches):
        if len(batch) == 1:
            ac = 1 if batch[0].numel() < _SINGLE_CORE_ELEMS else cores
            kernel = get_stage2_single_kernel(dtype_name, ac, from_norm_tensor=from_norm_tensor)
            _launch_kernel(kernel, batch[0], ctrl_or_norm, max_norm, eps)
        else:
            cap = _bucket_cap(len(batch), _LIST_BUCKETS)
            kernel = get_list_stage2_var_kernel(cap, dtype_name, cores, from_norm_tensor=from_norm_tensor)
            _launch_kernel(kernel, ctrl_or_norm, len(batch), max_norm, eps, *_pad_batch(batch, cap))


def _dispatch_stage1_batches(
    batches: list[list[torch.Tensor]],
    dtype_name: str,
    norm_mode: str,
    ws_p: torch.Tensor,
    cores: int,
) -> None:
    slot_off = 0
    for batch in batches:
        if len(batch) == 1:
            ac = 1 if batch[0].numel() < _SINGLE_CORE_ELEMS else cores
            _launch_kernel(get_stage1_single_kernel(dtype_name, norm_mode, ac), batch[0], ws_p, slot_off)
            slot_off += ac
        else:
            cap = _bucket_cap(len(batch), _LIST_BUCKETS)
            _launch_kernel(
                get_list_stage1_var_kernel(cap, dtype_name, norm_mode, cores),
                ws_p,
                slot_off,
                len(batch),
                *_pad_batch(batch, cap),
            )
            slot_off += cores


def _dispatch_general_full(
    dtype_name: str,
    norm_mode: str,
    device: torch.device,
    slices: list[torch.Tensor],
    out_1d: torch.Tensor,
    cores: int,
    do_clip: bool,
    max_norm: float,
    eps: float,
) -> None:
    batches = _chunk_batches(slices)
    kernel_count = (2 * len(batches) + 1) if do_clip else (len(batches) + 1)
    _warn_multi_kernel('grad_clip_norm' if do_clip else 'grad_norm', len(slices), kernel_count)
    total_slots = 0
    for batch in batches:
        total_slots += 1 if (len(batch) == 1 and batch[0].numel() < _SINGLE_CORE_ELEMS) else cores
    ws_p, ws_ctrl = _alloc_workspace(device, total_slots)
    _dispatch_stage1_batches(batches, dtype_name, norm_mode, ws_p, cores)
    merge_kernel = get_stage15_merge_kernel(norm_mode, compute_coef=do_clip)
    _launch_kernel(merge_kernel, ws_p, out_1d, ws_ctrl, total_slots, max_norm, eps)
    if do_clip:
        _dispatch_stage2_batches(dtype_name, batches, ws_ctrl, cores, False, 0.0, 0.0)


def _dispatch_full(
    dtype_name: str,
    norm_mode: str,
    device: torch.device,
    slices: list[torch.Tensor],
    out_norm: torch.Tensor,
    do_clip: bool,
    max_norm: float,
    eps: float,
) -> None:
    out_1d = out_norm.view(1)
    n_sl = len(slices)
    if n_sl == 0:
        ws_p, ws_ctrl = _alloc_workspace(device, 1)
        merge_kernel = get_stage15_merge_kernel(norm_mode, compute_coef=False)
        _launch_kernel(merge_kernel, ws_p, out_1d, ws_ctrl, 0, 0.0, 0.0)
        return
    cores = get_num_vector_cores()
    if n_sl == 1:
        sl = slices[0]
        if sl.nbytes <= TINY_MAX_BYTES:
            _launch_kernel(get_tiny_single_kernel(dtype_name, norm_mode, do_clip=do_clip), sl, out_1d, max_norm, eps)
            return
        ws_p, ws_ctrl = _alloc_workspace(device, cores)
        fused_kernel = get_fused_single_kernel(dtype_name, norm_mode, cores, do_clip=do_clip)
        _launch_kernel(fused_kernel, sl, ws_p, ws_ctrl, out_1d, max_norm, eps)
        return
    if n_sl <= _SINGLE_KERNEL_LIST_CAP:
        cap = _bucket_cap(n_sl, _LIST_BUCKETS)
        ws_p, ws_ctrl = _alloc_workspace(device, cores)
        list_kernel = get_list_fused_var_kernel(cap, dtype_name, norm_mode, cores, do_clip=do_clip)
        _launch_kernel(list_kernel, ws_p, ws_ctrl, out_1d, n_sl, max_norm, eps, *_pad_batch(slices, cap))
        return
    _dispatch_general_full(dtype_name, norm_mode, device, slices, out_1d, cores, do_clip, max_norm, eps)


def _grad_clip_norm_impl(grads: Sequence[torch.Tensor], max_norm: float, norm_type: float, eps: float) -> torch.Tensor:
    norm_mode = _validate_norm_type(norm_type)
    mn = _validate_nonneg_finite_fp32('max_norm', max_norm)
    ep = _validate_nonneg_finite_fp32('eps', eps)
    require_ascend()
    dtype_name, device, slices = _validate_and_decompose(grads, None)
    out_norm = torch.empty((), dtype=torch.float32, device=device)
    _dispatch_full(dtype_name, norm_mode, device, slices, out_norm, True, mn, ep)
    return out_norm


def _grad_norm_impl(grads: Sequence[torch.Tensor], norm_type: float) -> torch.Tensor:
    norm_mode = _validate_norm_type(norm_type)
    require_ascend()
    dtype_name, device, slices = _validate_and_decompose(grads, None)
    out_norm = torch.empty((), dtype=torch.float32, device=device)
    _dispatch_full(dtype_name, norm_mode, device, slices, out_norm, False, 0.0, 0.0)
    return out_norm


def _grad_clip_with_norm_impl(
    grads: Sequence[torch.Tensor],
    max_norm: float,
    total_norm: torch.Tensor,
    eps: float,
) -> None:
    mn = _validate_nonneg_finite_fp32('max_norm', max_norm)
    ep = _validate_nonneg_finite_fp32('eps', eps)
    _validate_scalar_tensor_meta(total_norm, 'total_norm')
    require_ascend()
    if (total_norm.data_ptr() & 3) != 0:
        raise ValueError('total_norm storage pointer must be 4-byte naturally aligned.')
    dtype_name, _, slices = _validate_and_decompose(grads, total_norm)
    if not slices:
        return
    cores = get_num_vector_cores()
    base_tn = total_norm.rename(None) if total_norm.has_names() else total_norm
    in_1d = base_tn if base_tn.ndim == 1 else base_tn.view(1)
    batches = _chunk_batches(slices)
    if len(batches) > 1:
        _warn_multi_kernel('grad_clip_with_norm', len(slices), len(batches))
    _dispatch_stage2_batches(dtype_name, batches, in_1d, cores, True, mn, ep)


def _grad_clip_prepare_ctrl_impl(
    grads: Sequence[torch.Tensor],
    max_norm: float,
    total_norm: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    mn = _validate_nonneg_finite_fp32('max_norm', max_norm)
    ep = _validate_nonneg_finite_fp32('eps', eps)
    _validate_scalar_tensor_meta(total_norm, 'total_norm')
    require_ascend()
    if (total_norm.data_ptr() & 3) != 0:
        raise ValueError('total_norm storage pointer must be 4-byte naturally aligned.')
    _, device, slices = _validate_and_decompose(grads, total_norm)
    ws_ctrl = torch.empty((_CTRL_LEN,), dtype=torch.float32, device=device)
    if not slices:
        return ws_ctrl
    base_tn = total_norm.rename(None) if total_norm.has_names() else total_norm
    in_1d = base_tn if base_tn.ndim == 1 else base_tn.view(1)
    _launch_kernel(get_stage15_from_norm_kernel(), in_1d, ws_ctrl, mn, ep)
    return ws_ctrl


def _grad_clip_apply_ctrl_impl(grad: torch.Tensor, ctrl: torch.Tensor) -> None:
    _validate_ctrl_tensor(ctrl, check_ptr=False)
    require_ascend()
    _validate_ctrl_tensor(ctrl, check_ptr=True)
    dtype_name, _, slices = _validate_and_decompose([grad], ctrl)
    if not slices:
        return
    cores = get_num_vector_cores()
    _dispatch_stage2_batches(dtype_name, [slices], ctrl, cores, False, 0.0, 0.0)


@torch.library.custom_op('cann_ops_tilelang::grad_clip_norm', mutates_args=('grads',), schema=_GRAD_CLIP_NORM_SCHEMA)
def _grad_clip_norm_op(
    grads: list[torch.Tensor],
    max_norm: float,
    norm_type: float = 2.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    return _grad_clip_norm_impl(grads, max_norm, norm_type, eps)


@_grad_clip_norm_op.register_fake
def _grad_clip_norm_fake(grads, max_norm, norm_type=2.0, eps=1e-6):
    _validate_norm_type(norm_type)
    _validate_nonneg_finite_fp32('max_norm', max_norm)
    _validate_nonneg_finite_fp32('eps', eps)
    device = _validate_fake_grads(grads, None)
    return torch.empty((), dtype=torch.float32, device=device)


@torch.library.custom_op(
    'cann_ops_tilelang::_grad_clip_norm_single',
    mutates_args=('grad',),
    schema=_GRAD_CLIP_NORM_SINGLE_SCHEMA,
)
def _grad_clip_norm_single(
    grad: torch.Tensor,
    max_norm: float,
    norm_type: float = 2.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    return _grad_clip_norm_impl([grad], max_norm, norm_type, eps)


@_grad_clip_norm_single.register_fake
def _grad_clip_norm_single_fake(grad, max_norm, norm_type=2.0, eps=1e-6):
    _validate_norm_type(norm_type)
    _validate_nonneg_finite_fp32('max_norm', max_norm)
    _validate_nonneg_finite_fp32('eps', eps)
    device = _validate_fake_grads([grad], None)
    return torch.empty((), dtype=torch.float32, device=device)


@torch.library.custom_op('cann_ops_tilelang::grad_norm', mutates_args=(), schema=_GRAD_NORM_SCHEMA)
def grad_norm(grads: list[torch.Tensor], norm_type: float = 2.0) -> torch.Tensor:
    return _grad_norm_impl(grads, norm_type)


@grad_norm.register_fake
def _grad_norm_fake(grads, norm_type=2.0):
    _validate_norm_type(norm_type)
    device = _validate_fake_grads(grads, None)
    return torch.empty((), dtype=torch.float32, device=device)


@torch.library.custom_op(
    'cann_ops_tilelang::grad_clip_with_norm',
    mutates_args=('grads',),
    schema=_GRAD_CLIP_WITH_NORM_SCHEMA,
)
def _grad_clip_with_norm_op(
    grads: list[torch.Tensor],
    max_norm: float,
    total_norm: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    _grad_clip_with_norm_impl(grads, max_norm, total_norm, eps)


@_grad_clip_with_norm_op.register_fake
def _grad_clip_with_norm_fake(grads, max_norm, total_norm, eps=1e-6):
    _validate_nonneg_finite_fp32('max_norm', max_norm)
    _validate_nonneg_finite_fp32('eps', eps)
    _validate_scalar_tensor_meta(total_norm, 'total_norm')
    _validate_fake_grads(grads, total_norm)


@torch.library.custom_op(
    'cann_ops_tilelang::_grad_clip_with_norm_single',
    mutates_args=('grad',),
    schema=_GRAD_CLIP_WITH_NORM_SINGLE_SCHEMA,
)
def _grad_clip_with_norm_single(
    grad: torch.Tensor,
    max_norm: float,
    total_norm: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    _grad_clip_with_norm_impl([grad], max_norm, total_norm, eps)


@_grad_clip_with_norm_single.register_fake
def _grad_clip_with_norm_single_fake(grad, max_norm, total_norm, eps=1e-6):
    _validate_nonneg_finite_fp32('max_norm', max_norm)
    _validate_nonneg_finite_fp32('eps', eps)
    _validate_scalar_tensor_meta(total_norm, 'total_norm')
    _validate_fake_grads([grad], total_norm)


@functools.cache
def _mark_prepare_ctrl_side_effect() -> None:
    from torch.fx.node import has_side_effect

    op_name = '_grad_clip_prepare_ctrl'
    has_side_effect(getattr(torch.ops.cann_ops_tilelang, op_name).default)


@torch.library.custom_op(
    'cann_ops_tilelang::_grad_clip_prepare_ctrl',
    mutates_args=(),
    schema=_GRAD_CLIP_PREPARE_CTRL_SCHEMA,
)
def _grad_clip_prepare_ctrl(
    grads: list[torch.Tensor],
    max_norm: float,
    total_norm: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    return _grad_clip_prepare_ctrl_impl(grads, max_norm, total_norm, eps)


@_grad_clip_prepare_ctrl.register_fake
def _grad_clip_prepare_ctrl_fake(grads, max_norm, total_norm, eps=1e-6):
    _mark_prepare_ctrl_side_effect()
    _validate_nonneg_finite_fp32('max_norm', max_norm)
    _validate_nonneg_finite_fp32('eps', eps)
    _validate_scalar_tensor_meta(total_norm, 'total_norm')
    device = _validate_fake_grads(grads, total_norm)
    return torch.empty((_CTRL_LEN,), dtype=torch.float32, device=device)


@torch.library.custom_op(
    'cann_ops_tilelang::_grad_clip_apply_ctrl',
    mutates_args=('grad',),
    schema=_GRAD_CLIP_APPLY_CTRL_SCHEMA,
)
def _grad_clip_apply_ctrl(grad: torch.Tensor, ctrl: torch.Tensor) -> None:
    _grad_clip_apply_ctrl_impl(grad, ctrl)


@_grad_clip_apply_ctrl.register_fake
def _grad_clip_apply_ctrl_fake(grad, ctrl):
    _validate_ctrl_tensor(ctrl, check_ptr=False)
    _validate_fake_grads([grad], ctrl)


def grad_clip_norm(
    grads: list[torch.Tensor],
    max_norm: float,
    norm_type: float = 2.0,
    eps: float = 1e-6,
) -> torch.Tensor:
    if torch.compiler.is_compiling():
        if isinstance(grads, (list, tuple)) and len(grads) == 1:
            return _grad_clip_norm_single(grads[0], max_norm, norm_type, eps)
        total_norm = grad_norm(grads, norm_type)
        ctrl = _grad_clip_prepare_ctrl(grads, max_norm, total_norm, eps)
        for grad in grads:
            _grad_clip_apply_ctrl(grad, ctrl)
        return total_norm
    return _grad_clip_norm_op(grads, max_norm, norm_type, eps)


def grad_clip_with_norm(
    grads: list[torch.Tensor],
    max_norm: float,
    total_norm: torch.Tensor,
    eps: float = 1e-6,
) -> None:
    if torch.compiler.is_compiling():
        if isinstance(grads, (list, tuple)) and len(grads) == 1:
            _grad_clip_with_norm_single(grads[0], max_norm, total_norm, eps)
            return
        ctrl = _grad_clip_prepare_ctrl(grads, max_norm, total_norm, eps)
        for grad in grads:
            _grad_clip_apply_ctrl(grad, ctrl)
        return
    _grad_clip_with_norm_op(grads, max_norm, total_norm, eps)
