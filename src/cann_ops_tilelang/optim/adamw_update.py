# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

from __future__ import annotations

import logging
import math
import numbers
import struct
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache

import torch

from cann_ops_tilelang.config import (
    get_num_vector_cores,
    require_ascend,
    should_print_kernel_source,
)

from .adamw_update_kernel import (
    SIMT_BLOCK,
    get_adamw_rank2_kernel,
    get_adamw_reused_kernel,
    get_adamw_safe_kernel,
    get_adamw_small_kernel,
    get_adamw_staged_kernel,
)

_FLT_MAX = struct.unpack('f', struct.pack('f', 3.4028234663852886e38))[0]
_STEP_DTYPE_NAMES = {
    torch.int64: 'int64',
    torch.float32: 'float32',
}
_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class _HyperParams:
    lr: float
    beta1: float
    beta2: float
    decay_factor: float
    eps: float
    num_mode: str = 'fast'

    def kernel_args(self) -> tuple[float, float, float, float, float]:
        return (self.lr, self.beta1, self.beta2, self.decay_factor, self.eps)


def _log_kernel_source(compiled) -> None:
    if should_print_kernel_source():
        _LOGGER.info('%s', compiled.get_kernel_source())


def _fraction_to_fp32(frac: Fraction) -> float:
    if frac == 0:
        return 0.0
    sign = -1.0 if frac < 0 else 1.0
    num, den = abs(frac).numerator, abs(frac).denominator
    exp = num.bit_length() - den.bit_length()
    if exp > 129:
        raise ValueError('scalar value overflows float32')
    if exp < -151:
        return 0.0
    lhs = num if exp >= 0 else num << (-exp)
    rhs = den << exp if exp >= 0 else den
    if lhs < rhs:
        exp -= 1
    if exp > 128:
        raise ValueError('scalar value overflows float32')
    lsb = max(exp - 23, -149)
    d_eff = den << lsb if lsb >= 0 else den
    n_eff = num if lsb >= 0 else num << (-lsb)
    quot, rem = divmod(n_eff, d_eff)
    twice_r = rem << 1
    if twice_r > d_eff or (twice_r == d_eff and (quot & 1)):
        quot += 1
    val = math.ldexp(float(quot), lsb)
    if val > _FLT_MAX:
        raise ValueError('scalar value overflows float32')
    return struct.unpack('f', struct.pack('f', sign * val))[0]


def _round_fp32(name: str, value: float) -> float:
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f'{name} must be a real host scalar')
    if isinstance(value, (int, Fraction)):
        try:
            return _fraction_to_fp32(Fraction(value))
        except ValueError as exc:
            raise ValueError(f'{name} must be finite in float32') from exc
    try:
        rounded = struct.unpack('f', struct.pack('f', float(value)))[0]
    except (OverflowError, struct.error) as exc:
        raise ValueError(f'{name} must be finite in float32') from exc
    if not math.isfinite(rounded):
        raise ValueError(f'{name} must be finite in float32')
    return rounded


def _in_fast_range(val: float, low: float, high: float, allow_zero: bool) -> bool:
    if allow_zero and val == 0.0:
        return True
    return low <= val <= high


def _is_fast_numerics(lr_f: float, beta1_f: float, beta2_f: float, decay_f: float, eps_f: float) -> bool:
    if lr_f * decay_f > 3.0 or not _in_fast_range(lr_f, 2.0**-50, 2.0**40, True):
        return False
    if not _in_fast_range(beta1_f, 2.0**-80, 1.0 - 2.0**-20, True):
        return False
    if not _in_fast_range(beta2_f, 2.0**-80, 1.0 - 2.0**-20, True):
        return False
    if not _in_fast_range(eps_f, 2.0**-80, 2.0**40, False):
        return False
    return lr_f <= (1.0 - beta1_f) * eps_f * 2.0**96


def _resolve_decay_mode(
    lr_f: float,
    beta1_f: float,
    beta2_f: float,
    decay_f: float,
    eps_f: float,
) -> tuple[float, str]:
    if _is_fast_numerics(lr_f, beta1_f, beta2_f, decay_f, eps_f):
        exact_df = Fraction(1) - Fraction(lr_f) * Fraction(decay_f)
        return _fraction_to_fp32(exact_df), 'fast'
    return decay_f, 'safe'


def _build_hyper_params(lr: float, beta1: float, beta2: float, weight_decay: float, eps: float) -> _HyperParams:
    lr_f = _round_fp32('lr', lr)
    beta1_f = _round_fp32('beta1', beta1)
    beta2_f = _round_fp32('beta2', beta2)
    decay_f = _round_fp32('weight_decay', weight_decay)
    eps_f = _round_fp32('eps', eps)
    if lr_f < 0.0 or decay_f < 0.0 or eps_f <= 0.0:
        raise ValueError('lr and weight_decay must be nonnegative, and eps must be positive')
    if not 0.0 <= beta1_f < 1.0 or not 0.0 <= beta2_f < 1.0:
        raise ValueError('beta1 and beta2 must be in [0, 1)')
    decay_factor, num_mode = _resolve_decay_mode(lr_f, beta1_f, beta2_f, decay_f, eps_f)
    return _HyperParams(
        lr=lr_f,
        beta1=beta1_f,
        beta2=beta2_f,
        decay_factor=decay_factor,
        eps=eps_f,
        num_mode=num_mode,
    )


@lru_cache(maxsize=32)
def _cached_hyper_params(lr: float, beta1: float, beta2: float, weight_decay: float, eps: float) -> _HyperParams:
    return _build_hyper_params(lr, beta1, beta2, weight_decay, eps)


def _is_positive_float_tuple(values: tuple[float, ...]) -> bool:
    return all(isinstance(item, float) and item > 0.0 for item in values)


def _resolve_options(options: tuple[float, float, float, float, float]) -> _HyperParams:
    if _is_positive_float_tuple(options):
        return _cached_hyper_params(*options)
    return _build_hyper_params(*options)


def _validate_data_tensor(tensor: torch.Tensor, device: torch.device, shape: torch.Size) -> None:
    if tensor.device != device or tensor.layout != torch.strided:
        raise ValueError('tensors must be contiguous, dense and on the same NPU')
    if not tensor.is_contiguous():
        raise ValueError('tensors must be contiguous, dense and on the same NPU')
    if tensor.dtype != torch.float32:
        raise TypeError('var, m, v and grad must all be float32')
    if tensor.shape != shape:
        raise ValueError('var, m, v and grad must share a rank 1..8 shape')


def _validate_step_tensor(step: torch.Tensor, device: torch.device) -> str:
    if step.device != device or step.layout != torch.strided:
        raise ValueError('tensors must be contiguous, dense and on the same NPU')
    if not step.is_contiguous():
        raise ValueError('tensors must be contiguous, dense and on the same NPU')
    dtype_name = _STEP_DTYPE_NAMES.get(step.dtype)
    if step.numel() != 1 or dtype_name is None:
        raise ValueError('step must contain one int64 or float32 element')
    return dtype_name


def _has_storage_overlap(spans: list[tuple[object, int, int]], storage: object, start: int, end: int) -> bool:
    for prev_storage, prev_start, prev_end in spans:
        if prev_storage is storage and start < prev_end and prev_start < end:
            return True
    return False


def _validate_non_overlapping(tensors: tuple[torch.Tensor, ...]) -> None:
    spans: list[tuple[object, int, int]] = []
    for tensor in tensors:
        count = tensor.numel()
        if count == 0:
            continue
        storage = tensor.untyped_storage()
        elem_size = tensor.element_size()
        start = tensor.storage_offset() * elem_size
        end = start + count * elem_size
        if _has_storage_overlap(spans, storage, start, end):
            raise ValueError('input byte ranges must not overlap')
        spans.append((storage, start, end))


def _validate_tensors(tensors: tuple[torch.Tensor, ...]) -> tuple[int, str]:
    for tensor in tensors:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError('var, m, v, grad and step must be tensors')
    var = tensors[0]
    device = var.device
    if device.type != 'npu':
        raise ValueError('NPU tensors required')
    if not 1 <= var.ndim <= 8:
        raise ValueError('var, m, v and grad must share a rank 1..8 shape')
    shape = var.shape
    for tensor in tensors[:4]:
        _validate_data_tensor(tensor, device, shape)
    step_dtype = _validate_step_tensor(tensors[4], device)
    _validate_non_overlapping(tensors)
    return var.numel(), step_dtype


def _validate_runtime_pointers(tensors: tuple[torch.Tensor, ...]) -> None:
    spans: list[tuple[int, int]] = []
    for tensor in tensors:
        count = tensor.numel()
        if count == 0:
            continue
        start = tensor.data_ptr()
        end = start + count * tensor.element_size()
        for prev_start, prev_end in spans:
            if start < prev_end and prev_start < end:
                raise ValueError('input byte ranges must not overlap')
        spans.append((start, end))


def _device_vector_cores(device_index: int) -> int:
    if device_index == torch.npu.current_device():
        return get_num_vector_cores()
    return get_num_vector_cores(device_index)


def _is_plain_tensor(tensor: torch.Tensor) -> bool:
    if isinstance(tensor, torch.nn.Parameter):
        return False
    return not torch.overrides.has_torch_function_unary(tensor)


def _all_plain_unnamed(tensors: tuple[torch.Tensor, ...]) -> bool:
    return all(_is_plain_tensor(tensor) and not tensor.has_names() for tensor in tensors)


def _all_aligned_32(tensors: tuple[torch.Tensor, ...]) -> bool:
    return all(tensor.data_ptr() % 32 == 0 for tensor in tensors)


def _select_kernel(
    data_tensors: tuple[torch.Tensor, ...],
    step_dtype: str,
    vector_cores: int,
    size: int,
    num_mode: str,
) -> tuple[object, bool]:
    if num_mode == 'safe':
        return get_adamw_safe_kernel(step_dtype, vector_cores), False
    staged_min_size = 256 * SIMT_BLOCK * vector_cores
    if size >= staged_min_size and _all_aligned_32(data_tensors):
        use_rank2 = data_tensors[0].ndim == 2 and step_dtype == 'int64' and _all_plain_unnamed(data_tensors)
        if use_rank2:
            return get_adamw_rank2_kernel(step_dtype, vector_cores), True
        return get_adamw_staged_kernel(step_dtype, vector_cores), False
    if size >= staged_min_size:
        return get_adamw_reused_kernel(step_dtype, vector_cores), False
    if size <= SIMT_BLOCK:
        return get_adamw_small_kernel(step_dtype, 1, True), False
    return get_adamw_small_kernel(step_dtype, vector_cores, False), False


def _unnamed_view(tensor: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    base = tensor.rename(None) if tensor.has_names() else tensor
    return base.view(*shape)


def _prepare_launch_tensors(
    data_tensors: tuple[torch.Tensor, ...],
    step: torch.Tensor,
    use_rank2: bool,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    direct_one_dim = data_tensors[0].ndim == 1 and _all_plain_unnamed(data_tensors)
    launch_data = data_tensors if use_rank2 or direct_one_dim else tuple(_unnamed_view(t, (-1,)) for t in data_tensors)
    launch_step = step
    if not _is_plain_tensor(step) or step.ndim != 1 or step.has_names():
        launch_step = _unnamed_view(step, (1,))
    return launch_data, launch_step


def _adamw_update_impl(
    tensors: tuple[torch.Tensor, ...],
    options: tuple[float, float, float, float, float],
) -> None:
    size, step_dtype = _validate_tensors(tensors)
    params = _resolve_options(options)
    require_ascend()
    if size == 0:
        return
    _validate_runtime_pointers(tensors)
    data_tensors = tensors[:4]
    step = tensors[4]
    device = data_tensors[0].device
    vector_cores = _device_vector_cores(device.index)
    compiled, use_rank2 = _select_kernel(data_tensors, step_dtype, vector_cores, size, params.num_mode)
    _log_kernel_source(compiled)
    launch_data, launch_step = _prepare_launch_tensors(data_tensors, step, use_rank2)
    if device.index != torch.npu.current_device():
        with torch.npu.device(device):
            compiled(*launch_data, launch_step, *params.kernel_args())
        return
    compiled(*launch_data, launch_step, *params.kernel_args())


@torch.library.custom_op('cann_ops_tilelang::adamw_update', mutates_args=('var', 'm', 'v'))
def adamw_update(
    var: torch.Tensor,
    m: torch.Tensor,
    v: torch.Tensor,
    grad: torch.Tensor,
    step: torch.Tensor,
    *,
    lr: float = 2.7e-4,
    beta1: float = 0.9,
    beta2: float = 0.95,
    weight_decay: float = 0.1,
    eps: float = 1e-20,
) -> None:
    _adamw_update_impl((var, m, v, grad, step), (lr, beta1, beta2, weight_decay, eps))


@adamw_update.register_fake
def _adamw_update_fake(var, m, v, grad, step, *, lr=2.7e-4, beta1=0.9, beta2=0.95, weight_decay=0.1, eps=1e-20):
    _validate_tensors((var, m, v, grad, step))
    _resolve_options((lr, beta1, beta2, weight_decay, eps))
