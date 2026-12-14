# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import logging
import math
import struct

import torch

from cann_ops_tilelang.config import (
    get_num_vector_cores,
    require_ascend,
    should_print_kernel_source,
)

from .logprob_compute_kernel import (
    DIV_SMALL_SHIFT,
    SPLIT_V_MAX_ROWS,
    SPLIT_V_MAX_SLOTS,
    SPLIT_V_MAX_UB_BYTES,
    VOCAB_BYTES,
    get_logprob_row_kernel,
    get_logprob_split_v_kernel,
)

_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1
_PLAIN_NPU_FORMATS = frozenset((0, 2, 30, 35, 47))
_LOGPROB_COMPUTE_SCHEMA = (
    '(Tensor logits, Tensor targets, *, Scalar temperature=1., '
    'Scalar ignore_index=-100, Scalar return_perplexity=False) -> (Tensor, Tensor?)'
)


def _dtype_info(dtype: torch.dtype):
    if dtype == torch.bfloat16:
        return 'bfloat16', 2, VOCAB_BYTES // 2
    if dtype == torch.float16:
        return 'float16', 2, VOCAB_BYTES // 2
    if dtype == torch.float32:
        return 'float32', 4, VOCAB_BYTES // 4
    return None


def _log_kernel_source(compiled) -> None:
    if should_print_kernel_source():
        logging.getLogger(__name__).info('%s', compiled.get_kernel_source())


def _next_pow2(value: int) -> int:
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def _active_cores(tasks: int, available: int) -> int:
    return min(available, _next_pow2(tasks))


def _device_vector_cores(device_index: int | None) -> int:
    if device_index is None or device_index == torch.npu.current_device():
        return get_num_vector_cores()
    return get_num_vector_cores(device_index)


def _validate_temperature(temperature) -> float:
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError('temperature must be a Python int or float, not bool')
    try:
        temp = float(temperature)
        if not math.isfinite(temp) or temp <= 0.0:
            raise ValueError('temperature must be finite and strictly positive')
        packed = struct.pack('>f', temp)
    except OverflowError as exc:
        raise ValueError('temperature overflows float32') from exc
    temp_f32 = struct.unpack('>f', packed)[0]
    if not math.isfinite(temp_f32) or temp_f32 <= 0.0:
        raise ValueError('temperature must stay finite and strictly positive in float32')
    return temp


def _validate_npu_formats(named_tensors: tuple[tuple[str, torch.Tensor], ...]) -> None:
    npu_ops = getattr(torch.ops, 'npu', None)
    get_fmt = getattr(npu_ops, 'get_npu_format', None)
    if get_fmt is None:
        import torch_npu

        get_fmt = torch_npu.get_npu_format
    for name, tensor in named_tensors:
        fmt = int(get_fmt(tensor))
        if fmt not in _PLAIN_NPU_FORMATS:
            raise ValueError(
                f'{name} uses unsupported NPU physical format ({fmt}); '
                'convert to ND via torch_npu.npu_format_cast(tensor, 2) first'
            )


def _validate_tensors(logits, targets):
    if not isinstance(logits, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise TypeError('logits and targets must be torch.Tensor instances')
    if logits.layout != torch.strided or targets.layout != torch.strided:
        raise ValueError('logits and targets must use torch.strided layout')
    if logits.ndim != 2 or targets.ndim != 1:
        raise ValueError('expected logits [N, V] and targets [N]')
    n, v = logits.shape
    if n != targets.shape[0] or v < 1:
        raise ValueError('matching N >= 0 and V >= 1 are required')
    dtype_info = _dtype_info(logits.dtype)
    if dtype_info is None or targets.dtype != torch.int64:
        raise TypeError('expected FP32/BF16/FP16 logits and int64 targets')
    if logits.device.type != 'npu' or targets.device != logits.device:
        raise ValueError('logits and targets must be on the same NPU device')
    s0, s1 = logits.stride()
    if v > 1 and s1 != 1:
        raise ValueError('logits require contiguous rows')
    if n > 1 and s0 < v:
        raise ValueError('logits require non-overlapping rows')
    if not targets.is_contiguous():
        raise ValueError('targets must be contiguous')
    return dtype_info


def _normalize_logits_view(logits: torch.Tensor, n: int, v: int) -> torch.Tensor:
    s0, s1 = logits.stride()
    norm_s0 = v if n == 1 and s0 < v else s0
    norm_s1 = 1 if v == 1 and s1 != 1 else s1
    if norm_s0 != s0 or norm_s1 != s1:
        return logits.as_strided((n, v), (norm_s0, norm_s1), logits.storage_offset())
    return logits


def _validate_options(temperature, ignore_index, return_perplexity) -> float:
    temp = _validate_temperature(temperature)
    if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
        raise TypeError('ignore_index must be a Python int, not bool')
    if ignore_index < _INT64_MIN or ignore_index > _INT64_MAX:
        raise ValueError('ignore_index must fit in int64')
    if not isinstance(return_perplexity, bool):
        raise TypeError('return_perplexity must be a Python bool')
    return temp


def _select_temp_mode(temp: float) -> tuple[str, float]:
    if temp == 1.0:
        return 'unit', 1.0
    if 1e-30 <= temp <= 1e30:
        return 'mul', float(struct.unpack('>f', struct.pack('>f', 1.0 / temp))[0])
    if temp < 1e-30:
        return 'div_small', float(struct.unpack('>f', struct.pack('>f', temp * DIV_SMALL_SHIFT))[0])
    return 'div_large', float(struct.unpack('>f', struct.pack('>f', temp * 0.5))[0])


def _split_v_candidate(cand: int, n: int, v: int, elem_bytes: int, cores: int):
    k = (v + cand - 1) // cand
    if k < 2:
        return None
    tasks = n * k
    active = _active_cores(tasks, cores)
    if active < 2:
        return None
    slots = (tasks + active - 1) // active
    if slots > SPLIT_V_MAX_SLOTS:
        return None
    ub_est = 2 * (cand + 128) * elem_bytes + active * slots * 32 + 6144
    if ub_est > SPLIT_V_MAX_UB_BYTES:
        return None
    util = tasks / (slots * active)
    return (util >= 0.90, -slots, util, cand), (cand, active, slots), util, slots


def _select_split_v_plan(n: int, v: int, elem_bytes: int, max_block: int, cores: int):
    if n <= 0 or n >= cores or n > SPLIT_V_MAX_ROWS:
        return None
    if v <= 2048 or v > (1 << 30):
        return None
    candidates = (2432, 4096, 18944) if n == 1 and v >= 65536 else (18944, 8192, 4096, 2048)
    best = None
    for cand in candidates:
        if cand > max_block:
            continue
        evaluated = _split_v_candidate(cand, n, v, elem_bytes, cores)
        if evaluated is None:
            continue
        score, plan, util, slots = evaluated
        if best is None or score > best[0]:
            best = (score, plan)
        if util >= 0.96 and slots <= 8:
            break
    return None if best is None else best[1]


def _launch_on_device(device: torch.device, compiled, args: tuple) -> None:
    _log_kernel_source(compiled)
    if device.index is not None and device.index != torch.npu.current_device():
        with torch.npu.device(device):
            compiled(*args)
        return
    compiled(*args)


def _run_split_v(logits, targets_i32, logprobs, plan, cfg):
    dtype_name, temp_mode, scale, ignore_index, return_perplexity = cfg
    split_block, active, slots = plan
    device = logits.device
    n = logits.shape[0]
    ws = torch.empty((active, slots * 8), device=device, dtype=torch.float32)
    if return_perplexity:
        ppl_buf = torch.empty((1,), device=device, dtype=torch.float32)
        compiled = get_logprob_split_v_kernel(dtype_name, split_block, active, slots, temp_mode, True)
        _launch_on_device(
            device,
            compiled,
            (logits, targets_i32, ws, logprobs, ppl_buf, ignore_index, scale, 1.0 / n, float(n)),
        )
        return logprobs, ppl_buf.squeeze(0)
    compiled = get_logprob_split_v_kernel(dtype_name, split_block, active, slots, temp_mode, False)
    _launch_on_device(device, compiled, (logits, targets_i32, ws, logprobs, ignore_index, scale))
    return logprobs, None


def _run_row_kernel(logits, targets_i32, logprobs, max_block, cores, cfg):
    dtype_name, temp_mode, scale, ignore_index, return_perplexity = cfg
    device = logits.device
    n = logits.shape[0]
    active = _active_cores(n, cores)
    if return_perplexity:
        partial_buf = torch.empty((active * 8,), device=device, dtype=torch.float32)
        ppl_buf = torch.empty((1,), device=device, dtype=torch.float32)
        compiled = get_logprob_row_kernel(dtype_name, max_block, active, temp_mode, True)
        _launch_on_device(
            device,
            compiled,
            (logits, targets_i32, logprobs, partial_buf, ppl_buf, ignore_index, scale, 1.0 / n, float(n)),
        )
        return logprobs, ppl_buf.squeeze(0)
    compiled = get_logprob_row_kernel(dtype_name, max_block, active, temp_mode, False)
    _launch_on_device(device, compiled, (logits, targets_i32, logprobs, ignore_index, scale))
    return logprobs, None


def _logprob_compute_forward_impl(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    temperature: float = 1.0,
    ignore_index: int = -100,
    return_perplexity: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    require_ascend()
    dtype_name, elem_bytes, max_block = _validate_tensors(logits, targets)
    temp = _validate_options(temperature, ignore_index, return_perplexity)
    _validate_npu_formats((('logits', logits), ('targets', targets)))
    n, v = logits.shape
    device = logits.device
    if n == 0:
        empty_lp = torch.empty((0,), device=device, dtype=torch.float32)
        ppl = torch.full((), float('nan'), device=device, dtype=torch.float32) if return_perplexity else None
        return empty_lp, ppl
    temp_mode, scale = _select_temp_mode(temp)
    cores = _device_vector_cores(device.index)
    logprobs = torch.empty((n,), device=device, dtype=torch.float32)
    logits_view = _normalize_logits_view(logits, n, v)
    targets_unit = (
        targets.as_strided((1,), (1,), targets.storage_offset()) if n == 1 and targets.stride(0) != 1 else targets
    )
    targets_i32 = targets_unit.view(torch.int32)
    cfg = (dtype_name, temp_mode, scale, ignore_index, return_perplexity)
    plan = _select_split_v_plan(n, v, elem_bytes, max_block, cores)
    if plan is not None:
        return _run_split_v(logits_view, targets_i32, logprobs, plan, cfg)
    return _run_row_kernel(logits_view, targets_i32, logprobs, max_block, cores, cfg)


@torch.library.custom_op(
    'cann_ops_tilelang::logprob_compute_forward',
    mutates_args=(),
    schema=_LOGPROB_COMPUTE_SCHEMA,
)
def logprob_compute_forward(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    temperature: float = 1.0,
    ignore_index: int = -100,
    return_perplexity: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    return _logprob_compute_forward_impl(
        logits,
        targets,
        temperature=temperature,
        ignore_index=ignore_index,
        return_perplexity=return_perplexity,
    )


@logprob_compute_forward.register_fake
def _logprob_compute_forward_fake(logits, targets, *, temperature=1.0, ignore_index=-100, return_perplexity=False):
    _validate_tensors(logits, targets)
    _validate_options(temperature, ignore_index, return_perplexity)
    logprobs = logits.new_empty((logits.shape[0],), dtype=torch.float32)
    perplexity = logits.new_empty((), dtype=torch.float32) if return_perplexity else None
    return logprobs, perplexity
