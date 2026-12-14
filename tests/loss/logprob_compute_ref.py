# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import math
import struct

import torch

INPUT_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
LOGPROB_RTOL = 1e-5
LOGPROB_ATOL = 1e-5
PPL_RTOL = 1e-4
PPL_ATOL = 1e-5
_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1
_FP32_INF_THRESHOLD = float.fromhex('0x1.ffffffp+127')


def _validate_ref_temperature(temperature) -> float:
    if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
        raise TypeError('reference temperature must be int or float')
    try:
        value = float(temperature)
        if not (math.isfinite(value) and value > 0.0):
            raise ValueError('reference temperature must be finite and positive')
        rounded = struct.unpack('>f', struct.pack('>f', value))[0]
    except OverflowError as exc:
        raise ValueError('reference temperature overflows fp32') from exc
    if not (math.isfinite(rounded) and rounded > 0.0):
        raise ValueError('reference temperature underflows or overflows fp32')
    return value


def _validate_ref_tensors(logits, targets) -> None:
    if not isinstance(logits, torch.Tensor) or not isinstance(targets, torch.Tensor):
        raise TypeError('logits and targets must be torch.Tensor instances')
    if logits.layout != torch.strided or targets.layout != torch.strided:
        raise ValueError('logits and targets must use torch.strided layout')
    if logits.ndim != 2 or targets.ndim != 1:
        raise ValueError('expected logits [N, V] and targets [N]')
    if logits.shape[0] != targets.shape[0] or logits.shape[1] < 1:
        raise ValueError('matching N >= 0 and V >= 1 are required')
    if logits.dtype not in INPUT_DTYPES or targets.dtype != torch.int64:
        raise TypeError('expected FP32/BF16/FP16 logits and int64 targets')
    if logits.device.type != 'cpu' or targets.device.type != 'cpu':
        raise ValueError('CPU reference requires CPU tensors')
    n, v = logits.shape
    if v > 1 and logits.stride(1) != 1:
        raise ValueError('logits require contiguous rows')
    if n > 1 and logits.stride(0) < v:
        raise ValueError('logits require non-overlapping rows')
    if not targets.is_contiguous():
        raise ValueError('targets must be contiguous')


def _validate_ref_inputs(logits, targets, temperature, ignore_index, return_perplexity) -> float:
    _validate_ref_tensors(logits, targets)
    temp = _validate_ref_temperature(temperature)
    if isinstance(ignore_index, bool) or not isinstance(ignore_index, int):
        raise TypeError('ignore_index must be a Python int, not bool')
    if ignore_index < _INT64_MIN or ignore_index > _INT64_MAX:
        raise ValueError('ignore_index must fit in int64')
    if not isinstance(return_perplexity, bool):
        raise TypeError('return_perplexity must be a Python bool')
    return temp


def _check_ref_values(logits: torch.Tensor, targets: torch.Tensor, ignore_index: int) -> None:
    if logits.numel() > 0 and not bool(torch.isfinite(logits).all()):
        raise ValueError('input logits must be finite')
    if targets.numel() > 0:
        invalid = (targets != ignore_index) & ((targets < 0) | (targets >= logits.shape[1]))
        if bool(invalid.any()):
            raise ValueError('each target must be in [0, V) or equal ignore_index')


def _fp64_to_fp32_checked(values: torch.Tensor) -> torch.Tensor:
    posinf = torch.isposinf(values) | (values >= _FP32_INF_THRESHOLD)
    neginf = torch.isneginf(values) | (values <= -_FP32_INF_THRESHOLD)
    rounded = values.to(torch.float32)
    rounded = torch.where(posinf, torch.full_like(rounded, float('inf')), rounded)
    return torch.where(neginf, torch.full_like(rounded, float('-inf')), rounded)


@torch.no_grad()
def row_logprobs_fp64(logits, targets, *, temperature=1.0, ignore_index=-100) -> torch.Tensor:
    temp = _validate_ref_inputs(logits, targets, temperature, ignore_index, False)
    _check_ref_values(logits, targets, ignore_index)
    n_rows, vocab_size = logits.shape
    rows = torch.zeros(n_rows, dtype=torch.float64)
    if n_rows == 0:
        return rows
    valid_mask = targets != ignore_index
    if not bool(valid_mask.any()):
        return rows
    x = logits[valid_mask].to(torch.float64)
    y = targets[valid_mask]
    m_raw, argmax_idx = x.max(dim=1)
    scaled_diff = (x - m_raw.unsqueeze(1)) / temp
    selected_diff = scaled_diff.gather(1, y.unsqueeze(1)).squeeze(1)
    if vocab_size == 1:
        rows[valid_mask] = 0.0
        return rows
    exp_terms = torch.exp(scaled_diff)
    row_indices = torch.arange(x.shape[0], dtype=torch.int64)
    exp_terms[row_indices, argmax_idx] = 0.0
    row_lp = selected_diff - torch.log1p(exp_terms.sum(dim=1))
    rows[valid_mask] = torch.where(row_lp == 0.0, torch.zeros_like(row_lp), row_lp)
    return rows


@torch.no_grad()
def perplexity_fp64(row_logprobs: torch.Tensor, targets: torch.Tensor, *, ignore_index=-100) -> torch.Tensor:
    valid_mask = targets != ignore_index
    valid_count = int(valid_mask.sum().item())
    if valid_count == 0:
        return torch.tensor(float('nan'), dtype=torch.float64)
    mean_nll = (-row_logprobs[valid_mask]).sum() / float(valid_count)
    return torch.exp(mean_nll)


@torch.no_grad()
def logprob_compute_golden(
    logits,
    targets,
    *,
    temperature=1.0,
    ignore_index=-100,
    return_perplexity=False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    _validate_ref_inputs(logits, targets, temperature, ignore_index, return_perplexity)
    rows_f64 = row_logprobs_fp64(logits, targets, temperature=temperature, ignore_index=ignore_index)
    logprobs_f32 = _fp64_to_fp32_checked(rows_f64)
    if not return_perplexity:
        return logprobs_f32, None
    ppl_f64 = perplexity_fp64(rows_f64, targets, ignore_index=ignore_index)
    return logprobs_f32, _fp64_to_fp32_checked(ppl_f64)


def _shares_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    sa, sb = a.untyped_storage(), b.untyped_storage()
    return sa.nbytes() > 0 and sb.nbytes() > 0 and sa.data_ptr() == sb.data_ptr()


def _check_masks(a: torch.Tensor, e: torch.Tensor, name: str) -> None:
    if not bool(torch.equal(torch.isnan(a), torch.isnan(e))):
        raise AssertionError(f'{name}: NaN mask mismatch')
    if not bool(torch.equal(torch.isposinf(a), torch.isposinf(e))):
        raise AssertionError(f'{name}: +Inf mask mismatch')
    if not bool(torch.equal(torch.isneginf(a), torch.isneginf(e))):
        raise AssertionError(f'{name}: -Inf mask mismatch')


def compare_fp32_tensor(actual: torch.Tensor, expected: torch.Tensor, rtol: float, atol: float, name: str) -> None:
    a = actual.detach().cpu()
    e = expected.detach().cpu()
    if a.dtype != torch.float32 or a.shape != e.shape:
        raise AssertionError(f'{name}: expected float32 {tuple(e.shape)}, got {a.dtype} {tuple(a.shape)}')
    if not actual.is_contiguous():
        raise AssertionError(f'{name}: output tensor must be contiguous')
    _check_masks(a, e, name)
    finite = torch.isfinite(e)
    if not bool(finite.any()):
        return
    af = a[finite].to(torch.float64)
    ef = e[finite].to(torch.float64)
    abs_err = (af - ef).abs()
    tol = atol + rtol * ef.abs()
    ratio = abs_err / tol
    max_ratio = float(ratio.max().item())
    if max_ratio > 1.0 or not math.isfinite(max_ratio):
        idx = int(ratio.argmax().item())
        raise AssertionError(
            f'{name}: err/tol={max_ratio:.6g} actual={af[idx].item():.8g} expected={ef[idx].item():.8g}'
        )


def _check_perplexity_meta(actual_ppl, actual_lp, logits_dev, targets_dev, return_perplexity) -> None:
    if not return_perplexity:
        if actual_ppl is not None:
            raise AssertionError('perplexity must be None when return_perplexity=False')
        return
    if not isinstance(actual_ppl, torch.Tensor) or actual_ppl.ndim != 0:
        raise AssertionError('perplexity must be a 0D scalar tensor')
    if actual_ppl.device != logits_dev.device:
        raise AssertionError('perplexity device mismatch')
    if _shares_storage(actual_ppl, logits_dev) or _shares_storage(actual_ppl, targets_dev):
        raise AssertionError('perplexity shares storage with input')
    if _shares_storage(actual_ppl, actual_lp):
        raise AssertionError('perplexity shares storage with logprobs')


def _check_storage_unchanged(before: torch.Tensor | None, base_dev: torch.Tensor | None, name: str) -> None:
    if before is None or base_dev is None:
        return
    after = base_dev.detach().cpu().view(torch.uint8)
    if not bool(torch.equal(before, after)):
        raise AssertionError(f'{name} underlying storage was modified')


def assert_logprob_close(
    actual,
    expected,
    *,
    logits_dev: torch.Tensor,
    targets_dev: torch.Tensor,
    targets_cpu: torch.Tensor,
    ignore_index: int,
    return_perplexity: bool,
    storage_checks: tuple = (),
) -> None:
    if not isinstance(actual, tuple) or len(actual) != 2:
        raise AssertionError('output must be a 2-tuple (logprobs, perplexity)')
    actual_lp, actual_ppl = actual
    expected_lp, expected_ppl = expected
    if not isinstance(actual_lp, torch.Tensor) or actual_lp.device != logits_dev.device:
        raise AssertionError('logprobs tensor missing or device mismatch')
    if _shares_storage(actual_lp, logits_dev) or _shares_storage(actual_lp, targets_dev):
        raise AssertionError('logprobs shares storage with input')
    _check_perplexity_meta(actual_ppl, actual_lp, logits_dev, targets_dev, return_perplexity)
    ignored_mask = targets_cpu == ignore_index
    if bool(ignored_mask.any()):
        ignored_vals = actual_lp.detach().cpu()[ignored_mask]
        if bool(torch.isnan(ignored_vals).any()) or not bool((ignored_vals == 0.0).all()):
            raise AssertionError('ignored rows must be strictly 0.0')
        if bool(torch.signbit(ignored_vals).any()):
            raise AssertionError('ignored rows must be positive +0.0')
    for before, base_dev, label in storage_checks:
        _check_storage_unchanged(before, base_dev, label)
    compare_fp32_tensor(actual_lp, expected_lp, LOGPROB_RTOL, LOGPROB_ATOL, 'logprobs')
    if return_perplexity:
        compare_fp32_tensor(actual_ppl, expected_ppl, PPL_RTOL, PPL_ATOL, 'perplexity')
