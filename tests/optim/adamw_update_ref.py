# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import math
import numbers
import struct
from fractions import Fraction

import torch


def _round_exact_fp32(frac):
    if frac == 0:
        return 0.0
    neg = frac < 0
    a_num, a_den = abs(frac).numerator, abs(frac).denominator
    shift = a_num.bit_length() - a_den.bit_length()
    if shift > 129:
        raise ValueError('scalar value overflows float32')
    if shift < -151:
        return 0.0
    left = a_num if shift >= 0 else a_num << (-shift)
    right = a_den << shift if shift >= 0 else a_den
    if left < right:
        shift -= 1
    if shift > 128:
        raise ValueError('scalar value overflows float32')
    low_bit = max(shift - 23, -149)
    scaled_num = a_num if low_bit >= 0 else a_num << (-low_bit)
    scaled_den = a_den << low_bit if low_bit >= 0 else a_den
    mant, rem = divmod(scaled_num, scaled_den)
    if (rem << 1) > scaled_den or ((rem << 1) == scaled_den and (mant & 1)):
        mant += 1
    mag = math.ldexp(float(mant), low_bit)
    if mag > torch.finfo(torch.float32).max:
        raise ValueError('scalar value overflows float32')
    return struct.unpack('f', struct.pack('f', -mag if neg else mag))[0]


def _round_fp32_scalar(name, value):
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise TypeError(f'{name} must be a real host scalar')
    if isinstance(value, (int, Fraction)):
        try:
            return _round_exact_fp32(Fraction(value))
        except ValueError as exc:
            raise ValueError(f'{name} must be finite in float32') from exc
    try:
        raw = float(value)
    except OverflowError as exc:
        raise ValueError(f'{name} must be finite in float32') from exc
    if not math.isfinite(raw):
        raise ValueError(f'{name} must be finite in float32')
    rounded = torch.tensor(raw, dtype=torch.float32).item()
    if not math.isfinite(rounded):
        raise ValueError(f'{name} must be finite in float32')
    return rounded


def _parse_step(step):
    if not isinstance(step, torch.Tensor):
        raise TypeError('step must be a torch.Tensor')
    if step.numel() != 1 or step.dtype not in (torch.int64, torch.float32):
        raise ValueError('step must contain one int64 or float32 element')
    raw = step.detach().to(device='cpu').item()
    if not math.isfinite(raw) or raw != int(raw):
        raise ValueError('step must be a finite integer')
    step_int = int(raw)
    if not 0 <= step_int <= 2**31 - 2:
        raise ValueError('step must be in [0, 2**31 - 2]')
    return step_int + 1


def _parse_options(lr, beta1, beta2, weight_decay, eps):
    lr_f = _round_fp32_scalar('lr', lr)
    beta1_f = _round_fp32_scalar('beta1', beta1)
    beta2_f = _round_fp32_scalar('beta2', beta2)
    decay_f = _round_fp32_scalar('weight_decay', weight_decay)
    eps_f = _round_fp32_scalar('eps', eps)
    if lr_f < 0.0 or decay_f < 0.0 or eps_f <= 0.0:
        raise ValueError('lr and weight_decay must be nonnegative, and eps must be positive')
    if not 0.0 <= beta1_f < 1.0 or not 0.0 <= beta2_f < 1.0:
        raise ValueError('beta1 and beta2 must be in [0, 1)')
    return lr_f, beta1_f, beta2_f, decay_f, eps_f


def _validate_data_tensors(var, m, v, grad):
    for tensor in (var, m, v, grad):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError('var, m, v and grad must be tensors')
        if tensor.dtype != torch.float32:
            raise TypeError('var, m, v and grad must be float32')
        if tensor.shape != var.shape:
            raise ValueError('var, m, v and grad must have the same shape')
        if not 1 <= tensor.ndim <= 8 or not tensor.is_contiguous():
            raise ValueError('data tensors must be contiguous with rank 1..8')


def _bias_correction(beta_f, update_number):
    if beta_f == 0.0:
        return 1.0
    log_beta = math.log1p(beta_f - 1.0) if beta_f >= 0.5 else math.log(beta_f)
    return -math.expm1(update_number * log_beta)


def adamw_update_golden(
    var,
    m,
    v,
    grad,
    step,
    *,
    lr=2.7e-4,
    beta1=0.9,
    beta2=0.95,
    weight_decay=0.1,
    eps=1e-20,
):
    _validate_data_tensors(var, m, v, grad)
    update_number = _parse_step(step)
    lr_f, beta1_f, beta2_f, decay_f, eps_f = _parse_options(lr, beta1, beta2, weight_decay, eps)
    p = var.detach().to(device='cpu', dtype=torch.float64, copy=True)
    m_old = m.detach().to(device='cpu', dtype=torch.float64, copy=True)
    v_old = v.detach().to(device='cpu', dtype=torch.float64, copy=True)
    g = grad.detach().to(device='cpu', dtype=torch.float64, copy=True)
    if not bool(torch.isfinite(p).all()) or not bool(torch.isfinite(g).all()):
        raise ValueError('var and grad must be finite')
    if not bool(torch.isfinite(m_old).all()) or not bool(torch.isfinite(v_old).all()):
        raise ValueError('m and v must be finite')
    if bool((v_old < 0.0).any()):
        raise ValueError('v must be nonnegative')
    next_m = beta1_f * m_old + (1.0 - beta1_f) * g
    next_v = beta2_f * v_old + (1.0 - beta2_f) * g.square()
    corr1 = _bias_correction(beta1_f, update_number)
    corr2 = _bias_correction(beta2_f, update_number)
    decay_factor = float(Fraction(1) - Fraction(lr_f) * Fraction(decay_f))
    decay_term = p * decay_factor
    update_term = torch.zeros_like(p) if lr_f == 0.0 else lr_f * (next_m / corr1) / ((next_v / corr2).sqrt() + eps_f)
    limit = torch.finfo(torch.float32).max
    term_cap = limit * (2.0**28)
    for term in (decay_term, update_term):
        if not bool(torch.isfinite(term).all()) or bool((term.abs() > term_cap).any()):
            raise ValueError('intermediate decay or update term exceeds supported range')
    next_p = decay_term - update_term
    outputs = (next_p, next_m, next_v)
    for item in outputs:
        if not bool(torch.isfinite(item).all()) or bool((item.abs() > limit).any()):
            raise ValueError('mathematical output is outside finite float32 range')
    return outputs


def assert_adamw_close(actual_states, expected_states):
    names = ('var', 'm', 'v')
    for name, actual, expected in zip(names, actual_states, expected_states, strict=True):
        observed = actual.detach().to(device='cpu')
        if observed.shape != expected.shape:
            raise AssertionError(f'{name} shape mismatch: {tuple(observed.shape)} vs {tuple(expected.shape)}')
        if observed.dtype != torch.float32:
            raise AssertionError(f'{name} dtype mismatch: {observed.dtype}')
        if not observed.is_contiguous():
            raise AssertionError(f'{name} must be contiguous')
        if observed.numel() == 0:
            continue
        if not bool(torch.isfinite(observed).all()) or not bool(torch.isfinite(expected).all()):
            raise AssertionError(f'{name} contains NaN or Inf')
        if name == 'v' and bool((observed < 0.0).any()):
            raise AssertionError('v contains negative values')
        delta = (observed.to(torch.float64) - expected).abs()
        bound = 1e-7 + 1e-5 * expected.abs()
        bad = delta > bound
        if bool(bad.any()):
            max_diff = float(delta[bad].max())
            max_ratio = float((delta[bad] / bound[bad]).max())
            count = int(bad.sum())
            raise AssertionError(
                f'{name} has {count} elements exceeding tolerance (max_diff={max_diff:.6e}, max_ratio={max_ratio:.3f})'
            )
