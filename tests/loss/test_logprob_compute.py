# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import math
import os
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from cann_ops_tilelang import logprob_compute_forward
from cann_ops_tilelang.config import clear_runtime_caches, get_num_vector_cores, reset_runtime_config
from cann_ops_tilelang.loss import logprob_compute as logprob_compute_mod

from .logprob_compute_ref import assert_logprob_close, logprob_compute_golden


@dataclass(frozen=True)
class LogprobCase:
    name: str
    n: int
    v: int
    dtype: torch.dtype
    temperature: float = 1.0
    ignore_index: int = -100
    return_perplexity: bool = False
    pattern: str = 'random'
    row_pad: int = 0
    row_offset: int = 0
    target_offset: int = 0
    seed: int = 20261126


def _get_test_level() -> int:
    raw = os.environ.get('OPS_TILELANG_TEST_LEVEL', '1')
    return int(raw) if raw in ('0', '1', '2') else 1


def _build_pattern_values(case: LogprobCase, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    n, v, pat = case.n, case.v, case.pattern
    if pat in ('random', 'half_ignored', 'all_ignored'):
        raw = torch.randn((n, v), generator=gen, dtype=torch.float32) * 2.5
        if pat == 'all_ignored':
            return raw, torch.full((n,), case.ignore_index, dtype=torch.int64)
        targets = (
            torch.randint(0, max(v, 1), (n,), generator=gen, dtype=torch.int64)
            if n > 0
            else torch.empty((0,), dtype=torch.int64)
        )
        if pat == 'half_ignored':
            targets[::2] = case.ignore_index
        return raw, targets
    if pat == 'all_equal':
        return torch.full((n, v), 1.25, dtype=torch.float32), torch.arange(n, dtype=torch.int64) % max(v, 1)
    if pat == 'edge_targets':
        raw = torch.randn((n, v), generator=gen, dtype=torch.float32) * 2.0
        choices = (0, v - 1, v // 2, case.ignore_index, min(1, v - 1), max(0, v - 2), 0)
        idx = [choices[i % len(choices)] for i in range(n)]
        return raw, torch.tensor(idx, dtype=torch.int64)
    return _build_extreme_pattern(case)


def _two_target_labels(n: int, v: int) -> torch.Tensor:
    targets = torch.zeros((n,), dtype=torch.int64)
    if n >= 2 and v >= 2:
        targets[1] = 1
    return targets


def _build_huge_span_pattern(case: LogprobCase) -> tuple[torch.Tensor, torch.Tensor]:
    n, v, pat = case.n, case.v, case.pattern
    if case.dtype == torch.float16:
        hi = 65504.0
    elif pat == 'huge_span_3e38':
        hi = 3e38
    else:
        hi = 3.3895313892515355e38
    raw = torch.full((n, v), -hi, dtype=torch.float32)
    raw[:, 0] = hi
    if pat == 'huge_span' and v >= 2:
        raw[:, v - 1] = hi
    return raw, _two_target_labels(n, v)


def _build_extreme_pattern(case: LogprobCase) -> tuple[torch.Tensor, torch.Tensor]:
    n, v, pat = case.n, case.v, case.pattern
    if pat == 'large_offset':
        val = 65000.0 if case.dtype == torch.float16 else 1024.0
        delta = 16.0 if case.dtype == torch.float16 else 8.0
        raw = torch.full((n, v), val, dtype=torch.float32)
        if v >= 2:
            raw[:, 1] = val - delta
        return raw, _two_target_labels(n, v)
    if pat == 'near_flt_max':
        raw = torch.full((n, v), 3.402e38, dtype=torch.float32)
        if v >= 2:
            raw[:, 1] = 3.402e38 - 1e32
        return raw, _two_target_labels(n, v)
    if pat in ('huge_span', 'huge_span_3e38'):
        return _build_huge_span_pattern(case)
    return _build_ppl_pattern(case)


def _build_ppl_pattern(case: LogprobCase) -> tuple[torch.Tensor, torch.Tensor]:
    n, v, pat = case.n, case.v, case.pattern
    if pat in ('ppl_finite_88', 'ppl_overflow_89'):
        raw = torch.full((n, v), -200.0, dtype=torch.float32)
        raw[:, 0] = 0.0
        raw[:, 1] = -88.0 if pat == 'ppl_finite_88' else -89.0
        return raw, torch.ones((n,), dtype=torch.int64)
    if pat in ('div_small_finite', 'div_subnormal_finite'):
        unit = 1e-35 if pat == 'div_small_finite' else 2.0**-140
        raw = torch.full((n, v), -4.0 * unit, dtype=torch.float32)
        raw[:, 0] = 0.0
        if v >= 2:
            raw[:, 1] = -unit
        if v >= 3:
            raw[:, 2] = -2.0 * unit
        targets = torch.arange(n, dtype=torch.int64) % min(v, 3)
        return raw, targets
    if pat == 'inf_then_finite':
        raw = torch.full((n, v), -1.0, dtype=torch.float32)
        raw[0, 0] = 3e38
        raw[0, 1] = -3e38
        targets = torch.zeros((n,), dtype=torch.int64)
        targets[0] = 1
        return raw, targets
    raise ValueError(f'unknown pattern: {pat}')


def _build_case_tensors(case: LogprobCase):
    gen = torch.Generator(device='cpu').manual_seed(case.seed)
    raw, targets = _build_pattern_values(case, gen)
    logits_q = raw.to(case.dtype)
    n, v = case.n, case.v
    if case.row_pad > 0 or case.row_offset > 0:
        stride0 = v + case.row_pad
        base_x = torch.full((case.row_offset + max(n, 1) * stride0 + 16,), float('nan'), dtype=case.dtype)
        view_x = torch.as_strided(base_x, size=(n, v), stride=(stride0, 1), storage_offset=case.row_offset)
        if n > 0:
            view_x.copy_(logits_q)
    else:
        base_x = logits_q.clone()
        view_x = base_x
    if case.target_offset > 0:
        base_y = torch.full((case.target_offset + n + 8,), -999999, dtype=torch.int64)
        view_y = base_y[slice(case.target_offset, case.target_offset + n)]
        if n > 0:
            view_y.copy_(targets)
    else:
        base_y = targets.clone()
        view_y = base_y
    return view_x, view_y, base_x, base_y


def _level0_cases() -> list[LogprobCase]:
    return [
        LogprobCase('l0_empty_lp', 0, 128, torch.bfloat16, 1.0, -100, False, 'random'),
        LogprobCase('l0_empty_ppl', 0, 128, torch.float32, 0.6, -100, True, 'random'),
        LogprobCase('l0_v1_fp32_ppl', 17, 1, torch.float32, 0.6, -100, True, 'half_ignored'),
        LogprobCase('l0_row_fp32_unit', 64, 257, torch.float32, 1.0, -100, True, 'edge_targets'),
        LogprobCase('l0_row_bf16_mul', 64, 257, torch.bfloat16, 0.6, -100, True, 'half_ignored'),
        LogprobCase('l0_row_fp16_mul', 64, 257, torch.float16, 2.5, -100, True, 'edge_targets'),
        LogprobCase('l0_row_bf16_unit_lp', 64, 129280, torch.bfloat16, 1.0, -100, False, 'half_ignored'),
        LogprobCase('l0_splitv_n1_bf16', 1, 129280, torch.bfloat16, 1.0, -100, True, 'edge_targets'),
        LogprobCase('l0_splitv_n7_fp32_mul', 7, 8193, torch.float32, 0.6, -100, True, 'edge_targets'),
        LogprobCase('l0_splitv_n3_fp16_lp', 3, 8191, torch.float16, 1.0, -100, False, 'edge_targets'),
        LogprobCase('l0_all_ignored_row', 64, 257, torch.bfloat16, 1.0, -100, True, 'all_ignored'),
        LogprobCase('l0_all_ignored_splitv', 4, 4096, torch.float32, 1.0, -100, True, 'all_ignored'),
        LogprobCase('l0_pos_ignore_in_vocab', 64, 257, torch.bfloat16, 1.0, 7, True, 'half_ignored'),
        LogprobCase('l0_ignore_int64_min', 64, 257, torch.float32, 1.0, -(2**63), True, 'half_ignored'),
        LogprobCase('l0_ignore_int64_max', 64, 257, torch.float16, 1.0, 2**63 - 1, True, 'half_ignored'),
        LogprobCase('l0_near_flt_max_t05', 64, 257, torch.float32, 0.5, -100, True, 'near_flt_max'),
        LogprobCase('l0_huge_span_3e38_t2', 64, 257, torch.float32, 2.0, -100, True, 'huge_span_3e38'),
        LogprobCase('l0_huge_span_bf16_t1', 64, 257, torch.bfloat16, 1.0, -100, True, 'huge_span'),
        LogprobCase('l0_splitv_huge_span_t2', 4, 4096, torch.float32, 2.0, -100, True, 'huge_span_3e38'),
        LogprobCase('l0_div_small_1e35', 64, 128, torch.float32, 1e-35, -100, True, 'div_small_finite'),
        LogprobCase('l0_div_subnormal_temp', 64, 128, torch.float32, 2.0**-140, -100, True, 'div_subnormal_finite'),
        LogprobCase('l0_div_large_1e35', 64, 128, torch.float32, 1e35, -100, True, 'huge_span_3e38'),
        LogprobCase('l0_ppl_finite_88', 64, 257, torch.float32, 1.0, -100, True, 'ppl_finite_88'),
        LogprobCase('l0_ppl_overflow_89', 64, 257, torch.float32, 1.0, -100, True, 'ppl_overflow_89'),
        LogprobCase('l0_inf_then_finite_ppl', 64, 257, torch.float32, 0.5, -100, True, 'inf_then_finite'),
        LogprobCase('l0_strided_row_bf16', 64, 257, torch.bfloat16, 0.6, -100, True, 'half_ignored', 37, 13, 5),
        LogprobCase('l0_strided_splitv_fp32', 5, 8193, torch.float32, 0.6, -100, True, 'edge_targets', 29, 7, 3),
    ]


def _level1_cases() -> list[LogprobCase]:
    return [
        *_level0_cases(),
        LogprobCase('l1_v31_fp32', 9, 31, torch.float32, 1.0, -100, True, 'random'),
        LogprobCase('l1_v32_bf16', 9, 32, torch.bfloat16, 0.6, -100, True, 'random'),
        LogprobCase('l1_v33_fp16', 9, 33, torch.float16, 2.0, -100, True, 'random'),
        LogprobCase('l1_v127_bf16', 13, 127, torch.bfloat16, 1.0, -100, False, 'random'),
        LogprobCase('l1_v129_fp32', 13, 129, torch.float32, 1.0, -100, True, 'random'),
        LogprobCase('l1_v2049_splitv', 5, 2049, torch.bfloat16, 1.0, -100, True, 'edge_targets'),
        LogprobCase('l1_v24577_fp32_multi', 57, 24577, torch.float32, 1.0, -100, True, 'random'),
        LogprobCase('l1_v49153_bf16_multi', 57, 49153, torch.bfloat16, 0.6, -100, True, 'random'),
        LogprobCase('l1_n55_splitv_129280', 55, 129280, torch.bfloat16, 1.0, -100, True, 'edge_targets'),
        LogprobCase('l1_n56_row_129280', 56, 129280, torch.bfloat16, 1.0, -100, True, 'edge_targets'),
        LogprobCase('l1_n57_row_129280', 57, 129280, torch.float32, 1.0, -100, True, 'edge_targets'),
        LogprobCase('l1_n129_bf16_t06', 129, 129280, torch.bfloat16, 0.6, -100, True, 'half_ignored'),
        LogprobCase('l1_n32_fp32_t06', 32, 129280, torch.float32, 0.6, -100, True, 'half_ignored'),
        LogprobCase('l1_large_offset_bf16', 64, 256, torch.bfloat16, 8.0, -100, True, 'large_offset'),
        LogprobCase('l1_large_offset_fp16', 64, 256, torch.float16, 16.0, -100, True, 'large_offset'),
        LogprobCase('l1_huge_span_fp16_t1', 64, 257, torch.float16, 1.0, -100, True, 'huge_span'),
        LogprobCase('l1_div_small_splitv', 4, 4096, torch.float32, 1e-35, -100, True, 'div_small_finite'),
        LogprobCase('l1_div_subnormal_splitv', 4, 4096, torch.float32, 2.0**-140, -100, True, 'div_subnormal_finite'),
        LogprobCase('l1_div_large_splitv', 4, 4096, torch.float32, 1e35, -100, True, 'huge_span_3e38'),
        LogprobCase('l1_splitv_inf_then_finite', 4, 4096, torch.float32, 0.5, -100, True, 'inf_then_finite'),
        LogprobCase('l1_splitv_n1_fp32_70k', 1, 70000, torch.float32, 0.6, -100, True, 'edge_targets'),
        LogprobCase('l1_ppl_long_65537', 65537, 16, torch.float32, 1.0, -100, True, 'all_equal'),
    ]


def _level2_cases() -> list[LogprobCase]:
    return [
        *_level1_cases(),
        LogprobCase('l2_n256_bf16_ppl', 256, 129280, torch.bfloat16, 1.0, -100, True, 'random', seed=102),
        LogprobCase('l2_n1024_bf16_t06', 1024, 129280, torch.bfloat16, 0.6, -100, False, 'random', seed=104),
        LogprobCase('l2_n1024_fp32_ppl', 1024, 129280, torch.float32, 1.0, -100, True, 'random', seed=107),
        LogprobCase('l2_n1024_fp16_ppl', 1024, 129280, torch.float16, 1.0, -100, True, 'random', seed=108),
        LogprobCase('l2_v152064_bf16', 64, 152064, torch.bfloat16, 1.0, -100, True, 'half_ignored', seed=109),
        LogprobCase('l2_v32000_bf16', 64, 32000, torch.bfloat16, 0.6, -100, True, 'half_ignored', seed=110),
    ]


def _cases_for_level(level: int) -> list[LogprobCase]:
    if level == 0:
        return _level0_cases()
    if level == 1:
        return _level1_cases()
    return _level2_cases()


def _to_device_views(case: LogprobCase, view_x_cpu, base_x_cpu, base_y_cpu, device: torch.device):
    base_x_dev = base_x_cpu.to(device)
    base_y_dev = base_y_cpu.to(device)
    if case.row_pad > 0 or case.row_offset > 0:
        view_x_dev = torch.as_strided(
            base_x_dev,
            size=view_x_cpu.shape,
            stride=view_x_cpu.stride(),
            storage_offset=case.row_offset,
        )
    else:
        view_x_dev = base_x_dev
    if case.target_offset > 0:
        view_y_dev = base_y_dev[slice(case.target_offset, case.target_offset + case.n)]
    else:
        view_y_dev = base_y_dev
    return view_x_dev, view_y_dev, base_x_dev, base_y_dev


def test_logprob_reference_cpu_formulas():
    x = torch.tensor([[2.0, 1.0, 0.0], [1.0, 3.0, 2.0], [5.0, -1.0, 2.0]], dtype=torch.float32)
    y = torch.tensor([0, 1, -100], dtype=torch.int64)
    lp, ppl = logprob_compute_golden(x, y, temperature=0.5, ignore_index=-100, return_perplexity=True)
    lsm = torch.nn.functional.log_softmax(x.double() / 0.5, dim=-1)
    expected_lp = torch.tensor([lsm[0, 0].item(), lsm[1, 1].item(), 0.0], dtype=torch.float32)
    expected_ppl = torch.tensor(math.exp(-0.5 * (lsm[0, 0].item() + lsm[1, 1].item())), dtype=torch.float32)
    torch.testing.assert_close(lp, expected_lp, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(ppl, expected_ppl, rtol=1e-6, atol=1e-6)
    lp_only, ppl_none = logprob_compute_golden(x, y, return_perplexity=False)
    if ppl_none is not None or lp_only.shape != (3,):
        raise AssertionError('return_perplexity=False should return (logprobs, None)')
    empty_lp, empty_ppl = logprob_compute_golden(
        torch.empty((0, 4)), torch.empty((0,), dtype=torch.int64), return_perplexity=True
    )
    if empty_lp.shape != (0,) or not math.isnan(float(empty_ppl.item())):
        raise AssertionError('empty input should yield empty logprobs and NaN perplexity')
    x_edge = torch.tensor([[0.0, float.fromhex('-0x1.a9deap+5')]], dtype=torch.float32)
    y_edge = torch.tensor([1], dtype=torch.int64)
    _, ppl_edge = logprob_compute_golden(x_edge, y_edge, temperature=0.6, return_perplexity=True)
    if not math.isinf(float(ppl_edge.item())) or float(ppl_edge.item()) <= 0.0:
        raise AssertionError('exact FP64 temperature=0.6 boundary should overflow to +inf')
    with pytest.raises(ValueError):
        logprob_compute_golden(x, y, temperature=10**400)


def _to_i32(val: int) -> int:
    return ((val & 0xFFFFFFFF) ^ 0x80000000) - 0x80000000


def _sim_match_in_block_64(y: int, ps: int, valid: int) -> tuple[bool, int]:
    low = _to_i32(y)
    high = _to_i32(y >> 32)
    ps_lo = _to_i32(ps)
    ps_hi = _to_i32(ps >> 32)
    last_hi = _to_i32((ps + valid - 1) >> 32)
    off = _to_i32(low - ps_lo)
    in_off = 0 <= off < valid
    hi_ok = (low >= 0 and high == last_hi) or (low < 0 and high == ps_hi)
    in_block = in_off and hi_ok
    return in_block, off if in_block else 0


def test_logprob_match_in_block_64bit_cpu():
    blocks = (
        (0, 49152),
        ((1 << 31) - 32768, 32768),
        ((1 << 31) - 16384, 49152),
        ((1 << 32) - 16384, 49152),
        ((1 << 32) + 49152, 12345),
    )
    probes = (
        -(1 << 63),
        -100,
        -1,
        0,
        49151,
        49152,
        (1 << 31) - 32768,
        (1 << 31) - 1,
        1 << 31,
        (1 << 31) + 32767,
        (1 << 32) - 16384,
        (1 << 32) - 1,
        1 << 32,
        (1 << 32) + 32767,
        (1 << 32) + 49152,
        (1 << 32) + 61496,
        (1 << 33) - 1,
    )
    for ps, valid in blocks:
        for y in probes:
            got_in, got_off = _sim_match_in_block_64(y, ps, valid)
            exp_in = ps <= y < ps + valid
            exp_off = y - ps if exp_in else 0
            if (got_in, got_off) != (exp_in, exp_off):
                raise AssertionError(f'mismatch for y={y} ps={ps} valid={valid}: {(got_in, got_off)}')


@pytest.mark.parametrize('mutation', ('over_tol', 'nan', 'posinf', 'neginf', 'nonzero_ignored', 'mutated_pad'))
def test_logprob_assert_negative_controls_cpu(mutation: str):
    x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 1.0, 0.0]], dtype=torch.float32)
    y = torch.tensor([2, -100], dtype=torch.int64)
    expected = logprob_compute_golden(x, y, return_perplexity=True)
    bad_lp = expected[0].clone()
    bad_ppl = expected[1].clone()
    pad_before = torch.zeros((8,), dtype=torch.uint8)
    pad_after = pad_before.clone()
    if mutation == 'over_tol':
        bad_lp[0] += 1e-2
    elif mutation == 'nan':
        bad_lp[0] = float('nan')
    elif mutation == 'posinf':
        bad_ppl.fill_(float('inf'))
    elif mutation == 'neginf':
        bad_lp[0] = float('-inf')
    elif mutation == 'nonzero_ignored':
        bad_lp[1] = 1e-7
    else:
        pad_after[0] = 1
    with pytest.raises(AssertionError):
        assert_logprob_close(
            (bad_lp, bad_ppl),
            expected,
            logits_dev=x,
            targets_dev=y,
            targets_cpu=y,
            ignore_index=-100,
            return_perplexity=True,
            storage_checks=((pad_before, pad_after, 'pad'),),
        )


@pytest.mark.npu
@pytest.mark.parametrize('case', _cases_for_level(_get_test_level()), ids=lambda case: case.name)
def test_logprob_compute_precision(case: LogprobCase):
    device = torch.device('npu:0')
    view_x_cpu, view_y_cpu, base_x_cpu, base_y_cpu = _build_case_tensors(case)
    expected = logprob_compute_golden(
        view_x_cpu,
        view_y_cpu,
        temperature=case.temperature,
        ignore_index=case.ignore_index,
        return_perplexity=case.return_perplexity,
    )
    view_x_dev, view_y_dev, base_x_dev, base_y_dev = _to_device_views(case, view_x_cpu, base_x_cpu, base_y_cpu, device)
    x_before = base_x_cpu.view(torch.uint8).clone()
    y_before = base_y_cpu.view(torch.uint8).clone()
    actual = logprob_compute_forward(
        view_x_dev,
        view_y_dev,
        temperature=case.temperature,
        ignore_index=case.ignore_index,
        return_perplexity=case.return_perplexity,
    )
    torch.npu.synchronize()
    assert_logprob_close(
        actual,
        expected,
        logits_dev=view_x_dev,
        targets_dev=view_y_dev,
        targets_cpu=view_y_cpu,
        ignore_index=case.ignore_index,
        return_perplexity=case.return_perplexity,
        storage_checks=((x_before, base_x_dev, 'logits'), (y_before, base_y_dev, 'targets')),
    )


def _run_direct_npu_case(x_cpu, y_cpu, *, temperature=1.0, ignore_index=-100, return_perplexity=True):
    device = torch.device('npu:0')
    expected = logprob_compute_golden(
        x_cpu, y_cpu, temperature=temperature, ignore_index=ignore_index, return_perplexity=return_perplexity
    )
    x_dev = x_cpu.to(device)
    y_dev = y_cpu.to(device)
    actual = logprob_compute_forward(
        x_dev, y_dev, temperature=temperature, ignore_index=ignore_index, return_perplexity=return_perplexity
    )
    torch.npu.synchronize()
    assert_logprob_close(
        actual,
        expected,
        logits_dev=x_dev,
        targets_dev=y_dev,
        targets_cpu=y_cpu,
        ignore_index=ignore_index,
        return_perplexity=return_perplexity,
    )


@pytest.mark.npu
def test_logprob_compute_single_core_kahan_regressions(monkeypatch):
    monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '1')
    try:
        clear_runtime_caches()
        case = LogprobCase('single_core_inf_kahan', 9, 257, torch.float32, 0.5, -100, True, 'inf_then_finite')
        view_x_cpu, view_y_cpu, _, _ = _build_case_tensors(case)
        _run_direct_npu_case(view_x_cpu, view_y_cpu, temperature=0.5, return_perplexity=True)

        n_k = 20000
        x_k = torch.zeros((n_k, 2), dtype=torch.float32)
        x_k[0, 1] = -80.0 * n_k
        x_k[1:, 1] = math.log(math.expm1(3e-6 * n_k))
        y_k = torch.zeros((n_k,), dtype=torch.int64)
        y_k[0] = 1
        _run_direct_npu_case(x_k, y_k, temperature=1.0, return_perplexity=True)

        x_b = torch.tensor([[0.0, -88.72283935546875], [0.0, -88.72283172607422]], dtype=torch.float32)
        _run_direct_npu_case(x_b, torch.tensor([1, 1], dtype=torch.int64), temperature=1.0, return_perplexity=True)

        v_multi = 241 * 49152
        x_m = torch.full((1, v_multi), -100.0, dtype=torch.bfloat16)
        x_m[0, 0] = 0.0
        x_m[0, 49152::49152] = -16.75
        _run_direct_npu_case(x_m, torch.zeros((1,), dtype=torch.int64), temperature=1.0, return_perplexity=False)
    finally:
        monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        reset_runtime_config()


def _run_kahan_multicore_and_splitv_checks(monkeypatch):
    cores = get_num_vector_cores()
    n_mc = max(cores, 56)
    x_mc = torch.zeros((n_mc, 2), dtype=torch.float32)
    x_mc[0, 1] = -80.0 * n_mc
    x_mc[1:, 1] = math.log(math.expm1(3.5e-6 * n_mc))
    y_mc = torch.zeros((n_mc,), dtype=torch.int64)
    y_mc[0] = 1
    _run_direct_npu_case(x_mc, y_mc, temperature=1.0, return_perplexity=True)

    n_k0 = max(128, 2 * cores)
    x_k0 = torch.zeros((n_k0, 2), dtype=torch.float32)
    x_k0[:, 1] = -100.0
    x_k0[0, 1] = -44.361419677734375 * n_k0
    x_k0[cores, 1] = -44.36141586303711 * n_k0
    y_k0 = torch.zeros((n_k0,), dtype=torch.int64)
    y_k0[0] = 1
    y_k0[cores] = 1
    _run_direct_npu_case(x_k0, y_k0, temperature=1.0, return_perplexity=True)

    if cores > 2:
        sv_calls = []
        orig_sv = logprob_compute_mod.get_logprob_split_v_kernel
        monkeypatch.setattr(
            logprob_compute_mod, 'get_logprob_split_v_kernel', lambda *a, **kw: sv_calls.append(a) or orig_sv(*a, **kw)
        )
        n_sv = min(32, cores - 1)
        x_sv = torch.full((n_sv, 4096), -100.0, dtype=torch.float32)
        x_sv[:, 0] = 0.0
        x_sv[0, 1] = -80.0 * n_sv
        x_sv[1:, 1] = math.log(math.expm1(3.5e-6 * n_sv))
        y_sv = torch.zeros((n_sv,), dtype=torch.int64)
        y_sv[0] = 1
        _run_direct_npu_case(x_sv, y_sv, temperature=1.0, return_perplexity=True)
        if not sv_calls:
            raise AssertionError('split_v Kahan test must execute split_v kernel')


@pytest.mark.npu
def test_logprob_compute_absorption_and_fast_mul_fallback(monkeypatch):
    x_abs = torch.full((64, 49152), -100.0, dtype=torch.bfloat16)
    x_abs[:, 0] = 0.0
    x_abs[:, 256::256] = -16.75
    _run_direct_npu_case(x_abs, torch.zeros((64,), dtype=torch.int64), temperature=1.0, return_perplexity=False)

    x_neg_inf = torch.zeros((64, 256), dtype=torch.float32)
    x_neg_inf[:, 1:] = -3e38
    _run_direct_npu_case(x_neg_inf, torch.zeros((64,), dtype=torch.int64), temperature=0.5, return_perplexity=True)

    for m_val, temp in ((14.0, 0.3), (1e38, 0.3)):
        x_fm = torch.full((64, 256), m_val - (0.5 if m_val < 100.0 else 1e32), dtype=torch.float32)
        x_fm[:, 0] = m_val
        _run_direct_npu_case(x_fm, torch.ones((64,), dtype=torch.int64), temperature=temp, return_perplexity=True)

    _run_kahan_multicore_and_splitv_checks(monkeypatch)

    row_calls = []
    orig_row = logprob_compute_mod.get_logprob_row_kernel
    monkeypatch.setattr(
        logprob_compute_mod, 'get_logprob_row_kernel', lambda *a, **kw: row_calls.append(a) or orig_row(*a, **kw)
    )
    x_late = torch.full((64, 60000), 0.5, dtype=torch.bfloat16)
    x_late[:, 0] = 1.0
    x_late[2, 55000] = 1e38
    x_late[2, 55001] = 1e38 - 2.0**121
    y_late = torch.zeros((64,), dtype=torch.int64)
    y_late[2] = 55001
    y_late[3] = -100
    _run_direct_npu_case(x_late, y_late, temperature=0.125, return_perplexity=True)
    if not row_calls:
        raise AssertionError('late multi-block fast_mul fallback test must execute row kernel')


@pytest.mark.npu
def test_logprob_compute_n1_nonunit_stride_targets():
    device = torch.device('npu:0')
    x_cpu = torch.randn((1, 33), dtype=torch.float32)
    x_dev = x_cpu.to(device)
    t_expand = torch.tensor(7, dtype=torch.int64).expand(1)
    t_step = torch.tensor([1, 13, 2, 19], dtype=torch.int64)[1::2][:1]
    for t_cpu in (t_expand, t_step):
        expected = logprob_compute_golden(x_cpu, t_cpu, temperature=0.6, return_perplexity=True)
        t_dev = (
            torch.tensor(7, dtype=torch.int64).to(device).expand(1)
            if t_cpu.stride(0) == 0
            else torch.tensor([1, 13, 2, 19], dtype=torch.int64).to(device)[1::2][:1]
        )
        actual = logprob_compute_forward(x_dev, t_dev, temperature=0.6, return_perplexity=True)
        torch.npu.synchronize()
        assert_logprob_close(
            actual,
            expected,
            logits_dev=x_dev,
            targets_dev=t_dev,
            targets_cpu=t_cpu,
            ignore_index=-100,
            return_perplexity=True,
        )


@pytest.mark.npu
def test_logprob_compute_large_n_and_rising_blocks():
    if _get_test_level() < 2:
        pytest.skip('large N > 2^24 and 5000-block drift regressions run at level 2')
    device = torch.device('npu:0')
    n = (1 << 24) + 1024
    ignore_val = -(2**63)
    x_dev = torch.zeros((n, 2), device=device, dtype=torch.float32)
    x_dev[:, 1] = -4.2
    x_big_val = float(torch.tensor([-80.0 * n], dtype=torch.float32).double().item())
    x_dev[0, 1] = x_big_val
    t_cpu = torch.zeros((n,), dtype=torch.int64)
    t_cpu[0] = 1
    t_cpu[1] = ignore_val
    t_dev = t_cpu.to(device)
    lp, ppl = logprob_compute_forward(x_dev, t_dev, temperature=1.0, ignore_index=ignore_val, return_perplexity=True)
    torch.npu.synchronize()
    n_small = n - 2
    x_small = torch.tensor([-4.2], dtype=torch.float32).double().item()
    small_nll = math.log1p(math.exp(x_small))
    expected_ppl = math.exp(((-x_big_val) + n_small * small_nll) / (1 + n_small))
    rel_err = abs(float(ppl.item()) - expected_ppl) / expected_ppl
    if not math.isfinite(float(ppl.item())) or rel_err > 1e-4:
        raise AssertionError(f'large N ppl={ppl.item()} expected={expected_ppl} rel_err={rel_err}')
    if float(lp[1].item()) != 0.0:
        raise AssertionError(f'ignored row must be exact 0.0, got {lp[1].item()}')
    del x_dev, t_dev, lp, ppl
    torch.npu.empty_cache()

    nb, blk = 5000, 24576
    step = 2.0**-25
    x_drift = torch.full((1, nb * blk), -100.0, device=device, dtype=torch.float32)
    x_drift[0, :blk] = -0.5
    idx = torch.arange(1, nb, dtype=torch.int64)
    vals = (-0.5 + idx.double() * step).to(torch.float32).to(device)
    x_drift[0, idx.to(device) * blk] = vals
    t_drift = torch.tensor([(nb - 1) * blk], dtype=torch.int64).to(device)
    lp_d, ppl_d = logprob_compute_forward(x_drift, t_drift, temperature=1.0, return_perplexity=True)
    torch.npu.synchronize()
    dq = math.exp(-step)
    exact_s = blk * math.exp(-(nb - 1) * step) + (1.0 - dq ** (nb - 1)) / (1.0 - dq)
    exact_lp = -math.log(exact_s)
    exact_p = math.exp(-exact_lp)
    lp_err = abs(float(lp_d[0].item()) - exact_lp)
    if lp_err > 1e-5 + 1e-5 * abs(exact_lp):
        raise AssertionError(f'5000-block drift lp={lp_d[0].item()} expected={exact_lp} err={lp_err}')
    if abs(float(ppl_d.item()) - exact_p) / exact_p > 1e-4:
        raise AssertionError(f'5000-block drift ppl={ppl_d.item()} expected={exact_p}')


@pytest.mark.npu
def test_logprob_compute_non_default_stream():
    device = torch.device('npu:0')
    stream = torch.npu.Stream(device=device)
    x_cpu = torch.randn((70, 513), dtype=torch.bfloat16)
    y_cpu = torch.randint(0, 513, (70,), dtype=torch.int64)
    y_cpu[::5] = -100
    expected = logprob_compute_golden(x_cpu, y_cpu, temperature=0.6, ignore_index=-100, return_perplexity=True)
    with torch.npu.stream(stream):
        x_dev = x_cpu.to(device)
        y_dev = y_cpu.to(device)
        actual = logprob_compute_forward(x_dev, y_dev, temperature=0.6, ignore_index=-100, return_perplexity=True)
    stream.synchronize()
    assert_logprob_close(
        actual,
        expected,
        logits_dev=x_dev,
        targets_dev=y_dev,
        targets_cpu=y_cpu,
        ignore_index=-100,
        return_perplexity=True,
    )


_BAD_VALIDATION_SCALARS = {
    'temp_bool_true': ({'temperature': True}, TypeError),
    'temp_bool_false': ({'temperature': False}, TypeError),
    'temp_complex': ({'temperature': 1 + 2j}, TypeError),
    'temp_zero': ({'temperature': 0.0}, ValueError),
    'temp_neg_zero': ({'temperature': -0.0}, ValueError),
    'temp_neg': ({'temperature': -1.0}, ValueError),
    'temp_nan': ({'temperature': float('nan')}, ValueError),
    'temp_inf': ({'temperature': float('inf')}, ValueError),
    'temp_neg_inf': ({'temperature': float('-inf')}, ValueError),
    'temp_underflow': ({'temperature': 1e-50}, ValueError),
    'temp_min_underflow': ({'temperature': 2.0**-150}, ValueError),
    'temp_just_over_flt_max': ({'temperature': 3.4028236e38}, ValueError),
    'temp_overflow': ({'temperature': 1e40}, ValueError),
    'temp_huge_int': ({'temperature': 10**400}, (ValueError, OverflowError, RuntimeError)),
    'ignore_bool_true': ({'ignore_index': True}, TypeError),
    'ignore_bool_false': ({'ignore_index': False}, TypeError),
    'ignore_float': ({'ignore_index': -100.0}, TypeError),
    'ignore_overflow': ({'ignore_index': 2**63}, (ValueError, OverflowError, RuntimeError)),
    'ignore_underflow': ({'ignore_index': -(2**63) - 1}, (ValueError, OverflowError, RuntimeError)),
    'ppl_int_one': ({'return_perplexity': 1}, TypeError),
    'ppl_int_zero': ({'return_perplexity': 0}, TypeError),
}


def _make_sparse_2d(device: torch.device):
    idx = torch.tensor([[0], [0]], dtype=torch.int64)
    vals = torch.tensor([1.0], dtype=torch.float32)
    return torch.sparse_coo_tensor(idx, vals, (4, 8))


def _make_sparse_1d(device: torch.device):
    idx = torch.tensor([[0]], dtype=torch.int64)
    vals = torch.tensor([1], dtype=torch.int64)
    return torch.sparse_coo_tensor(idx, vals, (4,))


_BAD_TENSOR_CASES = {
    'logits_1d': (lambda x, y, d: (x[0], y), ValueError),
    'logits_3d': (lambda x, y, d: (x.unsqueeze(0), y), ValueError),
    'targets_2d': (lambda x, y, d: (x, y.unsqueeze(0)), ValueError),
    'n_mismatch': (lambda x, y, d: (x, y[:3]), ValueError),
    'v_zero': (lambda x, y, d: (torch.empty((4, 0), device=d, dtype=torch.bfloat16), y), ValueError),
    'logits_int32': (lambda x, y, d: (torch.zeros((4, 8), dtype=torch.int32).to(d), y), TypeError),
    'targets_int32': (lambda x, y, d: (x, torch.zeros((4,), dtype=torch.int32).to(d)), TypeError),
    'cpu_logits': (lambda x, y, d: (x.cpu(), y), ValueError),
    'cpu_targets': (lambda x, y, d: (x, y.cpu()), ValueError),
    'sparse_logits': (lambda x, y, d: (_make_sparse_2d(d), y), ValueError),
    'sparse_targets': (lambda x, y, d: (x, _make_sparse_1d(d)), ValueError),
    'noncontig_col': (lambda x, y, d: (x[:, ::2], y), ValueError),
    'col_broadcast': (lambda x, y, d: (x[:, :1].expand(4, 8), y), ValueError),
    'overlap_row': (lambda x, y, d: (x[:1].expand(4, 8), y), ValueError),
    'partial_overlap_row': (lambda x, y, d: (x.as_strided((4, 8), (4, 1)), y), ValueError),
    'empty_noncontig_col': (lambda x, y, d: (x[:0, ::2], y[:0]), ValueError),
    'noncontig_targets': (lambda x, y, d: (x, torch.zeros((8,), dtype=torch.int64).to(d)[::2]), ValueError),
    'broadcast_targets': (lambda x, y, d: (x, y[:1].expand(4)), ValueError),
}


@pytest.mark.npu
@pytest.mark.parametrize('kind', (*_BAD_TENSOR_CASES, *_BAD_VALIDATION_SCALARS))
def test_logprob_compute_validation(kind: str):
    device = torch.device('npu:0')
    x = torch.randn((4, 8), device=device, dtype=torch.bfloat16)
    y = torch.zeros((4,), dtype=torch.int64).to(device)
    kwargs = {}
    tensor_spec = _BAD_TENSOR_CASES.get(kind)
    if tensor_spec is not None:
        builder, expected_exc = tensor_spec
        x, y = builder(x, y, device)
    else:
        kwargs, expected_exc = _BAD_VALIDATION_SCALARS.get(kind, ({}, ValueError))
    with pytest.raises(expected_exc):
        logprob_compute_forward(x, y, **kwargs)


def _assert_plain_format_accepted(x_2d: torch.Tensor, expected_fmt: int):
    got_fmt = int(torch.ops.npu.get_npu_format(x_2d))
    if got_fmt != expected_fmt:
        raise AssertionError(f'expected format {expected_fmt}, got {got_fmt}')
    n, v = x_2d.shape
    y_cpu = torch.arange(n, dtype=torch.int64) % v
    y_dev = y_cpu.to(x_2d.device)
    expected = logprob_compute_golden(x_2d.cpu(), y_cpu, temperature=0.6, return_perplexity=True)
    actual = logprob_compute_forward(x_2d, y_dev, temperature=0.6, return_perplexity=True)
    assert_logprob_close(
        actual,
        expected,
        logits_dev=x_2d,
        targets_dev=y_dev,
        targets_cpu=y_cpu,
        ignore_index=-100,
        return_perplexity=True,
    )


def _check_mocked_npu_formats(monkeypatch, x: torch.Tensor, y: torch.Tensor, x_nz: torch.Tensor):
    orig_get_fmt = torch.ops.npu.get_npu_format
    for bad_fmt in (29, 16, 27):
        monkeypatch.setattr(torch.ops.npu, 'get_npu_format', lambda t, f=bad_fmt: f if t is y else orig_get_fmt(t))
        with pytest.raises(ValueError, match='targets'):
            logprob_compute_forward(x, y)
        monkeypatch.setattr(torch.ops.npu, 'get_npu_format', lambda t, f=bad_fmt: f if t is x else orig_get_fmt(t))
        with pytest.raises(ValueError, match='ND'):
            logprob_compute_forward(x, y)
    for ok_fmt in (35, 47):
        monkeypatch.setattr(torch.ops.npu, 'get_npu_format', lambda t, f=ok_fmt: f if t is x else orig_get_fmt(t))
        _assert_plain_format_accepted(x, ok_fmt)
    y_empty = y[:0]
    monkeypatch.setattr(torch.ops.npu, 'get_npu_format', lambda t: 29 if t is y_empty else orig_get_fmt(t))
    with pytest.raises(ValueError, match='targets'):
        logprob_compute_forward(x[:0], y_empty)
    monkeypatch.setattr(torch.ops.npu, 'get_npu_format', orig_get_fmt)
    monkeypatch.setattr(torch.ops, 'npu', SimpleNamespace())
    with pytest.raises(ValueError, match='ND'):
        logprob_compute_forward(x_nz[:0], y_empty)
    monkeypatch.setattr(torch.ops, 'npu', None)
    with pytest.raises(ValueError, match='ND'):
        logprob_compute_forward(x_nz[:0], y_empty)


@pytest.mark.npu
def test_logprob_npu_physical_format(monkeypatch):
    device = torch.device('npu:0')
    x = torch.randn((32, 64), device=device, dtype=torch.bfloat16)
    y = torch.arange(32, dtype=torch.int64).to(device)
    x_nz = torch.ops.npu.npu_format_cast(x.clone(), 29)
    if int(torch.ops.npu.get_npu_format(x_nz)) != 29 or not x_nz.is_contiguous():
        raise AssertionError('expected contiguous FRACTAL_NZ tensor')
    with pytest.raises(ValueError, match='ND'):
        logprob_compute_forward(x_nz, y)
    with pytest.raises(ValueError, match='ND'):
        logprob_compute_forward(x_nz[:0], y[:0])
    x_nhwc = torch.ops.npu.npu_format_cast(x.clone(), 1)
    if int(torch.ops.npu.get_npu_format(x_nhwc)) != 1:
        raise AssertionError('expected NHWC format on 2D cast')
    with pytest.raises(ValueError, match='ND'):
        logprob_compute_forward(x_nhwc, y)
    x4 = torch.randn((2, 3, 4, 8), device=device, dtype=torch.float32)
    x4_nhwc_2d = torch.ops.npu.npu_format_cast(x4.clone(), 1).reshape(6, 32)
    y6 = torch.arange(6, dtype=torch.int64).to(device)
    with pytest.raises(ValueError, match='ND'):
        logprob_compute_forward(x4_nhwc_2d, y6)
    x4_nchw = torch.ops.npu.npu_format_cast(x4.clone(), 0)
    _assert_plain_format_accepted(x4_nchw.reshape(6, 32), 0)
    _assert_plain_format_accepted(x4_nchw[0, 0], 0)
    x4_nchw_exp = x4_nchw.reshape(6, 32)[2:3].expand(4, 32)[:1]
    _assert_plain_format_accepted(x4_nchw_exp, 0)
    x5 = torch.randn((2, 2, 3, 4, 8), device=device, dtype=torch.float32)
    x5_ncdhw = torch.ops.npu.npu_format_cast(x5.clone(), 30)
    _assert_plain_format_accepted(x5_ncdhw.reshape(12, 32), 30)
    _assert_plain_format_accepted(x5_ncdhw[0, 0, 0], 30)
    _check_mocked_npu_formats(monkeypatch, x, y, x_nz)


def _check_against_native_log_softmax(x_cpu: torch.Tensor, y_cpu: torch.Tensor, temperature: float):
    device = torch.device('npu:0')
    _check_dev_against_native_log_softmax(x_cpu.to(device), x_cpu, y_cpu, temperature)


def _check_dev_against_native_log_softmax(
    x_dev: torch.Tensor, x_cpu: torch.Tensor, y_cpu: torch.Tensor, temperature: float
):
    lp_dev, ppl_dev = logprob_compute_forward(
        x_dev, y_cpu.to(x_dev.device), temperature=temperature, ignore_index=-100, return_perplexity=True
    )
    lp_actual = lp_dev.cpu()
    ppl_actual = ppl_dev.cpu()
    lsm = F.log_softmax(x_cpu.double() / float(temperature), dim=-1)
    valid_vals = []
    for row_idx in range(x_cpu.shape[0]):
        tgt = int(y_cpu[row_idx].item())
        if tgt == -100:
            val = float(lp_actual[row_idx].item())
            if val != 0.0 or math.copysign(1.0, val) < 0.0:
                raise AssertionError(f'ignored row must be +0.0, got {val}')
        else:
            exp_val = float(lsm[row_idx, tgt].item())
            valid_vals.append(exp_val)
            torch.testing.assert_close(
                lp_actual[row_idx], torch.tensor(exp_val, dtype=torch.float32), rtol=1e-5, atol=1e-5
            )
    exp_ppl = torch.exp(-torch.tensor(valid_vals, dtype=torch.float64).mean()).to(torch.float32)
    torch.testing.assert_close(ppl_actual, exp_ppl, rtol=1e-4, atol=1e-5)


@pytest.mark.npu
def test_logprob_native_pytorch_boundaries():
    device = torch.device('npu:0')
    y4 = torch.tensor([0, 1, -100, 3], dtype=torch.int64)
    base = torch.tensor(
        [
            [2.0, -1.0, 0.0, -0.0],
            [-0.0, 0.0, -0.0, 0.0],
            [5.0, -3.0, 1.0, 2.0],
            [-1.5, 0.0, -0.0, 1.5],
        ],
        dtype=torch.float32,
    )
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        _check_against_native_log_softmax(base.to(dtype), y4, 1.0)
        _check_against_native_log_softmax(base.to(dtype), y4, 0.6)
    v1_x = torch.tensor([[0.0], [-0.0], [3.5]], dtype=torch.float32)
    _check_against_native_log_softmax(v1_x, torch.tensor([0, 0, -100], dtype=torch.int64), 1.0)
    v1_t_dev = torch.randn((1, 4), device=device, dtype=torch.float32).T
    _check_dev_against_native_log_softmax(
        v1_t_dev, v1_t_dev.cpu(), torch.tensor([0, -100, 0, 0], dtype=torch.int64), 0.7
    )
    v1_exp_dev = torch.tensor(1.5, device=device, dtype=torch.float32).expand(1, 1)
    _check_dev_against_native_log_softmax(v1_exp_dev, v1_exp_dev.cpu(), torch.tensor([0], dtype=torch.int64), 1.0)
    v1_col_dev = torch.randn((6, 10), device=device, dtype=torch.float32)[:, ::10]
    _check_dev_against_native_log_softmax(v1_col_dev, v1_col_dev.cpu(), torch.zeros((6,), dtype=torch.int64), 1.0)
    n1_exp_dev = torch.randn((100,), device=device, dtype=torch.float32)[10:43].expand(4, 33)[:1]
    _check_dev_against_native_log_softmax(n1_exp_dev, n1_exp_dev.cpu(), torch.tensor([7], dtype=torch.int64), 0.6)


@pytest.mark.npu
def test_logprob_native_temp_boundaries_and_paths():
    tiny_x = torch.tensor([[0.0, -1e-35, -2e-35], [-1e-35, 0.0, -3e-35]], dtype=torch.float32)
    _check_against_native_log_softmax(tiny_x, torch.tensor([1, 0], dtype=torch.int64), 1e-35)
    sub_u = 2.0**-140
    sub_x = torch.tensor([[0.0, -sub_u, -2.0 * sub_u], [-sub_u, 0.0, -3.0 * sub_u]], dtype=torch.float32)
    _check_against_native_log_softmax(sub_x, torch.tensor([1, 0], dtype=torch.int64), sub_u)
    t_lo = math.nextafter(1e-30, 0.0)
    lo_x = torch.tensor([[0.0, -t_lo, -2.0 * t_lo], [-t_lo, 0.0, -2.0 * t_lo]], dtype=torch.float32)
    _check_against_native_log_softmax(lo_x, torch.tensor([1, 0], dtype=torch.int64), 1e-30)
    _check_against_native_log_softmax(lo_x, torch.tensor([1, 0], dtype=torch.int64), t_lo)
    t_hi = math.nextafter(1e30, math.inf)
    hi_x = torch.tensor([[0.0, -1e30, -2e30], [-1e30, 0.0, -2e30]], dtype=torch.float32)
    _check_against_native_log_softmax(hi_x, torch.tensor([1, 0], dtype=torch.int64), 1e30)
    _check_against_native_log_softmax(hi_x, torch.tensor([1, 0], dtype=torch.int64), t_hi)
    huge_x = torch.tensor([[0.0, -1e35, -2e35], [-1e35, 0.0, -2e35]], dtype=torch.float32)
    _check_against_native_log_softmax(huge_x, torch.tensor([1, 0], dtype=torch.int64), 1e35)
    near_max_x = torch.tensor([[0.0, -1.7e38, -3.4e38], [-1.7e38, 0.0, -3.4e38]], dtype=torch.float32)
    _check_against_native_log_softmax(near_max_x, torch.tensor([1, 0], dtype=torch.int64), 3.4e38)
    gen = torch.Generator(device='cpu').manual_seed(77)
    row_x = (torch.randn((4, 4096), generator=gen, dtype=torch.float32) * 1.5).to(torch.bfloat16)
    _check_against_native_log_softmax(row_x, torch.tensor([0, 2049, -100, 4095], dtype=torch.int64), 0.7)
    sv_x = (torch.randn((2, 8192), generator=gen, dtype=torch.float32) * 1.5).to(torch.bfloat16)
    _check_against_native_log_softmax(sv_x, torch.tensor([13, 7000], dtype=torch.int64), 0.7)


@pytest.mark.npu
@pytest.mark.benchmark
@pytest.mark.parametrize(
    ('n', 'v', 'dtype_name', 'temperature', 'return_perplexity'),
    (
        (1, 129280, 'bfloat16', 1.0, False),
        (32, 129280, 'bfloat16', 1.0, False),
        (64, 129280, 'bfloat16', 1.0, False),
        (256, 129280, 'bfloat16', 1.0, True),
        (1024, 129280, 'bfloat16', 1.0, False),
        (1024, 129280, 'bfloat16', 0.6, False),
        (4096, 129280, 'bfloat16', 1.0, False),
        (4096, 129280, 'bfloat16', 1.0, True),
        (4096, 129280, 'float32', 1.0, False),
        (8192, 129280, 'bfloat16', 1.0, False),
    ),
    ids=(
        'n1_v129280_bf16',
        'n32_v129280_bf16',
        'n64_v129280_bf16',
        'n256_v129280_bf16_ppl',
        'n1024_v129280_bf16',
        'n1024_v129280_bf16_t06',
        'n4096_v129280_bf16',
        'n4096_v129280_bf16_ppl',
        'n4096_v129280_fp32',
        'n8192_v129280_bf16',
    ),
)
def test_logprob_compute_benchmark(benchmark_timer, benchmark_record, n, v, dtype_name, temperature, return_perplexity):
    device = torch.device('npu:0')
    dtype = getattr(torch, dtype_name)
    x = torch.randn((n, v), device=device, dtype=dtype)
    y = torch.randint(0, v, (n,), dtype=torch.int64).to(device)
    logprob_compute_forward(x, y, temperature=temperature, return_perplexity=return_perplexity)
    time_us = benchmark_timer(
        lambda: logprob_compute_forward(x, y, temperature=temperature, return_perplexity=return_perplexity)
    )
    total_bytes = n * v * x.element_size() + 8 * n + 4 * n + (4 if return_perplexity else 0)
    benchmark_record(
        kernel='logprob_compute_forward',
        operation='fwd',
        params={
            'n': n,
            'v': v,
            'dtype': dtype_name,
            'temperature': temperature,
            'return_perplexity': return_perplexity,
        },
        time_us=time_us,
        bandwidth_gbs=total_bytes / time_us / 1000.0,
    )
