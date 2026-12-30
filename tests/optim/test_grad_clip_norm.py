# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

from __future__ import annotations

import itertools
import logging
import math
import struct
import sys
import time

import pytest
import torch
from torch._dynamo.source import ConstantSource
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import cann_ops_tilelang
from cann_ops_tilelang import grad_clip_norm, grad_clip_with_norm, grad_norm
from cann_ops_tilelang.config import (
    clear_runtime_caches,
    get_device,
    get_num_vector_cores,
    reset_runtime_config,
    set_num_ai_cores,
)
from tests.optim.grad_clip_norm_ref import (
    calc_rel_l2,
    grad_clip_norm_ref,
    grad_clip_with_norm_ref,
    grad_norm_ref,
)
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level

_DTYPES = {
    'float32': torch.float32,
    'bfloat16': torch.bfloat16,
    'float16': torch.float16,
}
_NORMS = {
    'l2': 2.0,
    'linf': math.inf,
    'l1': 1.0,
}
_BENCH_CASES = [
    {
        'case': 'single_256m_fp32_clip',
        'dtype': 'float32',
        'norm': 'l2',
        'shape': (65536, 1024),
        'max_norm': 1e4,
        'eps': 1e4,
    },
    {
        'case': 'single_256m_fp32_skip',
        'dtype': 'float32',
        'norm': 'l2',
        'shape': (65536, 1024),
        'max_norm': 1e6,
        'eps': 1e-6,
    },
    {
        'case': 'single_256m_bf16_clip',
        'dtype': 'bfloat16',
        'norm': 'l2',
        'shape': (65536, 2048),
        'max_norm': 1e4,
        'eps': 1e4,
    },
    {
        'case': 'single_256m_fp16_clip',
        'dtype': 'float16',
        'norm': 'l2',
        'shape': (65536, 2048),
        'max_norm': 1e4,
        'eps': 1e4,
    },
    {
        'case': 'single_64m_fp32_clip',
        'dtype': 'float32',
        'norm': 'l2',
        'shape': (16384, 1024),
        'max_norm': 5e3,
        'eps': 5e3,
    },
    {
        'case': 'list_16_fp32_clip',
        'dtype': 'float32',
        'norm': 'l2',
        'shape': (16, 4096),
        'max_norm': 500.0,
        'eps': 500.0,
    },
]


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _assert_norm_close(actual: torch.Tensor, ref_fp32: torch.Tensor, norm_type: float, exact: bool = False) -> None:
    a = actual.detach().cpu().reshape(())
    r = ref_fp32.detach().cpu().reshape(())
    r_val = float(r.item())
    a_val = float(a.item())
    if math.isnan(r_val):
        _require(math.isnan(a_val), f'expected NaN, got {a_val}')
        return
    if math.isinf(r_val):
        _require(math.isinf(a_val) and (a_val > 0) == (r_val > 0), f'inf mismatch: {a_val} vs {r_val}')
        return
    if exact or norm_type == math.inf:
        _require(torch.equal(a, r), f'exact mismatch: {a_val} vs {r_val}')
        return
    torch.testing.assert_close(a, r, rtol=1e-5, atol=1e-6)


def _check_single_grad(
    actual_dev: torch.Tensor, ref_cpu: torch.Tensor, dtype: torch.dtype, exact_bitwise: bool
) -> None:
    a_cpu = actual_dev.detach().cpu()
    _require(a_cpu.shape == ref_cpu.shape and a_cpu.dtype == ref_cpu.dtype, 'shape or dtype mismatch')
    if a_cpu.numel() == 0:
        return
    if exact_bitwise:
        nan_a = torch.isnan(a_cpu)
        nan_r = torch.isnan(ref_cpu)
        _require(torch.equal(nan_a, nan_r), 'NaN mask mismatch')
        if bool(nan_r.all().item()):
            return
        valid = ~nan_r
        a_bits = a_cpu[valid].contiguous().reshape(-1).view(torch.uint8)
        r_bits = ref_cpu[valid].contiguous().reshape(-1).view(torch.uint8)
        _require(torch.equal(a_bits, r_bits), 'bitwise mismatch')
        return
    nan_a = torch.isnan(a_cpu)
    nan_r = torch.isnan(ref_cpu)
    _require(torch.equal(nan_a, nan_r), 'NaN mask mismatch')
    if bool(nan_r.all().item()):
        return
    valid = ~nan_r
    av = a_cpu[valid]
    rv = ref_cpu[valid]
    inf_a = torch.isinf(av)
    inf_r = torch.isinf(rv)
    _require(torch.equal(inf_a, inf_r), 'Inf mask mismatch')
    if bool(inf_r.any().item()):
        _require(torch.equal(av[inf_r] > 0, rv[inf_r] > 0), 'Inf sign mismatch')
    if dtype == torch.float32:
        torch.testing.assert_close(av, rv, rtol=1e-5, atol=1e-6)
        if bool(torch.isfinite(rv).all().item()):
            _require(calc_rel_l2(av, rv) <= 1e-5, 'fp32 rel L2 exceeded')
    elif dtype == torch.bfloat16:
        torch.testing.assert_close(av, rv, rtol=8e-3, atol=1e-3)
        if bool(torch.isfinite(rv).all().item()):
            _require(calc_rel_l2(av, rv) <= 1e-3, 'bf16 rel L2 exceeded')
    else:
        torch.testing.assert_close(av, rv, rtol=1e-3, atol=1e-4)
        if bool(torch.isfinite(rv).all().item()):
            _require(calc_rel_l2(av, rv) <= 5e-4, 'fp16 rel L2 exceeded')


def _assert_grads_close(
    actual_list: list[torch.Tensor],
    ref_list: list[torch.Tensor],
    dtype: torch.dtype,
    exact_bitwise: bool = False,
) -> None:
    _require(len(actual_list) == len(ref_list), 'grad list length mismatch')
    for actual_dev, ref_cpu in zip(actual_list, ref_list, strict=True):
        _check_single_grad(actual_dev, ref_cpu, dtype, exact_bitwise)


def _assert_clip_result(
    actual_tn: torch.Tensor,
    actual_grads: list[torch.Tensor],
    orig_cpu_grads: list[torch.Tensor],
    ref,
    max_norm: float,
    norm_type: float,
    eps: float,
    dtype: torch.dtype,
) -> None:
    _assert_norm_close(actual_tn, ref.total_norm_fp32, norm_type)
    _, _, s2_exact = grad_clip_with_norm_ref(orig_cpu_grads, max_norm, actual_tn.detach().cpu(), eps)
    _assert_grads_close(actual_grads, s2_exact, dtype, exact_bitwise=True)
    exact_ref = (not ref.clipped_applied) or norm_type == math.inf
    _assert_grads_close(actual_grads, ref.clipped_grads, dtype, exact_bitwise=exact_ref)


def _shape_params(level: int) -> list[dict]:
    items = [
        {'dtype': 'float32', 'norm': 'l2', 'shape': (64,), 'max_norm': 1.0},
        {'dtype': 'float32', 'norm': 'l2', 'shape': (20480,), 'max_norm': 1.0},
        {'dtype': 'bfloat16', 'norm': 'l2', 'shape': (257,), 'max_norm': 1.0},
        {'dtype': 'float16', 'norm': 'l2', 'shape': (128,), 'max_norm': 1.0},
        {'dtype': 'float32', 'norm': 'linf', 'shape': (130,), 'max_norm': 0.5},
        {'dtype': 'float32', 'norm': 'l1', 'shape': (130,), 'max_norm': 1.0},
        {'dtype': 'float32', 'norm': 'l2', 'shape': (16384 + 16,), 'max_norm': 1.0},
        {'dtype': 'bfloat16', 'norm': 'l2', 'shape': (16,), 'max_norm': 1e6},
    ]
    if level >= 1:
        extra_shapes = ((), (1,), (8,), (63,), (65,), (2, 3, 5, 7), (1, 2, 1, 2, 1, 2, 1, 3), (1024, 130))
        grid = itertools.product(('float32', 'bfloat16', 'float16'), ('l2', 'linf', 'l1'), extra_shapes)
        for dtype_name, norm_name, shape in grid:
            items.append({'dtype': dtype_name, 'norm': norm_name, 'shape': shape, 'max_norm': 0.5})
    if level >= 2:
        for dtype_name in ('float32', 'bfloat16', 'float16'):
            items.append({'dtype': dtype_name, 'norm': 'l2', 'shape': (32768 + 16,), 'max_norm': 1e6})
    return items


def test_ref_manual_examples_and_negative_control() -> None:
    g = torch.tensor([3.0, -4.0], dtype=torch.float32)
    ref_l2 = grad_clip_norm_ref([g], 2.5, 2.0, 0.0)
    _require(float(ref_l2.total_norm_fp32.item()) == 5.0, 'L2 norm mismatch')
    _assert_grads_close([torch.tensor([1.5, -2.0])], ref_l2.clipped_grads, torch.float32, exact_bitwise=True)
    ref_l1 = grad_clip_norm_ref([g], 3.5, 1.0, 0.0)
    _require(float(ref_l1.total_norm_fp32.item()) == 7.0, 'L1 norm mismatch')
    ref_inf = grad_clip_norm_ref([g], 2.0, math.inf, 0.0)
    _require(float(ref_inf.total_norm_fp32.item()) == 4.0, 'Linf norm mismatch')
    bad_nan = torch.tensor([float('nan'), -2.0], dtype=torch.float32)
    with pytest.raises(AssertionError):
        _assert_grads_close([bad_nan], ref_l2.clipped_grads, torch.float32)
    bad_inf = torch.tensor([float('inf'), -2.0], dtype=torch.float32)
    with pytest.raises(AssertionError):
        _assert_grads_close([bad_inf], ref_l2.clipped_grads, torch.float32)
    neg_zero = torch.tensor([-0.0, 1.0], dtype=torch.float32)
    pos_zero = torch.tensor([0.0, 1.0], dtype=torch.float32)
    with pytest.raises(AssertionError):
        _assert_grads_close([pos_zero], [neg_zero], torch.float32, exact_bitwise=True)
    with pytest.raises(AssertionError):
        _assert_norm_close(torch.tensor(float('nan')), torch.tensor(5.0), 2.0)

    bf_one_plus_ulp = torch.tensor([1.0 + 2.0**-7], dtype=torch.bfloat16)
    _, bf_applied, bf_ref = grad_clip_with_norm_ref(
        [bf_one_plus_ulp], 1.0, torch.tensor(1.0 + 2.0**-7, dtype=torch.float32), 0.0
    )
    _require(bf_applied and float(bf_ref[0].item()) == 1.0, 'bf16 1-ULP clip ref mismatch')
    with pytest.raises(AssertionError):
        _assert_grads_close([bf_one_plus_ulp], bf_ref, torch.bfloat16, exact_bitwise=True)
    _assert_grads_close([torch.tensor([1.0], dtype=torch.bfloat16)], bf_ref, torch.bfloat16, exact_bitwise=True)

    fp16_one_plus_ulp = torch.tensor([1.0 + 2.0**-10], dtype=torch.float16)
    _, fp16_applied, fp16_ref = grad_clip_with_norm_ref(
        [fp16_one_plus_ulp], 1.0, torch.tensor(1.0 + 2.0**-10, dtype=torch.float32), 0.0
    )
    _require(fp16_applied and float(fp16_ref[0].item()) == 1.0, 'fp16 1-ULP clip ref mismatch')
    with pytest.raises(AssertionError):
        _assert_grads_close([fp16_one_plus_ulp], fp16_ref, torch.float16, exact_bitwise=True)
    _assert_grads_close([torch.tensor([1.0], dtype=torch.float16)], fp16_ref, torch.float16, exact_bitwise=True)

    fp16_hi = torch.tensor([65504.0], dtype=torch.float16)
    _, _, fp16_hi_ref = grad_clip_with_norm_ref([fp16_hi], 65472.0, torch.tensor(65504.0, dtype=torch.float32), 0.0)
    _require(float(fp16_hi_ref[0].item()) == 65472.0, 'fp16 max-1ULP clip ref mismatch')
    with pytest.raises(AssertionError):
        _assert_grads_close([fp16_hi], fp16_hi_ref, torch.float16, exact_bitwise=True)

    mn_i64 = (1 << 62) + (1 << 38) + 1
    exact_mn = math.ldexp(1.0, 62) + math.ldexp(1.0, 39)
    ref_i64 = grad_clip_norm_ref([torch.tensor([exact_mn], dtype=torch.float32)], mn_i64, 2.0, 0)
    _require(not ref_i64.clipped_applied, 'ref int64 single-step RNTE failed')


def _check_fake_symbolic_and_unbacked_cases() -> None:
    shape_env = ShapeEnv()
    with FakeTensorMode(shape_env=shape_env):
        s0 = shape_env.create_symintnode(shape_env.create_symbol(64, ConstantSource('s0')), hint=64)
        s1 = s0 + 1
        s8 = s0 + 8
        s2 = 2 * s0
        s2_1 = s2 + 1
        buf = torch.empty((2 * s0 + 16,), dtype=torch.float32)
        out_ok = grad_clip_norm([buf[:s0], buf[s0:s2]], 1.0)
        _require(isinstance(out_ok, FakeTensor) and out_ok.shape == (), 'disjoint sym fake clip failed')
        with pytest.raises(ValueError, match='disjoint'):
            grad_clip_norm([buf[:s0], buf[:s0]], 1.0)
        with pytest.raises(ValueError, match='disjoint'):
            grad_clip_norm([buf[:s0], buf[1:s1]], 1.0)
        with pytest.raises(ValueError, match='disjoint'):
            grad_clip_norm([buf[:s8], buf[4:8]], 1.0)
        with pytest.raises(ValueError, match='disjoint'):
            grad_clip_with_norm([buf[:s0]], 1.0, buf[0:1])
        raw = torch.empty((1000,), dtype=torch.uint8)
        f32_s = raw.view(torch.float32)[s0:s1]
        bf16_disj = raw.view(torch.bfloat16)[s0:s1]
        bf16_ovlp = raw.view(torch.bfloat16)[s2:s2_1]
        grad_clip_with_norm([bf16_disj], 1.0, f32_s)
        with pytest.raises(ValueError, match='disjoint'):
            grad_clip_with_norm([bf16_ovlp], 1.0, f32_s)

        u0 = shape_env.create_unbacked_symint()
        u1 = shape_env.create_unbacked_symint()
        ubuf = torch.empty((256,), dtype=torch.float32)
        u0_view = ubuf.as_strided((4,), (1,), u0)
        u1_view = ubuf.as_strided((4,), (1,), u1)
        out_u = grad_clip_norm([u0_view, u1_view], 1.0)
        _require(isinstance(out_u, FakeTensor) and out_u.shape == (), 'unbacked sym fake clip failed')
        with pytest.raises(ValueError, match='disjoint'):
            grad_clip_norm([u0_view, u0_view], 1.0)
        s_zero = shape_env.create_symintnode(shape_env.create_symbol(0, ConstantSource('s_zero')), hint=0)
        out_z = grad_clip_norm([ubuf[:s_zero], ubuf[:s_zero]], 1.0)
        _require(isinstance(out_z, FakeTensor) and out_z.shape == (), 'zero symint false positive')
        u_len = shape_env.create_unbacked_symint()
        out_ul = grad_clip_norm([ubuf[:u_len], ubuf[:4]], 1.0)
        _require(isinstance(out_ul, FakeTensor) and out_ul.shape == (), 'unbacked zero-capable len false positive')
        with pytest.raises(ValueError, match='device'):
            grad_clip_norm(
                [
                    torch.empty((4,), dtype=torch.float32, device='cpu'),
                    torch.empty((4,), dtype=torch.float32, device='meta'),
                ],
                1.0,
            )


def test_fake_tensor_isolation_and_guards(monkeypatch) -> None:
    mod = sys.modules.get('cann_ops_tilelang.optim.grad_clip_norm')
    _require(mod is not None, 'grad_clip_norm module not loaded')

    def fail_impl(*args, **kwargs):
        raise AssertionError('real implementation must not execute under FakeTensorMode')

    monkeypatch.setattr(mod, '_grad_clip_norm_impl', fail_impl)
    monkeypatch.setattr(mod, '_grad_norm_impl', fail_impl)
    monkeypatch.setattr(mod, '_grad_clip_with_norm_impl', fail_impl)
    monkeypatch.setattr(mod, '_grad_clip_prepare_ctrl_impl', fail_impl)
    monkeypatch.setattr(mod, '_grad_clip_apply_ctrl_impl', fail_impl)
    with FakeTensorMode():
        fx1 = torch.empty((64,), dtype=torch.float32)
        fx2 = torch.empty((64,), dtype=torch.float32)
        out_c = grad_clip_norm([fx1, fx2], 1.0)
        out_n = grad_norm([fx1, fx2], math.inf)
        _require(isinstance(out_c, FakeTensor) and out_c.shape == () and out_c.dtype == torch.float32, 'bad fake clip')
        _require(isinstance(out_n, FakeTensor) and out_n.shape == () and out_n.dtype == torch.float32, 'bad fake norm')
        grad_clip_with_norm([fx1, fx2], 1.0, out_n)
        ops_ns = torch.ops.cann_ops_tilelang
        prep_name, apply_name = '_grad_clip_prepare_ctrl', '_grad_clip_apply_ctrl'
        prep_op, apply_op = getattr(ops_ns, prep_name), getattr(ops_ns, apply_name)
        fctrl = prep_op([fx1, fx2], 1.0, out_n, 1e-6)
        _require(isinstance(fctrl, FakeTensor) and fctrl.shape == (8,) and fctrl.dtype == torch.float32, 'bad ctrl')
        apply_op(fx1, fctrl)
        with pytest.raises(TypeError):
            apply_op(fx1, torch.empty((8,), dtype=torch.int32))
        with pytest.raises(ValueError):
            apply_op(fx1, torch.empty((4,), dtype=torch.float32))
        fbase = torch.empty((2000 * 64,), dtype=torch.float32)
        fslices = list(fbase.split(64))
        t0 = time.perf_counter()
        grad_norm(fslices, 2.0)
        _require((time.perf_counter() - t0) * 1000.0 < 2000.0, 'fake disjoint check too slow')
        with pytest.raises(ValueError, match='disjoint'):
            grad_clip_norm([fbase[:64], fbase[32:96]], 1.0)
        with pytest.raises(ValueError, match='disjoint'):
            grad_clip_with_norm([fbase[:64]], 1.0, fbase[:1])
        with pytest.raises(TypeError):
            grad_clip_norm([fx1], True)
        with pytest.raises(ValueError):
            grad_clip_norm([fx1], -1.0)
        with pytest.raises(ValueError):
            grad_norm([fx1], 3.0)
    _check_fake_symbolic_and_unbacked_cases()


def test_public_exports_match_custom_ops() -> None:
    _require(cann_ops_tilelang.grad_clip_norm is grad_clip_norm, 'root export mismatch')
    _require(cann_ops_tilelang.grad_norm is grad_norm, 'root export mismatch')
    _require(cann_ops_tilelang.grad_clip_with_norm is grad_clip_with_norm, 'root export mismatch')
    _require(hasattr(grad_norm, 'register_fake'), 'grad_norm must be CustomOpDef')
    for op_name in (
        'grad_clip_norm',
        '_grad_clip_norm_single',
        'grad_norm',
        'grad_clip_with_norm',
        '_grad_clip_with_norm_single',
        '_grad_clip_prepare_ctrl',
        '_grad_clip_apply_ctrl',
    ):
        _require(hasattr(torch.ops.cann_ops_tilelang, op_name), f'missing custom op {op_name}')


@pytest.mark.npu
def test_exact_pythagorean_and_bitwise_skip() -> None:
    device = get_device()
    for p, max_n, exp_norm in ((2.0, 2.5, 5.0), (1.0, 3.5, 7.0), (math.inf, 2.0, 4.0)):
        g_cpu = torch.tensor([3.0, -4.0], dtype=torch.float32)
        ref = grad_clip_norm_ref([g_cpu], max_n, p, 0.0)
        g_npu = g_cpu.to(device)
        tn = grad_clip_norm([g_npu], max_n, p, 0.0)
        _require(tn.dtype == torch.float32 and tn.shape == (), 'norm shape/dtype mismatch')
        _assert_norm_close(tn, ref.total_norm_fp32, p, exact=True)
        _assert_grads_close([g_npu], ref.clipped_grads, torch.float32, exact_bitwise=True)
        _require(float(tn.cpu().item()) == exp_norm, 'unexpected exact norm')
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        for length in (17, 1024 + 13):
            g_cpu = torch.zeros((length,), dtype=dtype)
            g_cpu[0] = -0.0
            g_cpu[1] = 1.0
            g_cpu[-1] = -0.0
            ref = grad_clip_norm_ref([g_cpu], 100.0, 2.0, 1e-6)
            g_npu = g_cpu.to(device)
            tn = grad_clip_norm([g_npu], 100.0, 2.0, 1e-6)
            _assert_norm_close(tn, ref.total_norm_fp32, 2.0)
            _assert_grads_close([g_npu], ref.clipped_grads, dtype, exact_bitwise=True)


@pytest.mark.npu
@pytest.mark.parametrize('params', _shape_params(get_test_level()), ids=make_param_id)
def test_grad_clip_norm_shapes_and_dtypes(params: dict) -> None:
    device = get_device()
    dtype = _DTYPES.get(params.get('dtype'))
    norm_type = _NORMS.get(params.get('norm'))
    shape = params.get('shape')
    max_norm = params.get('max_norm')
    gen = torch.Generator(device='cpu').manual_seed(20261225)
    g_cpu = torch.randn(shape, generator=gen, dtype=torch.float32).to(dtype)
    ref = grad_clip_norm_ref([g_cpu], max_norm, norm_type, 1e-6)
    g_npu = g_cpu.to(device)
    tn = grad_clip_norm([g_npu], max_norm, norm_type, 1e-6)
    _assert_clip_result(tn, [g_npu], [g_cpu], ref, max_norm, norm_type, 1e-6, dtype)


@pytest.mark.npu
@pytest.mark.parametrize('dtype', (torch.float32, torch.bfloat16, torch.float16))
def test_unaligned_slices_and_canary_guards(dtype: torch.dtype) -> None:
    device = get_device()
    gen = torch.Generator(device='cpu').manual_seed(1337)
    base_cpu = torch.randn((4096,), generator=gen, dtype=torch.float32).to(dtype)
    for off, ln in ((1, 1000), (3, 70), (5, 19)):
        end = off + ln
        work = base_cpu.to(device)
        left_guard = work[:off].cpu().clone()
        right_guard = work[end:].cpu().clone()
        sl_npu = work[off:end]
        ref = grad_clip_norm_ref([base_cpu[off:end]], 1.0, 2.0, 1e-6)
        tn = grad_clip_norm([sl_npu], 1.0, 2.0, 1e-6)
        _assert_clip_result(tn, [sl_npu], [base_cpu[off:end]], ref, 1.0, 2.0, 1e-6, dtype)
        _require(torch.equal(work[:off].cpu(), left_guard), 'left guard corrupted')
        _require(torch.equal(work[end:].cpu(), right_guard), 'right guard corrupted')


def _build_same_sector_pool(
    device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
    total_len = 3 + 32 * 4 + 64
    pool = torch.full((total_len,), float('nan'), dtype=dtype, device=device)
    guard_mask = torch.ones((total_len,), dtype=torch.bool)
    slices: list[torch.Tensor] = []
    for idx in range(32):
        lo = 3 + idx * 4
        hi = lo + 3
        pool[lo:hi] = float((idx % 7) + 1)
        guard_mask[lo:hi] = False
        slices.append(pool[lo:hi])
    return pool, slices, guard_mask


def _check_unaligned_single_kernel_convergence(device: torch.device, launches: list[bool], caplog) -> None:
    for dtype in (torch.float32, torch.bfloat16, torch.float16):
        pool, slices, guard_mask = _build_same_sector_pool(device, dtype)
        cpu_slices = [s.cpu().clone() for s in slices]
        launches.clear()
        caplog.clear()
        tn = grad_clip_norm(slices, 1.0, 2.0, 0.0)
        _require(launches == [True], f'32 uncoalesced same-sector slices must launch 1 list kernel, got {launches}')
        _require(not caplog.record_tuples, f'single-kernel list must not warn: {caplog.record_tuples}')
        ref = grad_clip_norm_ref(cpu_slices, 1.0, 2.0, 0.0)
        _assert_clip_result(tn, slices, cpu_slices, ref, 1.0, 2.0, 0.0, dtype)
        _require(bool(torch.isnan(pool.cpu()[guard_mask]).all()), 'same-sector gap/border canary hit')

        s2_pool, s2_slices, s2_guard = _build_same_sector_pool(device, dtype)
        s2_cpu = [s.cpu().clone() for s in s2_slices]
        tn_in = torch.tensor(20.0, dtype=torch.float32, device=device)
        _, _, s2_ref = grad_clip_with_norm_ref(s2_cpu, 1.0, tn_in.cpu(), 0.0)
        launches.clear()
        caplog.clear()
        grad_clip_with_norm(s2_slices, 1.0, tn_in, 0.0)
        _require(launches == [True], f'32 uncoalesced cwn slices must launch 1 list kernel, got {launches}')
        _require(not caplog.record_tuples, f'single-kernel cwn must not warn: {caplog.record_tuples}')
        _assert_grads_close(s2_slices, s2_ref, dtype, exact_bitwise=True)
        _require(bool(torch.isnan(s2_pool.cpu()[s2_guard]).all()), 'same-sector cwn gap/border canary hit')


def _collect_warnings(caplog, logger_name: str) -> list[str]:
    return [msg for name, lvl, msg in caplog.record_tuples if name == logger_name and lvl == logging.WARNING]


def _check_multi_kernel_warnings(device: torch.device, launches: list[bool], caplog, logger_name: str) -> None:
    bucket = torch.ones((130 * 16,), dtype=torch.float32, device=device)
    coal = list(bucket.split(16))
    launches.clear()
    caplog.clear()
    grad_clip_norm(coal, 1.0, 2.0, 1e-6)
    _require(launches == [False] and not caplog.record_tuples, 'coalesced 130 slices must launch 1 single kernel')

    disc_128 = [torch.ones((16,), dtype=torch.float32, device=device) for _ in range(128)]
    launches.clear()
    caplog.clear()
    grad_clip_norm(disc_128, 1.0, 2.0, 1e-6)
    _require(launches == [True] and not caplog.record_tuples, '128 discrete tensors must launch 1 list kernel silently')

    disc_129 = [torch.ones((16,), dtype=torch.float32, device=device) for _ in range(129)]
    empty_g = torch.empty((0,), dtype=torch.float32, device=device)
    inp_129 = [*disc_129, empty_g, empty_g]
    caplog.clear()
    launches.clear()
    grad_clip_norm(inp_129, 1.0, 2.0, 1e-6)
    grad_clip_norm(inp_129, 1.0, 2.0, 1e-6)
    _require(len(launches) == 10, f'2 calls of 129-tensor grad_clip_norm must launch 10 kernels, got {len(launches)}')
    warns = _collect_warnings(caplog, logger_name)
    _require(len(warns) == 2, f'expected stateless warning on every multi-kernel call, got {len(warns)}')
    for msg in warns:
        _require(
            'grad_clip_norm:' in msg
            and '129 non-empty uncoalesced gradient slices' in msg
            and 'launching 5 kernels' in msg,
            msg,
        )
        _require('single kernel launch' in msg, f'missing tuning hint: {msg}')

    for api_tag, exp_launches, call_fn in (
        ('grad_norm:', 3, lambda: grad_norm(inp_129, 2.0)),
        (
            'grad_clip_with_norm:',
            2,
            lambda: grad_clip_with_norm(inp_129, 1.0, torch.tensor(10.0, dtype=torch.float32, device=device), 1e-6),
        ),
    ):
        caplog.clear()
        launches.clear()
        call_fn()
        _require(len(launches) == exp_launches, f'{api_tag} expected {exp_launches} kernels, got {len(launches)}')
        got_w = _collect_warnings(caplog, logger_name)
        _require(
            len(got_w) == 1 and api_tag in got_w[0] and f'launching {exp_launches} kernels' in got_w[0], str(got_w)
        )


@pytest.mark.npu
def test_single_kernel_convergence_and_multi_kernel_warning(monkeypatch, caplog) -> None:
    device = get_device()
    mod = sys.modules.get('cann_ops_tilelang.optim.grad_clip_norm')
    _require(mod is not None, 'grad_clip_norm module not loaded')
    logger_name = 'cann_ops_tilelang.optim.grad_clip_norm'
    caplog.set_level(logging.WARNING, logger=logger_name)
    launches: list[bool] = []
    launch_attr = '_launch_kernel'
    orig_launch = getattr(mod, launch_attr)

    def rec_launch(kernel, *args):
        is_list_kernel = len(args) >= 12
        launches.append(is_list_kernel)
        orig_launch(kernel, *args)

    with monkeypatch.context() as patch:
        patch.setattr(mod, launch_attr, rec_launch)
        _check_unaligned_single_kernel_convergence(device, launches, caplog)
        _check_multi_kernel_warnings(device, launches, caplog, logger_name)


@pytest.mark.npu
def test_multitensor_coalesced_heterogeneous_empty_and_cacheline() -> None:
    device = get_device()
    gen = torch.Generator(device='cpu').manual_seed(777)
    flat = torch.randn((16 * 512,), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    slices_cpu = [chunk.reshape(16, 32) for chunk in flat.split(512)]
    ref = grad_clip_norm_ref(slices_cpu, 1.0, 2.0, 1e-6)
    flat_npu = flat.to(device)
    slices_npu = [chunk.reshape(16, 32) for chunk in flat_npu.split(512)]
    tn = grad_clip_norm(slices_npu, 1.0, 2.0, 1e-6)
    _assert_clip_result(tn, slices_npu, slices_cpu, ref, 1.0, 2.0, 1e-6, torch.bfloat16)

    mixed_cpu = [
        torch.randn((256,), generator=gen, dtype=torch.float32),
        torch.randn((16,), generator=gen, dtype=torch.float32),
        torch.randn((13,), generator=gen, dtype=torch.float32),
        torch.empty((0, 4), dtype=torch.float32),
        torch.randn((31,), generator=gen, dtype=torch.float32),
    ]
    ref_m = grad_clip_norm_ref(mixed_cpu, 1.0, 2.0, 1e-6)
    mixed_npu = [t.to(device) for t in mixed_cpu]
    tn_m = grad_clip_norm(mixed_npu, 1.0, 2.0, 1e-6)
    _assert_clip_result(tn_m, mixed_npu, mixed_cpu, ref_m, 1.0, 2.0, 1e-6, torch.float32)

    b64 = torch.arange(1, 17, dtype=torch.float32, device=device)
    tn_b64 = grad_clip_norm([b64[8:16], b64[0:8]], 1.0, 2.0, 0.0)
    b64_cpu = torch.arange(1, 17, dtype=torch.float32)
    ref_b64 = grad_clip_norm_ref([b64_cpu], 1.0, 2.0, 0.0)
    _assert_clip_result(tn_b64, [b64], [b64_cpu], ref_b64, 1.0, 2.0, 0.0, torch.float32)

    for p in (2.0, math.inf, 1.0):
        empty_list = [
            torch.empty((0,), dtype=torch.float32, device=device),
            torch.empty((3, 0, 5), dtype=torch.float32, device=device),
        ]
        _require(float(grad_clip_norm(empty_list, 1.0, p, 1e-6).cpu().item()) == 0.0, 'empty clip norm nonzero')
        _require(float(grad_norm(empty_list, p).cpu().item()) == 0.0, 'empty grad_norm nonzero')


@pytest.mark.npu
def test_multitensor_large_buckets_and_over256() -> None:
    if get_test_level() < 1:
        pytest.skip('large list bucket tests run at test level >= 1')
    device = get_device()
    gen = torch.Generator(device='cpu').manual_seed(888)
    for n_tensors, dtype in ((64, torch.float32), (128, torch.bfloat16), (256, torch.float32)):
        gl_cpu = [
            torch.randn((16 if i % 16 == 0 else 256 + (i % 7) * 64,), generator=gen, dtype=torch.float32).to(dtype)
            for i in range(n_tensors)
        ]
        ref_l = grad_clip_norm_ref(gl_cpu, 1.0, 2.0, 1e-6)
        gl_npu = [g.to(device) for g in gl_cpu]
        tn_l = grad_clip_norm(gl_npu, 1.0, 2.0, 1e-6)
        _assert_clip_result(tn_l, gl_npu, gl_cpu, ref_l, 1.0, 2.0, 1e-6, dtype)
    grads_300 = [
        torch.empty((0, 4), dtype=torch.float16)
        if i % 50 == 0
        else torch.randn((13 + (i * 17) % 300,), generator=gen, dtype=torch.float32).to(torch.float16)
        for i in range(300)
    ]
    ref300 = grad_clip_norm_ref(grads_300, 1.0, 2.0, 1e-6)
    npu300 = [g.to(device) for g in grads_300]
    tn300 = grad_clip_norm(npu300, 1.0, 2.0, 1e-6)
    _assert_clip_result(tn300, npu300, grads_300, ref300, 1.0, 2.0, 1e-6, torch.float16)


@pytest.mark.npu
@pytest.mark.parametrize('dtype', (torch.float32, torch.bfloat16, torch.float16))
def test_two_stage_equivalence(dtype: torch.dtype) -> None:
    device = get_device()
    gen = torch.Generator(device='cpu').manual_seed(999)
    grads_cpu = [
        torch.randn((257,), generator=gen, dtype=torch.float32).to(dtype),
        torch.randn((64, 128), generator=gen, dtype=torch.float32).to(dtype),
        torch.randn((17,), generator=gen, dtype=torch.float32).to(dtype),
    ]
    for p in (2.0, math.inf, 1.0):
        g1 = [g.to(device) for g in grads_cpu]
        tn1 = grad_clip_norm(g1, 1.0, p, 1e-6)
        g2 = [g.to(device) for g in grads_cpu]
        tn2 = grad_norm(g2, p)
        _assert_grads_close(g2, grads_cpu, dtype, exact_bitwise=True)
        grad_clip_with_norm(g2, 1.0, tn2, 1e-6)
        _require(torch.equal(tn1.cpu(), tn2.cpu()), 'two-stage norm mismatch')
        for t1, t2 in zip(g1, g2, strict=True):
            _require(torch.equal(t1.cpu(), t2.cpu()), 'two-stage grad mismatch')
        g3 = [g.to(device) for g in grads_cpu]
        grad_clip_with_norm(g3, 1.0, tn2.view(1), 1e-6)
        for t1, t3 in zip(g1, g3, strict=True):
            _require(torch.equal(t1.cpu(), t3.cpu()), 'shape-(1,) total_norm grad mismatch')
    ref_n64, ref_n32 = grad_norm_ref(grads_cpu, 2.0)
    _require(math.isfinite(ref_n64), 'ref norm must be finite')
    _, _, ref_s2 = grad_clip_with_norm_ref(grads_cpu, 1.0, ref_n32, 1e-6)
    g4 = [g.to(device) for g in grads_cpu]
    grad_clip_with_norm(g4, 1.0, ref_n32.to(device), 1e-6)
    _assert_grads_close(g4, ref_s2, dtype, exact_bitwise=True)


@pytest.mark.npu
def test_numerical_overflow_underflow_and_cross_core_merge() -> None:
    device = get_device()
    g16 = torch.full((1024, 1024), 10000.0, dtype=torch.float16)
    g16_f64 = g16.to(torch.float64)
    p_ref = torch.nn.Parameter(g16_f64.clone())
    p_ref.grad = g16_f64.clone()
    pt_norm = float(torch.nn.utils.clip_grad_norm_([p_ref], max_norm=100.0, norm_type=2.0).item())
    _require(math.isfinite(pt_norm) and pt_norm > 0.0, f'expected finite fp64 PyTorch ref norm, got {pt_norm}')
    d16 = g16.to(device)
    tn16 = grad_clip_norm([d16], 100.0, 2.0, 1e-6)
    tn16_val = float(tn16.cpu().item())
    _require(math.isfinite(tn16_val), f'fp16 spike norm must be finite, got {tn16_val}')
    _require(abs(tn16_val - pt_norm) <= pt_norm * 1e-5, f'fp16 spike vs PyTorch mismatch: {tn16_val} vs {pt_norm}')
    ref16 = grad_clip_norm_ref([g16], 100.0, 2.0, 1e-6)
    _assert_clip_result(tn16, [d16], [g16], ref16, 100.0, 2.0, 1e-6, torch.float16)

    for length in (2, 1024):
        g_big = torch.zeros((length,), dtype=torch.float32)
        g_big[0] = 2.0e19
        ref_big = grad_clip_norm_ref([g_big], 1.0, 2.0, 0.0)
        d_big = g_big.to(device)
        _assert_norm_close(grad_clip_norm([d_big], 1.0, 2.0, 0.0), ref_big.total_norm_fp32, 2.0)
        _assert_grads_close([d_big], ref_big.clipped_grads, torch.float32)

        g_tiny = torch.zeros((length,), dtype=torch.float32)
        g_tiny[0] = 1.0e-25
        g_tiny[1] = 1.0e-25
        ref_tiny = grad_clip_norm_ref([g_tiny], 1.0e-26, 2.0, 0.0)
        d_tiny = g_tiny.to(device)
        _assert_norm_close(grad_clip_norm([d_tiny], 1.0e-26, 2.0, 0.0), ref_tiny.total_norm_fp32, 2.0)
        _assert_grads_close([d_tiny], ref_tiny.clipped_grads, torch.float32)

    hi_l2_plus = struct.unpack('=f', struct.pack('=I', 0x55800001))[0]
    lo_l2_minus = struct.unpack('=f', struct.pack('=I', 0x307FFFFF))[0]
    hi_l1_plus = struct.unpack('=f', struct.pack('=I', 0x6C800001))[0]
    pairs = [
        (2.0, [torch.full((8192,), 2.0**44), torch.tensor([hi_l2_plus] + [0.0] * 7)]),
        (2.0, [torch.tensor([2.0**-30] + [0.0] * 7), torch.full((8192,), lo_l2_minus)]),
        (1.0, [torch.full((8192,), 2.0**90), torch.tensor([hi_l1_plus] + [0.0] * 7)]),
    ]
    for nm, pair in pairs:
        for ordered in (pair, list(reversed(pair))):
            ref_c = grad_clip_norm_ref(ordered, 1.0, nm, 0.0)
            d_c = [t.to(device) for t in ordered]
            _assert_norm_close(grad_clip_norm(d_c, 1.0, nm, 0.0), ref_c.total_norm_fp32, nm)
            _assert_grads_close(d_c, ref_c.clipped_grads, torch.float32)


@pytest.mark.npu
def test_single_tensor_accumulation_overflow_and_order_invariance() -> None:
    device = get_device()
    flt_max = struct.unpack('=f', struct.pack('=I', 0x7F7FFFFF))[0]

    g_l1 = torch.full((65536,), 2.0**100, dtype=torch.float32, device=device)
    g_l1[:256] = flt_max / 256.0
    tn_l1 = grad_clip_norm([g_l1], flt_max, 1.0, 0.0)
    _require(math.isinf(float(tn_l1.cpu().item())), 'single-tensor L1 accumulation missed overflow')
    _require(bool((g_l1.cpu() == 0.0).all().item()), 'single-tensor L1 overflow failed to zero grads')

    g_l2 = torch.full((65536,), 2.0**113, dtype=torch.float32, device=device)
    g_l2[0] = flt_max
    tn_l2 = grad_clip_norm([g_l2], flt_max, 2.0, 0.0)
    _require(math.isinf(float(tn_l2.cpu().item())), 'single-tensor L2 accumulation missed overflow')
    _require(bool((g_l2.cpu() == 0.0).all().item()), 'single-tensor L2 overflow failed to zero grads')

    tail_buf = torch.full((24,), 2.0**103, dtype=torch.float32, device=device)
    tail_buf[1] = flt_max
    tn_tail = grad_clip_norm([tail_buf[1:16]], flt_max, 1.0, 0.0)
    _require(math.isinf(float(tn_tail.cpu().item())), 'tail slice L1 accumulation missed overflow')
    _require(bool((tail_buf[1:16].cpu() == 0.0).all().item()), 'tail slice L1 overflow failed to zero grads')

    big_t = torch.tensor([flt_max] + [0.0] * 63, dtype=torch.float32)
    smalls = [torch.full((64,), 2.0**100, dtype=torch.float32) for _ in range(80)]
    for ordered in ([big_t, *smalls], [*smalls, big_t]):
        devs = [t.to(device) for t in ordered]
        tn_m = grad_clip_norm(devs, flt_max, 1.0, 0.0)
        _require(math.isinf(float(tn_m.cpu().item())), 'multi-tensor order-dependent overflow missed +inf')
        for t in devs:
            _require(bool((t.cpu() == 0.0).all().item()), 'multi-tensor overflow failed to zero grads')

    big_f = torch.tensor([2.0**60] + [0.0] * 63, dtype=torch.float32)
    small_f = [torch.full((64,), 2.0**32, dtype=torch.float32) for _ in range(70)]
    for p in (1.0, 2.0):
        tn_a = grad_norm([t.to(device) for t in [big_f, *small_f]], p)
        tn_b = grad_norm([t.to(device) for t in [*small_f, big_f]], p)
        ref_n = grad_norm_ref([big_f, *small_f], p)[1]
        _require(torch.equal(tn_a.cpu(), tn_b.cpu()), f'multi-tensor p={p} norm depends on order')
        _assert_norm_close(tn_a, ref_n, p)
    _check_long_reduction_no_stagnation(device)


def _check_long_reduction_no_stagnation(device: torch.device) -> None:
    k_long = 65536
    for p, small_val in ((1.0, 2.0**-24), (2.0, 2.0**-12)):
        g_long = torch.full((k_long,), small_val, dtype=torch.float32)
        g_long[:256] = 1.0
        ref_long = grad_norm_ref([g_long], p)[1]
        for off in (0, 1):
            stop = off + k_long
            pool = torch.zeros((k_long + 8,), dtype=torch.float32, device=device)
            pool[off:stop] = g_long.to(device)
            _assert_norm_close(grad_norm([pool[off:stop]], p), ref_long, p)

    g_tiny_long = torch.full((16384,), 2.0**-24, dtype=torch.float32)
    g_tiny_long[:256] = 1.0
    _assert_norm_close(grad_norm([g_tiny_long.to(device)], 1.0), grad_norm_ref([g_tiny_long], 1.0)[1], 1.0)

    list_long = [torch.cat([torch.ones((4,), dtype=torch.float32), torch.full((1020,), 2.0**-24)]) for _ in range(64)]
    _assert_norm_close(grad_norm([t.to(device) for t in list_long], 1.0), grad_norm_ref(list_long, 1.0)[1], 1.0)


@pytest.mark.npu
def test_overflow_boundary_exact_twosquare_and_lossless_merge() -> None:
    device = get_device()

    def u32(bits: int) -> float:
        return struct.unpack('=f', struct.pack('=I', bits))[0]

    flt_max = u32(0x7F7FFFFF)

    for length in (2, 64):
        g1a = torch.zeros((length,), dtype=torch.float32, device=device)
        g1a[0] = flt_max
        g1a[1] = math.ldexp(1.0, 116)
        tn1a = grad_clip_norm([g1a], flt_max, 2.0, 0.0)
        _require(math.isinf(float(tn1a.cpu().item())), f'L2 len={length} missed exact TwoSquare overflow')
        _require(bool((g1a.cpu() == 0.0).all().item()), f'L2 len={length} overflow did not zero grads')

        g1b = torch.zeros((length,), dtype=torch.float32, device=device)
        g1b[0] = u32(0x7F7FF4AF)
        g1b[1] = u32(0x7C983786)
        snap1b = g1b.cpu().clone()
        tn1b = grad_clip_norm([g1b], flt_max, 2.0, 0.0)
        _require(float(tn1b.cpu().item()) == flt_max, f'L2 len={length} false overflow: {tn1b.cpu().item()}')
        _assert_grads_close([g1b], [snap1b], torch.float32, exact_bitwise=True)

    v2a = [flt_max, u32(0x72FFFFFF), u32(0x66C00000)]
    for length in (3, 64):
        g2a = torch.zeros((length,), dtype=torch.float32, device=device)
        for i, val in enumerate(v2a):
            g2a[i] = val
        snap2a = g2a.cpu().clone()
        tn2a = grad_clip_norm([g2a], flt_max, 1.0, 0.0)
        _require(float(tn2a.cpu().item()) == flt_max, f'L1 len={length} false overflow: {tn2a.cpu().item()}')
        _assert_grads_close([g2a], [snap2a], torch.float32, exact_bitwise=True)

    g2b = torch.zeros((64,), dtype=torch.float32, device=device)
    g2b[0] = u32(0x7F000000)
    g2b[1] = u32(0x73000000)
    g2b[2] = u32(0x5D800000)
    tn2b = grad_norm([g2b], 1.0)
    _require(struct.unpack('=I', struct.pack('=f', float(tn2b.cpu().item())))[0] == 0x7F000001, 'L1 sticky tie lost')

    t_big = torch.zeros((64,), dtype=torch.float32, device=device)
    t_big[0] = flt_max
    t_tail_buf = torch.zeros((8,), dtype=torch.float32, device=device)
    for idx, val in enumerate((u32(0x72FFFFFF), u32(0x66FFFFFF), u32(0x5AFFFFFF), math.ldexp(1.0, 30))):
        t_tail_buf[1 + idx] = val
    tn3 = grad_clip_norm([t_big, t_tail_buf[1:5]], flt_max, 1.0, 0.0)
    _require(float(tn3.cpu().item()) == flt_max, f'tail negative residual false overflow: {tn3.cpu().item()}')

    g_min = torch.tensor([math.ldexp(1.0, -149), 0.0], dtype=torch.float32, device=device)
    for p in (1.0, 2.0):
        tn_m = float(grad_norm([g_min], p).cpu().item())
        _require(tn_m == math.ldexp(1.0, -149), f'min subnormal p={p} mismatch: {tn_m}')


@pytest.mark.npu
def test_int64_scalar_single_rounding_no_double_round() -> None:
    device = get_device()
    mn_i64 = (1 << 62) + (1 << 38) + 1
    exact_mn = math.ldexp(1.0, 62) + math.ldexp(1.0, 39)
    g1_cpu = torch.tensor([exact_mn, -0.0], dtype=torch.float32)
    g1 = g1_cpu.to(device)
    tn1 = grad_clip_norm([g1], mn_i64, 2.0, 0)
    _assert_norm_close(tn1, torch.tensor(exact_mn, dtype=torch.float32), 2.0, exact=True)
    _assert_grads_close([g1], [g1_cpu], torch.float32, exact_bitwise=True)

    eps_i64 = (1 << 62) + (1 << 39) + (1 << 38) - 1
    g2_cpu = torch.tensor([1.5, -0.0], dtype=torch.float32)
    g2 = g2_cpu.to(device)
    grad_clip_with_norm([g2], (1 << 62) + (1 << 39), torch.tensor(0.0, dtype=torch.float32, device=device), eps_i64)
    _assert_grads_close([g2], [g2_cpu], torch.float32, exact_bitwise=True)

    g3_cpu = torch.tensor([0.0, 1.0], dtype=torch.float32)
    g3 = g3_cpu.to(device)
    grad_clip_norm([g3], (1 << 62) + (1 << 39), 2.0, eps_i64)
    _assert_grads_close([g3], [g3_cpu], torch.float32, exact_bitwise=True)

    g4_cpu = torch.tensor([float(1 << 63), -0.0], dtype=torch.float32)
    g4 = g4_cpu.to(device)
    grad_clip_norm([g4], (1 << 63) - 1, 2.0, 0)
    _assert_grads_close([g4], [g4_cpu], torch.float32, exact_bitwise=True)

    for tie_i, expect_skip in (((1 << 24) + 1, False), ((1 << 24) + 3, True)):
        g_tie = torch.tensor([float((1 << 24) + 2), 0.0], dtype=torch.float32, device=device)
        snap = g_tie.cpu().clone()
        grad_clip_norm([g_tie], tie_i, 2.0, 0)
        _require(torch.equal(g_tie.cpu(), snap) == expect_skip, f'ties-to-even mismatch for {tie_i}')


@pytest.mark.npu
def test_numerical_subnormals_ftz_nan_inf_and_denom_overflow() -> None:
    device = get_device()
    sub = math.ldexp(1.0, -130)
    for length in (3, 128, 20480):
        for p in (2.0, 1.0):
            g_sub = torch.zeros((length,), dtype=torch.float32)
            g_sub[0] = sub
            g_sub[1] = sub
            ref_s = grad_clip_norm_ref([g_sub], 1.0, p, 0.0)
            tn_s = grad_norm([g_sub.to(device)], p)
            _require(float(tn_s.cpu().item()) > 0.0, 'subnormal norm flushed to zero')
            torch.testing.assert_close(tn_s.cpu(), ref_s.total_norm_fp32, rtol=1e-5, atol=0.0)

    for mn_bits, tn_val, g_exp, exp_bits in (
        (0x00C00001, 8388609.0, 100, 0x27000000),
        (0x00FFFFFE, struct.unpack('=f', struct.pack('=I', 0x3FFFFFFF))[0], 126, 0x3F7FFFFE),
    ):
        mn_exact = struct.unpack('=f', struct.pack('=I', mn_bits))[0]
        exp_val = struct.unpack('=f', struct.pack('=I', exp_bits))[0]
        g_sr = torch.full((64,), math.ldexp(1.0, g_exp), dtype=torch.float32, device=device)
        grad_clip_with_norm([g_sr], mn_exact, torch.tensor(tn_val, dtype=torch.float32, device=device), 0.0)
        _require(float(g_sr[0].cpu().item()) == exp_val, 'subnormal single-rounding mismatch')

    g_ovf = torch.tensor([3.0e38, 3.0e38] + [0.0] * 62, dtype=torch.float32)
    ref_ovf = grad_clip_norm_ref([g_ovf], 1.0e38, 2.0, 0.0)
    d_ovf = g_ovf.to(device)
    tn_ovf = grad_clip_norm([d_ovf], 1.0e38, 2.0, 0.0)
    _require(math.isinf(float(tn_ovf.cpu().item())) and float(tn_ovf.cpu().item()) > 0, 'expected +inf norm')
    _assert_grads_close([d_ovf], ref_ovf.clipped_grads, torch.float32)

    g_flt = torch.zeros((128,), dtype=torch.float32)
    g_flt[0] = 3.0e38
    ref_flt = grad_clip_norm_ref([g_flt], 1.5e38, 2.0, 1.0e38)
    d_flt = g_flt.to(device)
    _assert_norm_close(grad_clip_norm([d_flt], 1.5e38, 2.0, 1.0e38), ref_flt.total_norm_fp32, 2.0)
    _assert_grads_close([d_flt], ref_flt.clipped_grads, torch.float32)

    for p in (2.0, math.inf, 1.0):
        g_nan = torch.tensor([1.0, float('inf'), float('nan')] + [2.0] * 125, dtype=torch.float32).to(device)
        tn_nan = grad_clip_norm([g_nan], 1.0, p, 1e-6)
        _require(math.isnan(float(tn_nan.cpu().item())), 'NaN must dominate Inf')
        _require(bool(torch.isnan(g_nan.cpu()).all().item()), 'NaN norm must propagate to grads')
        g_inf_cpu = torch.tensor([1.0, float('inf'), -float('inf')] + [2.0] * 125, dtype=torch.float32)
        ref_inf = grad_clip_norm_ref([g_inf_cpu], 1.0, p, 1e-6)
        g_inf = g_inf_cpu.to(device)
        tn_inf = grad_clip_norm([g_inf], 1.0, p, 1e-6)
        _require(math.isinf(float(tn_inf.cpu().item())) and float(tn_inf.cpu().item()) > 0, 'expected +inf')
        _assert_grads_close([g_inf], ref_inf.clipped_grads, torch.float32)

    g_z = torch.tensor([-0.0, 0.0] * 64, dtype=torch.float32)
    ref_z = grad_clip_norm_ref([g_z], 0.0, 2.0, 0.0)
    d_z = g_z.to(device)
    _require(float(grad_clip_norm([d_z], 0.0, 2.0, 0.0).cpu().item()) == 0.0, 'zero norm expected')
    _assert_grads_close([d_z], ref_z.clipped_grads, torch.float32, exact_bitwise=True)


@pytest.mark.npu
def test_determinism_streams_and_print_kernel_source(monkeypatch, caplog) -> None:
    device = get_device()
    gen = torch.Generator(device='cpu').manual_seed(42)
    base_cpu = torch.randn((4096, 128), generator=gen, dtype=torch.float32).to(torch.bfloat16)
    g0 = base_cpu.to(device)
    ref_tn = grad_clip_norm([g0], 1.0, 2.0, 1e-6).cpu()
    ref_g = g0.cpu()
    for _ in range(5):
        gi = base_cpu.to(device)
        tni = grad_clip_norm([gi], 1.0, 2.0, 1e-6).cpu()
        _require(torch.equal(tni, ref_tn) and torch.equal(gi.cpu(), ref_g), 'nondeterministic output')
    s1 = torch.npu.Stream()
    s2 = torch.npu.Stream()
    d1 = base_cpu.to(device)
    d2 = base_cpu.to(device)
    with torch.npu.stream(s1):
        o1 = grad_clip_norm([d1], 1.0, 2.0, 1e-6)
    with torch.npu.stream(s2):
        o2 = grad_clip_norm([d2], 1.0, 2.0, 1e-6)
    s1.synchronize()
    s2.synchronize()
    _require(torch.equal(o1.cpu(), ref_tn) and torch.equal(o2.cpu(), ref_tn), 'stream isolation failed')
    _require(torch.equal(d1.cpu(), ref_g) and torch.equal(d2.cpu(), ref_g), 'stream grad mismatch')

    logger_name = 'cann_ops_tilelang.optim.grad_clip_norm'
    caplog.set_level(logging.INFO, logger=logger_name)
    caplog.clear()
    monkeypatch.setenv('OPS_TILELANG_PRINT_KERNEL_SOURCE', '1')
    grad_norm([torch.ones((64,), dtype=torch.float32, device=device)], 2.0)
    logged = [msg for name, _, msg in caplog.record_tuples if name == logger_name and 'tiny_single_kernel' in msg]
    _require(len(logged) >= 1, 'OPS_TILELANG_PRINT_KERNEL_SOURCE did not log kernel source')
    caplog.clear()
    monkeypatch.setenv('OPS_TILELANG_PRINT_KERNEL_SOURCE', '0')
    grad_norm([torch.ones((64,), dtype=torch.float32, device=device)], 2.0)
    _require(not caplog.record_tuples, 'OPS_TILELANG_PRINT_KERNEL_SOURCE=0 must not log kernel source')


@pytest.mark.npu
def test_non64_tail_rescale_and_mantissa_merge() -> None:
    device = get_device()
    for length in (8, 72, 328, 16384 + 8):
        for val, p, mn in ((2.0e19, 2.0, 1.0), (1.0e-25, 2.0, 1.0e-26), (2.0**95, 1.0, 1.0), (2.0**-70, 1.0, 2.0**-72)):
            g_cpu = torch.zeros((length,), dtype=torch.float32)
            g_cpu[0] = val
            g_cpu[-1] = val
            ref = grad_clip_norm_ref([g_cpu], mn, p, 0.0)
            g_dev = g_cpu.to(device)
            _assert_norm_close(grad_clip_norm([g_dev], mn, p, 0.0), ref.total_norm_fp32, p)
            _assert_grads_close([g_dev], ref.clipped_grads, torch.float32)
    for dt in (torch.bfloat16, torch.float16):
        g_cpu = torch.zeros((80,), dtype=dt)
        g_cpu[0] = 65504.0 if dt is torch.float16 else 2.0**50
        g_cpu[-1] = g_cpu[0]
        ref = grad_clip_norm_ref([g_cpu], 10.0, 2.0, 0.0)
        g_dev = g_cpu.to(device)
        tn_dt = grad_clip_norm([g_dev], 10.0, 2.0, 0.0)
        _assert_clip_result(tn_dt, [g_dev], [g_cpu], ref, 10.0, 2.0, 0.0, dt)
    t_a = torch.tensor([1.75 * (2.0**45)] + [0.0] * 7, dtype=torch.float32)
    t_b = torch.tensor([1.25 * (2.0**45)] + [0.0] * 7, dtype=torch.float32)
    for pair in ([t_a, t_b], [t_b, t_a]):
        ref_m = grad_clip_norm_ref(pair, 1.0, 2.0, 0.0)
        d_m = [x.to(device) for x in pair]
        _assert_norm_close(grad_clip_norm(d_m, 1.0, 2.0, 0.0), ref_m.total_norm_fp32, 2.0)
        _assert_grads_close(d_m, ref_m.clipped_grads, torch.float32)


@pytest.mark.npu
def test_prescaled_div_branches_simt_subnormal_and_nonfinite_dtypes() -> None:
    device = get_device()
    for mn, tn_val, g_val in (
        (2.0**80, 2.0**90, 1.0),
        (2.0**-135, 2.0**-130, 1.0),
        (struct.unpack('=f', struct.pack('=I', 0x00000001))[0], 2.0, 2.0**100),
        (struct.unpack('=f', struct.pack('=I', 0x00000003))[0], 4.0, 2.0**100),
    ):
        g_cpu = torch.full((64,), g_val, dtype=torch.float32)
        tn_t = torch.tensor(tn_val, dtype=torch.float32)
        _, _, ref_g = grad_clip_with_norm_ref([g_cpu], mn, tn_t, 0.0)
        g_dev = g_cpu.to(device)
        grad_clip_with_norm([g_dev], mn, tn_t.to(device), 0.0)
        _assert_grads_close([g_dev], ref_g, torch.float32, exact_bitwise=True)

    g_simt = torch.tensor([2.0**-120, 0.0, 0.0], dtype=torch.float32)
    ref_simt = grad_clip_norm_ref([g_simt], 2.0**-130, 2.0, 0.0)
    d_simt = g_simt.to(device)
    _assert_norm_close(grad_clip_norm([d_simt], 2.0**-130, 2.0, 0.0), ref_simt.total_norm_fp32, 2.0)
    _require(float(d_simt[0].cpu().item()) > 0.0, 'SIMT subnormal output flushed to zero')
    _assert_grads_close([d_simt], ref_simt.clipped_grads, torch.float32)

    snan = struct.unpack('=f', struct.pack('=I', 0x7F800001))[0]
    for dt in (torch.bfloat16, torch.float16):
        g_nf = torch.tensor([1.0, float('inf'), float('nan')] + [2.0] * 61, dtype=dt).to(device)
        _require(math.isnan(float(grad_clip_norm([g_nf], 1.0, 2.0, 1e-6).cpu().item())), 'nonfinite dtype NaN')
        _require(bool(torch.isnan(g_nf.cpu()).all().item()), 'nonfinite dtype grad NaN')
    g_snan = [torch.full((64,), float('inf')), torch.tensor([snan, 1.0, 2.0])]
    _require(math.isnan(float(grad_norm([x.to(device) for x in g_snan], 2.0).cpu().item())), 'sNaN lost in merge')
    g_zero_mn = torch.tensor([-1.0, 2.0, float('inf')] + [0.0] * 61, dtype=torch.float32)
    ref_zm = grad_clip_norm_ref([g_zero_mn], 0.0, 2.0, 1e-6)
    d_zm = g_zero_mn.to(device)
    _assert_norm_close(grad_clip_norm([d_zm], 0.0, 2.0, 1e-6), ref_zm.total_norm_fp32, 2.0)
    _assert_grads_close([d_zm], ref_zm.clipped_grads, torch.float32)


@pytest.mark.npu
def test_grad_clip_with_norm_boundaries_and_named_parameter() -> None:
    device = get_device()
    buf_tn = torch.tensor([99.0, 5.0, -77.0], dtype=torch.float32, device=device)
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        g_cpu = torch.full((264,), 2.0, dtype=dt)
        _, _, ref_mc = grad_clip_with_norm_ref([g_cpu], 2.5, torch.tensor(5.0), 0.0)
        g_dev = g_cpu.to(device)
        grad_clip_with_norm([g_dev], 2.5, buf_tn[1], 0.0)
        _assert_grads_close([g_dev], ref_mc, dt, exact_bitwise=True)
        _require(torch.equal(buf_tn.cpu(), torch.tensor([99.0, 5.0, -77.0])), 'total_norm neighbors corrupted')

    for tn_val, mn, ep in (
        (float('nan'), 1.0, 1e-6),
        (float('inf'), 1.0, 1e-6),
        (-float('inf'), 1.0, 1e-6),
        (-5.0, 1.0, 0.0),
        (0.0, 0.0, 0.0),
        (3.0e38, 1.5e38, 1.0e38),
    ):
        g_cpu = torch.tensor([3.0, -4.0] + [1.0] * 262, dtype=torch.float32)
        tn_t = torch.tensor(tn_val, dtype=torch.float32)
        _, _, ref_b = grad_clip_with_norm_ref([g_cpu], mn, tn_t, ep)
        g_dev = g_cpu.to(device)
        grad_clip_with_norm([g_dev], mn, tn_t.to(device), ep)
        _assert_grads_close([g_dev], ref_b, torch.float32, exact_bitwise=True)

    named_tn = torch.tensor([5.0], dtype=torch.float32, device=device).refine_names('n')
    p_grad = torch.nn.Parameter(torch.full((64,), 4.0, dtype=torch.float32, device=device))
    with torch.no_grad():
        with pytest.raises((RuntimeError, ValueError)):
            grad_clip_with_norm([p_grad], 2.5, named_tn, 0.0)
        grad_clip_with_norm([p_grad], 2.5, buf_tn[1], 0.0)
    _assert_grads_close([p_grad], [torch.full((64,), 2.0)], torch.float32, exact_bitwise=True)
    grad_clip_with_norm([torch.empty((0,), dtype=torch.float32, device=device)], 1.0, buf_tn[1], 0.0)
    _require(float(grad_clip_norm([torch.tensor([3.0, -4.0], device=device)], 2, 2, 0).cpu().item()) == 5.0, 'int args')

    g_negz_cpu = torch.tensor([3.0, -4.0, 0.0, -0.0], dtype=torch.float32)
    ref_negz = grad_clip_norm_ref([g_negz_cpu], -0.0, 2.0, -0.0)
    g_negz_dev = g_negz_cpu.to(device)
    tn_negz = grad_clip_norm([g_negz_dev], -0.0, 2.0, -0.0)
    _assert_clip_result(tn_negz, [g_negz_dev], [g_negz_cpu], ref_negz, 0.0, 2.0, 0.0, torch.float32)
    _require(math.copysign(1.0, float(g_negz_dev[2].cpu().item())) > 0.0, 'max_norm=-0.0 flipped +0.0 sign')
    g_negz_cwn = g_negz_cpu.to(device)
    grad_clip_with_norm([g_negz_cwn], -0.0, buf_tn[1], -0.0)
    _, _, ref_negz_cwn = grad_clip_with_norm_ref([g_negz_cpu], -0.0, torch.tensor(5.0), -0.0)
    _assert_grads_close([g_negz_cwn], ref_negz_cwn, torch.float32, exact_bitwise=True)
    _require(math.copysign(1.0, float(g_negz_cwn[2].cpu().item())) > 0.0, 'cwn max_norm=-0.0 flipped +0.0 sign')
    g_zeros_cpu = torch.tensor([0.0, -0.0], dtype=torch.float32)
    g_zeros_dev = g_zeros_cpu.to(device)
    grad_clip_norm([g_zeros_dev], -0.0, 2.0, -0.0)
    _assert_grads_close([g_zeros_dev], [g_zeros_cpu], torch.float32, exact_bitwise=True)


class _SavedVersionProbe(torch.autograd.Function):
    @staticmethod
    def forward(ctx, anchor, tensor):
        ctx.save_for_backward(tensor)
        return anchor.view_as(anchor)


def _check_readonly_versions_and_backward(device: torch.device, anchor: torch.Tensor) -> None:
    ver_attr = '_version'
    g_ro = torch.full((128,), 3.0, dtype=torch.float32, device=device)
    probe_ro = _SavedVersionProbe.apply(anchor, g_ro)
    ver_ro = getattr(g_ro, ver_attr)
    grad_norm([g_ro], 2.0)
    _require(getattr(g_ro, ver_attr) == ver_ro and len(probe_ro.grad_fn.saved_tensors) == 1, 'grad_norm bumped ver')

    x_ro = torch.tensor([3.0, -4.0], dtype=torch.float32, device=device, requires_grad=True)
    y_ro = x_ro * 2.0
    z_ro = (y_ro * y_ro).sum()
    with torch.no_grad():
        ver_y = getattr(y_ro, ver_attr)
        tn_ro_val = grad_norm([y_ro], 2.0)
        _require(getattr(y_ro, ver_attr) == ver_y and float(tn_ro_val.cpu().item()) == 10.0, 'grad_norm ver mismatch')
    z_ro.backward()
    _require(torch.equal(x_ro.grad.cpu(), torch.tensor([24.0, -32.0])), 'backward after grad_norm failed')

    tn_leaf = torch.tensor(10.0, dtype=torch.float32, device=device, requires_grad=True)
    tn_mid = tn_leaf * 2.0
    loss_tn = tn_mid * tn_mid
    g_tn1 = torch.full((128,), 4.0, dtype=torch.float32, device=device)
    g_tn2 = torch.full((128,), 6.0, dtype=torch.float32, device=device)
    c_cwn_ro = torch.compile(grad_clip_with_norm, backend='npugraph_ex', fullgraph=True, dynamic=False)
    with torch.no_grad():
        ver_tn = getattr(tn_mid, ver_attr)
        grad_clip_with_norm([g_tn1], 1.0, tn_mid, 0.0)
        grad_clip_with_norm([g_tn1, g_tn2], 1.0, tn_mid, 0.0)
        c_cwn_ro([g_tn1], 1.0, tn_mid, 0.0)
        c_cwn_ro([g_tn1, g_tn2], 1.0, tn_mid, 0.0)
        _require(getattr(tn_mid, ver_attr) == ver_tn, 'grad_clip_with_norm bumped read-only total_norm version')
    loss_tn.backward()
    _require(float(tn_leaf.grad.cpu().item()) == 80.0, 'backward after read-only total_norm failed')


@pytest.mark.npu
@pytest.mark.usefixtures('graph_context')
def test_mutation_versions_and_autograd_semantics() -> None:
    device = get_device()
    anchor = torch.ones((), device=device, requires_grad=True)
    _check_readonly_versions_and_backward(device, anchor)

    for max_n in (1.0, 1e6):
        g_rw = torch.full((128,), 3.0, dtype=torch.float32, device=device)
        probe_rw = _SavedVersionProbe.apply(anchor, g_rw)
        grad_clip_norm([g_rw], max_n, 2.0, 1e-6)
        with pytest.raises(RuntimeError, match='modified by an inplace operation'):
            _ = probe_rw.grad_fn.saved_tensors

    g_s2 = torch.full((128,), 3.0, dtype=torch.float32, device=device)
    probe_s2 = _SavedVersionProbe.apply(anchor, g_s2)
    grad_clip_with_norm([g_s2], 1.0, torch.tensor(10.0, device=device), 1e-6)
    with pytest.raises(RuntimeError, match='modified by an inplace operation'):
        _ = probe_s2.grad_fn.saved_tensors

    g_c0 = torch.full((128,), 3.0, dtype=torch.float32, device=device)
    g_c1 = torch.full((128,), 4.0, dtype=torch.float32, device=device)
    g_cs = torch.full((128,), 5.0, dtype=torch.float32, device=device)
    probe_c0 = _SavedVersionProbe.apply(anchor, g_c0)
    probe_c1 = _SavedVersionProbe.apply(anchor, g_c1)
    probe_cs = _SavedVersionProbe.apply(anchor, g_cs)
    compiled_ver = torch.compile(grad_clip_norm, backend='npugraph_ex', fullgraph=True, dynamic=False)
    with torch.no_grad():
        compiled_ver([g_cs], 1.0, 2.0, 1e-6)
        compiled_ver([g_c0, g_c1], 1.0, 2.0, 1e-6)
    for pr in (probe_cs, probe_c0, probe_c1):
        with pytest.raises(RuntimeError, match='modified by an inplace operation'):
            _ = pr.grad_fn.saved_tensors


def _check_cross_device_zero_partial_writes(device: torch.device) -> None:
    g_npu = torch.full((64,), 3.0, dtype=torch.float32, device=device)
    g_cpu = torch.full((64,), 4.0, dtype=torch.float32)
    empty_npu = torch.empty((0,), dtype=torch.float32, device=device)
    empty_cpu = torch.empty((0,), dtype=torch.float32)
    tn_npu = torch.tensor(10.0, dtype=torch.float32, device=device)
    tn_cpu = torch.tensor(10.0, dtype=torch.float32)

    for fn in (
        lambda: grad_clip_norm([g_npu, g_cpu], 1.0, 2.0, 0.0),
        lambda: grad_norm([g_npu, g_cpu], 2.0),
        lambda: grad_clip_with_norm([g_npu, g_cpu], 1.0, tn_npu, 0.0),
        lambda: grad_clip_norm([g_npu, empty_cpu], 1.0, 2.0, 0.0),
        lambda: grad_clip_with_norm([g_npu, empty_cpu], 1.0, tn_npu, 0.0),
        lambda: grad_clip_norm([empty_npu, empty_cpu], 1.0, 2.0, 0.0),
        lambda: grad_norm([empty_npu, empty_cpu], 2.0),
        lambda: grad_clip_with_norm([empty_npu, empty_cpu], 1.0, tn_npu, 0.0),
        lambda: grad_clip_with_norm([g_npu], 1.0, tn_cpu, 0.0),
        lambda: grad_clip_with_norm([empty_npu], 1.0, tn_cpu, 0.0),
    ):
        with pytest.raises(ValueError, match='device'):
            fn()
    _require(torch.equal(g_npu.cpu(), torch.full((64,), 3.0)), 'cross-device error mutated grad tensor')

    g128 = [torch.full((16,), 2.0, dtype=torch.float32, device=device) for _ in range(128)]
    with pytest.raises(ValueError, match='device'):
        grad_clip_norm([*g128, torch.ones((16,), dtype=torch.float32)], 1.0, 2.0, 0.0)
    _require(all(torch.equal(t.cpu(), torch.full((16,), 2.0)) for t in g128), '129-tensor device error mutated batch 0')
    with pytest.raises(ValueError, match='device'):
        grad_clip_with_norm([*g128, torch.ones((16,), dtype=torch.float32)], 1.0, tn_npu, 0.0)
    _require(all(torch.equal(t.cpu(), torch.full((16,), 2.0)) for t in g128), '129-tensor cwn device error mutated')


@pytest.mark.npu
def test_invalid_args_and_aliasing() -> None:
    device = get_device()
    g_ok = torch.randn((128,), dtype=torch.float32, device=device)
    g_snap = g_ok.cpu().clone()
    neg_op_name = '_neg_view'
    neg_view_op = getattr(torch.ops.aten, neg_op_name)
    for call, exc in (
        (lambda: grad_clip_norm([], 1.0), ValueError),
        (lambda: grad_clip_norm([g_ok], -1.0), ValueError),
        (lambda: grad_clip_norm([g_ok], True), TypeError),
        (lambda: grad_clip_norm([g_ok], 1.0e40), ValueError),
        (lambda: grad_clip_norm([g_ok], 10**400), (ValueError, OverflowError)),
        (lambda: grad_clip_norm([g_ok], 1.0, 3.0), ValueError),
        (lambda: grad_clip_norm([g_ok], 1.0, -math.inf), ValueError),
        (lambda: grad_clip_norm([g_ok], 1.0, 2.0, -1e-6), ValueError),
        (lambda: grad_clip_norm([g_ok, g_ok.to(torch.float16)], 1.0), TypeError),
        (lambda: grad_clip_norm([g_ok.to(torch.int32)], 1.0), TypeError),
        (lambda: grad_clip_norm([g_ok[::2]], 1.0), ValueError),
        (lambda: grad_clip_norm([g_ok, g_ok], 1.0), ValueError),
        (lambda: grad_clip_norm([g_ok[:64], g_ok[32:96]], 1.0), ValueError),
        (lambda: grad_clip_norm([g_ok[:64], torch.from_dlpack(g_ok[32:96])], 1.0), ValueError),
        (lambda: grad_clip_with_norm([g_ok], 1.0, g_ok[:1]), ValueError),
        (lambda: grad_clip_with_norm([g_ok], 1.0, torch.ones((2,), device=device)), ValueError),
        (lambda: grad_clip_with_norm([g_ok], 1.0, torch.ones((1,), dtype=torch.float16, device=device)), TypeError),
        (lambda: grad_clip_norm([neg_view_op(g_ok)], 1.0), (ValueError, RuntimeError)),
        (lambda: grad_clip_norm([torch.empty((1,), device=device).reshape((1,) * 9)], 1.0), ValueError),
    ):
        with pytest.raises(exc):
            call()
    _require(torch.equal(g_ok.cpu(), g_snap), 'invalid call mutated grad tensor')
    _check_cross_device_zero_partial_writes(device)


@pytest.mark.npu
def test_opcheck_all_three_ops() -> None:
    device = get_device()
    g1 = torch.randn((128,), dtype=torch.float32, device=device)
    g2 = torch.randn((33,), dtype=torch.float32, device=device)
    tn = torch.tensor(5.0, dtype=torch.float32, device=device)
    ops_ns = torch.ops.cann_ops_tilelang
    torch.library.opcheck(
        ops_ns.grad_clip_norm,
        ([g1.clone(), g2.clone()], 1.0),
        test_utils=('test_schema', 'test_faketensor'),
    )
    single_clip_name = '_grad_clip_norm_single'
    single_cwn_name = '_grad_clip_with_norm_single'
    torch.library.opcheck(
        getattr(ops_ns, single_clip_name),
        (g1.clone(), 1.0),
        test_utils=('test_schema', 'test_faketensor'),
    )
    torch.library.opcheck(grad_norm, ([g1.clone(), g2.clone()], 2.0), test_utils=('test_schema', 'test_faketensor'))
    torch.library.opcheck(
        ops_ns.grad_clip_with_norm,
        ([g1.clone(), g2.clone()], 1.0, tn),
        test_utils=('test_schema', 'test_faketensor'),
    )
    torch.library.opcheck(
        getattr(ops_ns, single_cwn_name),
        (g1.clone(), 1.0, tn),
        test_utils=('test_schema', 'test_faketensor'),
    )
    prep_name, apply_name = '_grad_clip_prepare_ctrl', '_grad_clip_apply_ctrl'
    prep_op, apply_op = getattr(ops_ns, prep_name), getattr(ops_ns, apply_name)
    torch.library.opcheck(
        prep_op,
        ([g1.clone(), g2.clone()], 1.0, tn, 1e-6),
        test_utils=('test_schema', 'test_faketensor'),
    )
    ctrl = prep_op([g1.clone(), g2.clone()], 1.0, tn, 1e-6)
    torch.library.opcheck(
        apply_op,
        (g1.clone(), ctrl),
        test_utils=('test_schema', 'test_faketensor'),
    )
    with pytest.raises(TypeError):
        apply_op(g1.clone(), torch.ones((8,), dtype=torch.int32, device=device))
    with pytest.raises(ValueError):
        apply_op(g1.clone(), torch.ones((1,), dtype=torch.float32, device=device))


@pytest.fixture
def graph_context():
    device_index = torch.npu.current_device()
    gen = torch.npu.default_generators[device_index]
    old = gen.graphsafe_get_state()
    gen.graphsafe_set_state(gen.clone_state())
    torch.compiler.reset()
    try:
        yield
    finally:
        torch.compiler.reset()
        gen.graphsafe_set_state(old)


def _profile_call(fn, *args):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        out = fn(*args)
        torch.npu.synchronize()
    return out, {ev.key for ev in prof.key_averages()}


@pytest.mark.npu
@pytest.mark.usefixtures('graph_context')
@torch.no_grad()
def test_npugraph_ex_capture_replay_and_composed_model() -> None:
    device = get_device()
    compiled = torch.compile(grad_clip_norm, backend='npugraph_ex', fullgraph=True, dynamic=False)
    static_g = torch.full((32768,), 2.0, dtype=torch.float32, device=device)
    out0, ev0 = _profile_call(compiled, [static_g], 10.0, 2.0, 1e-6)
    _require('fx_run_eagerly' not in ev0 and 'acl_graph_capture' in ev0, f'missing capture: {ev0}')
    ref0 = grad_clip_norm_ref([torch.full((32768,), 2.0)], 10.0, 2.0, 1e-6)
    _assert_norm_close(out0, ref0.total_norm_fp32, 2.0)
    _assert_grads_close([static_g], ref0.clipped_grads, torch.float32)

    skip_src = torch.zeros((32768,), dtype=torch.float32)
    skip_src[0] = -0.0
    skip_src[1] = 3.0
    static_g.copy_(skip_src.to(device))
    out1, ev1 = _profile_call(compiled, [static_g], 10.0, 2.0, 1e-6)
    _require(
        'fx_run_eagerly' not in ev1 and 'acl_graph_capture' not in ev1 and 'acl_graph_replay' in ev1,
        f'missing pure replay: {ev1}',
    )
    ref1 = grad_clip_norm_ref([skip_src], 10.0, 2.0, 1e-6)
    _assert_norm_close(out1, ref1.total_norm_fp32, 2.0)
    _assert_grads_close([static_g], ref1.clipped_grads, torch.float32, exact_bitwise=True)

    new_g = torch.full((32768,), 4.0, dtype=torch.float32, device=device)
    out2, ev2 = _profile_call(compiled, [new_g], 10.0, 2.0, 1e-6)
    _require('fx_run_eagerly' not in ev2 and 'acl_graph_replay' in ev2, f'new storage replay failed: {ev2}')
    ref2 = grad_clip_norm_ref([torch.full((32768,), 4.0)], 10.0, 2.0, 1e-6)
    _assert_norm_close(out2, ref2.total_norm_fp32, 2.0)
    _assert_grads_close([new_g], ref2.clipped_grads, torch.float32)

    def two_stage_step(g0, g1):
        total = grad_norm([g0, g1], 2.0)
        grad_clip_with_norm([g0, g1], 1.0, total, 1e-6)
        return total

    compiled_two = torch.compile(two_stage_step, backend='npugraph_ex', fullgraph=True, dynamic=False)
    p0 = torch.nn.Parameter(torch.full((128,), 3.0, dtype=torch.float32, device=device))
    p1 = torch.nn.Parameter(torch.full((13,), 4.0, dtype=torch.float32, device=device))
    out_two, ev_two = _profile_call(compiled_two, p0, p1)
    _require('fx_run_eagerly' not in ev_two and 'acl_graph_capture' in ev_two, f'two-stage capture: {ev_two}')
    ref_two = grad_clip_norm_ref([torch.full((128,), 3.0), torch.full((13,), 4.0)], 1.0, 2.0, 1e-6)
    _assert_norm_close(out_two, ref_two.total_norm_fp32, 2.0)
    _assert_grads_close([p0, p1], ref_two.clipped_grads, torch.float32)

    q0 = torch.full((128,), 6.0, dtype=torch.float32, device=device)
    q1 = torch.full((13,), 8.0, dtype=torch.float32, device=device)
    out_rep, ev_rep = _profile_call(compiled_two, q0, q1)
    _require('fx_run_eagerly' not in ev_rep and 'acl_graph_replay' in ev_rep, f'two-stage replay: {ev_rep}')
    ref_rep = grad_clip_norm_ref([torch.full((128,), 6.0), torch.full((13,), 8.0)], 1.0, 2.0, 1e-6)
    _assert_norm_close(out_rep, ref_rep.total_norm_fp32, 2.0)
    _assert_grads_close([q0, q1], ref_rep.clipped_grads, torch.float32)
    with pytest.raises((ValueError, RuntimeError), match='disjoint'):
        compiled_two(q0[:64], q0[32:96])


@pytest.mark.npu
@pytest.mark.usefixtures('graph_context')
@torch.no_grad()
def test_npugraph_ex_standalone_norm_and_clip_with_norm() -> None:
    device = get_device()
    c_norm = torch.compile(grad_norm, backend='npugraph_ex', fullgraph=True, dynamic=False)
    c_clip = torch.compile(grad_clip_with_norm, backend='npugraph_ex', fullgraph=True, dynamic=False)
    g0 = torch.full((128,), 3.0, dtype=torch.float32, device=device)
    g1 = torch.full((128,), 4.0, dtype=torch.float32, device=device)
    tn0, ev_n0 = _profile_call(c_norm, [g0, g1], 2.0)
    _require('acl_graph_capture' in ev_n0 and 'fx_run_eagerly' not in ev_n0, f'norm capture: {ev_n0}')
    _, ev_c0 = _profile_call(c_clip, [g0, g1], 1.0, tn0, 1e-6)
    _require('acl_graph_capture' in ev_c0 and 'fx_run_eagerly' not in ev_c0, f'clip capture: {ev_c0}')

    h0 = torch.full((128,), 6.0, dtype=torch.float32, device=device)
    h1 = torch.full((128,), 8.0, dtype=torch.float32, device=device)
    tn1, ev_n1 = _profile_call(c_norm, [h0, h1], 2.0)
    _require('acl_graph_replay' in ev_n1 and 'fx_run_eagerly' not in ev_n1, f'norm replay: {ev_n1}')
    _, ev_c1 = _profile_call(c_clip, [h0, h1], 1.0, tn1, 1e-6)
    _require('acl_graph_replay' in ev_c1 and 'fx_run_eagerly' not in ev_c1, f'clip replay: {ev_c1}')
    ref_h = grad_clip_norm_ref([torch.full((128,), 6.0), torch.full((128,), 8.0)], 1.0, 2.0, 1e-6)
    _assert_norm_close(tn1, ref_h.total_norm_fp32, 2.0)
    _assert_grads_close([h0, h1], ref_h.clipped_grads, torch.float32)

    c_empty = torch.compile(grad_clip_norm, backend='npugraph_ex', fullgraph=True, dynamic=False)
    e0 = torch.empty((0,), dtype=torch.float32, device=device)
    out_e, ev_e = _profile_call(c_empty, [e0], 1.0, 2.0, 1e-6)
    _require('fx_run_eagerly' not in ev_e and float(out_e.cpu().item()) == 0.0, 'empty graph failed')


def _check_shared_slice_replay_step(
    compiled, buf, slices_spec, vals_spec, guard_idx, guard_val, expect_pure_replay: bool = False
) -> None:
    buf.fill_(guard_val)
    cpu_inputs = []
    dev_inputs = []
    for (start, stop), val in zip(slices_spec, vals_spec, strict=True):
        buf[start:stop] = val
        cpu_inputs.append(torch.full((stop - start,), val, dtype=buf.dtype))
        dev_inputs.append(buf[start:stop])
    out, ev = _profile_call(compiled, dev_inputs, 1.0, 2.0, 0.0)
    _require('fx_run_eagerly' not in ev and 'acl_graph_replay' in ev, f'shared replay failed: {ev}')
    if expect_pure_replay:
        _require('acl_graph_capture' not in ev, f'unexpected recapture during replay: {ev}')
    ref = grad_clip_norm_ref(cpu_inputs, 1.0, 2.0, 0.0)
    _assert_clip_result(out, dev_inputs, cpu_inputs, ref, 1.0, 2.0, 0.0, buf.dtype)
    _require(float(buf[guard_idx].cpu().item()) == guard_val, 'shared slice replay corrupted guard region')


@pytest.mark.npu
@pytest.mark.usefixtures('graph_context')
@torch.no_grad()
def test_npugraph_ex_shared_storage_slice_offset_replay() -> None:
    device = get_device()
    c_clip = torch.compile(grad_clip_norm, backend='npugraph_ex', fullgraph=True, dynamic=False)
    buf = torch.zeros((512,), dtype=torch.float32, device=device)
    _check_shared_slice_replay_step(c_clip, buf, ((0, 128), (128, 256)), (2.0, 4.0), 256, 99.0)
    _check_shared_slice_replay_step(c_clip, buf, ((0, 128), (256, 384)), (2.0, 8.0), 128, 99.0)
    _check_shared_slice_replay_step(c_clip, buf, ((0, 128), (256, 384)), (3.0, 5.0), 128, 99.0, True)
    _check_shared_slice_replay_step(c_clip, buf, ((0, 128), (129, 257)), (2.0, 6.0), 128, 99.0)
    _check_shared_slice_replay_step(c_clip, buf, ((128, 256), (0, 128)), (8.0, 4.0), 256, 99.0)
    with pytest.raises((ValueError, RuntimeError), match='disjoint'):
        c_clip([buf[0:128], buf[64:192]], 1.0, 2.0, 0.0)

    x0 = torch.full((128,), 4.0, dtype=torch.float32, device=device)
    x1 = torch.full((128,), 8.0, dtype=torch.float32, device=device)
    out_sep, ev_sep = _profile_call(c_clip, [x0, x1], 1.0, 2.0, 0.0)
    _require('fx_run_eagerly' not in ev_sep, f'separate replay after shared fell back: {ev_sep}')
    ref_sep = grad_clip_norm_ref([torch.full((128,), 4.0), torch.full((128,), 8.0)], 1.0, 2.0, 0.0)
    _assert_norm_close(out_sep, ref_sep.total_norm_fp32, 2.0)
    _assert_grads_close([x0, x1], ref_sep.clipped_grads, torch.float32)

    c_cwn = torch.compile(grad_clip_with_norm, backend='npugraph_ex', fullgraph=True, dynamic=False)
    tn_dev = torch.tensor(20.0, dtype=torch.float32, device=device)
    buf.fill_(99.0)
    buf[0:128] = 2.0
    buf[128:256] = 4.0
    _, ev_w0 = _profile_call(c_cwn, [buf[0:128], buf[128:256]], 10.0, tn_dev, 0.0)
    _require('fx_run_eagerly' not in ev_w0, f'cwn capture failed: {ev_w0}')
    buf.fill_(99.0)
    buf[0:128] = 2.0
    buf[256:384] = 8.0
    _, ev_w1 = _profile_call(c_cwn, [buf[0:128], buf[256:384]], 10.0, tn_dev, 0.0)
    _require('fx_run_eagerly' not in ev_w1 and 'acl_graph_replay' in ev_w1, f'cwn shifted replay failed: {ev_w1}')
    _require(float(buf[128].cpu().item()) == 99.0, 'cwn shifted replay corrupted guard slice')
    _assert_grads_close(
        [buf[0:128], buf[256:384]],
        [torch.full((128,), 1.0), torch.full((128,), 4.0)],
        torch.float32,
        exact_bitwise=True,
    )
    with pytest.raises((ValueError, RuntimeError), match='disjoint'):
        c_cwn([buf[0:128], buf[64:192]], 10.0, tn_dev, 0.0)
    _check_single_cwn_shared_storage_replay(device, buf)
    _check_compiled_anti_dce_and_atomicity(device)


def _check_single_cwn_shared_storage_replay(device: torch.device, buf: torch.Tensor) -> None:
    c_cwn_one = torch.compile(grad_clip_with_norm, backend='npugraph_ex', fullgraph=True, dynamic=False)
    buf.fill_(99.0)
    buf[0:128] = 4.0
    buf[256] = 20.0
    _, ev_s0 = _profile_call(c_cwn_one, [buf[0:128]], 10.0, buf[256:257], 0.0)
    _require('fx_run_eagerly' not in ev_s0 and 'acl_graph_capture' in ev_s0, f'cwn single capture failed: {ev_s0}')
    _assert_grads_close([buf[0:128]], [torch.full((128,), 2.0)], torch.float32, exact_bitwise=True)
    _require(float(buf[128].cpu().item()) == 99.0, 'cwn single capture corrupted guard')

    buf.fill_(99.0)
    buf[128:256] = 8.0
    buf[0] = 20.0
    _, ev_s1 = _profile_call(c_cwn_one, [buf[128:256]], 10.0, buf[0:1], 0.0)
    _require('fx_run_eagerly' not in ev_s1 and 'acl_graph_replay' in ev_s1, f'cwn single shift replay failed: {ev_s1}')
    _assert_grads_close([buf[128:256]], [torch.full((128,), 4.0)], torch.float32, exact_bitwise=True)
    _require(float(buf[1].cpu().item()) == 99.0 and float(buf[256].cpu().item()) == 99.0, 'cwn single shift guard hit')

    buf.fill_(99.0)
    buf[128:256] = 6.0
    buf[0] = 20.0
    _, ev_s2 = _profile_call(c_cwn_one, [buf[128:256]], 10.0, buf[0:1], 0.0)
    _require(
        'fx_run_eagerly' not in ev_s2 and 'acl_graph_capture' not in ev_s2 and 'acl_graph_replay' in ev_s2,
        f'cwn single pure replay failed: {ev_s2}',
    )
    _assert_grads_close([buf[128:256]], [torch.full((128,), 3.0)], torch.float32, exact_bitwise=True)
    buf.fill_(99.0)
    buf[256:384] = 10.0
    buf[128] = 20.0
    _, ev_s3 = _profile_call(c_cwn_one, [buf[256:384]], 10.0, buf[128:129], 0.0)
    _require('fx_run_eagerly' not in ev_s3 and 'acl_graph_replay' in ev_s3, f'cwn single 3rd shift failed: {ev_s3}')
    _assert_grads_close([buf[256:384]], [torch.full((128,), 5.0)], torch.float32, exact_bitwise=True)
    torch.compiler.reset()
    c_cwn_one_bad = torch.compile(grad_clip_with_norm, backend='npugraph_ex', fullgraph=True, dynamic=False)
    buf.fill_(99.0)
    buf[0:128] = 4.0
    snap_one = buf.cpu().clone()
    with pytest.raises((ValueError, RuntimeError), match='disjoint'):
        c_cwn_one_bad([buf[0:128]], 10.0, buf[64:65], 0.0)
    _require(torch.equal(buf.cpu(), snap_one), 'cwn single overlap caused partial write')

    for dt, o_a, o_b in ((torch.float32, 8, 1), (torch.float32, 1, 8), (torch.bfloat16, 16, 3)):
        big = torch.empty((40000,), dtype=dt, device=device)
        c_one = torch.compile(grad_clip_norm, backend='npugraph_ex', fullgraph=True, dynamic=False)
        _check_shared_slice_replay_step(c_one, big, ((o_a, o_a + 32768),), (4.0,), o_a - 1, 7.0)
        _check_shared_slice_replay_step(c_one, big, ((o_b, o_b + 32768),), (4.0,), o_b - 1, 7.0)
        _check_shared_slice_replay_step(c_one, big, ((o_b, o_b + 32768),), (6.0,), o_b - 1, 7.0, True)


def _check_compiled_anti_dce_and_atomicity(device: torch.device) -> None:
    torch.compiler.reset()
    c_cwn_aot = torch.compile(
        lambda g0, g1, tn: grad_clip_with_norm([g0, g1], 1.0, tn, 0.0),
        backend='aot_eager',
        fullgraph=True,
        dynamic=False,
    )
    abuf = torch.full((128,), 4.0, dtype=torch.float32, device=device)
    tn_ok = torch.tensor(2.0, dtype=torch.float32, device=device)
    c_cwn_aot(abuf[0:64], abuf[64:128], tn_ok)
    _assert_grads_close([abuf], [torch.full((128,), 2.0)], torch.float32, exact_bitwise=True)
    snap = abuf.cpu().clone()
    with pytest.raises((ValueError, RuntimeError), match='disjoint'):
        c_cwn_aot(abuf[0:64], abuf[32:96], tn_ok)
    with pytest.raises((ValueError, RuntimeError), match='disjoint'):
        c_cwn_aot(abuf[0:64], abuf[64:128], abuf[10:11])
    _require(torch.equal(abuf.cpu(), snap), 'aot_eager prepare_ctrl check was eliminated or caused partial write')

    torch.compiler.reset()
    c_empty_cwn = torch.compile(
        lambda e0, e1, tn: grad_clip_with_norm([e0, e1], 1.0, tn, 0.0),
        backend='aot_eager',
        fullgraph=True,
        dynamic=False,
    )
    e_npu = torch.empty((0,), dtype=torch.float32, device=device)
    e_cpu = torch.empty((0,), dtype=torch.float32)
    with pytest.raises((ValueError, RuntimeError), match='device'):
        c_empty_cwn(e_npu, e_cpu, tn_ok)
    with pytest.raises((ValueError, RuntimeError), match='device'):
        c_empty_cwn(e_npu, e_npu, torch.tensor(2.0, dtype=torch.float32))

    torch.compiler.reset()
    c_dev_clip = torch.compile(
        lambda g0, g1: grad_clip_norm([g0, g1], 1.0, 2.0, 0.0),
        backend='aot_eager',
        fullgraph=True,
        dynamic=False,
    )
    g_keep = torch.full((64,), 5.0, dtype=torch.float32, device=device)
    with pytest.raises((ValueError, RuntimeError), match='device'):
        c_dev_clip(g_keep, torch.full((64,), 5.0, dtype=torch.float32))
    _require(torch.equal(g_keep.cpu(), torch.full((64,), 5.0)), 'compiled cross-device error caused partial write')

    torch.compiler.reset()
    c_bad_empty = torch.compile(lambda tn: grad_clip_with_norm([], 1.0, tn, 0.0), backend='aot_eager', fullgraph=True)
    with pytest.raises((ValueError, RuntimeError)):
        c_bad_empty(tn_ok)


def _check_core_step(compiled, grad, ref, seen_cores: list[int], expected_cores: int, expect_capture: bool) -> None:
    seen_cores.clear()
    grad.fill_(2.0)
    out, ev = _profile_call(compiled, [grad], 10.0, 2.0, 1e-6)
    _require('fx_run_eagerly' not in ev, f'fell back to eager: {ev}')
    if expect_capture:
        _require('acl_graph_capture' in ev and set(seen_cores) == {expected_cores}, f'capture mismatch: {seen_cores}')
    else:
        _require('acl_graph_replay' in ev and not seen_cores, f'replay mismatch: {ev}')
    _assert_norm_close(out, ref.total_norm_fp32, 2.0)
    _assert_grads_close([grad], ref.clipped_grads, torch.float32)


@pytest.mark.npu
@pytest.mark.usefixtures('graph_context')
@torch.no_grad()
def test_compile_core_config_recapture(monkeypatch) -> None:
    device = get_device()
    mod = sys.modules.get('cann_ops_tilelang.optim.grad_clip_norm')
    _require(mod is not None, 'grad_clip_norm module not loaded')
    orig_builder = mod.get_fused_single_kernel
    seen_cores: list[int] = []

    def record_builder(dtype: str, norm_mode: str, cores: int, do_clip: bool):
        seen_cores.append(cores)
        return orig_builder(dtype, norm_mode, cores, do_clip)

    try:
        with monkeypatch.context() as patch:
            patch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
            reset_runtime_config()
            patch.setattr(mod, 'get_fused_single_kernel', record_builder)
            compiled = torch.compile(grad_clip_norm, backend='npugraph_ex', fullgraph=True, dynamic=False)
            g = torch.full((32768,), 2.0, dtype=torch.float32, device=device)
            ref = grad_clip_norm_ref([torch.full((32768,), 2.0)], 10.0, 2.0, 1e-6)
            default_cores = get_num_vector_cores()
            _check_core_step(compiled, g, ref, seen_cores, default_cores, True)
            set_num_ai_cores(1)
            _check_core_step(compiled, g, ref, seen_cores, 2, True)
            set_num_ai_cores(1)
            _check_core_step(compiled, g, ref, seen_cores, 2, False)
            with pytest.raises(ValueError):
                set_num_ai_cores(0)
            _check_core_step(compiled, g, ref, seen_cores, 2, False)
            reset_runtime_config()
            patch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '1')
            clear_runtime_caches()
            _check_core_step(compiled, g, ref, seen_cores, 1, True)
            patch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '2')
            clear_runtime_caches()
            _check_core_step(compiled, g, ref, seen_cores, 2, True)
            patch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
            reset_runtime_config()
            clear_runtime_caches()
            _check_core_step(compiled, g, ref, seen_cores, default_cores, True)
    finally:
        reset_runtime_config()


@pytest.mark.npu
@pytest.mark.benchmark
@pytest.mark.parametrize('params', _BENCH_CASES, ids=make_param_id)
def test_grad_clip_norm_benchmark(benchmark_timer, benchmark_record, params: dict) -> None:
    device = get_device()
    dtype = _DTYPES.get(params.get('dtype'))
    norm_type = _NORMS.get(params.get('norm'))
    shape = params.get('shape')
    max_norm = params.get('max_norm')
    eps = params.get('eps')
    case_name = params.get('case')
    is_skip = case_name.endswith('_skip')
    if case_name.startswith('list_'):
        grads = [torch.randn((shape[1],), dtype=dtype, device=device) for _ in range(shape[0])]
    else:
        grads = [torch.randn(shape, dtype=dtype, device=device)]
    init_norm = float(grad_norm(grads, norm_type).cpu().item())
    grad_clip_norm(grads, max_norm, norm_type, eps)
    after_warmup_norm = float(grad_norm(grads, norm_type).cpu().item())
    time_us = benchmark_timer(lambda: grad_clip_norm(grads, max_norm, norm_type, eps))
    for g in grads:
        post_max = float(g.abs().max().item())
        _require(math.isfinite(post_max) and post_max > 0.0, 'benchmark gradients became zero or non-finite')
    post_norm = float(grad_norm(grads, norm_type).cpu().item())
    if is_skip:
        _require(post_norm == init_norm, f'skip benchmark modified gradients: {post_norm} vs {init_norm}')
    else:
        _require(post_norm < after_warmup_norm, f'clip benchmark stopped scaling: {post_norm} vs {after_warmup_norm}')
    grad_bytes = sum(g.nbytes for g in grads)
    unique_bytes = grad_bytes if is_skip else 2 * grad_bytes
    benchmark_record(
        kernel='grad_clip_norm',
        operation='clip_norm',
        params=params,
        time_us=time_us,
        bandwidth_gbs=unique_bytes / time_us / 1e3,
    )
