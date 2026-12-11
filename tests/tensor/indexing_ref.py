# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import math
import struct
import sys
from fractions import Fraction

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from cann_ops_tilelang import config

DTYPES = {
    'bf16': torch.bfloat16,
    'f32': torch.float32,
    'f16': torch.float16,
    'f64': torch.float64,
    'i32': torch.int32,
    'i64': torch.int64,
    'i16': torch.int16,
    'i8': torch.int8,
    'u8': torch.uint8,
    'bool': torch.bool,
    'fp8e4m3': torch.float8_e4m3fn,
    'fp8e5m2': torch.float8_e5m2,
}

IDX_DTYPES = {'i32': torch.int32, 'i64': torch.int64}

INVALID_SCATTER_CASES = (
    ('cpu_self', ValueError),
    ('bad_dtype', TypeError),
    ('dtype_mismatch', TypeError),
    ('bad_idx_dtype', TypeError),
    ('rank_mismatch', ValueError),
    ('idx_gt_self', ValueError),
    ('idx_gt_src', ValueError),
    ('dim_oob', IndexError),
    ('bad_dim_type', (TypeError, RuntimeError)),
    ('overlap_inplace', ValueError),
    ('overlap_idx_inplace', ValueError),
    ('self_overlap_expand', ValueError),
    ('self_overlap_unfold', ValueError),
    ('empty_target_axis', IndexError),
)

_RAW_VIEW_BY_SIZE = {
    1: torch.uint8,
    2: torch.int16,
    4: torch.int32,
    8: torch.int64,
}

_FLOAT_SPECIAL_BITS = {
    torch.float8_e4m3fn: (0x00, 0x80, 0x01, 0x38, 0xB8, 0x7E, 0xFE, 0x7F, 0xFF),
    torch.float8_e5m2: (0x00, 0x80, 0x01, 0x3C, 0xBC, 0x7C, 0xFC, 0x7D, 0x7F),
    torch.bfloat16: (0x0000, 0x8000, 0x0001, 0x3F80, 0xBF80, 0x7F80, 0xFF80, 0x7F81, 0x7FC3),
    torch.float16: (0x0000, 0x8000, 0x0001, 0x3C00, 0xBC00, 0x7C00, 0xFC00, 0x7C01, 0x7E03),
    torch.float32: (
        0x00000000,
        0x80000000,
        0x00000001,
        0x3F800000,
        0xBF800000,
        0x7F800000,
        0xFF800000,
        0x7F800001,
        0x7FC00003,
    ),
    torch.float64: (
        0,
        -(1 << 63),
        1,
        0x3FF0000000000000,
        0xBFF0000000000000 - (1 << 64),
        0x7FF0000000000000,
        0xFFF0000000000000 - (1 << 64),
        0x7FF0000000000001,
        0x7FF8000000000003,
    ),
}


def check_true(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def select_level_cases(level: int, l0, l1, l2):
    if level == 0:
        return list(l0)
    if level == 1:
        return list(l0 + l1)
    return list(l0 + l1 + l2)


@pytest.fixture
def graph_test_env():
    device_index = torch.npu.current_device()
    generator = torch.npu.default_generators[device_index]
    original = generator.graphsafe_get_state()
    generator.graphsafe_set_state(generator.clone_state())
    torch.compiler.reset()
    try:
        yield
    finally:
        torch.compiler.reset()
        generator.graphsafe_set_state(original)


def raw_bits_cpu(tensor: torch.Tensor) -> torch.Tensor:
    cpu = tensor.detach().cpu().contiguous()
    raw_dtype = _RAW_VIEW_BY_SIZE.get(cpu.element_size())
    if cpu.dtype is torch.bool:
        return cpu.view(torch.uint8)
    return cpu.view(raw_dtype)


def assert_bitwise_equal(actual: torch.Tensor, expected: torch.Tensor, label: str = '') -> None:
    check_true(actual.shape == expected.shape, f'{label} shape mismatch: {actual.shape} vs {expected.shape}')
    check_true(actual.dtype == expected.dtype, f'{label} dtype mismatch: {actual.dtype} vs {expected.dtype}')
    act_bits = raw_bits_cpu(actual)
    exp_bits = raw_bits_cpu(expected)
    if not torch.equal(act_bits, exp_bits):
        diff = (act_bits != exp_bits).nonzero(as_tuple=False)
        first = tuple(int(v) for v in diff[0])
        raise AssertionError(
            f'{label} bitwise mismatch at {first}: actual_bits={act_bits[first].item()} '
            f'vs expected_bits={exp_bits[first].item()} ({diff.shape[0]} diffs)'
        )


_FLOAT_OVF_BOUNDS = {
    torch.float16: (65520.0, 65504.0),
    torch.bfloat16: (float.fromhex('0x1.ffp+127'), float.fromhex('0x1.fep+127')),
    torch.float32: (float.fromhex('0x1.ffffffp+127'), float.fromhex('0x1.fffffep+127')),
}

_LOWP_ULP_SPEC = {
    torch.float16: (10, 2.0**-24),
    torch.bfloat16: (7, 2.0**-133),
}

FP16_BOUNDARY_CASES = (
    (65504.0, (65504.0, -(2.0**-8), -65504.0, 16.0)),
    (65504.0, (16.0, -(2.0**-24), 0.0, 0.0)),
    (-65504.0, (-16.0, 2.0**-24, 0.0, 0.0)),
    (65504.0, (16.0, 0.0, 0.0, 0.0)),
    (65504.0, (16.0, 2.0**-24, 0.0, 0.0)),
    (-65504.0, (-16.0, 0.0, 0.0, 0.0)),
    (float('inf'), (-65504.0, 0.0, 0.0, 0.0)),
    (float('inf'), (float('-inf'), 0.0, 0.0, 0.0)),
    (float('nan'), (1.0, 0.0, 0.0, 0.0)),
)


def exact_rne_fp16_bits(frac: Fraction, *, neg_zero: bool = False) -> int:
    if frac == 0:
        return 0x8000 if neg_zero else 0x0000
    sign = 0x8000 if frac < 0 else 0
    mag = abs(frac)
    if mag >= 65520:
        return sign | 0x7C00
    lo, hi = 0, 0x7BFF
    while lo < hi:
        mid = (lo + hi) // 2
        val = Fraction(struct.unpack('<e', struct.pack('<H', mid))[0])
        if val < mag:
            lo = mid + 1
        else:
            hi = mid
    hi_b = lo
    lo_b = max(0, hi_b - 1)
    v_lo = Fraction(struct.unpack('<e', struct.pack('<H', lo_b))[0])
    v_hi = Fraction(struct.unpack('<e', struct.pack('<H', hi_b))[0])
    d_lo, d_hi = mag - v_lo, v_hi - mag
    if d_lo < d_hi:
        return sign | lo_b
    if d_hi < d_lo:
        return sign | hi_b
    return sign | (lo_b if (lo_b & 1) == 0 else hi_b)


def _combine_inf_init_bits(init_val: float, p_neg: bool) -> int:
    if math.isinf(init_val) and ((init_val < 0) != p_neg):
        return 0x7E00
    return 0xFC00 if p_neg else 0x7C00


def _fp16_nonfinite_bits(init_val: float, deltas: list[float], alpha_f32: float) -> int | None:
    if math.isnan(init_val) or math.isnan(alpha_f32) or any(math.isnan(v) for v in deltas):
        return 0x7E00
    has_pinf = any(math.isinf(v) and v > 0 for v in deltas)
    has_ninf = any(math.isinf(v) and v < 0 for v in deltas)
    if has_pinf and has_ninf:
        return 0x7E00
    if math.isinf(alpha_f32):
        if any(v == 0.0 for v in deltas):
            return 0x7E00
        has_pos = any(v > 0 for v in deltas)
        has_neg = any(v < 0 for v in deltas)
        if has_pos and has_neg:
            return 0x7E00
        return _combine_inf_init_bits(init_val, (alpha_f32 < 0) ^ has_neg)
    if has_pinf or has_ninf:
        if alpha_f32 == 0.0:
            return 0x7E00
        return _combine_inf_init_bits(init_val, (math.copysign(1.0, alpha_f32) < 0) ^ has_ninf)
    if math.isinf(init_val):
        return 0xFC00 if init_val < 0 else 0x7C00
    return None


def _fp16_exact_from_f32_alpha(init_val: float, deltas: list[float], alpha_f32: float) -> int:
    nf_bits = _fp16_nonfinite_bits(init_val, deltas, alpha_f32)
    if nf_bits is not None:
        return nf_bits
    sum_f = sum(Fraction(v) for v in deltas)
    exact = Fraction(init_val) + Fraction(alpha_f32) * sum_f
    a_neg = math.copysign(1.0, alpha_f32) < 0
    all_zero_src = bool(deltas) and all(v == 0.0 for v in deltas)
    all_neg_terms = bool(deltas) and all((a_neg ^ (math.copysign(1.0, v) < 0)) for v in deltas)
    prod_nz = (alpha_f32 == 0.0 or all_zero_src) and all_neg_terms
    init_nz = init_val == 0.0 and math.copysign(1.0, init_val) < 0
    return exact_rne_fp16_bits(exact, neg_zero=(init_nz and prod_nz))


def fp16_exact_scalar_tensor(init_val: float, deltas: list[float], alpha: float = 1.0) -> torch.Tensor:
    for v in (init_val, *deltas):
        if not math.isnan(v):
            check_true(float(torch.tensor(v, dtype=torch.float16).item()) == v, f'non-FP16 literal input: {v}')
    if not deltas:
        return torch.tensor(init_val, dtype=torch.float16)
    alpha_f32 = float(torch.tensor(float(alpha), dtype=torch.float32).item())
    bits = _fp16_exact_from_f32_alpha(init_val, deltas, alpha_f32)
    signed_bits = bits - 65536 if bits >= 32768 else bits
    return torch.tensor(signed_bits, dtype=torch.int16).view(torch.float16)


def _check_special_float_masks(act_d: torch.Tensor, ref_d: torch.Tensor, ovf_thresh: float, label: str) -> torch.Tensor:
    act_nan = torch.isnan(act_d)
    exp_nan = torch.isnan(ref_d)
    check_true(torch.equal(act_nan, exp_nan), f'{label} NaN mask mismatch')
    act_inf = torch.isinf(act_d)
    exp_inf = torch.isinf(ref_d) | (ref_d.abs() >= ovf_thresh)
    check_true(torch.equal(act_inf, exp_inf), f'{label} Inf mask mismatch')
    if bool(exp_inf.any()):
        check_true(torch.equal(torch.sign(act_d[exp_inf]), torch.sign(ref_d[exp_inf])), f'{label} Inf sign mismatch')
    return ~(exp_nan | exp_inf)


def _lowp_ulp_tensor(exp_fin: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    mant_bits, min_sub = _LOWP_ULP_SPEC.get(dtype)
    _, exp2 = torch.frexp(exp_fin.abs())
    one = torch.ones_like(exp_fin)
    normal_ulp = torch.ldexp(one, exp2 - 1 - mant_bits)
    min_t = torch.tensor(min_sub, dtype=torch.float64)
    return torch.where(exp_fin == 0.0, min_t, torch.maximum(normal_ulp, min_t))


def assert_accum_close(actual, ref_tensor, dtype, max_hits: int = 1, label: str = '') -> None:
    check_true(actual.shape == ref_tensor.shape, f'{label} shape mismatch: {actual.shape} vs {ref_tensor.shape}')
    check_true(actual.dtype == dtype, f'{label} dtype mismatch: {actual.dtype} vs {dtype}')
    act_cpu = actual.detach().cpu()
    if not dtype.is_floating_point:
        check_true(torch.equal(act_cpu, ref_tensor.to(dtype)), f'{label} integer mismatch')
        return
    ovf_thresh, _ = _FLOAT_OVF_BOUNDS.get(dtype)
    act_d = act_cpu.double()
    ref_d = ref_tensor.detach().cpu().double()
    finite = _check_special_float_masks(act_d, ref_d, ovf_thresh, label)
    exp_fin = torch.where(finite, ref_d, torch.zeros_like(ref_d))
    if dtype in _LOWP_ULP_SPEC:
        ulp = _lowp_ulp_tensor(exp_fin, dtype)
        bf16_scale = 1.01 if max_hits <= 64 else 2.01
        scale = 0.5 if dtype == torch.float16 else bf16_scale
        err = (act_d - exp_fin).abs()
        tol = ulp * scale
        bad = finite & (err > tol)
        if bool(bad.any()):
            idx = bad.nonzero(as_tuple=False)[0]
            pos = tuple(int(v) for v in idx)
            raise AssertionError(
                f'{label} {dtype} mismatch at {pos}: actual={act_d[pos].item()} '
                f'expected={exp_fin[pos].item()} err={err[pos].item()} tol={tol[pos].item()}'
            )
        return
    scale = max(4.0, math.sqrt(float(max(1, max_hits))) * 8.0)
    atol = 1e-6 * scale
    rtol = 1e-6 * scale
    torch.testing.assert_close(act_d[finite], exp_fin[finite], atol=atol, rtol=rtol)


def verify_accum_negative_controls(expected: torch.Tensor) -> None:
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        good = expected.to(dt)
        assert_accum_close(good, expected, dt)
        for bad_val in (float('nan'), float('inf'), float('-inf'), 99.0):
            corrupted = good.clone()
            corrupted.view(-1)[0] = bad_val
            with pytest.raises(AssertionError):
                assert_accum_close(corrupted, expected, dt)
    inf_ref = torch.tensor([[float('inf'), 1.0]], dtype=torch.float64)
    for dt in (torch.float32, torch.bfloat16, torch.float16):
        assert_accum_close(torch.tensor([[float('inf'), 1.0]], dtype=dt), inf_ref, dt)
        for wrong in (float('nan'), float('-inf'), 1.0):
            with pytest.raises(AssertionError):
                assert_accum_close(torch.tensor([[wrong, 1.0]], dtype=dt), inf_ref, dt)
    sub_ovf = torch.tensor([65520.0 - 2.0**-24, -(65520.0 - 2.0**-24)], dtype=torch.float64)
    with pytest.raises(AssertionError):
        assert_accum_close(
            torch.tensor([65472.0], dtype=torch.float16),
            torch.tensor([65488.0 + 2.0**-24], dtype=torch.float64),
            torch.float16,
        )
    assert_bitwise_equal(fp16_exact_scalar_tensor(1.0, [], float('inf')), torch.tensor(1.0, dtype=torch.float16))
    assert_bitwise_equal(fp16_exact_scalar_tensor(-0.0, [], 1.0), torch.tensor(-0.0, dtype=torch.float16))
    check_true(bool(torch.isnan(fp16_exact_scalar_tensor(0.0, [0.0, 1.0], float('inf')))), 'fp16 inf*0 nan')
    check_true(bool(torch.isnan(fp16_exact_scalar_tensor(0.0, [2.0, -1.0], float('inf')))), 'fp16 inf*(2,-1) nan')
    assert_bitwise_equal(fp16_exact_scalar_tensor(-0.0, [1.0, -1.0], -0.0), torch.tensor(0.0, dtype=torch.float16))
    assert_bitwise_equal(fp16_exact_scalar_tensor(-0.0, [1.0, 2.0], -0.0), torch.tensor(-0.0, dtype=torch.float16))
    assert_accum_close(torch.tensor([65504.0, -65504.0], dtype=torch.float16), sub_ovf, torch.float16)
    with pytest.raises(AssertionError):
        assert_accum_close(torch.tensor([float('inf'), -65504.0], dtype=torch.float16), sub_ovf, torch.float16)
    at_ovf = torch.tensor([65520.0, -65520.0], dtype=torch.float64)
    assert_accum_close(torch.tensor([float('inf'), float('-inf')], dtype=torch.float16), at_ovf, torch.float16)
    with pytest.raises(AssertionError):
        assert_accum_close(torch.tensor([65504.0, float('-inf')], dtype=torch.float16), at_ovf, torch.float16)
    subnorm_f16 = torch.tensor([2.0**-14 - 2.0**-24], dtype=torch.float64)
    with pytest.raises(AssertionError):
        assert_accum_close(torch.tensor([0.0], dtype=torch.float16), subnorm_f16, torch.float16)
    small_bf16 = torch.tensor([5.0e-7, 2.0**-126], dtype=torch.float64)
    with pytest.raises(AssertionError):
        assert_accum_close(torch.tensor([-5.0e-7, 0.0], dtype=torch.bfloat16), small_bf16, torch.bfloat16)


def make_fractal_nz(tensor: torch.Tensor) -> torch.Tensor:
    return torch.ops.npu.npu_format_cast(tensor, 29)


def make_data_tensor(shape, dtype, device, seed: int = 0, scale: float = 1.0) -> torch.Tensor:
    total = math.prod(shape)
    base = torch.arange(total, dtype=torch.int64)
    mixed = ((base * 131 + seed * 17 + 7) % 97) - 48
    if dtype is torch.bool:
        return (mixed > 0).reshape(shape).to(device)
    if dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        return (mixed.float() * 0.125).reshape(shape).to(dtype).to(device)
    if dtype.is_floating_point:
        return (mixed.float() * (0.0625 * scale)).reshape(shape).to(dtype).to(device)
    if dtype is torch.uint8:
        return ((base * 37 + seed * 13) % 251).reshape(shape).to(dtype).to(device)
    return mixed.reshape(shape).to(dtype).to(device)


def make_special_float_tensor(shape, dtype, device) -> torch.Tensor:
    bits = _FLOAT_SPECIAL_BITS.get(dtype)
    check_true(bits is not None, f'unsupported special float dtype: {dtype}')
    raw_dtype = _RAW_VIEW_BY_SIZE.get(torch.empty((), dtype=dtype).element_size())
    total = math.prod(shape)
    table = torch.tensor(bits, dtype=torch.int64).to(raw_dtype)
    picked = table[torch.arange(total, dtype=torch.int64) % len(bits)]
    return picked.view(dtype).reshape(shape).to(device)


def make_unique_2d_index(rows: int, cols: int, dst_cols: int, dtype, device, seed: int = 0) -> torch.Tensor:
    stride = 1
    for cand in (17, 31, 61, 127, 251, 509, 1021):
        if math.gcd(cand, dst_cols) == 1:
            stride = cand
            break
    r = torch.arange(rows, dtype=torch.int64).unsqueeze(1)
    c = torch.arange(cols, dtype=torch.int64).unsqueeze(0)
    idx = (r * 13 + c * stride + seed * 7) % dst_cols
    return idx.to(dtype).to(device)


def make_zipf_index(shape, high: int, dtype, device, seed: int = 0, hot_span: int = 16) -> torch.Tensor:
    total = math.prod(shape)
    seq = torch.arange(total, dtype=torch.int64)
    hot = min(hot_span, max(1, high))
    is_hot = ((seq * 19 + seed * 11) % 5) < 3
    hot_val = (seq * 7 + seed * 3) % hot
    cold_val = (seq * 29 + seed * 5) % max(1, high)
    idx = torch.where(is_hot, hot_val, cold_val)
    return idx.reshape(shape).to(dtype).to(device)


def _apply_invalid_scatter_overlap(kind: str, base, idx, src, device):
    if kind == 'overlap_inplace':
        return base, idx, base[:, :4]
    if kind == 'overlap_idx_inplace':
        raw = torch.zeros((8, 16), dtype=torch.int32, device=device)
        return raw, raw[:, :4], torch.zeros((8, 4), dtype=torch.int32, device=device)
    if kind == 'self_overlap_expand':
        return base[:1, :].expand(8, 16), idx, src
    return base.view(-1)[:20].unfold(0, 16, 1), torch.zeros((5, 4), dtype=torch.int64, device=device), src[:5]


def build_invalid_scatter_inputs(kind: str, device, bad_dtype_kind: str):
    base = torch.randn((8, 16), dtype=torch.float32, device=device)
    idx = torch.zeros((8, 4), dtype=torch.int64, device=device)
    src = torch.randn((8, 4), dtype=torch.float32, device=device)
    dim, inplace = 1, False
    if kind in ('overlap_inplace', 'overlap_idx_inplace', 'self_overlap_expand', 'self_overlap_unfold'):
        base, idx, src = _apply_invalid_scatter_overlap(kind, base, idx, src, device)
        return base, dim, idx, src, True
    if kind == 'cpu_self':
        base = base.cpu()
    elif kind == 'bad_dtype':
        bad_dt = torch.bool if bad_dtype_kind == 'bool' else torch.complex64
        base = torch.empty((8, 16), dtype=bad_dt, device=device)
        src = torch.empty((8, 4), dtype=bad_dt, device=device)
    elif kind == 'dtype_mismatch':
        src = src.half()
    elif kind == 'bad_idx_dtype':
        idx = idx.float()
    elif kind == 'rank_mismatch':
        idx = torch.zeros((8,), dtype=torch.int64, device=device)
    elif kind == 'idx_gt_self':
        idx = torch.zeros((9, 4), dtype=torch.int64, device=device)
        src = torch.randn((9, 4), dtype=torch.float32, device=device)
    elif kind == 'idx_gt_src':
        src = torch.randn((8, 3), dtype=torch.float32, device=device)
    elif kind == 'dim_oob':
        dim = 2
    elif kind == 'bad_dim_type':
        dim = '1'
    elif kind == 'empty_target_axis':
        base = torch.empty((8, 0), dtype=torch.float32, device=device)
    return base, dim, idx, src, inplace


def index_select_golden(x: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
    x_cpu = x.detach().cpu()
    idx_cpu = index.detach().cpu().long()
    if x_cpu.ndim == 0:
        return x_cpu.clone()
    raw_dtype = _RAW_VIEW_BY_SIZE.get(x_cpu.element_size())
    x_raw = raw_bits_cpu(x_cpu)
    out_raw = torch.index_select(x_raw, dim, idx_cpu.reshape(-1))
    if x_cpu.dtype is torch.bool:
        return out_raw.view(torch.bool)
    return out_raw.view(raw_dtype).view(x_cpu.dtype)


def index_add_golden(self_tensor, dim: int, index, source, alpha: float = 1.0) -> torch.Tensor:
    base = self_tensor.detach().cpu()
    idx = index.detach().cpu().long().reshape(-1)
    src = source.detach().cpu()
    if base.dtype.is_floating_point:
        alpha_f32 = float(torch.tensor(float(alpha), dtype=torch.float32).item())
        if base.ndim == 0:
            return base.double() + alpha_f32 * src.double()
        return base.double().index_add(dim, idx, src.double(), alpha=alpha_f32)
    if base.ndim == 0:
        return base.long() + int(alpha) * src.long()
    return base.long().index_add(dim, idx, src.long(), alpha=int(alpha))


def gather_elements_golden(x: torch.Tensor, dim: int, index: torch.Tensor) -> torch.Tensor:
    x_cpu = x.detach().cpu()
    idx_cpu = index.detach().cpu().long()
    if x_cpu.ndim == 0:
        return x_cpu.clone()
    x_raw = raw_bits_cpu(x_cpu)
    out_raw = torch.gather(x_raw, dim, idx_cpu)
    if x_cpu.dtype is torch.bool:
        return out_raw.view(torch.bool)
    return out_raw.view(x_cpu.dtype)


def scatter_golden(self_tensor, dim: int, index, src) -> torch.Tensor:
    base = self_tensor.detach().cpu()
    idx = index.detach().cpu().long()
    src_cpu = src.detach().cpu()
    if base.ndim == 0:
        return src_cpu.clone()
    out_raw = raw_bits_cpu(base).clone().scatter(dim, idx, raw_bits_cpu(src_cpu))
    if base.dtype is torch.bool:
        return out_raw.view(torch.bool)
    return out_raw.view(base.dtype)


def scatter_add_golden(self_tensor, dim: int, index, src) -> torch.Tensor:
    dst_cpu = self_tensor.detach().cpu()
    pos_cpu = index.detach().cpu().long()
    val_cpu = src.detach().cpu()
    if dst_cpu.ndim == 0:
        return (
            (dst_cpu.double() + val_cpu.double())
            if dst_cpu.dtype.is_floating_point
            else (dst_cpu.long() + val_cpu.long())
        )
    if dst_cpu.dtype.is_floating_point:
        return dst_cpu.double().scatter_add(dim, pos_cpu, val_cpu.double())
    return dst_cpu.long().scatter_add(dim, pos_cpu, val_cpu.long())


def _unravel_coord(flat: int, shape: torch.Size) -> tuple[int, ...]:
    coord = []
    rem = flat
    for size in reversed(shape):
        coord.append(rem % size)
        rem //= size
    coord.reverse()
    return tuple(coord)


def assert_scatter_duplicate_valid(actual, orig, dim: int, index, src) -> None:
    check_true(actual.shape == orig.shape, f'shape mismatch: {actual.shape} vs {orig.shape}')
    check_true(actual.dtype == orig.dtype, f'dtype mismatch: {actual.dtype} vs {orig.dtype}')
    act_raw = raw_bits_cpu(actual)
    orig_raw = raw_bits_cpu(orig)
    src_raw = raw_bits_cpu(src)
    if orig.ndim == 0:
        check_true(int(act_raw.item()) == int(src_raw.item()), '0D scatter value mismatch')
        return
    axis = dim + orig.ndim if dim < 0 else dim
    idx_cpu = index.detach().cpu().long()
    candidates: dict[tuple[int, ...], set[int]] = {}
    for flat in range(idx_cpu.numel()):
        coord = _unravel_coord(flat, idx_cpu.shape)
        dst_coord = list(coord)
        dst_coord[axis] = int(idx_cpu[coord].item())
        candidates.setdefault(tuple(dst_coord), set()).add(int(src_raw[coord].item()))
    for flat in range(orig_raw.numel()):
        key = _unravel_coord(flat, orig_raw.shape)
        got_val = int(act_raw[key].item())
        allowed = candidates.get(key)
        if allowed is None:
            check_true(got_val == int(orig_raw[key].item()), f'untouched coord {key} modified')
        else:
            check_true(got_val in allowed, f'coord {key} got {got_val} not in {allowed}')


def profile_graph_call(function, *args, **kwargs):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        result = function(*args, **kwargs)
        torch.npu.synchronize()
    counts = {event.key: event.count for event in profile.key_averages()}
    events = {
        'acl_graph_capture': counts.get('acl_graph_capture', 0),
        'acl_graph_replay': counts.get('acl_graph_replay', 0),
        'fx_run_eagerly': counts.get('fx_run_eagerly', 0),
    }
    return result, events


def verify_acl_graph_replay(events_by_call: list[dict[str, int]]) -> None:
    check_true(bool(events_by_call[0].get('acl_graph_capture')), f'missing capture on call 0: {events_by_call}')
    for step, ev in enumerate(events_by_call[1:], start=1):
        check_true(not ev.get('acl_graph_capture'), f'unexpected recapture on call {step}: {events_by_call}')
        check_true(bool(ev.get('acl_graph_replay')), f'missing replay on call {step}: {events_by_call}')
    for step, ev in enumerate(events_by_call):
        check_true(not ev.get('fx_run_eagerly'), f'unexpected eager fallback on call {step}: {events_by_call}')


def verify_model_replay(model, step_prepare, check_step) -> None:
    compiled = torch.compile(model, backend='npugraph_ex', fullgraph=True, dynamic=False)
    grad_before = torch.is_grad_enabled()
    events = []
    with torch.no_grad():
        for step in range(3):
            args, expected = step_prepare(step)
            actual, ev = profile_graph_call(compiled, *args)
            events.append(ev)
            check_step(actual, args, expected, step)
    check_true(torch.is_grad_enabled() == grad_before, 'grad mode changed')
    verify_acl_graph_replay(events)


def verify_fake_isolation(op, module_name: str, impl_attr: str, make_args, monkeypatch) -> None:
    module = sys.modules.get(module_name)
    check_true(module is not None, f'module {module_name} must be loaded')
    common = sys.modules.get('cann_ops_tilelang.tensor.impl.indexing_common')
    check_true(common is not None, 'indexing_common module must be loaded')

    def fail(*args, **kwargs):
        raise AssertionError('fake execution must not invoke implementation or device query')

    monkeypatch.setattr(module, impl_attr, fail)
    monkeypatch.setattr(common, 'device_vector_cores', fail)
    with FakeTensorMode():
        args, kwargs = make_args()
        op(*args, **kwargs)


def verify_fake_stride_parity(op, args: tuple, kwargs: dict | None = None, label: str = '') -> None:
    kw = kwargs or {}
    real_out = op(*args, **kw)
    with FakeTensorMode() as mode:
        fake_args = tuple(mode.from_tensor(a) if isinstance(a, torch.Tensor) else a for a in args)
        fake_kw = {k: (mode.from_tensor(v) if isinstance(v, torch.Tensor) else v) for k, v in kw.items()}
        fake_out = op(*fake_args, **fake_kw)
    check_true(real_out.shape == fake_out.shape, f'{label} shape mismatch: {real_out.shape} vs {fake_out.shape}')
    check_true(
        real_out.stride() == fake_out.stride(), f'{label} stride mismatch: {real_out.stride()} vs {fake_out.stride()}'
    )
    check_true(real_out.dtype == fake_out.dtype, f'{label} dtype mismatch: {real_out.dtype} vs {fake_out.dtype}')


def _run_core_step(compiled, make_args, check_result, expected_cores, capture_expected, label):
    check_true(config.get_num_vector_cores() == expected_cores, f'{label}: wrong core count')
    args, kwargs, expected = make_args()
    result, events = profile_graph_call(compiled, *args, **kwargs)
    check_true(not events.get('fx_run_eagerly'), f'{label}: eager fallback {events}')
    check_true(bool(events.get('acl_graph_capture')) == capture_expected, f'{label}: capture mismatch {events}')
    check_true(bool(events.get('acl_graph_replay')), f'{label}: replay missing {events}')
    check_result(result, args, expected, label)


def verify_core_reconfig(op, make_args, check_result, monkeypatch) -> None:
    env_name = 'OPS_TILELANG_NUM_VECTOR_CORES'
    monkeypatch.delenv(env_name, raising=False)
    config.clear_runtime_caches()
    default_cores = config.get_num_vector_cores()
    compiled = torch.compile(op, backend='npugraph_ex', fullgraph=True, dynamic=False)
    try:
        _run_core_step(compiled, make_args, check_result, default_cores, True, 'default')
        _run_core_step(compiled, make_args, check_result, default_cores, False, 'default_replay')
        config.set_num_ai_cores(1)
        _run_core_step(compiled, make_args, check_result, 2, True, 'ai_core_1')
        config.set_num_ai_cores(1)
        _run_core_step(compiled, make_args, check_result, 2, False, 'ai_core_1_same')
        config.reset_runtime_config()
        _run_core_step(compiled, make_args, check_result, default_cores, True, 'ai_core_reset')
        monkeypatch.setenv(env_name, '1')
        config.clear_runtime_caches()
        _run_core_step(compiled, make_args, check_result, 1, True, 'env_1_core')
        monkeypatch.setenv(env_name, '0')
        config.clear_runtime_caches()
        with pytest.raises(ValueError, match='OPS_TILELANG_NUM_VECTOR_CORES'):
            config.get_num_vector_cores()
    finally:
        monkeypatch.delenv(env_name, raising=False)
        config.reset_runtime_config()
        config.clear_runtime_caches()
