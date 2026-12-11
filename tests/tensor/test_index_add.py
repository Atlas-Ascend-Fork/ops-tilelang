# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import pytest
import torch

from cann_ops_tilelang import index_add, index_add_inplace
from cann_ops_tilelang.config import get_device
from cann_ops_tilelang.tensor.index_add import _index_add_fake, _index_add_inplace_fake
from tests.tensor import indexing_ref as ref
from tests.tensor.indexing_ref import graph_test_env as graph_test_env
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level


def _ia_case(shape, dim, m, dtype, idx_dtype='i32', alpha=1.0, det=False, inplace=False, pattern='uniform'):
    return {
        'shape': shape,
        'dim': dim,
        'm': m,
        'dtype': dtype,
        'idx_dtype': idx_dtype,
        'alpha': alpha,
        'det': det,
        'inplace': inplace,
        'pattern': pattern,
    }


_L0_CASES = (
    _ia_case((64, 128), 0, 512, 'bf16', 'i32', inplace=True),
    _ia_case((64, 128), 0, 512, 'f16', 'i64', det=True, inplace=False),
    _ia_case((64, 128), 0, 4200, 'f32', 'i32', inplace=True, pattern='zipf'),
    _ia_case((64, 128), 0, 256, 'f32', 'i32', inplace=False),
    _ia_case((16, 4608), 0, 32, 'f32', 'i64', inplace=True),
    _ia_case((64, 128), 0, 256, 'i32', 'i32', inplace=True),
    _ia_case((16, 12), 0, 40, 'i64', 'i64', alpha=3.0, inplace=False),
    _ia_case((2, 16, 7), 1, 20, 'f32', 'i32', alpha=2.5, det=True, inplace=True),
    _ia_case((3, 5, 4), -1, 6, 'bf16', 'i64', alpha=-0.5, inplace=False),
    _ia_case((2, 1, 1, 1, 1, 1, 3, 4), 6, 5, 'f32', 'i32', inplace=False),
    _ia_case((), 0, 1, 'f32', 'i32', alpha=2.0, inplace=True),
    _ia_case((16, 64), 0, 0, 'f32', 'i32', inplace=True),
    _ia_case((16, 0), 0, 4, 'bf16', 'i32', inplace=False),
)

_L1_EXTRA = (
    _ia_case((128, 256), 0, 768, 'bf16', 'i64', pattern='zipf', inplace=True),
    _ia_case((128, 256), 0, 4500, 'f32', 'i64', pattern='zipf', inplace=False),
    _ia_case((32, 4160), 0, 4200, 'f32', 'i32', pattern='uniform', inplace=True),
    _ia_case((32, 5184), 0, 512, 'bf16', 'i32', pattern='uniform', inplace=False),
    _ia_case((5000, 64), 0, 600, 'bf16', 'i32', pattern='uniform', inplace=True),
    _ia_case((17000, 64), 0, 600, 'bf16', 'i64', pattern='uniform', inplace=False),
    _ia_case((64, 64), 0, 16, 'bf16', 'i32', pattern='uniform', inplace=True),
    _ia_case((32, 64), 0, 192, 'f32', 'i32', det=True, inplace=True),
    _ia_case((32, 32), 0, 96, 'i32', 'i64', alpha=-2.0, inplace=False),
    _ia_case((4, 8, 6, 3), 2, 12, 'f16', 'i32', alpha=0.5, inplace=True),
    _ia_case((24,), 0, 40, 'i64', 'i32', inplace=True),
)

_L2_EXTRA = (
    _ia_case((256, 512), 0, 1536, 'bf16', 'i32', pattern='zipf', inplace=True),
    _ia_case((256, 64), 0, 60000, 'bf16', 'i32', pattern='zipf', inplace=True),
    _ia_case((128, 512), 0, 5000, 'f32', 'i32', pattern='uniform', inplace=True),
    _ia_case((8, 6, 5, 3, 2), -2, 10, 'i32', 'i64', inplace=False),
)


def _make_inputs(shape, dim, m, dtype, idx_dtype, device, seed=0, pattern='uniform'):
    scale = 0.25 if dtype in (torch.bfloat16, torch.float16) else 0.5
    base = ref.make_data_tensor(shape, dtype, device, seed=seed, scale=scale)
    axis = dim + len(shape) if len(shape) > 0 and dim < 0 else dim
    if len(shape) == 0:
        src = ref.make_data_tensor((), dtype, device, seed=seed + 1, scale=scale)
        return base, torch.zeros((), dtype=idx_dtype, device=device), src
    src_shape = tuple(m if i == axis else s for i, s in enumerate(shape))
    src = ref.make_data_tensor(src_shape, dtype, device, seed=seed + 1, scale=scale * 0.25)
    high = max(1, shape[axis])
    if pattern == 'zipf':
        idx = ref.make_zipf_index((m,), high, idx_dtype, device, seed=seed)
    else:
        raw = (torch.arange(m, dtype=torch.int64) * 11 + seed * 3) % high
        idx = raw.to(idx_dtype).to(device)
    return base, idx, src


def test_index_add_reference_and_negative_control():
    base = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    idx = torch.tensor([0, 0, 1], dtype=torch.int32)
    src = torch.tensor([[0.5, 1.0], [1.5, 2.0], [2.0, -1.0]], dtype=torch.float32)
    expected = ref.index_add_golden(base, 0, idx, src, alpha=2.0)
    ref.assert_accum_close(torch.tensor([[5.0, 8.0], [7.0, 2.0]], dtype=torch.float32), expected, torch.float32)
    ref.verify_accum_negative_controls(expected)


@pytest.mark.npu
@pytest.mark.parametrize(
    'params', ref.select_level_cases(get_test_level(), _L0_CASES, _L1_EXTRA, _L2_EXTRA), ids=make_param_id
)
def test_index_add_precision(params):
    device = get_device()
    dtype = ref.DTYPES.get(params.get('dtype'))
    idx_dtype = ref.IDX_DTYPES.get(params.get('idx_dtype'))
    shape, dim, m = params.get('shape'), params.get('dim'), params.get('m')
    alpha, det, inplace = params.get('alpha'), params.get('det'), params.get('inplace')
    base, idx, src = _make_inputs(shape, dim, m, dtype, idx_dtype, device, pattern=params.get('pattern'))
    base_orig, src_orig, idx_orig = base.cpu().clone(), src.cpu().clone(), idx.cpu().clone()
    expected = ref.index_add_golden(base, dim, idx, src, alpha=alpha)
    max_hits = max(1, m // max(1, shape[dim] if len(shape) > 0 else 1) * 4)
    if inplace:
        ptr_before = base.data_ptr()
        ret = index_add_inplace(base, dim, idx, src, alpha=alpha, deterministic=det)
        ref.check_true(ret is None and base.data_ptr() == ptr_before, 'inplace contract broken')
        actual = base
    else:
        actual = index_add(base, dim, idx, src, alpha=alpha, deterministic=det)
        ref.assert_bitwise_equal(base, base_orig, label='base_ro')
    ref.assert_accum_close(actual, expected, dtype, max_hits=max_hits, label='index_add')
    ref.assert_bitwise_equal(src, src_orig, label='src_ro')
    ref.assert_bitwise_equal(idx, idx_orig, label='idx_ro')


@pytest.mark.npu
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32], ids=['bf16', 'f16', 'f32'])
def test_index_add_deterministic_repeatability(dtype):
    device = get_device()
    base, idx, src = _make_inputs((32, 128), 0, 384, dtype, torch.int32, device, seed=9, pattern='zipf')
    runs = [index_add(base, 0, idx, src, alpha=1.0, deterministic=True) for _ in range(3)]
    for run in runs[1:]:
        ref.assert_bitwise_equal(run, runs[0], label='det_repeat')
    ref.assert_accum_close(runs[0], ref.index_add_golden(base, 0, idx, src, alpha=1.0), dtype, max_hits=64, label='det')


@pytest.mark.npu
@pytest.mark.parametrize(('rows', 'cols', 'm'), [(8, 16, 4), (64, 128, 4200)], ids=['small_general', 'large_2d'])
def test_index_add_near_bound_finiteness_and_overflow(rows, cols, m):
    device = get_device()
    base_f32 = torch.full((rows, cols), 2.0e38, dtype=torch.float32, device=device)
    idx = torch.arange(m, dtype=torch.int32, device=device) % rows
    src_f32 = torch.zeros((m, cols), dtype=torch.float32, device=device)
    src_f32[:rows].fill_(1.0e38)
    out_f32 = index_add(base_f32, 0, idx, src_f32, alpha=1.0)
    ref.check_true(bool(torch.isfinite(out_f32).all()), 'near-FLT_MAX index_add produced non-finite values')
    ref.assert_accum_close(out_f32, ref.index_add_golden(base_f32, 0, idx, src_f32, 1.0), torch.float32, max_hits=16)

    base_ov = torch.full((rows, cols), 2.5e38, dtype=torch.float32, device=device)
    src_ov = torch.zeros((m, cols), dtype=torch.float32, device=device)
    src_ov[0].fill_(2.5e38)
    out_ov = index_add(base_ov, 0, idx, src_ov, alpha=1.0)
    ref.check_true(bool(torch.isposinf(out_ov[0]).all()), 'true FP32 overflow must remain +Inf')
    ref.check_true(not bool(torch.isnan(out_ov).any()), 'true FP32 overflow must not produce NaN')

    base_f16 = torch.full((rows, cols), 50000.0, dtype=torch.float16, device=device)
    idx_f16 = torch.zeros((4,), dtype=torch.int32, device=device)
    src_f16 = torch.zeros((4, cols), dtype=torch.float16, device=device)
    src_f16[0].fill_(30000.0)
    src_f16[1].fill_(-30000.0)
    out_f16 = index_add(base_f16, 0, idx_f16, src_f16, alpha=1.0)
    ref.check_true(bool(torch.isfinite(out_f16).all()), 'FP16 internal FP32 cancel must stay finite')
    ref.assert_accum_close(out_f16, ref.index_add_golden(base_f16, 0, idx_f16, src_f16, 1.0), torch.float16, max_hits=4)


@pytest.mark.npu
@pytest.mark.parametrize('head_zeros', [80, 109], ids=['chunk_bnd_single', 'perm_ub_oob_guard'])
def test_index_add_sorted_fp32_boundary_and_single_runs(head_zeros):
    device = get_device()
    m = 4200
    base = torch.zeros((m, 64), dtype=torch.float32, device=device)
    idx = torch.cat(
        [torch.zeros((head_zeros,), dtype=torch.int32), torch.arange(1, m - head_zeros + 1, dtype=torch.int32)]
    ).to(device)
    src = torch.ones((m, 64), dtype=torch.float32, device=device)
    out = index_add(base, 0, idx, src, alpha=1.0, deterministic=False)
    ref.assert_accum_close(out, ref.index_add_golden(base, 0, idx, src, 1.0), torch.float32, max_hits=head_zeros)


@pytest.mark.npu
def test_index_add_large_and_nonbinary_alpha():
    device = get_device()
    base = torch.full((8, 16), 1.0e38, dtype=torch.float32, device=device)
    idx = torch.arange(8, dtype=torch.int32, device=device)
    src = torch.full((8, 16), 1.0e18, dtype=torch.float32, device=device)
    out_big = index_add(base, 0, idx, src, alpha=2.0e20)
    ref.check_true(bool(torch.isfinite(out_big).all()), 'large finite alpha*src must stay finite')
    ref.assert_accum_close(out_big, ref.index_add_golden(base, 0, idx, src, 2.0e20), torch.float32, max_hits=1)

    nb_base = ref.make_data_tensor((4, 16), torch.float32, device, seed=17, scale=0.5)
    nb_idx = torch.tensor([0, 0, 2, 2, 1], dtype=torch.int32, device=device)
    nb_src = ref.make_data_tensor((5, 16), torch.float32, device, seed=18, scale=0.5)
    out_nb = index_add(nb_base, 0, nb_idx, nb_src, alpha=0.1, deterministic=True)
    ref.assert_accum_close(out_nb, ref.index_add_golden(nb_base, 0, nb_idx, nb_src, 0.1), torch.float32, max_hits=2)

    i64_base = torch.zeros((2, 4), dtype=torch.int64).to(device)
    i64_idx = torch.tensor([0], dtype=torch.int32, device=device)
    i64_src = torch.ones((1, 4), dtype=torch.int64).to(device)
    for big_a in ((1 << 53) + 1, (1 << 63) - 1, -(1 << 63)):
        out_i64 = index_add(i64_base, 0, i64_idx, i64_src, alpha=big_a)
        ref.check_true(bool((out_i64[0].cpu() == big_a).all()), f'int64 alpha={big_a} truncated')


@pytest.mark.npu
@pytest.mark.parametrize('cols', [16, 128], ids=['narrow', 'wide'])
def test_index_add_fp16_overflow_boundary(cols):
    device = get_device()
    rows = len(ref.FP16_BOUNDARY_CASES)
    base = torch.zeros((rows, cols), dtype=torch.float16, device=device)
    idx_list, src_rows = [], []
    for r, (init_val, deltas) in enumerate(ref.FP16_BOUNDARY_CASES):
        base[r].fill_(init_val)
        for delta in deltas:
            idx_list.append(r)
            src_rows.append(torch.full((cols,), delta, dtype=torch.float16, device=device))
    idx = torch.tensor(idx_list, dtype=torch.int32, device=device)
    src = torch.stack(src_rows, dim=0)
    out = index_add(base, 0, idx, src, alpha=1.0)
    ref.assert_accum_close(out, ref.index_add_golden(base, 0, idx, src, 1.0), torch.float16, max_hits=4)
    ref.check_true(bool(torch.isfinite(out[:3]).all()), 'strictly sub-65520 FP16 cases must stay finite')
    ref.check_true(bool(torch.isposinf(out[3:5]).all()) and bool(torch.isneginf(out[5]).all()), 'true FP16 overflow')
    ref.check_true(bool(torch.isposinf(out[6]).all()), '+Inf - 65504 must stay +Inf without NaN pollution')


def _fp16_exact_redteam_cases():
    vals_sub = [-65504.0] * 16 + [-512.0] + [-0.0625] * 16 + [-(2.0**-24)] + [65504.0] * 17 + [512.0, 17.0]
    vals_ovf = [65504.0] * 16 + [512.0] + [0.0625] * 16 + [2.0**-24, 2.0**-24] + [-65504.0] * 15 + [-512.0, 15.0]
    vals_ovf = vals_ovf + [-(2.0**-23)]
    vals_tiny_gap = [65504.0] * 4098 + [64.0, -(2.0**-16)]
    cases = [
        (-65504.0, (65504.0, 2.0**-9), 1.0),
        (-65504.0, (32752.0, 2.0**-10), 2.0),
        (0.0, vals_sub, 1.0),
        (0.0, vals_ovf, 1.0),
        (65504.0, vals_tiny_gap, 2.0**-24),
        (32768.0, (16.0, 2.0**-24), 1.0),
        (65472.0, (16.0,), 1.0),
        (65472.0, (16.0, 2.0**-24), 1.0),
        (0.25, (-(2.0**-24),), 1.0),
        (256.0, (-(2.0**-24),), 1.0),
        (0.0, (-(2.0**-24),), 0.25),
        (float('inf'), (-4.0,), 2.0**127),
        (0.0, (65504.0, 16.0), 1.0 - 2.0**-23),
        (65504.0, (16.0,), 1.0 - 2.0**-23),
        (0.0, (2.0**-24,), 2.0**20),
        (0.0, (2.0**-24,), 2.0**25),
        (65504.0, (65504.0,), 2.0**-40),
        (1.0, (65504.0,), 2.0**-100),
        (0.0, (65504.0,), 2.0**-149),
        (0.0, (32768.0, 32768.0), float(2**21)),
        (-1.0, (32768.0, 32768.0), float(2**21)),
        (0.0, (1.0, -1.0), 2.0**127),
        (1.0, (1.0,), float('inf')),
        (1.0, (1.0,), float('nan')),
        (1.0, (float('inf'),), 0.0),
        (0.0, (0.0, 1.0), float('inf')),
        (0.0, (0.0, 1.0), float('-inf')),
        (0.0, (2.0, -1.0), float('inf')),
        (0.0, (2.0, -1.0), float('-inf')),
        (0.0, (0.0, float('inf')), float('inf')),
        (0.0, (-2.0, float('inf')), float('inf')),
        (0.0, (2.0, 1.0), float('inf')),
        (0.0, (2.0, 1.0), float('-inf')),
        (0.0, (-2.0, -1.0), float('-inf')),
        (float('-inf'), (2.0, 1.0), float('inf')),
        (-0.0, (-0.0,), 1.0),
        (-0.0, (0.0,), -1.0),
        (-0.0, (0.0,), -0.0),
        (-0.0, (1.0, -1.0), -0.0),
        (-0.0, (1.0, 2.0), -0.0),
        (-0.0, (-1.0, -2.0), 0.0),
    ]
    return cases


@pytest.mark.npu
def test_index_add_fp16_exact_redteam_regressions():
    device = get_device()
    for init_val, vals, alpha in _fp16_exact_redteam_cases():
        base = torch.full((2, 64), init_val, dtype=torch.float16, device=device)
        base[1].fill_(-0.0)
        idx = torch.zeros((len(vals),), dtype=torch.int32, device=device)
        src = torch.tensor(vals, dtype=torch.float16, device=device).unsqueeze(1).expand(len(vals), 64).contiguous()
        out = index_add(base, 0, idx, src, alpha=alpha, deterministic=True)
        exp_scalar = ref.fp16_exact_scalar_tensor(init_val, list(vals), alpha)
        if bool(torch.isnan(exp_scalar)):
            ref.check_true(bool(torch.isnan(out[0]).all()), f'fp16_exact nan init={init_val} alpha={alpha}')
        else:
            ref.assert_bitwise_equal(out[0], exp_scalar.expand(64), label=f'fp16_exact init={init_val} alpha={alpha}')
        ref.assert_bitwise_equal(out[1], torch.full((64,), -0.0, dtype=torch.float16), label='fp16_untouched_nz')

    h2_base = torch.full((2, 4), -65504.0, dtype=torch.float16, device=device)
    h2_idx = torch.zeros((262144,), dtype=torch.int32, device=device)
    h2_src = torch.full((262144, 4), 32768.0, dtype=torch.float16, device=device)
    h2_out = index_add(h2_base, 0, h2_idx, h2_src, alpha=2.0**-17, deterministic=True)
    ref.assert_bitwise_equal(h2_out[0], torch.full((4,), 32.0, dtype=torch.float16), label='fp16_h2_sh39')

    for vals in ((0.0, 1.0), (2.0, -1.0), (2.0, 1.0)):
        b_cpu = torch.zeros((1, 4), dtype=torch.float32)
        i_cpu = torch.zeros((2,), dtype=torch.int64)
        s_cpu = torch.tensor(vals, dtype=torch.float32).unsqueeze(1).expand(2, 4).contiguous()
        pt_ref = b_cpu.index_add(0, i_cpu, s_cpu, alpha=float('inf'))
        out_f16 = index_add(
            b_cpu.half().to(device), 0, i_cpu.int().to(device), s_cpu.half().to(device), alpha=float('inf')
        )
        if bool(torch.isnan(pt_ref).all()):
            ref.check_true(bool(torch.isnan(out_f16).all()), f'fp16_vs_pytorch_nan vals={vals}')
        else:
            ref.assert_bitwise_equal(out_f16, pt_ref.half(), label=f'fp16_vs_pytorch_inf vals={vals}')


@pytest.mark.npu
def test_index_add_rejects_fractal_nz():
    device = get_device()
    base_nz = ref.make_fractal_nz(torch.zeros((32, 64), dtype=torch.bfloat16, device=device))
    src_nd = torch.ones((16, 64), dtype=torch.bfloat16, device=device)
    src_nz = ref.make_fractal_nz(src_nd)
    idx = torch.zeros((16,), dtype=torch.int32, device=device)
    with pytest.raises(ValueError, match='physical format'):
        index_add(base_nz, 0, idx, src_nd)
    with pytest.raises(ValueError, match='physical format'):
        index_add_inplace(base_nz, 0, idx, src_nd)
    with pytest.raises(ValueError, match='physical format'):
        index_add(torch.zeros((32, 64), dtype=torch.bfloat16, device=device), 0, idx, src_nz)
    for dt in (torch.float16, torch.bfloat16, torch.float32):
        b = torch.zeros((2, 4), dtype=dt, device=device)
        s = torch.zeros((1, 4), dtype=dt, device=device)
        i = torch.zeros((1,), dtype=torch.int32, device=device)
        for bad_alpha in (1e40, -1e40):
            with pytest.raises(ValueError, match='overflows float32'):
                index_add(b, 0, i, s, alpha=bad_alpha)
    s1 = ref.make_data_tensor((4, 8), torch.float32, device, seed=19).t()[:, :1]
    ref.verify_fake_stride_parity(
        index_add,
        (s1, 0, torch.zeros((2,), dtype=torch.int32, device=device), torch.ones((2, 1), device=device)),
        label='ia_s1',
    )


@pytest.mark.npu
def test_index_add_grouped_alpha_and_path_consistency():
    device = get_device()
    big = float.fromhex('0x1.4p+127')
    mid = float.fromhex('0x1.8p+127')
    idx = torch.zeros((2,), dtype=torch.int32, device=device)
    for dtype in (torch.float32, torch.bfloat16):
        s_big = torch.full((2, 8), big, dtype=dtype, device=device)
        out0 = index_add(torch.ones((1, 8), dtype=dtype, device=device), 0, idx, s_big, alpha=0.0, deterministic=True)
        ref.assert_bitwise_equal(out0, torch.ones((1, 8), dtype=dtype), label=f'alpha0_{dtype}')
        outq = index_add(torch.zeros((1, 8), dtype=dtype, device=device), 0, idx, s_big, alpha=0.25, deterministic=True)
        ref.assert_bitwise_equal(outq, torch.full((1, 8), float.fromhex('0x1.4p+126'), dtype=dtype), label=f'q_{dtype}')
        out_inf = index_add(
            torch.full((1, 8), float('inf'), dtype=dtype, device=device), 0, idx, -s_big, alpha=1.0, deterministic=True
        )
        ref.assert_bitwise_equal(out_inf, torch.full((1, 8), float('inf'), dtype=dtype), label=f'inf_{dtype}')
    for cols in (63, 64):
        b = torch.full((1, cols), mid, dtype=torch.bfloat16, device=device)
        s = torch.full((2, cols), -big, dtype=torch.bfloat16, device=device)
        out = index_add(b, 0, idx, s, alpha=1.0, deterministic=True)
        ref.assert_bitwise_equal(
            out, torch.full((1, cols), float.fromhex('-0x1.0p+127'), dtype=torch.bfloat16), label=f'cons_{cols}'
        )
        nz = index_add(
            torch.full((1, cols), -0.0, dtype=torch.bfloat16, device=device),
            0,
            torch.zeros((1,), dtype=torch.int32, device=device),
            torch.full((1, cols), -0.0, dtype=torch.bfloat16, device=device),
            alpha=1.0,
            deterministic=True,
        )
        ref.assert_bitwise_equal(nz, torch.full((1, cols), -0.0, dtype=torch.bfloat16), label=f'nz_{cols}')


@pytest.mark.npu
def test_index_add_storage_offset_and_guard():
    device = get_device()
    backing = ref.make_data_tensor((16 * 32 + 12,), torch.float32, device, seed=5)
    snap = backing.cpu().clone()
    end = 5 + 16 * 32
    view = backing[slice(5, end)].view(16, 32)
    idx = (torch.arange(48, dtype=torch.int32, device=device) * 3) % 16
    src = ref.make_data_tensor((48, 32), torch.float32, device, seed=6, scale=0.1)
    expected = ref.index_add_golden(view, 0, idx, src, alpha=1.0)
    index_add_inplace(view, 0, idx, src)
    ref.assert_accum_close(view, expected, torch.float32, max_hits=10, label='offset')
    ref.assert_bitwise_equal(backing[:5], snap[:5], label='guard_lo')
    ref.assert_bitwise_equal(backing[slice(end, None)], snap[slice(end, None)], label='guard_hi')

    shared = ref.make_data_tensor((256,), torch.float32, device, seed=7, scale=0.25)
    dst_s = shared[:128].view(4, 32)
    src_s = shared[128:256].view(4, 32)
    idx_s = torch.tensor([3, 1, 0, 2], dtype=torch.int32, device=device)
    _index_add_inplace_fake(dst_s, 0, idx_s, src_s, 1.0, True)
    exp_s = ref.index_add_golden(dst_s, 0, idx_s, src_s, alpha=1.0)
    index_add_inplace(dst_s, 0, idx_s, src_s, alpha=1.0, deterministic=True)
    ref.assert_accum_close(dst_s, exp_s, torch.float32, max_hits=1, label='shared_disjoint_slices')

    raw = torch.zeros((64,), dtype=torch.int8, device=device)
    dst_m = raw[:16].view(torch.float16).view(4, 2)
    dst_m.copy_(ref.make_data_tensor((4, 2), torch.float16, device, seed=8, scale=0.25))
    idx_m = raw[16:48].view(torch.int64)
    idx_m.copy_(torch.tensor([3, 1, 0, 2], dtype=torch.int64, device=device))
    src_m = ref.make_data_tensor((4, 2), torch.float16, device, seed=9, scale=0.25)
    _index_add_inplace_fake(dst_m, 0, idx_m, src_m, 1.0, True)
    exp_m = ref.index_add_golden(dst_m, 0, idx_m, src_m, alpha=1.0)
    index_add_inplace(dst_m, 0, idx_m, src_m, alpha=1.0, deterministic=True)
    ref.assert_accum_close(dst_m, exp_m, torch.float16, max_hits=1, label='shared_mixed_idx_disjoint')
    dst_ov = raw[14:30].view(torch.float16).view(4, 2)
    for fn in (index_add_inplace, _index_add_inplace_fake):
        with pytest.raises(ValueError, match='overlap other input tensors'):
            fn(dst_ov, 0, idx_m, src_m, 1.0, True)


def _make_invalid_index_add_extra(kind: str, base, idx, src, device: torch.device):
    b_i32 = torch.zeros((8,), dtype=torch.int32, device=device)
    s_i32 = torch.ones((4,), dtype=torch.int32, device=device)
    builders = {
        'bad_alpha_type': lambda: (base, 0, idx, src, 'bad', False, False),
        'bool_alpha': lambda: (base, 0, idx, src, True, False, False),
        'bad_det': lambda: (base, 0, idx, src, 1.0, 'yes', False),
        'shape_mismatch': lambda: (
            base,
            0,
            idx,
            torch.randn((5, 16), dtype=torch.float32, device=device),
            1.0,
            False,
            False,
        ),
        'dim_oob': lambda: (base, 2, idx, src, 1.0, False, False),
        'bad_dim_type': lambda: (base, '0', idx, src, 1.0, False, False),
        'overlap_inplace': lambda: (base, 0, idx, base[:4], 1.0, False, True),
        'overlap_idx_inplace': lambda: (b_i32, 0, b_i32[:4], s_i32, 1, False, True),
        'empty_target_axis': lambda: (
            torch.empty((0, 4), dtype=torch.float32, device=device),
            0,
            torch.zeros((2,), dtype=torch.int32, device=device),
            torch.ones((2, 4), dtype=torch.float32, device=device),
            1.0,
            False,
            False,
        ),
        'rank_9': lambda: (
            torch.zeros((1,) * 9, dtype=torch.float32, device=device),
            0,
            torch.zeros((1,), dtype=torch.int32, device=device),
            torch.zeros((1,) * 9, dtype=torch.float32, device=device),
            1.0,
            False,
            False,
        ),
        'idx_2d': lambda: (base, 0, torch.zeros((2, 2), dtype=torch.int32, device=device), src, 1.0, False, False),
    }
    return builders.get(kind)()


def _make_invalid_index_add_inputs(kind: str, device: torch.device):
    base = torch.randn((8, 16), dtype=torch.float32, device=device)
    idx = torch.zeros((4,), dtype=torch.int32, device=device)
    src = torch.randn((4, 16), dtype=torch.float32, device=device)
    builders = {
        'cpu_self': lambda: (base.cpu(), 0, idx, src, 1.0, False, False),
        'noncontig_self': lambda: (base.t(), 0, idx, src, 1.0, False, False),
        'noncontig_idx': lambda: (
            base,
            0,
            torch.arange(8, dtype=torch.int32, device=device)[::2],
            src,
            1.0,
            False,
            False,
        ),
        'noncontig_src': lambda: (
            base,
            0,
            idx,
            torch.randn((16, 4), dtype=torch.float32, device=device).t(),
            1.0,
            False,
            False,
        ),
        'bad_dtype': lambda: (base.bool(), 0, idx, src.bool(), 1.0, False, False),
        'dtype_mismatch': lambda: (base, 0, idx, src.half(), 1.0, False, False),
        'bad_idx_dtype': lambda: (base, 0, idx.float(), src, 1.0, False, False),
        'non_int_alpha': lambda: (base.int(), 0, idx, src.int(), 1.5, False, False),
        'int32_alpha_oob': lambda: (base.int(), 0, idx, src.int(), 1 << 31, False, False),
        'int64_alpha_oob': lambda: (base.long(), 0, idx, src.long(), 1.0e30, False, False),
    }
    fn = builders.get(kind)
    return fn() if fn is not None else _make_invalid_index_add_extra(kind, base, idx, src, device)


@pytest.mark.npu
@pytest.mark.parametrize(
    ('kind', 'exc'),
    [
        ('cpu_self', ValueError),
        ('noncontig_self', ValueError),
        ('noncontig_idx', ValueError),
        ('bad_dtype', TypeError),
        ('dtype_mismatch', TypeError),
        ('bad_idx_dtype', TypeError),
        ('non_int_alpha', ValueError),
        ('int32_alpha_oob', ValueError),
        ('int64_alpha_oob', ValueError),
        ('bad_alpha_type', (TypeError, RuntimeError)),
        ('bad_det', (TypeError, RuntimeError)),
        ('shape_mismatch', ValueError),
        ('dim_oob', IndexError),
        ('bad_dim_type', (TypeError, RuntimeError)),
        ('overlap_inplace', ValueError),
        ('overlap_idx_inplace', ValueError),
        ('empty_target_axis', IndexError),
        ('rank_9', ValueError),
        ('idx_2d', ValueError),
        ('bool_alpha', (TypeError, RuntimeError)),
        ('noncontig_src', ValueError),
    ],
)
def test_index_add_validation(kind, exc):
    base, dim, idx, src, alpha, det, inplace = _make_invalid_index_add_inputs(kind, get_device())
    fns = (index_add_inplace, _index_add_inplace_fake) if inplace else (index_add, _index_add_fake)
    for fn in fns:
        with pytest.raises(exc):
            fn(base, dim, idx, src, alpha, det)


@pytest.mark.npu
def test_index_add_registration_and_fake(monkeypatch):
    device = get_device()
    base, idx, src = _make_inputs((32, 64), 0, 64, torch.bfloat16, torch.int32, device)
    kw = {'alpha': 1.0, 'deterministic': False}
    torch.library.opcheck(index_add, (base, 0, idx, src), kwargs=kw, test_utils=('test_schema', 'test_faketensor'))
    torch.library.opcheck(
        index_add_inplace, (base.clone(), 0, idx, src), kwargs=kw, test_utils=('test_schema', 'test_faketensor')
    )

    def make_fake():
        fb = torch.empty((32, 64), dtype=torch.bfloat16, device='npu')
        fi = torch.empty((64,), dtype=torch.int32, device='npu')
        fs = torch.empty((64, 64), dtype=torch.bfloat16, device='npu')
        return (fb, 0, fi, fs), kw

    ref.verify_fake_isolation(
        index_add, 'cann_ops_tilelang.tensor.index_add', '_index_add_impl', make_fake, monkeypatch
    )
    ref.verify_fake_isolation(
        index_add_inplace, 'cann_ops_tilelang.tensor.index_add', '_index_add_impl', make_fake, monkeypatch
    )


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
@pytest.mark.parametrize('inplace', [False, True], ids=['out_of_place', 'inplace'])
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float32], ids=['bf16', 'f32'])
@torch.inference_mode()
def test_index_add_compile(inplace, dtype):
    device = get_device()
    op = index_add_inplace if inplace else index_add
    compiled = torch.compile(op, backend='npugraph_ex', fullgraph=True, dynamic=False)
    base, idx, src = _make_inputs((32, 128), 0, 128, dtype, torch.int32, device, seed=0)
    for step in range(3):
        if step == 1:
            nb, ni, ns = _make_inputs((32, 128), 0, 128, dtype, torch.int32, device, seed=1)
            base.copy_(nb)
            idx.copy_(ni)
            src.copy_(ns)
        elif step == 2:
            base, idx, src = _make_inputs((32, 128), 0, 128, dtype, torch.int32, device, seed=2)
        expected = ref.index_add_golden(base, 0, idx, src, alpha=1.0)
        res = compiled(base, 0, idx, src)
        ref.assert_accum_close(base if inplace else res, expected, dtype, max_hits=16, label=f'step={step}')


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
def test_index_add_compile_replay_and_model():
    device = get_device()
    base, idx, src = _make_inputs((32, 128), 0, 128, torch.float32, torch.int32, device)

    def model(dst, ind, val):
        index_add_inplace(dst, 0, ind, val)
        return dst.sum()

    def step_prepare(step):
        _ = step
        src.mul_(0.5)
        return (base, idx, src), ref.index_add_golden(base, 0, idx, src, alpha=1.0)

    def check_step(out, args, expected, step):
        ref.assert_accum_close(args[0], expected, torch.float32, max_hits=16, label=f'ia_replay={step}')
        torch.testing.assert_close(out.cpu().double(), expected.sum(), atol=1e-2, rtol=1e-4)

    ref.verify_model_replay(model, step_prepare, check_step)


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
@torch.inference_mode()
def test_index_add_compile_offset_switch():
    device = get_device()
    compiled = torch.compile(index_add_inplace, backend='npugraph_ex', fullgraph=True, dynamic=False)
    backing = ref.make_data_tensor((64 * 128 + 32,), torch.bfloat16, device, seed=14, scale=0.25)
    idx = (torch.arange(128, dtype=torch.int32, device=device) * 5) % 64
    src = ref.make_data_tensor((128, 128), torch.bfloat16, device, seed=15, scale=0.1)
    for off in (16, 1, 0, 1):
        view = backing[slice(off, off + 64 * 128)].view(64, 128)
        snap_lo = backing[:off].cpu().clone()
        snap_hi = backing[slice(off + 64 * 128, None)].cpu().clone()
        exp = ref.index_add_golden(view, 0, idx, src, alpha=1.0)
        compiled(view, 0, idx, src)
        ref.assert_accum_close(view, exp, torch.bfloat16, max_hits=16, label=f'off={off}')
        ref.assert_bitwise_equal(backing[:off], snap_lo, label=f'lo={off}')
        ref.assert_bitwise_equal(backing[slice(off + 64 * 128, None)], snap_hi, label=f'hi={off}')


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
@torch.inference_mode()
def test_index_add_compile_core_config(monkeypatch):
    device = get_device()
    base_init, idx, src = _make_inputs((32, 128), 0, 192, torch.bfloat16, torch.int32, device)
    expected = ref.index_add_golden(base_init, 0, idx, src, alpha=1.0)
    work = base_init.clone()

    def make_args():
        work.copy_(base_init)
        return (work, 0, idx, src), {}, expected

    def check_res(result, args, exp, label):
        ref.check_true(result is None, f'{label}: expected None')
        ref.assert_accum_close(args[0], exp, torch.bfloat16, max_hits=16, label=label)

    ref.verify_core_reconfig(index_add_inplace, make_args, check_res, monkeypatch)


@pytest.mark.npu
@pytest.mark.benchmark
@pytest.mark.parametrize(
    'params',
    [
        {
            'case': 'GS09',
            'rows': 4096,
            'cols': 4096,
            'm': 24576,
            'dtype': 'f32',
            'idx_dtype': 'i32',
            'pattern': 'uniform',
        },
        {'case': 'GS11', 'rows': 16160, 'cols': 7168, 'm': 8192, 'dtype': 'f32', 'idx_dtype': 'i64', 'pattern': 'zipf'},
        {
            'case': 'GS10',
            'rows': 4096,
            'cols': 5120,
            'm': 24576,
            'dtype': 'bf16',
            'idx_dtype': 'i32',
            'pattern': 'uniform',
        },
        {
            'case': 'GS12',
            'rows': 4096,
            'cols': 4096,
            'm': 2048,
            'dtype': 'f32',
            'idx_dtype': 'i32',
            'pattern': 'uniform',
        },
        {'case': 'GS08', 'rows': 32, 'cols': 4096, 'm': 192, 'dtype': 'f32', 'idx_dtype': 'i32', 'pattern': 'uniform'},
    ],
    ids=make_param_id,
)
def test_index_add_benchmark(benchmark_timer, benchmark_record, params):
    device = get_device()
    dtype = ref.DTYPES.get(params.get('dtype'))
    idx_dtype = ref.IDX_DTYPES.get(params.get('idx_dtype'))
    rows, cols, m = params.get('rows'), params.get('cols'), params.get('m')
    base, idx, src = _make_inputs((rows, cols), 0, m, dtype, idx_dtype, device, pattern=params.get('pattern'))
    index_add_inplace(base, 0, idx, src)
    time_us = benchmark_timer(lambda: index_add_inplace(base, 0, idx, src))
    total_bytes = (m + rows * 2) * cols * base.element_size() + m * idx.element_size()
    benchmark_record(
        kernel='index_add',
        operation='inplace',
        params=params,
        time_us=time_us,
        bandwidth_gbs=total_bytes / time_us / 1e3,
    )
