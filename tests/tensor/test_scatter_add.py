# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import pytest
import torch

from cann_ops_tilelang import scatter_add, scatter_add_inplace
from cann_ops_tilelang.config import get_device
from cann_ops_tilelang.tensor.scatter_add import _scatter_add_fake, _scatter_add_inplace_fake
from tests.tensor import indexing_ref as ref
from tests.tensor.indexing_ref import graph_test_env as graph_test_env
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level


def _sa_case(self_shape, idx_shape, src_shape, dim, dtype, idx_dtype='i64', det=False, inplace=False, pattern='zipf'):
    return {
        'self_shape': self_shape,
        'idx_shape': idx_shape,
        'src_shape': src_shape,
        'dim': dim,
        'dtype': dtype,
        'idx_dtype': idx_dtype,
        'det': det,
        'inplace': inplace,
        'pattern': pattern,
    }


_L0_CASES = (
    _sa_case((16, 512), (16, 4096), (16, 4096), 1, 'f32', 'i32', inplace=True, pattern='zipf'),
    _sa_case((32, 64), (32, 24), (32, 24), 1, 'f32', 'i64', det=True, inplace=False),
    _sa_case((256, 128), (256, 16), (256, 16), 1, 'f32', 'i64', inplace=True),
    _sa_case((64, 64), (64, 32), (64, 32), 1, 'i32', 'i32', inplace=False),
    _sa_case((32, 64), (32, 24), (32, 24), 1, 'i64', 'i64', inplace=True),
    _sa_case((3, 8, 5), (2, 6, 4), (3, 7, 5), 0, 'f32', 'i32', inplace=False),
    _sa_case((3, 8, 5), (2, 6, 4), (2, 6, 4), 1, 'bf16', 'i64', det=True, inplace=True),
    _sa_case((4, 6, 8), (4, 6, 6), (4, 6, 6), -1, 'f16', 'i32', inplace=False),
    _sa_case(
        (2, 1, 1, 1, 1, 1, 3, 4), (2, 1, 1, 1, 1, 1, 2, 3), (2, 1, 1, 1, 1, 1, 2, 3), 7, 'i32', 'i32', inplace=True
    ),
    _sa_case((), (), (), 0, 'f32', 'i32', inplace=True),
    _sa_case((8, 16), (8, 0), (8, 4), 1, 'f32', 'i64', inplace=False),
    _sa_case((0, 16), (0, 4), (0, 4), 1, 'bf16', 'i32', inplace=True),
)

_L1_EXTRA = (
    _sa_case((8, 1024), (8, 4096), (8, 4096), 1, 'f32', 'i64', inplace=True, pattern='zipf'),
    _sa_case((8, 512), (8, 6144), (8, 6144), 1, 'f32', 'i64', inplace=True, pattern='zipf'),
    _sa_case((4, 1024), (4, 4096), (4, 4096), 1, 'f32', 'i32', inplace=False, pattern='zipf'),
    _sa_case((64, 128), (64, 24), (64, 24), 1, 'bf16', 'i32', inplace=True),
    _sa_case((64, 128), (64, 24), (64, 24), 1, 'f16', 'i64', det=True, inplace=False),
    _sa_case((19,), (35,), (40,), 0, 'i64', 'i32', inplace=True),
)

_L2_EXTRA = (
    _sa_case((16, 1024), (16, 8192), (16, 8192), 1, 'f32', 'i32', inplace=True, pattern='zipf'),
    _sa_case((512, 384), (512, 6), (512, 6), 1, 'f32', 'i64', inplace=True),
    _sa_case((2, 4, 6, 8, 3), (2, 3, 5, 4, 2), (2, 4, 5, 6, 3), -2, 'bf16', 'i64', det=True, inplace=False),
)


def _make_inputs(self_shape, idx_shape, src_shape, dim, dtype, idx_dtype, device, seed=0, pattern='zipf'):
    scale = 0.0625 if dtype in (torch.bfloat16, torch.float16) else 0.125
    base = ref.make_data_tensor(self_shape, dtype, device, seed=seed, scale=scale)
    src = ref.make_data_tensor(src_shape, dtype, device, seed=seed + 1, scale=scale * 0.5)
    if len(self_shape) == 0:
        return base, torch.zeros((), dtype=idx_dtype, device=device), src
    axis = dim + len(self_shape) if dim < 0 else dim
    high = max(1, self_shape[axis])
    if pattern == 'zipf':
        idx = ref.make_zipf_index(idx_shape, high, idx_dtype, device, seed=seed)
    else:
        total = 1
        for s in idx_shape:
            total *= s
        raw = (torch.arange(total, dtype=torch.int64) * 13 + seed * 7) % high
        idx = raw.reshape(idx_shape).to(idx_dtype).to(device)
    return base, idx, src


def test_scatter_add_reference_and_negative_control():
    base = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float32)
    idx = torch.tensor([[0, 0, 2]], dtype=torch.int32)
    src = torch.tensor([[0.5, 1.5, 2.0]], dtype=torch.float32)
    expected = ref.scatter_add_golden(base, 1, idx, src)
    ref.assert_accum_close(torch.tensor([[3.0, 2.0, 5.0]], dtype=torch.float32), expected, torch.float32)
    ref.verify_accum_negative_controls(expected)


@pytest.mark.npu
@pytest.mark.parametrize(
    'params', ref.select_level_cases(get_test_level(), _L0_CASES, _L1_EXTRA, _L2_EXTRA), ids=make_param_id
)
def test_scatter_add_precision(params):
    device = get_device()
    dtype = ref.DTYPES.get(params.get('dtype'))
    idx_dtype = ref.IDX_DTYPES.get(params.get('idx_dtype'))
    dim, det, inplace = params.get('dim'), params.get('det'), params.get('inplace')
    self_shape, idx_shape = params.get('self_shape'), params.get('idx_shape')
    base, idx, src = _make_inputs(
        self_shape, idx_shape, params.get('src_shape'), dim, dtype, idx_dtype, device, pattern=params.get('pattern')
    )
    base_orig, idx_orig, src_orig = base.cpu().clone(), idx.cpu().clone(), src.cpu().clone()
    expected = ref.scatter_add_golden(base, dim, idx, src)
    max_hits = max(1, idx_shape[dim] if len(idx_shape) > 0 else 1)
    if inplace:
        ptr_before = base.data_ptr()
        ret = scatter_add_inplace(base, dim, idx, src, deterministic=det)
        ref.check_true(ret is None and base.data_ptr() == ptr_before, 'inplace contract broken')
        actual = base
    else:
        actual = scatter_add(base, dim, idx, src, deterministic=det)
        ref.assert_bitwise_equal(base, base_orig, label='base_ro')
    ref.assert_accum_close(actual, expected, dtype, max_hits=max_hits, label='scatter_add')
    ref.assert_bitwise_equal(idx, idx_orig, label='idx_ro')
    ref.assert_bitwise_equal(src, src_orig, label='src_ro')


@pytest.mark.npu
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32], ids=['bf16', 'f16', 'f32'])
def test_scatter_add_deterministic_repeatability(dtype):
    device = get_device()
    base, idx, src = _make_inputs((16, 64), (16, 128), (16, 128), 1, dtype, torch.int32, device, seed=7)
    runs = [scatter_add(base, 1, idx, src, deterministic=True) for _ in range(3)]
    for run in runs[1:]:
        ref.assert_bitwise_equal(run, runs[0], label='det_repeat')
    ref.assert_accum_close(runs[0], ref.scatter_add_golden(base, 1, idx, src), dtype, max_hits=128, label='det')


@pytest.mark.npu
@pytest.mark.parametrize(
    ('self_shape', 'idx_shape'),
    [((8, 16), (8, 8)), ((16, 512), (16, 4096))],
    ids=['small_coreseq', 'large_ub_hist'],
)
def test_scatter_add_near_bound_finiteness_and_overflow(self_shape, idx_shape):
    device = get_device()
    rows, dst_cols = self_shape
    k_len = idx_shape[1]
    base_f32 = torch.full(self_shape, 2.0e38, dtype=torch.float32, device=device)
    idx = torch.arange(k_len, dtype=torch.int32, device=device).remainder(dst_cols).unsqueeze(0).expand(rows, k_len)
    idx = idx.contiguous()
    src_f32 = torch.zeros(idx_shape, dtype=torch.float32, device=device)
    src_f32[:, slice(0, min(dst_cols, k_len))].fill_(1.0e38)
    out_f32 = scatter_add(base_f32, 1, idx, src_f32, deterministic=False)
    ref.check_true(bool(torch.isfinite(out_f32).all()), 'near-FLT_MAX scatter_add produced non-finite values')
    ref.assert_accum_close(out_f32, ref.scatter_add_golden(base_f32, 1, idx, src_f32), torch.float32, max_hits=16)

    base_ov = torch.full(self_shape, 2.5e38, dtype=torch.float32, device=device)
    src_ov = torch.zeros(idx_shape, dtype=torch.float32, device=device)
    src_ov[:, 0].fill_(2.5e38)
    out_ov = scatter_add(base_ov, 1, idx, src_ov, deterministic=False)
    ref.check_true(bool(torch.isposinf(out_ov[:, 0]).all()), 'true FP32 overflow must remain +Inf')
    ref.check_true(not bool(torch.isnan(out_ov).any()), 'true FP32 overflow must not produce NaN')

    base_f16 = torch.full((8, 16), 50000.0, dtype=torch.float16, device=device)
    idx_f16 = torch.zeros((8, 4), dtype=torch.int32, device=device)
    src_f16 = torch.zeros((8, 4), dtype=torch.float16, device=device)
    src_f16[:, 0].fill_(30000.0)
    src_f16[:, 1].fill_(-30000.0)
    out_f16 = scatter_add(base_f16, 1, idx_f16, src_f16, deterministic=True)
    ref.check_true(bool(torch.isfinite(out_f16).all()), 'FP16 internal FP32 cancel must stay finite')
    ref.assert_accum_close(out_f16, ref.scatter_add_golden(base_f16, 1, idx_f16, src_f16), torch.float16, max_hits=4)


@pytest.mark.npu
@pytest.mark.parametrize('det', [False, True], ids=['nondet', 'det'])
def test_scatter_add_fp16_overflow_boundary(det):
    device = get_device()
    rows = len(ref.FP16_BOUNDARY_CASES)
    base = torch.zeros((rows, 4), dtype=torch.float16, device=device)
    src = torch.zeros((rows, 4), dtype=torch.float16, device=device)
    idx = torch.zeros((rows, 4), dtype=torch.int32, device=device)
    for r, (init_val, deltas) in enumerate(ref.FP16_BOUNDARY_CASES):
        base[r, 0] = init_val
        for k, delta in enumerate(deltas):
            src[r, k] = delta
    out = scatter_add(base, 1, idx, src, deterministic=det)
    ref.assert_accum_close(out, ref.scatter_add_golden(base, 1, idx, src), torch.float16, max_hits=4)
    ref.check_true(bool(torch.isfinite(out[:3, 0]).all()), 'strictly sub-65520 FP16 cases must stay finite')
    ref.check_true(bool(torch.isposinf(out[3:5, 0]).all()) and bool(torch.isneginf(out[5, 0]).all()), 'true overflow')
    ref.check_true(bool(torch.isposinf(out[6, 0]).all()), '+Inf - 65504 must stay +Inf without NaN pollution')


@pytest.mark.npu
def test_scatter_add_ub_hist_special_values():
    device = get_device()
    base = torch.full((16, 512), -0.0, dtype=torch.float32, device=device)
    idx = torch.full((16, 4096), 5, dtype=torch.int32, device=device)
    idx[:, 0] = 0
    idx[:, 1] = 1
    idx[:, 2] = 2
    idx[:, 3] = 3
    idx[:, 4] = 4
    idx[:, 5] = 4
    src = torch.full((16, 4096), -0.0, dtype=torch.float32, device=device)
    src[:, 0] = float('nan')
    src[:, 1] = float('inf')
    src[:, 2] = float('-inf')
    src[:, 3] = 0.0
    src[:, 4] = 1.0
    src[:, 5] = -1.0
    out = scatter_add(base, 1, idx, src, deterministic=False)
    ref.check_true(bool(torch.isnan(out[:, 0]).all()), 'ub_hist must preserve NaN')
    ref.check_true(bool(torch.isposinf(out[:, 1]).all()), 'ub_hist must preserve +Inf')
    ref.check_true(bool(torch.isneginf(out[:, 2]).all()), 'ub_hist must preserve -Inf')
    ref.assert_bitwise_equal(out[:, 3:5], torch.zeros((16, 2), dtype=torch.float32), label='ub_hist_pos_zero')
    ref.assert_bitwise_equal(out[:, 5:], torch.full((16, 507), -0.0, dtype=torch.float32), label='ub_hist_neg_zero')


@pytest.mark.npu
def test_scatter_add_full_loop_coverage():
    device = get_device()
    h_base = ref.make_data_tensor((4, 128), torch.float32, device, seed=21, scale=0.1)
    h_idx = ref.make_zipf_index((4, 160000), 128, torch.int32, device, seed=22)
    h_src = ref.make_data_tensor((4, 160000), torch.float32, device, seed=23, scale=0.01)
    h_exp = ref.scatter_add_golden(h_base, 1, h_idx, h_src)
    ref.assert_accum_close(
        scatter_add(h_base, 1, h_idx, h_src, deterministic=False),
        h_exp,
        torch.float32,
        max_hits=160000,
        label='hist_pp',
    )
    i_base = ref.make_data_tensor((1024, 64), torch.float32, device, seed=24, scale=0.1)
    i_idx = ref.make_zipf_index((1024, 64), 64, torch.int64, device, seed=25)
    i_src = ref.make_data_tensor((1024, 64), torch.float32, device, seed=26, scale=0.1)
    i_exp = ref.scatter_add_golden(i_base, 1, i_idx, i_src)
    ref.assert_accum_close(
        scatter_add(i_base, 1, i_idx, i_src, deterministic=False), i_exp, torch.float32, max_hits=64, label='ilp4_full'
    )


@pytest.mark.npu
def test_scatter_add_fp16_midpoint_negzero_and_3d():
    device = get_device()
    base = torch.tensor(
        [[32768.0, 65472.0, 2.0, -0.0, -0.0]],
        dtype=torch.float16,
        device=device,
    )
    idx = torch.tensor([[0, 0, 1, 1, 2, 2, 3]], dtype=torch.int32, device=device)
    src = torch.tensor([[16.0, 2.0**-24, 16.0, 2.0**-24, 2.0**-10, 2.0**-24, -0.0]], dtype=torch.float16, device=device)
    out = scatter_add(base, 1, idx, src, deterministic=True)
    expected = torch.stack(
        [
            ref.fp16_exact_scalar_tensor(32768.0, [16.0, 2.0**-24]),
            ref.fp16_exact_scalar_tensor(65472.0, [16.0, 2.0**-24]),
            ref.fp16_exact_scalar_tensor(2.0, [2.0**-10, 2.0**-24]),
            ref.fp16_exact_scalar_tensor(-0.0, [-0.0]),
            torch.tensor(-0.0, dtype=torch.float16),
        ]
    ).unsqueeze(0)
    ref.assert_bitwise_equal(out, expected, label='fp16_midpoint_negzero')

    b3 = torch.full((2, 3, 2), -0.0, dtype=torch.float16, device=device)
    b3[:, 0, :] = 65504.0
    i3 = torch.zeros((2, 2, 2), dtype=torch.int32, device=device)
    s3 = torch.zeros((2, 2, 2), dtype=torch.float16, device=device)
    s3[:, 0, :] = 16.0
    s3[:, 1, :] = -(2.0**-24)
    o3 = scatter_add(b3, 1, i3, s3, deterministic=True)
    ref.assert_bitwise_equal(o3[:, 0, :], torch.full((2, 2), 65504.0, dtype=torch.float16), label='fp16_3d_hit')
    ref.assert_bitwise_equal(o3[:, 1:, :], torch.full((2, 2, 2), -0.0, dtype=torch.float16), label='fp16_3d_negzero')

    vals_cancel = [65504.0] * 17 + [-65504.0] * 16 + [16.0, -(2.0**-24)]
    bc = torch.zeros((1, 2), dtype=torch.float16, device=device)
    ic_t = torch.zeros((1, len(vals_cancel)), dtype=torch.int32, device=device)
    sc_t = torch.tensor([vals_cancel], dtype=torch.float16, device=device)
    oc = scatter_add(bc, 1, ic_t, sc_t, deterministic=True)
    ref.assert_bitwise_equal(oc[0, 0], torch.tensor(65504.0, dtype=torch.float16), label='fp16_cancel_17')
    s0 = scatter_add(
        torch.tensor(65504.0, dtype=torch.float16, device=device),
        0,
        torch.tensor(0, dtype=torch.int32, device=device),
        torch.tensor(-32.0, dtype=torch.float16, device=device),
    )
    ref.assert_bitwise_equal(s0, torch.tensor(65472.0, dtype=torch.float16), label='fp16_0d')


@pytest.mark.npu
def test_scatter_add_noncontiguous_and_offset():
    device = get_device()
    backing = ref.make_data_tensor((16 * 12 + 10,), torch.float32, device, seed=3)
    snap = backing.cpu().clone()
    end = 3 + 16 * 12
    view = backing[slice(3, end)].view(16, 12).t()
    idx = ref.make_zipf_index((12, 8), 16, torch.int64, device, seed=4)
    src = ref.make_data_tensor((8, 12), torch.float32, device, seed=5, scale=0.1).t()
    expected = ref.scatter_add_golden(view, 1, idx, src)
    scatter_add_inplace(view, 1, idx, src)
    ref.assert_accum_close(view, expected, torch.float32, max_hits=16, label='noncontig')
    ref.assert_bitwise_equal(backing[:3], snap[:3], label='guard_lo')
    ref.assert_bitwise_equal(backing[slice(end, None)], snap[slice(end, None)], label='guard_hi')

    buf = ref.make_data_tensor((8, 16), torch.float32, device, seed=6, scale=0.2)
    col_dst, col_src = buf[:, :8], buf[:, 8:]
    col_idx = ref.make_zipf_index((8, 8), 8, torch.int64, device, seed=7)
    col_exp = ref.scatter_add_golden(col_dst, 1, col_idx, col_src)
    scatter_add_inplace(col_dst, 1, col_idx, col_src)
    ref.assert_accum_close(col_dst, col_exp, torch.float32, max_hits=8, label='disjoint_col_slice')

    buf2 = ref.make_data_tensor((8, 16), torch.float32, device, seed=8, scale=0.2)
    ev_dst, od_src = buf2[:, ::2], buf2[:, 1::2]
    ev_exp = ref.scatter_add_golden(ev_dst, 1, col_idx, od_src)
    scatter_add_inplace(ev_dst, 1, col_idx, od_src)
    ref.assert_accum_close(ev_dst, ev_exp, torch.float32, max_hits=8, label='disjoint_strided_slice')


@pytest.mark.npu
def test_scatter_add_large_injective_strided_and_fractal_nz():
    device = get_device()
    big_dst = torch.zeros((260,), dtype=torch.float32, device=device).unfold(0, 4, 2)[:, ::3]
    big_idx = torch.zeros((129, 1), dtype=torch.int32, device=device)
    big_src = ref.make_data_tensor((129, 1), torch.float32, device, seed=16)
    big_exp = ref.scatter_add_golden(big_dst, 1, big_idx, big_src)
    scatter_add_inplace(big_dst, 1, big_idx, big_src)
    ref.assert_accum_close(big_dst, big_exp, torch.float32, max_hits=1, label='sa_large_injective_258')

    ov_dst = torch.zeros((270,), dtype=torch.float32, device=device).as_strided((129, 3), (2, 3))
    with pytest.raises(ValueError, match='overlapping internal storage'):
        scatter_add_inplace(ov_dst, 1, big_idx, big_src)

    nz_base = ref.make_fractal_nz(torch.zeros((32, 64), dtype=torch.bfloat16, device=device))
    nz_idx = torch.zeros((32, 8), dtype=torch.int32, device=device)
    nd_src = torch.ones((32, 8), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match='physical format'):
        scatter_add(nz_base, 1, nz_idx, nd_src)
    with pytest.raises(ValueError, match='physical format'):
        scatter_add_inplace(nz_base, 1, nz_idx, nd_src)
    buf24 = ref.make_data_tensor((24, 8), torch.float32, device, seed=17, scale=0.2)
    d_eo, s_eo = buf24[0::4, :], buf24[1::6, :]
    i_eo = torch.zeros((4, 8), dtype=torch.int64, device=device)
    eo_exp = ref.scatter_add_golden(d_eo, 1, i_eo, s_eo)
    scatter_add_inplace(d_eo, 1, i_eo, s_eo)
    ref.assert_accum_close(d_eo, eo_exp, torch.float32, max_hits=8, label='sa_disjoint_2d_outer_gcd')
    s1 = ref.make_data_tensor((4, 8), torch.float32, device, seed=18).t()[:, :1]
    ref.verify_fake_stride_parity(
        scatter_add,
        (s1, 1, torch.zeros((8, 1), dtype=torch.int32, device=device), torch.ones((8, 1), device=device)),
        label='sa_s1',
    )


@pytest.mark.npu
def test_scatter_add_highdim_lattice_injective():
    device = get_device()
    cases = (
        ('sa_3d_lattice_4913', 25233, (17, 17, 17), (512, 525, 540), (17, 17, 2), 2),
        ('sa_4d_lattice_6561', 231817, (9, 9, 9, 9), (5639, 7119, 7309, 8910), (9, 9, 9, 2), 3),
    )
    for label, span, shape, stride, ishp, axis in cases:
        dst = torch.zeros((span,), dtype=torch.float32, device=device).as_strided(shape, stride)
        idx = ref.make_zipf_index(ishp, shape[axis], torch.int32, device, seed=25)
        src = ref.make_data_tensor(ishp, torch.float32, device, seed=26, scale=0.25)
        exp = ref.scatter_add_golden(dst, axis, idx, src)
        scatter_add_inplace(dst, axis, idx, src, True)
        ref.assert_accum_close(dst, exp, torch.float32, max_hits=2, label=label)

    ov_dst = torch.zeros((37849,), dtype=torch.float32, device=device).as_strided((25, 25, 25), (512, 525, 540))
    ov_idx = torch.zeros((25, 25, 1), dtype=torch.int32, device=device)
    ov_src = torch.ones((25, 25, 1), dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match='overlapping internal storage'):
        scatter_add_inplace(ov_dst, 2, ov_idx, ov_src, False)

    buf_af = ref.make_data_tensor((30,), torch.float32, device, seed=28, scale=0.25)
    af_dst = buf_af.as_strided((2, 2), (7, 11))
    af_src = buf_af[1:].as_strided((2, 2), (7, 13))
    af_idx = torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device=device)
    af_exp = ref.scatter_add_golden(af_dst, 1, af_idx, af_src)
    scatter_add_inplace(af_dst, 1, af_idx, af_src, True)
    ref.assert_accum_close(af_dst, af_exp, torch.float32, max_hits=1, label='sa_affine_2d_disjoint')
    af_ov = buf_af[4:].as_strided((2, 2), (7, 13))
    with pytest.raises(ValueError, match='overlap other input tensors'):
        scatter_add_inplace(af_dst, 1, af_idx, af_ov, True)
    _scatter_add_inplace_fake(af_dst, 1, af_idx, af_src, True)
    with pytest.raises(ValueError, match='overlap other input tensors'):
        _scatter_add_inplace_fake(af_dst, 1, af_idx, af_ov, True)


@pytest.mark.npu
def test_scatter_add_affine_mixed_and_4d_overlap():
    device = get_device()
    ov4 = torch.zeros((3021,), dtype=torch.float32, device=device).as_strided((7, 5, 5, 6), (57, 97, 195, 302))
    ov4_i = torch.zeros((7, 5, 5, 1), dtype=torch.int32, device=device)
    ov4_s = torch.ones((7, 5, 5, 1), dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match='overlapping internal storage'):
        scatter_add_inplace(ov4, 3, ov4_i, ov4_s, False)

    raw = torch.zeros((160,), dtype=torch.int8, device=device)
    dst_m = raw.view(torch.float16).as_strided((2, 2), (7, 11))
    dst_m.copy_(ref.make_data_tensor((2, 2), torch.float16, device, seed=29, scale=0.25))
    idx_m = raw[24:].view(torch.int32).as_strided((2, 2), (7, 13))
    idx_m.copy_(torch.tensor([[0, 1], [1, 0]], dtype=torch.int32, device=device))
    src_m = ref.make_data_tensor((2, 2), torch.float16, device, seed=30, scale=0.25)
    exp_m = ref.scatter_add_golden(dst_m, 1, idx_m, src_m)
    scatter_add_inplace(dst_m, 1, idx_m, src_m, True)
    ref.assert_accum_close(dst_m, exp_m, torch.float16, max_hits=1, label='sa_mixed_es_idx_disjoint')
    idx_ov = raw[20:].view(torch.int32).as_strided((2, 2), (7, 13))
    with pytest.raises(ValueError, match='overlap other input tensors'):
        scatter_add_inplace(dst_m, 1, idx_ov, src_m, True)


@pytest.mark.npu
@pytest.mark.parametrize(('kind', 'exc'), (('bad_det', (TypeError, RuntimeError)), *ref.INVALID_SCATTER_CASES))
def test_scatter_add_validation(kind, exc):
    base, dim, idx, src, inplace = ref.build_invalid_scatter_inputs(kind, get_device(), 'bool')
    det = 'yes' if kind == 'bad_det' else False
    fns = (scatter_add_inplace, _scatter_add_inplace_fake) if inplace else (scatter_add, _scatter_add_fake)
    for fn in fns:
        with pytest.raises(exc):
            fn(base, dim, idx, src, det)


@pytest.mark.npu
def test_scatter_add_registration_and_fake(monkeypatch):
    device = get_device()
    base, idx, src = _make_inputs((16, 64), (16, 128), (16, 128), 1, torch.float32, torch.int32, device)
    kw = {'deterministic': False}
    torch.library.opcheck(scatter_add, (base, 1, idx, src), kwargs=kw, test_utils=('test_schema', 'test_faketensor'))
    torch.library.opcheck(
        scatter_add_inplace, (base.clone(), 1, idx, src), kwargs=kw, test_utils=('test_schema', 'test_faketensor')
    )

    def make_fake():
        fb = torch.empty((16, 64), dtype=torch.float32, device='npu')
        fi = torch.empty((16, 128), dtype=torch.int32, device='npu')
        fs = torch.empty((16, 128), dtype=torch.float32, device='npu')
        return (fb, 1, fi, fs), kw

    ref.verify_fake_isolation(
        scatter_add, 'cann_ops_tilelang.tensor.scatter_add', '_scatter_add_impl', make_fake, monkeypatch
    )
    ref.verify_fake_isolation(
        scatter_add_inplace, 'cann_ops_tilelang.tensor.scatter_add', '_scatter_add_impl', make_fake, monkeypatch
    )


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
@pytest.mark.parametrize('inplace', [False, True], ids=['out_of_place', 'inplace'])
@pytest.mark.parametrize(
    ('self_shape', 'idx_shape', 'det'),
    [((16, 512), (16, 4096), False), ((32, 64), (32, 24), True)],
    ids=['ub_hist', 'row_det'],
)
@torch.inference_mode()
def test_scatter_add_compile(inplace, self_shape, idx_shape, det):
    device = get_device()
    op = scatter_add_inplace if inplace else scatter_add
    compiled = torch.compile(op, backend='npugraph_ex', fullgraph=True, dynamic=False)
    base, idx, src = _make_inputs(self_shape, idx_shape, idx_shape, 1, torch.float32, torch.int32, device, seed=0)
    for step in range(3):
        if step == 1:
            nb, ni, ns = _make_inputs(self_shape, idx_shape, idx_shape, 1, torch.float32, torch.int32, device, seed=1)
            base.copy_(nb)
            idx.copy_(ni)
            src.copy_(ns)
        elif step == 2:
            base, idx, src = _make_inputs(
                self_shape, idx_shape, idx_shape, 1, torch.float32, torch.int32, device, seed=2
            )
        expected = ref.scatter_add_golden(base, 1, idx, src)
        res = compiled(base, 1, idx, src, det)
        ref.assert_accum_close(
            base if inplace else res, expected, torch.float32, max_hits=idx_shape[1], label=f'step={step}'
        )


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
def test_scatter_add_compile_replay_and_model():
    device = get_device()
    base, idx, src = _make_inputs((16, 512), (16, 4096), (16, 4096), 1, torch.float32, torch.int32, device)

    def model(dst, ind, val):
        scatter_add_inplace(dst, 1, ind, val)
        return dst.sum()

    def step_prepare(step):
        _ = step
        src.mul_(0.5)
        return (base, idx, src), ref.scatter_add_golden(base, 1, idx, src)

    def check_step(out, args, expected, step):
        ref.assert_accum_close(args[0], expected, torch.float32, max_hits=4096, label=f'sa_replay={step}')
        torch.testing.assert_close(out.cpu().double(), expected.sum(), atol=5e-2, rtol=1e-3)

    ref.verify_model_replay(model, step_prepare, check_step)


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
@torch.inference_mode()
def test_scatter_add_compile_offset_switch():
    device = get_device()
    compiled = torch.compile(scatter_add_inplace, backend='npugraph_ex', fullgraph=True, dynamic=False)
    base = ref.make_data_tensor((16, 512), torch.float32, device, seed=16, scale=0.1)
    backing_idx = ref.make_zipf_index((16 * 4096 + 32,), 512, torch.int32, device, seed=17)
    backing_src = ref.make_data_tensor((16 * 4096 + 32,), torch.float32, device, seed=18, scale=0.05)
    for off in (16, 1, 0, 1):
        idx = backing_idx[slice(off, off + 16 * 4096)].view(16, 4096)
        src = backing_src[slice(off, off + 16 * 4096)].view(16, 4096)
        work = base.clone()
        exp = ref.scatter_add_golden(work, 1, idx, src)
        compiled(work, 1, idx, src, False)
        ref.assert_accum_close(work, exp, torch.float32, max_hits=4096, label=f'off={off}')


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
@torch.inference_mode()
def test_scatter_add_compile_core_config(monkeypatch):
    device = get_device()
    base_init, idx, src = _make_inputs((16, 512), (16, 4096), (16, 4096), 1, torch.float32, torch.int32, device)
    expected = ref.scatter_add_golden(base_init, 1, idx, src)
    work = base_init.clone()

    def make_args():
        work.copy_(base_init)
        return (work, 1, idx, src), {}, expected

    def check_res(result, args, exp, label):
        ref.check_true(result is None, f'{label}: expected None')
        ref.assert_accum_close(args[0], exp, torch.float32, max_hits=4096, label=label)

    ref.verify_core_reconfig(scatter_add_inplace, make_args, check_res, monkeypatch)


@pytest.mark.npu
@pytest.mark.benchmark
@pytest.mark.parametrize(
    'params',
    [
        {
            'case': 'GS20',
            'rows': 16,
            'dst_cols': 1024,
            'k': 65536,
            'dtype': 'f32',
            'idx_dtype': 'i32',
            'pattern': 'zipf',
        },
        {
            'case': 'GS19',
            'rows': 16384,
            'dst_cols': 384,
            'k': 6,
            'dtype': 'f32',
            'idx_dtype': 'i64',
            'pattern': 'uniform',
        },
    ],
    ids=make_param_id,
)
def test_scatter_add_benchmark(benchmark_timer, benchmark_record, params):
    device = get_device()
    dtype = ref.DTYPES.get(params.get('dtype'))
    idx_dtype = ref.IDX_DTYPES.get(params.get('idx_dtype'))
    rows, dst_cols, k = params.get('rows'), params.get('dst_cols'), params.get('k')
    base, idx, src = _make_inputs(
        (rows, dst_cols), (rows, k), (rows, k), 1, dtype, idx_dtype, device, pattern=params.get('pattern')
    )
    scatter_add_inplace(base, 1, idx, src)
    time_us = benchmark_timer(lambda: scatter_add_inplace(base, 1, idx, src))
    total_bytes = rows * k * (base.element_size() + idx.element_size()) + rows * dst_cols * base.element_size() * 2
    benchmark_record(
        kernel='scatter_add',
        operation='inplace',
        params=params,
        time_us=time_us,
        bandwidth_gbs=total_bytes / time_us / 1e3,
    )
