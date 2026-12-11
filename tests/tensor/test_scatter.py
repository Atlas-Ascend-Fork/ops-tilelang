# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import pytest
import torch

from cann_ops_tilelang import scatter, scatter_inplace
from cann_ops_tilelang.config import get_device
from cann_ops_tilelang.tensor.scatter import _scatter_fake, _scatter_inplace_fake
from tests.tensor import indexing_ref as ref
from tests.tensor.indexing_ref import graph_test_env as graph_test_env
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level


def _sc_case(self_shape, idx_shape, src_shape, dim, dtype, idx_dtype='i64', inplace=False):
    return {
        'self_shape': self_shape,
        'idx_shape': idx_shape,
        'src_shape': src_shape,
        'dim': dim,
        'dtype': dtype,
        'idx_dtype': idx_dtype,
        'inplace': inplace,
    }


_L0_CASES = (
    _sc_case((64, 1024), (64, 512), (64, 512), 1, 'bool', 'i64', inplace=True),
    _sc_case((456, 1024), (456, 512), (456, 512), 1, 'bf16', 'i32', inplace=False),
    _sc_case((456, 1024), (456, 512), (456, 512), 1, 'i16', 'i32', inplace=True),
    _sc_case((256, 2048), (256, 1536), (256, 1536), 1, 'i8', 'i32', inplace=True),
    _sc_case((64, 1024), (64, 384), (64, 384), 1, 'f32', 'i64', inplace=True),
    _sc_case((16, 64), (16, 12), (16, 12), 1, 'i64', 'i32', inplace=False),
    _sc_case((4, 8, 5), (2, 6, 4), (3, 7, 5), 0, 'f32', 'i64', inplace=True),
    _sc_case((4, 6, 8), (4, 6, 4), (4, 6, 4), -1, 'f16', 'i32', inplace=False),
    _sc_case((64, 1024), (64, 512), (64, 512), 1, 'fp8e4m3', 'i64', inplace=True),
    _sc_case(
        (2, 1, 1, 1, 1, 1, 3, 4), (2, 1, 1, 1, 1, 1, 2, 3), (2, 1, 1, 1, 1, 1, 2, 3), 7, 'i32', 'i32', inplace=True
    ),
    _sc_case((), (), (), 0, 'f32', 'i32', inplace=True),
    _sc_case((8, 16), (8, 0), (8, 4), 1, 'bf16', 'i64', inplace=False),
    _sc_case((0, 16), (0, 4), (0, 4), 1, 'f32', 'i32', inplace=True),
)

_L1_EXTRA = (
    _sc_case((64, 2048), (64, 1024), (64, 1024), 1, 'bf16', 'i64', inplace=True),
    _sc_case((64, 2048), (64, 1024), (64, 1024), 1, 'f32', 'i64', inplace=True),
    _sc_case((64, 2048), (64, 2048), (64, 2048), 1, 'f32', 'i64', inplace=False),
    _sc_case((64, 512), (64, 256), (64, 256), 1, 'u8', 'i64', inplace=True),
    _sc_case((16, 32), (16, 8), (16, 8), 1, 'fp8e5m2', 'i32', inplace=False),
    _sc_case((16, 32), (16, 8), (16, 8), 1, 'f64', 'i64', inplace=True),
    _sc_case((19,), (11,), (15,), 0, 'i32', 'i64', inplace=False),
)

_L2_EXTRA = (
    _sc_case((64, 4096), (64, 2048), (64, 2048), 1, 'bool', 'i64', inplace=True),
    _sc_case((64, 4096), (64, 1024), (64, 1024), 1, 'bf16', 'i64', inplace=True),
    _sc_case((2, 4, 6, 8, 3), (2, 3, 5, 4, 2), (2, 4, 5, 6, 3), -2, 'i32', 'i32', inplace=False),
)


def _make_unique_inputs(self_shape, idx_shape, src_shape, dim, dtype, idx_dtype, device, seed=0):
    base = ref.make_data_tensor(self_shape, dtype, device, seed=seed)
    src = ref.make_data_tensor(src_shape, dtype, device, seed=seed + 1)
    if len(self_shape) == 0:
        return base, torch.zeros((), dtype=idx_dtype, device=device), src
    axis = dim + len(self_shape) if dim < 0 else dim
    if len(self_shape) == 2 and axis == 1 and idx_shape[0] == self_shape[0]:
        return (
            base,
            ref.make_unique_2d_index(idx_shape[0], idx_shape[1], self_shape[1], idx_dtype, device, seed=seed),
            src,
        )
    dst_len = max(1, self_shape[axis])
    idx_axis = idx_shape[axis]
    outer = 1
    for s in idx_shape[:axis]:
        outer *= s
    inner = 1
    for s in idx_shape[slice(axis + 1, None)]:
        inner *= s
    stride = 1
    for cand in (3, 5, 7, 11, 13):
        if cand < dst_len and dst_len % cand != 0:
            stride = cand
            break
    o_id = torch.arange(outer, dtype=torch.int64).view(outer, 1, 1)
    k_id = torch.arange(idx_axis, dtype=torch.int64).view(1, idx_axis, 1)
    i_id = torch.arange(inner, dtype=torch.int64).view(1, 1, inner)
    idx_3d = (o_id * 5 + i_id * 7 + k_id * stride + seed) % dst_len
    return base, idx_3d.reshape(idx_shape).to(idx_dtype).to(device), src


def test_scatter_reference_and_negative_control():
    base = torch.zeros((2, 4), dtype=torch.int32)
    idx = torch.tensor([[0, 0, 2], [1, 3, 1]], dtype=torch.int64)
    src = torch.tensor([[10, 20, 30], [40, 50, 60]], dtype=torch.int32)
    valid = torch.tensor([[20, 0, 30, 0], [0, 40, 0, 50]], dtype=torch.int32)
    ref.assert_scatter_duplicate_valid(valid, base, 1, idx, src)
    ref.assert_scatter_duplicate_valid(torch.tensor(9), torch.tensor(1), 0, torch.tensor(0), torch.tensor(9))
    for bad in (
        torch.tensor([[20, 99, 30, 0], [0, 40, 0, 50]], dtype=torch.int32),
        torch.tensor([[99, 0, 30, 0], [0, 40, 0, 50]], dtype=torch.int32),
        torch.zeros((3, 5), dtype=torch.int32),
        valid.float(),
    ):
        with pytest.raises(AssertionError):
            ref.assert_scatter_duplicate_valid(bad, base, 1, idx, src)
    with pytest.raises(AssertionError):
        ref.assert_scatter_duplicate_valid(torch.tensor(8), torch.tensor(1), 0, torch.tensor(0), torch.tensor(9))


@pytest.mark.npu
@pytest.mark.parametrize(
    'params', ref.select_level_cases(get_test_level(), _L0_CASES, _L1_EXTRA, _L2_EXTRA), ids=make_param_id
)
def test_scatter_precision(params):
    device = get_device()
    dtype = ref.DTYPES.get(params.get('dtype'))
    idx_dtype = ref.IDX_DTYPES.get(params.get('idx_dtype'))
    dim, inplace = params.get('dim'), params.get('inplace')
    base, idx, src = _make_unique_inputs(
        params.get('self_shape'), params.get('idx_shape'), params.get('src_shape'), dim, dtype, idx_dtype, device
    )
    base_orig, idx_orig, src_orig = base.cpu().clone(), idx.cpu().clone(), src.cpu().clone()
    expected = ref.scatter_golden(base, dim, idx, src)
    if inplace:
        ptr_before = base.data_ptr()
        ret = scatter_inplace(base, dim, idx, src)
        ref.check_true(ret is None and base.data_ptr() == ptr_before, 'inplace contract broken')
        actual = base
    else:
        actual = scatter(base, dim, idx, src)
        ref.assert_bitwise_equal(base, base_orig, label='base_ro')
    ref.assert_bitwise_equal(actual, expected, label='scatter')
    ref.assert_bitwise_equal(idx, idx_orig, label='idx_ro')
    ref.assert_bitwise_equal(src, src_orig, label='src_ro')


@pytest.mark.npu
@pytest.mark.parametrize('dtype', [torch.bfloat16, torch.float16, torch.float32], ids=['bf16', 'f16', 'f32'])
@pytest.mark.parametrize(
    ('self_shape', 'idx_shape', 'dim'),
    [((456, 1024), (456, 512), 1), ((256, 1024), (256, 384), 1), ((16, 64), (16, 12), 1), ((4, 8, 5), (2, 6, 4), 0)],
    ids=['ub_pp', 'ub_chunk', 'row_simt', 'flat_3d'],
)
def test_scatter_special_float_bits(dtype, self_shape, idx_shape, dim):
    device = get_device()
    base = ref.make_special_float_tensor(self_shape, dtype, device)
    src = ref.make_special_float_tensor(idx_shape, dtype, device)
    _, idx, _ = _make_unique_inputs(self_shape, idx_shape, idx_shape, dim, dtype, torch.int64, device, seed=5)
    ref.assert_bitwise_equal(
        scatter(base, dim, idx, src), ref.scatter_golden(base, dim, idx, src), label='special_bits'
    )


@pytest.mark.npu
@pytest.mark.parametrize(
    'dtype', [torch.float64, torch.float8_e4m3fn, torch.float8_e5m2], ids=['f64', 'fp8e4', 'fp8e5']
)
def test_scatter_special_f64_fp8_bits(dtype):
    device = get_device()
    base = ref.make_special_float_tensor((16, 32), dtype, device)
    src = ref.make_special_float_tensor((16, 8), dtype, device)
    idx = ref.make_unique_2d_index(16, 8, 32, torch.int64, device, seed=6)
    ref.assert_bitwise_equal(scatter(base, 1, idx, src), ref.scatter_golden(base, 1, idx, src), label=f'sp_{dtype}')


@pytest.mark.npu
def test_scatter_duplicate_targets_and_noncontiguous():
    device = get_device()
    for base_s, idx_s, dim in (((12, 32), (12, 24), 1), ((64, 512), (64, 512), 1), ((3, 6, 5), (2, 4, 4), 1)):
        base = ref.make_data_tensor(base_s, torch.bfloat16, device, seed=1)
        idx = ref.make_zipf_index(idx_s, base_s[dim], torch.int32, device, seed=2, hot_span=4)
        src = ref.make_data_tensor(idx_s, torch.bfloat16, device, seed=3)
        ref.assert_scatter_duplicate_valid(scatter(base, dim, idx, src), base, dim, idx, src)

    nc_base = ref.make_data_tensor((16, 12), torch.float32, device, seed=4).t()
    nc_idx = ref.make_unique_2d_index(12, 6, 16, torch.int64, device, seed=5)
    nc_src = ref.make_data_tensor((6, 12), torch.float32, device, seed=6).t()
    expected = ref.scatter_golden(nc_base, 1, nc_idx, nc_src)
    scatter_inplace(nc_base, 1, nc_idx, nc_src)
    ref.assert_bitwise_equal(nc_base, expected, label='noncontig_inplace')

    buf = ref.make_data_tensor((8, 16), torch.float32, device, seed=7)
    col_dst, col_src = buf[:, :8], buf[:, 8:]
    col_idx = ref.make_unique_2d_index(8, 8, 8, torch.int64, device, seed=8)
    col_exp = ref.scatter_golden(col_dst, 1, col_idx, col_src)
    scatter_inplace(col_dst, 1, col_idx, col_src)
    ref.assert_bitwise_equal(col_dst, col_exp, label='disjoint_col_slice')

    buf2 = ref.make_data_tensor((8, 16), torch.float32, device, seed=9)
    ev_dst, od_src = buf2[:, ::2], buf2[:, 1::2]
    ev_exp = ref.scatter_golden(ev_dst, 1, col_idx, od_src)
    scatter_inplace(ev_dst, 1, col_idx, od_src)
    ref.assert_bitwise_equal(ev_dst, ev_exp, label='disjoint_strided_slice')


@pytest.mark.npu
def test_scatter_coprime_disjoint_and_strided_views():
    device = get_device()
    buf = ref.make_data_tensor((10,), torch.float32, device, seed=10)
    cp_dst, cp_src = buf[0:7:3], buf[1:10:4]
    cp_idx = torch.tensor([2, 0, 1], dtype=torch.int64, device=device)
    cp_exp = ref.scatter_golden(cp_dst, 0, cp_idx, cp_src)
    scatter_inplace(cp_dst, 0, cp_idx, cp_src)
    ref.assert_bitwise_equal(cp_dst, cp_exp, label='disjoint_coprime_1d')

    as_buf = ref.make_data_tensor((10,), torch.float32, device, seed=11)
    as_dst = as_buf.as_strided((2, 3), (3, 2))
    as_idx = torch.tensor([[2, 0, 1], [1, 2, 0]], dtype=torch.int64, device=device)
    as_src = ref.make_data_tensor((2, 3), torch.float32, device, seed=12)
    as_exp = ref.scatter_golden(as_dst, 1, as_idx, as_src)
    scatter_inplace(as_dst, 1, as_idx, as_src)
    ref.assert_bitwise_equal(as_dst, as_exp, label='as_strided_injective')

    exp_self = torch.ones((1, 4), dtype=torch.float32, device=device).expand(2, 4)
    exp_idx = torch.tensor([[0, 2], [1, 3]], dtype=torch.int64, device=device)
    exp_src = ref.make_data_tensor((2, 2), torch.float32, device, seed=13)
    ref.assert_bitwise_equal(
        scatter(exp_self, 1, exp_idx, exp_src), ref.scatter_golden(exp_self, 1, exp_idx, exp_src), label='oop_expand'
    )


@pytest.mark.npu
def test_scatter_outer_gcd_disjoint_and_fake_stride():
    device = get_device()
    cols = torch.arange(7, -1, -1, dtype=torch.int64, device=device)
    buf24 = ref.make_data_tensor((24, 8), torch.float32, device, seed=16)
    d_eo, s_eo = buf24[0::4, :], buf24[1::6, :]
    i_eo = cols.unsqueeze(0).repeat(4, 1)
    eo_exp = ref.scatter_golden(d_eo, 1, i_eo, s_eo)
    scatter_inplace(d_eo, 1, i_eo, s_eo)
    ref.assert_bitwise_equal(d_eo, eo_exp, label='disjoint_2d_outer_gcd')
    buf10 = ref.make_data_tensor((10, 8), torch.float32, device, seed=17)
    d_c2, s_c2 = buf10[0:7:3, :], buf10[1:10:4, :]
    i_c2 = cols.unsqueeze(0).repeat(3, 1)
    c2_exp = ref.scatter_golden(d_c2, 1, i_c2, s_c2)
    scatter_inplace(d_c2, 1, i_c2, s_c2)
    ref.assert_bitwise_equal(d_c2, c2_exp, label='disjoint_2d_coprime')
    buf3d = ref.make_data_tensor((4, 24, 8), torch.float32, device, seed=18)
    d_3d, s_3d = buf3d[:, 0::4, :], buf3d[:, 1::6, :]
    i_3d = cols.view(1, 1, 8).repeat(4, 4, 1)
    e_3d = ref.scatter_golden(d_3d, 2, i_3d, s_3d)
    scatter_inplace(d_3d, 2, i_3d, s_3d)
    ref.assert_bitwise_equal(d_3d, e_3d, label='disjoint_3d_outer_gcd')
    s1 = ref.make_data_tensor((4, 8), torch.float32, device, seed=19).t()[:, :1]
    ref.verify_fake_stride_parity(
        scatter,
        (s1, 1, torch.zeros((8, 1), dtype=torch.int32, device=device), torch.ones((8, 1), device=device)),
        label='sc_s1',
    )
    e0 = torch.empty((4, 8), dtype=torch.float32, device=device)[:, :0]
    ref.verify_fake_stride_parity(
        scatter,
        (e0, 1, torch.empty((4, 0), dtype=torch.int32, device=device), torch.empty((4, 0), device=device)),
        label='sc_e0',
    )


@pytest.mark.npu
def test_scatter_large_injective_strided_and_fractal_nz():
    device = get_device()
    big_dst = torch.zeros((260,), dtype=torch.float32, device=device).unfold(0, 4, 2)[:, ::3]
    big_idx = torch.zeros((129, 1), dtype=torch.int32, device=device)
    big_src = ref.make_data_tensor((129, 1), torch.float32, device, seed=14)
    big_exp = ref.scatter_golden(big_dst, 1, big_idx, big_src)
    scatter_inplace(big_dst, 1, big_idx, big_src)
    ref.assert_bitwise_equal(big_dst, big_exp, label='large_2d_injective_258')

    big3_buf = torch.zeros((1040,), dtype=torch.float32, device=device)
    big3_dst = big3_buf.as_strided((4, 129, 2), (260, 2, 3))
    big3_idx = torch.zeros((4, 129, 1), dtype=torch.int32, device=device)
    big3_src = ref.make_data_tensor((4, 129, 1), torch.float32, device, seed=15)
    big3_exp = ref.scatter_golden(big3_dst, 2, big3_idx, big3_src)
    scatter_inplace(big3_dst, 2, big3_idx, big3_src)
    ref.assert_bitwise_equal(big3_dst, big3_exp, label='large_3d_injective_1032')

    ov_dst = torch.zeros((270,), dtype=torch.float32, device=device).as_strided((129, 3), (2, 3))
    with pytest.raises(ValueError, match='overlapping internal storage'):
        scatter_inplace(ov_dst, 1, big_idx, big_src)

    nz_base = ref.make_fractal_nz(torch.zeros((32, 64), dtype=torch.bfloat16, device=device))
    nz_idx = torch.zeros((32, 8), dtype=torch.int32, device=device)
    nd_src = torch.ones((32, 8), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match='physical format'):
        scatter(nz_base, 1, nz_idx, nd_src)
    with pytest.raises(ValueError, match='physical format'):
        scatter_inplace(nz_base, 1, nz_idx, nd_src)


@pytest.mark.npu
def test_scatter_highdim_lattice_injective_and_wide_disjoint():
    device = get_device()
    d3 = torch.zeros((25233,), dtype=torch.float32, device=device).as_strided((17, 17, 17), (512, 525, 540))
    i3 = torch.arange(16, -1, -1, dtype=torch.int64, device=device).view(1, 1, 17).repeat(17, 17, 1)
    s3 = ref.make_data_tensor((17, 17, 17), torch.float32, device, seed=21)
    e3 = ref.scatter_golden(d3, 2, i3, s3)
    scatter_inplace(d3, 2, i3, s3)
    ref.assert_bitwise_equal(d3, e3, label='sc_3d_lattice_4913')

    d4 = torch.zeros((231817,), dtype=torch.float32, device=device).as_strided((9, 9, 9, 9), (5639, 7119, 7309, 8910))
    i4 = torch.zeros((9, 9, 9, 1), dtype=torch.int32, device=device)
    s4 = ref.make_data_tensor((9, 9, 9, 1), torch.float32, device, seed=22)
    e4 = ref.scatter_golden(d4, 3, i4, s4)
    scatter_inplace(d4, 3, i4, s4)
    ref.assert_bitwise_equal(d4, e4, label='sc_4d_lattice_6561')

    ov3 = torch.zeros((37849,), dtype=torch.float32, device=device).as_strided((25, 25, 25), (512, 525, 540))
    ov_i = torch.zeros((25, 25, 1), dtype=torch.int32, device=device)
    ov_s = torch.ones((25, 25, 1), dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match='overlapping internal storage'):
        scatter_inplace(ov3, 2, ov_i, ov_s)

    ov4 = torch.zeros((3021,), dtype=torch.float32, device=device).as_strided((7, 5, 5, 6), (57, 97, 195, 302))
    ov4_i = torch.zeros((7, 5, 5, 1), dtype=torch.int32, device=device)
    ov4_s = torch.ones((7, 5, 5, 1), dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match='overlapping internal storage'):
        scatter_inplace(ov4, 3, ov4_i, ov4_s)

    buf_b = ref.make_data_tensor((110,), torch.int8, device, seed=23)
    w_dst = buf_b.as_strided((5, 8), (21, 1))
    w_src = buf_b[8:].as_strided((5, 8), (22, 1))
    w_idx = torch.arange(7, -1, -1, dtype=torch.int32, device=device).unsqueeze(0).repeat(5, 1)
    w_exp = ref.scatter_golden(w_dst, 1, w_idx, w_src)
    scatter_inplace(w_dst, 1, w_idx, w_src)
    ref.assert_bitwise_equal(w_dst, w_exp, label='sc_wide_1d_min_mod')


@pytest.mark.npu
def test_scatter_multidim_gcd_peel_and_outer_box_disjoint():
    device = get_device()
    b1 = ref.make_data_tensor((18, 10), torch.float32, device, seed=24)
    t1, s1 = b1[0::6, 0:7:3], b1[0::4, 1:10:4]
    i1 = torch.arange(2, -1, -1, dtype=torch.int64, device=device).unsqueeze(0).repeat(3, 1)
    e1 = ref.scatter_golden(t1, 1, i1, s1)
    scatter_inplace(t1, 1, i1, s1)
    ref.assert_bitwise_equal(t1, e1, label='sc_gcd_peel_disjoint')

    b2 = ref.make_data_tensor((10, 4), torch.float32, device, seed=25)
    t2, s2 = b2[0:7:3, ::2], b2[1:10:4, ::2]
    i2 = torch.tensor([[1, 0], [1, 0], [1, 0]], dtype=torch.int64, device=device)
    e2 = ref.scatter_golden(t2, 1, i2, s2)
    scatter_inplace(t2, 1, i2, s2)
    ref.assert_bitwise_equal(t2, e2, label='sc_outer_box_disjoint')

    b3 = ref.make_data_tensor((125,), torch.float32, device, seed=26)
    t3 = b3.as_strided((2, 2, 2), (42, 70, 2))
    s3 = b3[3:].as_strided((2, 1, 2), (105, 1, 2))
    i3 = torch.tensor([[[1, 0]], [[1, 0]]], dtype=torch.int64, device=device)
    e3 = ref.scatter_golden(t3, 2, i3, s3)
    scatter_inplace(t3, 2, i3, s3)
    ref.assert_bitwise_equal(t3, e3, label='sc_ternary_gcd_disjoint')

    b4 = ref.make_data_tensor((30,), torch.float32, device, seed=27)
    t4 = b4.as_strided((2, 2), (7, 11))
    s4 = b4[1:].as_strided((2, 2), (7, 13))
    i4 = torch.tensor([[1, 0], [0, 1]], dtype=torch.int64, device=device)
    e4 = ref.scatter_golden(t4, 1, i4, s4)
    scatter_inplace(t4, 1, i4, s4)
    ref.assert_bitwise_equal(t4, e4, label='sc_affine_2d_disjoint')
    s4_ov = b4[4:].as_strided((2, 2), (7, 13))
    with pytest.raises(ValueError, match='overlap other input tensors'):
        scatter_inplace(t4, 1, i4, s4_ov)
    _scatter_inplace_fake(t4, 1, i4, s4)
    with pytest.raises(ValueError, match='overlap other input tensors'):
        _scatter_inplace_fake(t4, 1, i4, s4_ov)


@pytest.mark.npu
def test_scatter_affine_mixed_broadcast_and_8d_disjoint():
    device = get_device()
    raw = torch.zeros((200,), dtype=torch.int8, device=device)
    t_mix = raw.view(torch.float16).as_strided((2, 2), (7, 11))
    t_mix.copy_(ref.make_data_tensor((2, 2), torch.float16, device, seed=28))
    i_mix = raw[24:].view(torch.int64).as_strided((2, 2), (3, 5))
    i_mix.copy_(torch.tensor([[1, 0], [0, 1]], dtype=torch.int64, device=device))
    s_mix = ref.make_data_tensor((2, 2), torch.float16, device, seed=29)
    e_mix = ref.scatter_golden(t_mix, 1, i_mix, s_mix)
    _scatter_inplace_fake(t_mix, 1, i_mix, s_mix)
    scatter_inplace(t_mix, 1, i_mix, s_mix)
    ref.assert_bitwise_equal(t_mix, e_mix, label='sc_mixed_es_idx_disjoint')
    i_ov = raw[16:].view(torch.int64).as_strided((2, 2), (3, 5))
    for fn in (scatter_inplace, _scatter_inplace_fake):
        with pytest.raises(ValueError, match='overlap other input tensors'):
            fn(t_mix, 1, i_ov, s_mix)

    b_bc = ref.make_data_tensor((20,), torch.float32, device, seed=30)
    t_bc = b_bc[slice(0, 16, 4)].view(2, 2)
    s_bc = b_bc[1:2].expand(2, 2)
    i_bc = torch.tensor([[1, 0], [0, 1]], dtype=torch.int32, device=device)
    e_bc = ref.scatter_golden(t_bc, 1, i_bc, s_bc)
    scatter_inplace(t_bc, 1, i_bc, s_bc)
    ref.assert_bitwise_equal(t_bc, e_bc, label='sc_broadcast_src_disjoint')
    with pytest.raises(ValueError, match='overlap other input tensors'):
        scatter_inplace(t_bc, 1, i_bc, b_bc[4:5].expand(2, 2))

    b8 = torch.zeros((90000,), dtype=torch.float32, device=device)
    t8 = b8.as_strided((2,) * 8, tuple(1 << (2 * k + 1) for k in range(8)))
    s8 = b8.as_strided((2,) * 8, tuple(1 << (2 * k + 2) for k in range(8)))
    i8 = torch.zeros((2,) * 8, dtype=torch.int32, device=device)
    for fn in (scatter_inplace, _scatter_inplace_fake):
        with pytest.raises(ValueError, match='overlap other input tensors'):
            fn(t8, 7, i8, s8)

    b5 = torch.zeros((2 * 120 * 60000 + 100000,), dtype=torch.int8, device=device)
    t5 = b5.as_strided((1, 50, 50, 2, 2), (1, 20, 1020, 120 * 60000 + 1, 120 * 60000 + 2))
    s5 = b5[60000:].as_strided((60, 50, 50, 120, 120), (40, 30, 1530, 60000, 60010))
    i5 = torch.zeros((1, 50, 50, 2, 2), dtype=torch.int32, device=device)
    _scatter_inplace_fake(t5, 4, i5, s5)


@pytest.mark.npu
@pytest.mark.parametrize(('kind', 'exc'), ref.INVALID_SCATTER_CASES)
def test_scatter_validation(kind, exc):
    base, dim, idx, src, inplace = ref.build_invalid_scatter_inputs(kind, get_device(), 'complex')
    fns = (scatter_inplace, _scatter_inplace_fake) if inplace else (scatter, _scatter_fake)
    for fn in fns:
        with pytest.raises(exc):
            fn(base, dim, idx, src)


@pytest.mark.npu
def test_scatter_registration_and_fake(monkeypatch):
    device = get_device()
    base, idx, src = _make_unique_inputs((64, 1024), (64, 512), (64, 512), 1, torch.bfloat16, torch.int32, device)
    torch.library.opcheck(scatter, (base, 1, idx, src), test_utils=('test_schema', 'test_faketensor'))
    torch.library.opcheck(scatter_inplace, (base.clone(), 1, idx, src), test_utils=('test_schema', 'test_faketensor'))

    def make_fake():
        fb = torch.empty((64, 1024), dtype=torch.bfloat16, device='npu')
        fi = torch.empty((64, 512), dtype=torch.int64, device='npu')
        fs = torch.empty((64, 512), dtype=torch.bfloat16, device='npu')
        return (fb, 1, fi, fs), {}

    ref.verify_fake_isolation(scatter, 'cann_ops_tilelang.tensor.scatter', '_scatter_impl', make_fake, monkeypatch)
    ref.verify_fake_isolation(
        scatter_inplace, 'cann_ops_tilelang.tensor.scatter', '_scatter_impl', make_fake, monkeypatch
    )


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
@pytest.mark.parametrize('inplace', [False, True], ids=['out_of_place', 'inplace'])
@pytest.mark.parametrize(
    ('self_shape', 'idx_shape', 'dtype'),
    [((64, 1024), (64, 512), torch.bfloat16), ((16, 64), (16, 12), torch.float32)],
    ids=['ub_pp', 'row_simt'],
)
@torch.inference_mode()
def test_scatter_compile(inplace, self_shape, idx_shape, dtype):
    device = get_device()
    op = scatter_inplace if inplace else scatter
    compiled = torch.compile(op, backend='npugraph_ex', fullgraph=True, dynamic=False)
    base, idx, src = _make_unique_inputs(self_shape, idx_shape, idx_shape, 1, dtype, torch.int64, device, seed=0)
    for step in range(3):
        if step == 1:
            nb, ni, ns = _make_unique_inputs(self_shape, idx_shape, idx_shape, 1, dtype, torch.int64, device, seed=1)
            base.copy_(nb)
            idx.copy_(ni)
            src.copy_(ns)
        elif step == 2:
            base, idx, src = _make_unique_inputs(
                self_shape, idx_shape, idx_shape, 1, dtype, torch.int64, device, seed=2
            )
        expected = ref.scatter_golden(base, 1, idx, src)
        res = compiled(base, 1, idx, src)
        ref.assert_bitwise_equal(base if inplace else res, expected, label=f'step={step}')


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
def test_scatter_compile_replay_and_model():
    device = get_device()
    base, idx, src = _make_unique_inputs((64, 1024), (64, 512), (64, 512), 1, torch.bfloat16, torch.int64, device)

    def model(dst, ind, val):
        scatter_inplace(dst, 1, ind, val)
        return dst.float().sum()

    def step_prepare(step):
        _ = step
        src.add_(0.25)
        return (base, idx, src), ref.scatter_golden(base, 1, idx, src)

    def check_step(out, args, expected, step):
        ref.assert_bitwise_equal(args[0], expected, label=f'sc_replay={step}')
        torch.testing.assert_close(out.cpu(), expected.float().sum(), atol=1e-1, rtol=1e-3)

    ref.verify_model_replay(model, step_prepare, check_step)


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
@torch.inference_mode()
def test_scatter_compile_offset_switch():
    device = get_device()
    compiled = torch.compile(scatter_inplace, backend='npugraph_ex', fullgraph=True, dynamic=False)
    backing = ref.make_data_tensor((64 * 1024 + 32,), torch.bfloat16, device, seed=11)
    idx = ref.make_unique_2d_index(64, 512, 1024, torch.int64, device, seed=12)
    src = ref.make_data_tensor((64, 512), torch.bfloat16, device, seed=13)
    for off in (16, 1, 0, 1):
        view = backing[slice(off, off + 64 * 1024)].view(64, 1024)
        snap_lo = backing[:off].cpu().clone()
        snap_hi = backing[slice(off + 64 * 1024, None)].cpu().clone()
        exp = ref.scatter_golden(view, 1, idx, src)
        compiled(view, 1, idx, src)
        ref.assert_bitwise_equal(view, exp, label=f'off={off}')
        ref.assert_bitwise_equal(backing[:off], snap_lo, label=f'lo={off}')
        ref.assert_bitwise_equal(backing[slice(off + 64 * 1024, None)], snap_hi, label=f'hi={off}')


@pytest.mark.npu
@pytest.mark.usefixtures('graph_test_env')
@torch.inference_mode()
def test_scatter_compile_core_config(monkeypatch):
    device = get_device()
    base_init, idx, src = _make_unique_inputs((64, 1024), (64, 512), (64, 512), 1, torch.bfloat16, torch.int64, device)
    expected = ref.scatter_golden(base_init, 1, idx, src)
    work = base_init.clone()

    def make_args():
        work.copy_(base_init)
        return (work, 1, idx, src), {}, expected

    def check_res(result, args, exp, label):
        ref.check_true(result is None, f'{label}: expected None')
        ref.assert_bitwise_equal(args[0], exp, label=label)

    ref.verify_core_reconfig(scatter_inplace, make_args, check_res, monkeypatch)


@pytest.mark.npu
@pytest.mark.benchmark
@pytest.mark.parametrize(
    'params',
    [
        {'case': 'GS17', 'rows': 4096, 'dst_cols': 8192, 'k': 2048, 'dtype': 'bool', 'idx_dtype': 'i64'},
        {'case': 'GS18', 'rows': 4096, 'dst_cols': 8192, 'k': 1024, 'dtype': 'bf16', 'idx_dtype': 'i64'},
    ],
    ids=make_param_id,
)
def test_scatter_benchmark(benchmark_timer, benchmark_record, params):
    device = get_device()
    dtype = ref.DTYPES.get(params.get('dtype'))
    idx_dtype = ref.IDX_DTYPES.get(params.get('idx_dtype'))
    rows, dst_cols, k = params.get('rows'), params.get('dst_cols'), params.get('k')
    base, idx, src = _make_unique_inputs((rows, dst_cols), (rows, k), (rows, k), 1, dtype, idx_dtype, device)
    scatter_inplace(base, 1, idx, src)
    time_us = benchmark_timer(lambda: scatter_inplace(base, 1, idx, src))
    total_bytes = rows * k * (2 * base.element_size() + idx.element_size())
    benchmark_record(
        kernel='scatter', operation='inplace', params=params, time_us=time_us, bandwidth_gbs=total_bytes / time_us / 1e3
    )
