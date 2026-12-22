# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

_SIMD_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}
_SIMT_THREADS = 256


def _make_fp16_u32_to_fp32_u32_macro():
    @T.macro
    def fp16_u32_to_fp32_u32(h_u32):
        h_i32 = T.reinterpret(h_u32, 'int32x64')
        zero_u32 = S.vdup(0, T.uint32)
        c_0400 = S.vdup(0x0400, T.int32)
        c_7c00 = S.vdup(0x7C00, T.int32)
        c_03ff = S.vdup(0x03FF, T.uint32)
        c_exp_bias = S.vdup(0x38000000, T.uint32)
        c_inf_u32 = S.vdup(0x7F800000, T.uint32)
        c_sub_bias = S.vdup(0x0C000000, T.uint32)
        norm_u32 = S.vadd(S.vshls(h_u32, 13), c_exp_bias)
        spec_u32 = S.vor(S.vshls(S.vand(h_u32, c_03ff), 13), c_inf_u32)
        sub_f32 = S.vcvt(h_i32, T.float32)
        sub_u32 = S.vsub(T.reinterpret(sub_f32, 'uint32x64'), c_sub_bias)
        is_spec = S.vcmp(h_i32, c_7c00, op='ge')
        is_sub = S.vcmp(h_i32, c_0400, op='lt')
        is_zero = S.vcmp(h_i32, S.vdup(0, T.int32), op='eq')
        u = S.vsel(spec_u32, norm_u32, is_spec)
        u = S.vsel(sub_u32, u, is_sub)
        return S.vsel(zero_u32, u, is_zero)

    return fp16_u32_to_fp32_u32


def _make_u16_gmax_to_u32_macro(dtype_str: str):
    if dtype_str == 'bfloat16':

        @T.macro
        def bf16_gmax_to_u32(gmax, zero_u16):
            lo_u16, _ = S.vintlv(zero_u16, gmax)
            return T.reinterpret(lo_u16, 'uint32x64')

        return bf16_gmax_to_u32

    @T.macro
    def fp16_gmax_to_u32(gmax, zero_u16):
        _ = zero_u16
        return S.vunpack(gmax, part=0)

    return fp16_gmax_to_u32


def _make_encode_vec64_macro(dtype_str: str):
    fp16_to_f32 = _make_fp16_u32_to_fp32_u32_macro()

    @T.macro
    def encode_vec64(raw_u32, clamp_v, add_v, bias_v, t01_v, t12_v):
        amax_u32 = fp16_to_f32(raw_u32) if dtype_str == 'float16' else raw_u32
        a_i32 = S.vmax(T.reinterpret(amax_u32, 'int32x64'), clamp_v)
        inf_v = S.vdup(0x7F800000, T.int32)
        i0_v = S.vdup(0, T.int32)
        i1_v = S.vdup(1, T.int32)
        i255_v = S.vdup(255, T.int32)
        is_special = S.vcmp(a_i32, inf_v, op='ge')
        a_u32 = T.reinterpret(a_i32, 'uint32x64')
        exp_c = T.reinterpret(S.vshrs(S.vadd(a_u32, add_v), 23), 'int32x64')
        clamped = S.vmin(S.vmax(S.vadd(exp_c, bias_v), i0_v), i255_v)
        res = S.vsel(i255_v, clamped, is_special)
        res = S.vsel(i1_v, res, S.vcmp(a_i32, t12_v, op='le'))
        return S.vsel(i0_v, res, S.vcmp(a_i32, t01_v, op='le'))

    return encode_vec64


def _make_reduce_flat_bursts_macro(dtype_str: str):
    if dtype_str in ('bfloat16', 'float16'):
        gmax_to_u32 = _make_u16_gmax_to_u32_macro(dtype_str)

        @T.macro
        def reduce_b16_bursts(x_ub, sub_ub, n_bursts):
            with T.SimdVF():
                abs_mask = S.vdup(0x7FFF, T.uint16)
                mask_vl8 = S.pset(32, 'PAT_VL8')
                zero_u16 = S.vdup(0, T.uint16)
                for b_idx in T.serial(n_bursts):
                    even, odd = S.vld2(x_ub[b_idx * 256], dist='DINTLV_B16')
                    ev_abs = S.vand(T.reinterpret(even, 'uint16x128'), abs_mask)
                    od_abs = S.vand(T.reinterpret(odd, 'uint16x128'), abs_mask)
                    gmax = S.vcgmax(S.vmax(ev_abs, od_abs))
                    sub8 = gmax_to_u32(gmax, zero_u16)
                    S.vsts(sub_ub[b_idx * 8], sub8, mask_vl8, dist='NORM_B32', extent=8)

        return reduce_b16_bursts

    @T.macro
    def reduce_f32_bursts(x_ub, sub_ub, n_bursts):
        with T.SimdVF():
            abs_mask = S.vdup(0x7FFFFFFF, T.uint32)
            mask_vl8 = S.pset(32, 'PAT_VL8')
            for b_idx in T.serial(n_bursts):
                e0, o0 = S.vld2(x_ub[b_idx * 256], dist='DINTLV_B32')
                e1, o1 = S.vld2(x_ub[b_idx * 256 + 128], dist='DINTLV_B32')
                p0 = S.vmax(
                    S.vand(T.reinterpret(e0, 'uint32x64'), abs_mask),
                    S.vand(T.reinterpret(o0, 'uint32x64'), abs_mask),
                )
                p1 = S.vmax(
                    S.vand(T.reinterpret(e1, 'uint32x64'), abs_mask),
                    S.vand(T.reinterpret(o1, 'uint32x64'), abs_mask),
                )
                qe, qo = S.vdintlv(p0, p1)
                gmax = S.vcgmax(S.vmax(qe, qo))
                S.vsts(sub_ub[b_idx * 8], gmax, mask_vl8, dist='NORM_B32', extent=8)

    return reduce_f32_bursts


def _make_fold_sub32_macro(block_size: int):
    @T.macro
    def fold_sub32(sub_ub, n_fold64, n_fold128):
        if block_size == 64:
            with T.SimdVF():
                for f_idx in T.serial(n_fold64):
                    ev, od = S.vld2(sub_ub[f_idx * 128], dist='DINTLV_B32')
                    S.vsts(sub_ub[f_idx * 64], S.vmax(ev, od), dist='NORM_B32')
        elif block_size == 128:
            with T.SimdVF():
                for f_idx in T.serial(n_fold64):
                    ev, od = S.vld2(sub_ub[f_idx * 128], dist='DINTLV_B32')
                    S.vsts(sub_ub[f_idx * 64], S.vmax(ev, od), dist='NORM_B32')
            with T.SimdVF():
                for f_idx in T.serial(n_fold128):
                    ev, od = S.vld2(sub_ub[f_idx * 128], dist='DINTLV_B32')
                    S.vsts(sub_ub[f_idx * 64], S.vmax(ev, od), dist='NORM_B32')

    return fold_sub32


def _make_encode_flat_groups_macro(dtype_str: str):
    encode_vec64 = _make_encode_vec64_macro(dtype_str)

    @T.macro
    def encode_flat_groups(sub_ub, out_ub, n_groups, clamp_u32_i, add_const_i, exp_bias_add_i, t01_i, t12_i):
        with T.SimdVF():
            clamp_v = S.vdup(clamp_u32_i, T.int32)
            add_v = S.vdup(T.cast(add_const_i, 'uint32'), T.uint32)
            bias_v = S.vdup(exp_bias_add_i, T.int32)
            t01_v = S.vdup(t01_i, T.int32)
            t12_v = S.vdup(t12_i, T.int32)
            mask_vl64 = S.pset(8, 'PAT_VL64')
            for g_idx in T.serial(n_groups):
                raw_u32 = S.vld(sub_ub[g_idx * 64])
                res = encode_vec64(raw_u32, clamp_v, add_v, bias_v, t01_v, t12_v)
                e16 = S.vpack(T.reinterpret(res, 'uint32x64'), part=0)
                e8 = S.vpack(e16, part=0)
                S.vsts(out_ub[g_idx * 64], e8, mask_vl64, dist='NORM_B8', extent=64)

    return encode_flat_groups


def _make_flat_tile_runner_macro(dtype_str: str, block_size: int, tile_elems: int, tile_blocks: int):
    reduce_bursts = _make_reduce_flat_bursts_macro(dtype_str)
    fold_sub32 = _make_fold_sub32_macro(block_size)
    encode_groups = _make_encode_flat_groups_macro(dtype_str)
    bursts_full = tile_elems // 256
    sub32_full = tile_elems // 32
    fold64_full = sub32_full // 128
    fold128_full = sub32_full // 256
    groups_full = tile_blocks // 64

    @T.macro
    def run_flat_tile(x_ub, sub_ub, out_ub, cur_blocks, cur_elems, clamp_i, add_i, bias_i, t01_i, t12_i):
        if cur_blocks == tile_blocks:
            reduce_bursts(x_ub, sub_ub, bursts_full)
            fold_sub32(sub_ub, fold64_full, fold128_full)
            encode_groups(sub_ub, out_ub, groups_full, clamp_i, add_i, bias_i, t01_i, t12_i)
        else:
            t_bursts = T.cast(T.ceildiv(cur_elems, 256), 'int32')
            t_fold64 = T.ceildiv(t_bursts * 8, 128)
            t_fold128 = T.ceildiv(t_fold64 * 64, 128)
            t_groups = T.cast(T.ceildiv(cur_blocks, 64), 'int32')
            reduce_bursts(x_ub, sub_ub, t_bursts)
            fold_sub32(sub_ub, t_fold64, t_fold128)
            encode_groups(sub_ub, out_ub, t_groups, clamp_i, add_i, bias_i, t01_i, t12_i)

    return run_flat_tile


def _make_reduce_padded_2d_b16_macro(dtype_str: str, rows_per_tile: int, bursts_per_row: int):
    gmax_to_u32 = _make_u16_gmax_to_u32_macro(dtype_str)

    @T.macro
    def reduce_2d_b16(x_ub, sub_ub, dim_i32):
        with T.SimdVF():
            mask_vl8 = S.pset(32, 'PAT_VL8')
            abs_mask = S.vdup(0x7FFF, T.uint16)
            zero_u16 = S.vdup(0, T.uint16)
            vci_2x = S.vshls(S.vci(0, T.int16), 1)
            vci_2x_p1 = S.vadds(vci_2x, 1)
            for r_idx in T.serial(rows_per_tile):
                for bc in T.serial(bursts_per_row):
                    rem_d = T.max(T.int32(0), T.min(T.int32(256), dim_i32 - bc * 256))
                    rem_v = S.vdup(T.cast(rem_d, 'int16'), T.int16)
                    ev_ok = S.vcmp(vci_2x, rem_v, op='lt')
                    od_ok = S.vcmp(vci_2x_p1, rem_v, op='lt')
                    even, odd = S.vld2(x_ub[r_idx, bc * 256], dist='DINTLV_B16')
                    ev_u16 = S.vsel(S.vand(T.reinterpret(even, 'uint16x128'), abs_mask), zero_u16, ev_ok)
                    od_u16 = S.vsel(S.vand(T.reinterpret(odd, 'uint16x128'), abs_mask), zero_u16, od_ok)
                    gmax = S.vcgmax(S.vmax(ev_u16, od_u16))
                    sub8 = gmax_to_u32(gmax, zero_u16)
                    S.vsts(sub_ub[(r_idx * bursts_per_row + bc) * 8], sub8, mask_vl8, dist='NORM_B32', extent=8)

    return reduce_2d_b16


def _make_reduce_padded_2d_f32_macro(rows_per_tile: int, bursts_per_row: int):
    @T.macro
    def reduce_2d_f32(x_ub, sub_ub, dim_i32):
        with T.SimdVF():
            mask_vl8 = S.pset(32, 'PAT_VL8')
            abs_mask = S.vdup(0x7FFFFFFF, T.uint32)
            zero_u32 = S.vdup(0, T.uint32)
            vci_2x = S.vshls(S.vci(0, T.int32), 1)
            vci_2x_p1 = S.vadds(vci_2x, 1)
            for r_idx in T.serial(rows_per_tile):
                for bc in T.serial(bursts_per_row):
                    rem0 = T.max(T.int32(0), T.min(T.int32(128), dim_i32 - bc * 256))
                    rem1 = T.max(T.int32(0), T.min(T.int32(128), dim_i32 - (bc * 256 + 128)))
                    r0_v = S.vdup(rem0, T.int32)
                    r1_v = S.vdup(rem1, T.int32)
                    e0, o0 = S.vld2(x_ub[r_idx, bc * 256], dist='DINTLV_B32')
                    e1, o1 = S.vld2(x_ub[r_idx, bc * 256 + 128], dist='DINTLV_B32')
                    e0_u = S.vsel(
                        S.vand(T.reinterpret(e0, 'uint32x64'), abs_mask), zero_u32, S.vcmp(vci_2x, r0_v, op='lt')
                    )
                    o0_u = S.vsel(
                        S.vand(T.reinterpret(o0, 'uint32x64'), abs_mask), zero_u32, S.vcmp(vci_2x_p1, r0_v, op='lt')
                    )
                    e1_u = S.vsel(
                        S.vand(T.reinterpret(e1, 'uint32x64'), abs_mask), zero_u32, S.vcmp(vci_2x, r1_v, op='lt')
                    )
                    o1_u = S.vsel(
                        S.vand(T.reinterpret(o1, 'uint32x64'), abs_mask), zero_u32, S.vcmp(vci_2x_p1, r1_v, op='lt')
                    )
                    qe, qo = S.vdintlv(S.vmax(e0_u, o0_u), S.vmax(e1_u, o1_u))
                    gmax = S.vcgmax(S.vmax(qe, qo))
                    S.vsts(sub_ub[(r_idx * bursts_per_row + bc) * 8], gmax, mask_vl8, dist='NORM_B32', extent=8)

    return reduce_2d_f32


def _make_encode_padded_2d_macro(dtype_str: str, blocks_per_row_ub: int, groups_64: int):
    encode_vec64 = _make_encode_vec64_macro(dtype_str)

    @T.macro
    def encode_2d_groups(sub_ub, out_ub, num_blocks_row_i, clamp_i, add_i, bias_i, t01_i, t12_i):
        with T.SimdVF():
            clamp_v = S.vdup(clamp_i, T.int32)
            add_v = S.vdup(T.cast(add_i, 'uint32'), T.uint32)
            bias_v = S.vdup(bias_i, T.int32)
            t01_v = S.vdup(t01_i, T.int32)
            t12_v = S.vdup(t12_i, T.int32)
            i0_v = S.vdup(0, T.int32)
            mask_vl64 = S.pset(8, 'PAT_VL64')
            vci_64 = S.vci(0, T.int32)
            col_mask_v = S.vdup(blocks_per_row_ub - 1, T.int32)
            nblk_row_v = S.vdup(num_blocks_row_i, T.int32)
            for g_idx in T.serial(groups_64):
                raw_u32 = S.vld(sub_ub[g_idx * 64])
                res = encode_vec64(raw_u32, clamp_v, add_v, bias_v, t01_v, t12_v)
                col_in_row = S.vand(S.vadds(vci_64, g_idx * 64), col_mask_v)
                is_pad_col = S.vcmp(col_in_row, nblk_row_v, op='ge')
                res = S.vsel(i0_v, res, is_pad_col)
                e16 = S.vpack(T.reinterpret(res, 'uint32x64'), part=0)
                e8 = S.vpack(e16, part=0)
                out_r = (g_idx * 64) // blocks_per_row_ub
                out_c = (g_idx * 64) % blocks_per_row_ub
                S.vsts(out_ub[out_r, out_c], e8, mask_vl64, dist='NORM_B8', extent=64)

    return encode_2d_groups


def _padded_2d_tile_spec(dtype_str: str, block_size: int, d_ub: int, tile_kib: int):
    elem_bytes = 2 if dtype_str in ('bfloat16', 'float16') else 4
    target_elems = (tile_kib * 1024) // elem_bytes
    blocks_per_row_ub = d_ub // block_size
    bursts_per_row = d_ub // 256
    min_rows = max(1, 64 // blocks_per_row_ub)
    if block_size == 128:
        min_rows = max(min_rows, 256 // (d_ub // 32))
    rows_per_tile = max(min_rows, (max(1, target_elems // d_ub) // min_rows) * min_rows)
    sub32_per_tile = (rows_per_tile * d_ub) // 32
    groups_64 = (rows_per_tile * blocks_per_row_ub) // 64
    return rows_per_tile, blocks_per_row_ub, bursts_per_row, sub32_per_tile, groups_64


def _make_simt_block_amax_macro(raw_mode: str):
    if raw_mode == 'fp32_i32':

        @T.macro
        def reduce_f32_block(x_raw, row, col_start, col_len):
            amax_i32 = T.alloc_var('int32', init=0)
            for k in T.serial(col_len):
                v = x_raw[row, col_start + k] & T.int32(0x7FFFFFFF)
                amax_i32 = T.max(amax_i32, v)
            return amax_i32

        return reduce_f32_block

    if raw_mode == 'bf16_u16':

        @T.macro
        def reduce_bf16_block(x_raw, row, col_start, col_len):
            max16 = T.alloc_var('int32', init=0)
            for k in T.serial(col_len):
                v16 = T.cast(x_raw[row, col_start + k], 'int32') & T.int32(0x7FFF)
                max16 = T.max(max16, v16)
            return max16 << 16

        return reduce_bf16_block

    @T.macro
    def reduce_fp16_block(x_raw, row, col_start, col_len):
        max16 = T.alloc_var('int32', init=0)
        for k in T.serial(col_len):
            v16 = T.cast(x_raw[row, col_start + k], 'int32') & T.int32(0x7FFF)
            max16 = T.max(max16, v16)
        sub_f32 = T.cast(max16, 'float32')
        sub_u = T.reinterpret(sub_f32, 'int32') - T.int32(0x0C000000)
        norm_u = (max16 << 13) + T.int32(0x38000000)
        spec_u = T.int32(0x7F800000) | ((max16 & T.int32(0x03FF)) << 13)
        u = T.Select(max16 >= T.int32(0x7C00), spec_u, norm_u)
        u = T.Select(max16 < T.int32(0x0400), sub_u, u)
        return T.Select(max16 == T.int32(0), T.int32(0), u)

    return reduce_fp16_block


def _make_simt_encode_scalar_macro(need_subnormal_norm: bool):
    @T.macro
    def encode_scalar(amax_in, clamp_i, add_i, bias_i, t01_i, t12_i):
        a_i32 = T.max(amax_in, clamp_i)
        a_u32 = T.cast(a_i32, 'uint32')
        add_u32 = T.cast(add_i, 'uint32')
        exp_n = T.cast((a_u32 + add_u32) >> T.uint32(23), 'int32')
        if need_subnormal_norm:
            sn_f = T.cast(a_i32, 'float32')
            sn_u = T.reinterpret(sn_f, 'uint32')
            exp_sn = T.cast((sn_u + add_u32) >> T.uint32(23), 'int32') - T.int32(149)
            exp_c = T.Select(a_i32 < T.int32(0x00800000), exp_sn, exp_n)
        else:
            exp_c = exp_n
        clamped = T.max(T.int32(0), T.min(T.int32(255), exp_c + bias_i))
        res = T.Select(a_i32 >= T.int32(0x7F800000), T.int32(255), clamped)
        res = T.Select(a_i32 <= t12_i, T.int32(1), res)
        res = T.Select(a_i32 <= t01_i, T.int32(0), res)
        return T.cast(res, 'uint8')

    return encode_scalar


def _make_simt_wave_macro(raw_mode: str, need_subnormal_norm: bool, num_rows, dim_len, out_row_bytes):
    reduce_block = _make_simt_block_amax_macro(raw_mode)
    encode_scalar = _make_simt_encode_scalar_macro(need_subnormal_norm)

    @T.macro
    def run_simt_elem(x_raw, out, idx, block_size, num_blocks_row, clamp_i, add_i, bias_i, t01_i, t12_i):
        row = idx // out_row_bytes
        col = idx - row * out_row_bytes
        if col >= num_blocks_row:
            out[row, col] = T.uint8(0)
        else:
            col_start = col * block_size
            col_len = T.min(block_size, dim_len - col_start)
            amax_i32 = reduce_block(x_raw, row, col_start, col_len)
            out[row, col] = encode_scalar(amax_i32, clamp_i, add_i, bias_i, t01_i, t12_i)

    @T.macro
    def run_simt_wave(x_raw, out, wave_base, block_size, num_blocks_row, clamp_i, add_i, bias_i, t01_i, t12_i):
        total_out = num_rows * out_row_bytes
        for lane in T.Parallel(_SIMT_THREADS):
            idx = wave_base + lane
            if idx < total_out:
                run_simt_elem(x_raw, out, idx, block_size, num_blocks_row, clamp_i, add_i, bias_i, t01_i, t12_i)

    return run_simt_wave


@tilelang.jit(out_idx=None, pass_configs=_SIMD_PASS_CONFIGS)
def get_quant_mx_scale_1core_kernel(dtype_str: str, block_size: int):
    elem_bytes = 2 if dtype_str in ('bfloat16', 'float16') else 4
    tile_elems = (64 * 1024) // elem_bytes
    tile_blocks = tile_elems // block_size
    sub32_per_tile = tile_elems // 32
    reduce_bursts = _make_reduce_flat_bursts_macro(dtype_str)
    fold_sub32 = _make_fold_sub32_macro(block_size)
    encode_groups = _make_encode_flat_groups_macro(dtype_str)
    n_blocks = T.dynamic('n_blocks', dtype='int64')
    n_elems = T.dynamic('n_elems', dtype='int64')

    @T.prim_func
    def quant_mx_scale_1core_kernel(
        src: T.Tensor((n_elems,), dtype_str),
        dst: T.Tensor((n_blocks,), 'uint8'),
        clamp_u32_i: T.int32,
        add_const_i: T.int32,
        exp_bias_add_i: T.int32,
        t01_i: T.int32,
        t12_i: T.int32,
    ):
        with T.Kernel(1) as _:
            x_ub = T.alloc_shared((tile_elems,), dtype_str)
            sub_ub = T.alloc_shared((sub32_per_tile,), 'uint32')
            out_ub = T.alloc_shared((tile_blocks,), 'uint8')
            t_bursts = T.cast(T.ceildiv(n_elems, 256), 'int32')
            t_fold64 = T.ceildiv(t_bursts * 8, 128)
            t_fold128 = T.ceildiv(t_fold64 * 64, 128)
            t_groups = T.cast(T.ceildiv(n_blocks, 64), 'int32')
            T.copy(src[0:n_elems], x_ub[0:n_elems])
            reduce_bursts(x_ub, sub_ub, t_bursts)
            fold_sub32(sub_ub, t_fold64, t_fold128)
            encode_groups(sub_ub, out_ub, t_groups, clamp_u32_i, add_const_i, exp_bias_add_i, t01_i, t12_i)
            T.copy(out_ub[0:n_blocks], dst[0:n_blocks])

    return quant_mx_scale_1core_kernel


@tilelang.jit(out_idx=None, pass_configs=_SIMD_PASS_CONFIGS)
def get_quant_mx_scale_flat_kernel(dtype_str: str, block_size: int, tile_kib: int, cores: int):
    elem_bytes = 2 if dtype_str in ('bfloat16', 'float16') else 4
    tile_elems = (tile_kib * 1024) // elem_bytes
    tile_blocks = tile_elems // block_size
    sub32_per_tile = tile_elems // 32
    run_flat_tile = _make_flat_tile_runner_macro(dtype_str, block_size, tile_elems, tile_blocks)
    n_blocks = T.dynamic('n_blocks', dtype='int64')
    n_elems = T.dynamic('n_elems', dtype='int64')

    @T.prim_func
    def quant_mx_scale_flat_kernel(
        x_in: T.Tensor((n_elems,), dtype_str),
        out: T.Tensor((n_blocks,), 'uint8'),
        clamp_i: T.int32,
        add_i: T.int32,
        bias_i: T.int32,
        t01_i: T.int32,
        t12_i: T.int32,
    ):
        with T.Kernel(cores) as bx:
            x_ub = T.alloc_shared((tile_elems,), dtype_str)
            sub_ub = T.alloc_shared((sub32_per_tile,), 'uint32')
            out_ub = T.alloc_shared((tile_blocks,), 'uint8')
            T.annotate_buffer_versions({x_ub: 2, sub_ub: 2, out_ub: 2})
            total_tiles = T.ceildiv(n_blocks, tile_blocks)
            n_waves = T.ceildiv(total_tiles, cores)
            for wave in T.Pipelined(n_waves, num_stages=2):
                tile_id = wave * cores + bx
                if tile_id < total_tiles:
                    blk_base = tile_id * tile_blocks
                    cur_blocks = T.min(tile_blocks, n_blocks - blk_base)
                    blk_end = blk_base + cur_blocks
                    elem_base = blk_base * block_size
                    cur_elems = cur_blocks * block_size
                    elem_end = elem_base + cur_elems
                    T.copy(x_in[elem_base:elem_end], x_ub[0:cur_elems])
                    run_flat_tile(x_ub, sub_ub, out_ub, cur_blocks, cur_elems, clamp_i, add_i, bias_i, t01_i, t12_i)
                    T.copy(out_ub[0:cur_blocks], out[blk_base:blk_end])

    return quant_mx_scale_flat_kernel


@tilelang.jit(out_idx=None, pass_configs=_SIMD_PASS_CONFIGS)
def get_quant_mx_scale_padded_2d_kernel(dtype_str: str, block_size: int, d_ub: int, tile_kib: int, cores: int):
    rows_per_tile, blocks_per_row_ub, bursts_per_row, sub32_per_tile, groups_64 = _padded_2d_tile_spec(
        dtype_str, block_size, d_ub, tile_kib
    )
    full_fold64 = sub32_per_tile // 128
    full_fold128 = sub32_per_tile // 256
    if dtype_str in ('bfloat16', 'float16'):
        reduce_2d = _make_reduce_padded_2d_b16_macro(dtype_str, rows_per_tile, bursts_per_row)
    else:
        reduce_2d = _make_reduce_padded_2d_f32_macro(rows_per_tile, bursts_per_row)
    fold_sub32 = _make_fold_sub32_macro(block_size)
    encode_2d = _make_encode_padded_2d_macro(dtype_str, blocks_per_row_ub, groups_64)
    num_rows = T.dynamic('num_rows', dtype='int64')
    dim_len = T.dynamic('dim_len', dtype='int64')

    @T.prim_func
    def quant_mx_scale_padded_2d_kernel(
        x_in: T.Tensor((num_rows, dim_len), dtype_str),
        out: T.Tensor((num_rows, blocks_per_row_ub), 'uint8'),
        num_blocks_row_i: T.int32,
        clamp_i: T.int32,
        add_i: T.int32,
        bias_i: T.int32,
        t01_i: T.int32,
        t12_i: T.int32,
    ):
        with T.Kernel(cores) as bx:
            x_ub = T.alloc_shared((rows_per_tile, d_ub), dtype_str)
            sub_ub = T.alloc_shared((sub32_per_tile,), 'uint32')
            out_ub = T.alloc_shared((rows_per_tile, blocks_per_row_ub), 'uint8')
            T.annotate_buffer_versions({x_ub: 2, sub_ub: 2, out_ub: 2})
            n_tiles = T.ceildiv(num_rows, rows_per_tile)
            n_waves = T.ceildiv(n_tiles, cores)
            dim_i32 = T.cast(dim_len, 'int32')
            for wave in T.Pipelined(n_waves, num_stages=2):
                tile_id = wave * cores + bx
                if tile_id < n_tiles:
                    r0 = tile_id * rows_per_tile
                    vr = T.min(rows_per_tile, num_rows - r0)
                    r1 = r0 + vr
                    T.copy(x_in[r0:r1, 0:dim_len], x_ub[0:vr, 0:dim_len])
                    reduce_2d(x_ub, sub_ub, dim_i32)
                    fold_sub32(sub_ub, full_fold64, full_fold128)
                    encode_2d(sub_ub, out_ub, num_blocks_row_i, clamp_i, add_i, bias_i, t01_i, t12_i)
                    T.copy(out_ub[0:vr, 0:blocks_per_row_ub], out[r0:r1, 0:blocks_per_row_ub])

    return quant_mx_scale_padded_2d_kernel


@tilelang.jit(out_idx=None)
def get_quant_mx_scale_simt_kernel(raw_mode: str, need_subnormal_norm: bool, cores: int):
    raw_dtype = 'int32' if raw_mode == 'fp32_i32' else 'uint16'
    num_rows = T.dynamic('num_rows', dtype='int64')
    dim_len = T.dynamic('dim_len', dtype='int64')
    out_row_bytes = T.dynamic('out_row_bytes', dtype='int64')
    run_wave = _make_simt_wave_macro(raw_mode, need_subnormal_norm, num_rows, dim_len, out_row_bytes)

    @T.prim_func
    def quant_mx_scale_simt_kernel(
        x_raw: T.Tensor((num_rows, dim_len), raw_dtype),
        out: T.Tensor((num_rows, out_row_bytes), 'uint8'),
        block_size: T.int64,
        num_blocks_row: T.int64,
        clamp_i: T.int32,
        add_i: T.int32,
        bias_i: T.int32,
        t01_i: T.int32,
        t12_i: T.int32,
    ):
        total_out = num_rows * out_row_bytes
        with T.Kernel(cores) as core, T.SimtVF(threads=_SIMT_THREADS):
            n_waves = T.ceildiv(total_out, cores * _SIMT_THREADS)
            for wave in T.serial(n_waves):
                wave_base = (wave * cores + core) * _SIMT_THREADS
                run_wave(x_raw, out, wave_base, block_size, num_blocks_row, clamp_i, add_i, bias_i, t01_i, t12_i)

    return quant_mx_scale_simt_kernel
