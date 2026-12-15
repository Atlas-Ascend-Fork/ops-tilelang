# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S


def norm_sum_zero_macro(is_max: bool):
    if is_max:

        @T.macro
        def keep_val(vec, zero_v):
            return vec

        return keep_val

    @T.macro
    def clear_neg_zero(vec, zero_v):
        return S.vadd(vec, zero_v)

    return clear_neg_zero


def combine_vec_macro(is_max: bool):
    if is_max:

        @T.macro
        def combine_max(lhs, rhs):
            return S.vmax(lhs, rhs)

        return combine_max

    @T.macro
    def combine_add(lhs, rhs):
        return S.vadd(lhs, rhs)

    return combine_add


def collapse_vec_macro(is_max: bool):
    if is_max:

        @T.macro
        def collapse_max(vec):
            return S.vcmax(vec)

        return collapse_max

    @T.macro
    def collapse_add(vec):
        return S.vcadd(vec)

    return collapse_add


def scale_vec_macro(is_mean: bool, pow2_mean: bool):
    if not is_mean:

        @T.macro
        def scale_noop(vec, scale_v):
            return vec

        return scale_noop

    if pow2_mean:

        @T.macro
        def scale_mul(vec, scale_v):
            return S.vmul(vec, scale_v)

        return scale_mul

    @T.macro
    def scale_div(vec, scale_v):
        v_in = vec
        mask_abs = T.reinterpret(S.vdup(T.uint32(0x7FFFFFFF), T.uint32), 'uint16x128')
        thresh_up = S.vdup(T.float32(1152921504606846976.0), T.float32)
        up_v = S.vdup(T.float32(18446744073709551616.0), T.float32)
        dn_v = S.vdup(T.float32(5.421010862427522e-20), T.float32)
        v_abs = T.reinterpret(S.vand(T.reinterpret(v_in, 'uint16x128'), mask_abs), 'float32x64')
        need_up = S.vcmp(v_abs, thresh_up, op='lt')
        v_w = S.vsel(S.vmul(v_in, up_v), v_in, need_up)
        q_w = S.vdiv(v_w, scale_v)
        return S.vsel(S.vmul(q_w, dn_v), q_w, need_up)

    return scale_div


def store_vec64_macro(out_dtype: str):
    if out_dtype == 'float32':

        @T.macro
        def store_f32(dst_ub, off, vec):
            S.vsts(dst_ub[off], vec)

        return store_f32

    @T.macro
    def store_b16(dst_ub, off, vec):
        S.vsts(dst_ub[off], S.vcvt(vec, out_dtype, part=0, sat=False), dist='PK_B32')

    return store_b16


def store_pair128_macro(out_dtype: str):
    if out_dtype == 'float32':

        @T.macro
        def store_pair_f32(dst_ub, off, even_v, odd_v):
            lo, hi = S.vintlv(even_v, odd_v)
            S.vsts(dst_ub[off], lo)
            S.vsts(dst_ub[off + 64], hi)

        return store_pair_f32

    vec_type = f'{out_dtype}x128'

    @T.macro
    def store_pair_b16(dst_ub, off, even_v, odd_v):
        e16 = S.vcvt(even_v, out_dtype, part=0, sat=False)
        o16 = S.vcvt(odd_v, out_dtype, part=1, sat=False)
        m16 = S.vor(T.reinterpret(e16, 'uint16x128'), T.reinterpret(o16, 'uint16x128'))
        S.vsts(dst_ub[off], T.reinterpret(m16, vec_type), dist='NORM_B16')

    return store_pair_b16


def load_b16_pair_macro(is_max: bool):
    combine = combine_vec_macro(is_max)

    @T.macro
    def load_pair(x_ub, off):
        packed = S.vld(x_ub[off])
        return combine(S.vcvt(packed, T.float32, part=0), S.vcvt(packed, T.float32, part=1))

    return load_pair


def reduce_f32_span_macro(is_max: bool):
    combine = combine_vec_macro(is_max)

    @T.macro
    def reduce_f32_span(x_ub, base_off, count, ident, acc_out):
        a0 = S.alloc_var(T.float32)
        a1 = S.alloc_var(T.float32)
        a0 = ident
        a1 = ident
        n128 = count // 128
        rem128 = count % 128
        for idx in T.serial(n128):
            a0 = combine(a0, S.vld(x_ub[base_off + idx * 128]))
            a1 = combine(a1, S.vld(x_ub[base_off + idx * 128 + 64]))
        a0 = combine(a0, a1)
        if rem128 >= 64:
            a0 = combine(a0, S.vld(x_ub[base_off + n128 * 128]))
        rem64 = rem128 % 64
        if rem64 > 0:
            off_t = base_off + n128 * 128 + (rem128 // 64) * 64
            mask = S.update_mask(rem64, 32)
            a0 = combine(a0, S.vsel(S.vld(x_ub[off_t]), ident, mask))
        acc_out[0] = combine(acc_out[0], a0)

    return reduce_f32_span


def reduce_b16_tail_macro(is_max: bool):
    combine = combine_vec_macro(is_max)

    @T.macro
    def reduce_b16_tail(x_ub, base_off, rem128, ident, acc_out):
        a0 = S.alloc_var(T.float32)
        a0 = acc_out[0]
        if rem128 >= 64:
            u0 = S.vcvt(S.vld(x_ub[base_off], dist='UNPK_B16'), T.float32, part=0)
            a0 = combine(a0, u0)
        rem64 = rem128 % 64
        if rem64 > 0:
            off_t = base_off + (rem128 // 64) * 64
            vt = S.vcvt(S.vld(x_ub[off_t], dist='UNPK_B16'), T.float32, part=0)
            mask = S.update_mask(rem64, 32)
            a0 = combine(a0, S.vsel(vt, ident, mask))
        acc_out[0] = a0

    return reduce_b16_tail


def reduce_b16_span_macro(is_max: bool):
    combine = combine_vec_macro(is_max)
    load_pair = load_b16_pair_macro(is_max)
    reduce_tail = reduce_b16_tail_macro(is_max)

    @T.macro
    def reduce_b16_span(x_ub, base_off, count, ident, acc_out):
        a0 = S.alloc_var(T.float32)
        a1 = S.alloc_var(T.float32)
        a0 = ident
        a1 = ident
        n256 = count // 256
        rem256 = count % 256
        for idx in T.serial(n256):
            a0 = combine(a0, load_pair(x_ub, base_off + idx * 256))
            a1 = combine(a1, load_pair(x_ub, base_off + idx * 256 + 128))
        a0 = combine(a0, a1)
        if rem256 >= 128:
            a0 = combine(a0, load_pair(x_ub, base_off + n256 * 256))
        tile_slot = S.alloc_local((1,), T.float32)
        tile_slot[0] = a0
        rem128 = rem256 % 128
        if rem128 > 0:
            tail_base = base_off + n256 * 256 + (rem256 // 128) * 128
            reduce_tail(x_ub, tail_base, rem128, ident, tile_slot)
        acc_out[0] = combine(acc_out[0], tile_slot[0])

    return reduce_b16_span


def reduce_span_macro(in_dtype: str, is_max: bool):
    if in_dtype == 'float32':
        return reduce_f32_span_macro(is_max)
    return reduce_b16_span_macro(is_max)


def finalize_buf_macro(is_mean: bool, pow2_mean: bool, out_dtype: str, clear_neg_zero: bool = False):
    scale_vec = scale_vec_macro(is_mean, pow2_mean)
    store_vec = store_vec64_macro(out_dtype)
    norm_zero = norm_sum_zero_macro(not clear_neg_zero)

    @T.macro
    def finalize_buf(src_ub, y_ub, count, scale_f32):
        scale_v = S.vdup(scale_f32, T.float32)
        zero_v = S.vdup(T.float32(0.0), T.float32)
        for ov in T.serial(T.ceildiv(count, 64)):
            off_o = ov * 64
            val = scale_vec(norm_zero(S.vld(src_ub[off_o]), zero_v), scale_v)
            store_vec(y_ub, off_o, val)

    return finalize_buf


@T.macro
def init_acc_ub(acc_ub, width, init_scalar):
    with T.SimdVF():
        ident = S.vdup(init_scalar, T.float32)
        for idx in T.serial(T.ceildiv(width, 64)):
            S.vsts(acc_ub[idx * 64], ident)
    T.ascend_pipe_barrier('PIPE_V')


@T.macro
def scalar_nan_max(acc_cur, val_cur):
    val_u32 = T.reinterpret(val_cur, 'uint32')
    acc_u32 = T.reinterpret(acc_cur, 'uint32')
    is_val_nan = (val_u32 & T.uint32(0x7FFFFFFF)) > T.uint32(0x7F800000)
    is_acc_nan = (acc_u32 & T.uint32(0x7FFFFFFF)) > T.uint32(0x7F800000)
    pos_zero_wins = (val_u32 == T.uint32(0)) & (acc_u32 == T.uint32(0x80000000))
    chosen = T.Select((val_cur > acc_cur) | pos_zero_wins, val_cur, acc_cur)
    return T.Select(is_val_nan, val_cur, T.Select(is_acc_nan, acc_cur, chosen))


@T.macro
def scalar_safe_div(num, denom):
    num_val = num
    num_abs_u32 = T.reinterpret(num_val, 'uint32') & T.uint32(0x7FFFFFFF)
    need_up = num_abs_u32 < T.uint32(0x5D800000)
    up = T.float32(18446744073709551616.0)
    dn = T.float32(5.421010862427522e-20)
    num_w = T.Select(need_up, num_val * up, num_val)
    q_w = num_w / denom
    return T.Select(need_up, q_w * dn, q_w)
