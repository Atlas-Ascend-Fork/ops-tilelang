# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

PARTIAL_STRIDE = 16
L2_FAST_LO_BITS = 0x30800000
L2_FAST_HI_BITS = 0x55800000
L1_FAST_LO_BITS = 0x1F800000
L1_FAST_HI_BITS = 0x6C800000
INF_BITS = 0x7F800000


def make_load_vec_2d(buf, buf_slot: int, dtype: str):
    if dtype == 'float32':

        @T.macro
        def load_v(offset):
            return S.vld(buf[buf_slot, offset])

        return load_v

    @T.macro
    def load_v(offset):
        return S.vcvt(S.vld(buf[buf_slot, offset], dist='UNPK_B16'), T.float32, part=0)

    return load_v


def make_store_vec_2d(buf, buf_slot: int, dtype: str):
    if dtype == 'float32':

        @T.macro
        def store_v(offset, val):
            S.vsts(buf[buf_slot, offset], val)

        return store_v

    @T.macro
    def store_v(offset, val):
        S.vsts(buf[buf_slot, offset], S.vcvt(val, dtype, sat=False), dist='PK_B32')

    return store_v


def make_load_vec_1d(buf, dtype: str):
    if dtype == 'float32':

        @T.macro
        def load_v(offset):
            return S.vld(buf[offset])

        return load_v

    @T.macro
    def load_v(offset):
        return S.vcvt(S.vld(buf[offset], dist='UNPK_B16'), T.float32, part=0)

    return load_v


def make_store_vec_1d(buf, dtype: str):
    if dtype == 'float32':

        @T.macro
        def store_v(offset, val):
            S.vsts(buf[offset], val)

        return store_v

    @T.macro
    def store_v(offset, val):
        S.vsts(buf[offset], S.vcvt(val, dtype, sat=False), dist='PK_B32')

    return store_v


@T.macro
def zero_acc_mx_ub(acc_ub, mx_ub, norm_mode):
    with T.SimdVF():
        mask = S.pset(32, 'PAT_ALL')
        S.vsts(mx_ub[0], S.vdup(0, T.int32, mask), mask, 'NORM_B32')
        if norm_mode != 'linf':
            z_f32 = S.vdup(T.float32(0.0), T.float32, mask)
            for slot_i in T.serial(12):
                S.vsts(acc_ub[slot_i * 64], z_f32, mask, 'NORM_B32')
    T.ascend_pipe_barrier('PIPE_ALL')


@T.macro
def zero_acc_ub_quad(acc_ub):
    with T.SimdVF():
        mask = S.pset(32, 'PAT_ALL')
        z_f32 = S.vdup(T.float32(0.0), T.float32, mask)
        for slot_i in T.serial(12):
            S.vsts(acc_ub[slot_i * 64], z_f32, mask, 'NORM_B32')
    T.ascend_pipe_barrier('PIPE_V')


@T.macro
def _barrel_shift_left_i64(val, k_sh):
    out = T.alloc_var(T.int64, init=val)
    if (k_sh & 32) != 0:
        out = out << T.int64(32)
    if (k_sh & 16) != 0:
        out = out << T.int64(16)
    if (k_sh & 8) != 0:
        out = out << T.int64(8)
    if (k_sh & 4) != 0:
        out = out << T.int64(4)
    if (k_sh & 2) != 0:
        out = out << T.int64(2)
    if (k_sh & 1) != 0:
        out = out << T.int64(1)
    return out


@T.macro
def _barrel_shift_right_i64(val, k_sh):
    out = T.alloc_var(T.int64, init=val)
    if (k_sh & 32) != 0:
        out = out >> T.int64(32)
    if (k_sh & 16) != 0:
        out = out >> T.int64(16)
    if (k_sh & 8) != 0:
        out = out >> T.int64(8)
    if (k_sh & 4) != 0:
        out = out >> T.int64(4)
    if (k_sh & 2) != 0:
        out = out >> T.int64(2)
    if (k_sh & 1) != 0:
        out = out >> T.int64(1)
    return out


@T.macro
def _bitlen_pos_i64(val):
    v = T.alloc_var(T.int64, init=val)
    bl = T.alloc_var(T.int32, init=1)
    if v >= T.int64(4294967296):
        v = v >> T.int64(32)
        bl = bl + 32
    if v >= T.int64(65536):
        v = v >> T.int64(16)
        bl = bl + 16
    if v >= T.int64(256):
        v = v >> T.int64(8)
        bl = bl + 8
    if v >= T.int64(16):
        v = v >> T.int64(4)
        bl = bl + 4
    if v >= T.int64(4):
        v = v >> T.int64(2)
        bl = bl + 2
    if v >= T.int64(2):
        bl = bl + 1
    return bl


@T.macro
def _update_emax_from_bits(bits_i32, pe_i32, k_pow, q_ub):
    u = T.alloc_var(T.int32, init=bits_i32 & 0x7FFFFFFF)
    if u != 0 and u < INF_BITS:
        sh = T.alloc_var(T.int32, init=0)
        if u < 0x00800000:
            u = T.reinterpret(T.reinterpret(u, 'float32') * T.float32(2.0**64), 'int32') & 0x7FFFFFFF
            sh = -64
        e_s = T.cast((u // 8388608) - 127 + sh + k_pow * pe_i32, T.int64)
        if q_ub[5] == T.int64(0) or e_s > q_ub[4]:
            q_ub[4] = e_s
            q_ub[5] = T.int64(1)


@T.macro
def _accum_q90_high_bands(m24, sign, d, q_ub):
    sh_l = T.alloc_var(T.int32, init=0)
    if d <= 7:
        sh_l = 7 - d
    if d > 7 and d <= 37:
        sh_l = 37 - d
    if d > 37 and d <= 67:
        sh_l = 67 - d
    shifted = _barrel_shift_left_i64(m24, sh_l)
    if d <= 7:
        q_ub[0] = q_ub[0] + sign * shifted
    if d > 7 and d <= 37:
        q_ub[0] = q_ub[0] + sign * (shifted >> T.int64(30))
        q_ub[1] = q_ub[1] + sign * (shifted & T.int64(0x3FFFFFFF))
    if d > 37 and d <= 67:
        q_ub[1] = q_ub[1] + sign * (shifted >> T.int64(30))
        q_ub[2] = q_ub[2] + sign * (shifted & T.int64(0x3FFFFFFF))


@T.macro
def _accum_q90_low_bands(m24, sign, d, q_ub):
    sh_r = T.alloc_var(T.int32, init=0)
    if d > 67 and d <= 90:
        sh_r = d - 67
    top_r = _barrel_shift_right_i64(m24, sh_r)
    back_r = _barrel_shift_left_i64(top_r, sh_r)
    need_sticky = T.alloc_var(T.int32, init=0)
    if d > 67 and d <= 90:
        q_ub[2] = q_ub[2] + sign * top_r
    if d > 67 and d <= 90 and back_r != m24:
        need_sticky = 1
    if d > 90:
        need_sticky = 1
    if need_sticky != 0 and sign <= T.int64(0):
        q_ub[2] = q_ub[2] - T.int64(1)
    if need_sticky != 0:
        q_ub[3] = T.int64(1)


@T.macro
def _accum_q90_shifted(m24, sign, d, q_ub):
    if d <= 67:
        _accum_q90_high_bands(m24, sign, d, q_ub)
    if d > 67:
        _accum_q90_low_bands(m24, sign, d, q_ub)


@T.macro
def _add_fp32_bits_to_q90(bits_i32, pe_i32, k_pow, q_ub):
    u = T.alloc_var(T.int32, init=bits_i32 & 0x7FFFFFFF)
    if u != 0 and u < INF_BITS:
        sign = T.alloc_var(T.int64, init=T.int64(1))
        if bits_i32 < 0:
            sign = T.int64(-1)
        sh = T.alloc_var(T.int32, init=0)
        if u < 0x00800000:
            u = T.reinterpret(T.reinterpret(u, 'float32') * T.float32(2.0**64), 'int32') & 0x7FFFFFFF
            sh = -64
        m24 = T.cast((u & 0x007FFFFF) | 0x00800000, T.int64)
        e_s = T.cast((u // 8388608) - 127 + sh + k_pow * pe_i32, T.int64)
        d = T.cast(q_ub[4] - e_s, T.int32)
        _accum_q90_shifted(m24, sign, d, q_ub)


@T.macro
def _extract_sig56_from_limbs(q0, q1, q2, st_in, q_ub):
    bl = _bitlen_pos_i64(q0)
    st = T.alloc_var(T.int64, init=st_in)
    sig56 = T.alloc_var(T.int64, init=T.int64(0))
    shl_q0 = T.max(0, 56 - bl)
    q0_shl = _barrel_shift_left_i64(q0, shl_q0)
    sh_q1 = T.max(0, 26 - bl)
    q1_shl = _barrel_shift_left_i64(q1, sh_q1)
    shr_src = T.alloc_var(T.int64, init=q0)
    shr_amt = T.alloc_var(T.int32, init=0)
    if bl > 56:
        shr_src = q0
        shr_amt = bl - 56
    if bl >= 26 and bl <= 56:
        shr_src = q1
        shr_amt = bl - 26
    if bl < 26:
        shr_src = q2
        shr_amt = bl + 4
    hi_part = _barrel_shift_right_i64(shr_src, shr_amt)
    back_part = _barrel_shift_left_i64(hi_part, shr_amt)
    if back_part != shr_src:
        st = T.int64(1)
    if bl > 56 and (q1 != T.int64(0) or q2 != T.int64(0)):
        st = T.int64(1)
    if bl >= 26 and bl <= 56 and q2 != T.int64(0):
        st = T.int64(1)
    if bl > 56:
        sig56 = hi_part
    if bl >= 26 and bl <= 56:
        sig56 = q0_shl | hi_part
    if bl < 26:
        sig56 = q0_shl | q1_shl | hi_part
    q_ub[6] = sig56
    q_ub[7] = q_ub[4] - T.int64(31) + T.cast(bl, T.int64)
    q_ub[3] = st


@T.macro
def _normalize_q90_to_sig56(q_ub):
    q2_raw = q_ub[2]
    r2 = q2_raw & T.int64(0x3FFFFFFF)
    q1_raw = q_ub[1] + (q2_raw - r2) // T.int64(1073741824)
    r1 = q1_raw & T.int64(0x3FFFFFFF)
    q0 = T.alloc_var(T.int64, init=q_ub[0] + (q1_raw - r1) // T.int64(1073741824))
    q1 = T.alloc_var(T.int64, init=r1)
    q2 = T.alloc_var(T.int64, init=r2)
    e_m = T.alloc_var(T.int64, init=q_ub[4])
    if q0 == T.int64(0) and (q1 != T.int64(0) or q2 != T.int64(0)):
        q0 = q1
        q1 = q2
        q2 = T.int64(0)
        e_m = e_m - T.int64(30)
    if q0 == T.int64(0) and q1 != T.int64(0):
        q0 = q1
        q1 = T.int64(0)
        e_m = e_m - T.int64(30)
    q_ub[4] = e_m
    if q0 <= T.int64(0):
        q_ub[6] = T.int64(0)
        q_ub[7] = T.int64(0)
        q_ub[3] = T.int64(0)
    else:
        _extract_sig56_from_limbs(q0, q1, q2, q_ub[3], q_ub)


@T.macro
def _rshift_rne_i64(val, st, shr):
    q = T.alloc_var(T.int64, init=_barrel_shift_right_i64(val, shr))
    rem = val - _barrel_shift_left_i64(q, shr)
    half = _barrel_shift_left_i64(T.int64(1), shr - 1)
    if rem > half or (rem == half and (st | (q & T.int64(1))) != T.int64(0)):
        q = q + T.int64(1)
    return q


@T.macro
def _pack_pos_int_to_fp32(val, base_exp):
    res = T.alloc_var(T.int32, init=0)
    if val != T.int64(0):
        bl = _bitlen_pos_i64(val)
        sh = _barrel_shift_left_i64(val, 24 - bl)
        res = ((base_exp + bl + 127) * 8388608) | (T.cast(sh, T.int32) & 0x007FFFFF)
    return res


@T.macro
def _pack_q90_to_df(q_ub, out_pack_ub):
    _normalize_q90_to_sig56(q_ub)
    sig56 = q_ub[6]
    if sig56 == T.int64(0):
        out_pack_ub[0] = 0
        out_pack_ub[3] = 0
        out_pack_ub[4] = 0
    else:
        e_top = T.cast(q_ub[7], T.int32)
        hi24 = T.cast(sig56 >> T.int64(32), T.int32)
        out_pack_ub[0] = ((e_top + 127) * 8388608) | (hi24 & 0x007FFFFF)
        mid24 = (sig56 >> T.int64(8)) & T.int64(0xFFFFFF)
        lo9 = ((sig56 & T.int64(0xFF)) << T.int64(1)) | q_ub[3]
        out_pack_ub[3] = _pack_pos_int_to_fp32(mid24, e_top - 48)
        out_pack_ub[4] = _pack_pos_int_to_fp32(lo9, e_top - 57)


@T.macro
def _merge_df_into_reg3(acc_reg, t_hi, t_lo, mask):
    a0 = acc_reg[0]
    a1 = acc_reg[1]
    a2 = acc_reg[2]
    s1 = S.vadd(a0, t_hi, mask)
    v1 = S.vsub(s1, a0, mask)
    e1 = S.vadd(S.vsub(a0, S.vsub(s1, v1, mask), mask), S.vsub(t_hi, v1, mask), mask)
    s2 = S.vadd(a1, e1, mask)
    v2 = S.vsub(s2, a1, mask)
    e2 = S.vadd(S.vsub(a1, S.vsub(s2, v2, mask), mask), S.vsub(e1, v2, mask), mask)
    a2_1 = S.vadd(a2, e2, mask)
    s3 = S.vadd(s1, t_lo, mask)
    v3 = S.vsub(s3, s1, mask)
    e3 = S.vadd(S.vsub(s1, S.vsub(s3, v3, mask), mask), S.vsub(t_lo, v3, mask), mask)
    s4 = S.vadd(s2, e3, mask)
    v4 = S.vsub(s4, s2, mask)
    e4 = S.vadd(S.vsub(s2, S.vsub(s4, v4, mask), mask), S.vsub(e3, v4, mask), mask)
    a2_2 = S.vadd(a2_1, e4, mask)
    r1 = S.vadd(s4, a2_2, mask)
    u1 = S.vsub(r1, s4, mask)
    a2_3 = S.vadd(S.vsub(s4, S.vsub(r1, u1, mask), mask), S.vsub(a2_2, u1, mask), mask)
    r0 = S.vadd(s3, r1, mask)
    u0 = S.vsub(r0, s3, mask)
    r1_e = S.vadd(S.vsub(s3, S.vsub(r0, u0, mask), mask), S.vsub(r1, u0, mask), mask)
    r1_f = S.vadd(r1_e, a2_3, mask)
    u2 = S.vsub(r1_f, r1_e, mask)
    a2_f = S.vadd(S.vsub(r1_e, S.vsub(r1_f, u2, mask), mask), S.vsub(a2_3, u2, mask), mask)
    acc_reg[0] = r0
    acc_reg[1] = r1_f
    acc_reg[2] = a2_f


@T.macro
def _merge_df_into_acc3_slot(acc_ub, base_off, t_hi, t_lo, mask):
    acc_reg = S.alloc_local(3, 'float32')
    acc_reg[0] = S.vld(acc_ub[base_off], 'NORM')
    acc_reg[1] = S.vld(acc_ub[base_off + 256], 'NORM')
    acc_reg[2] = S.vld(acc_ub[base_off + 512], 'NORM')
    _merge_df_into_reg3(acc_reg, t_hi, t_lo, mask)
    S.vsts(acc_ub[base_off], acc_reg[0], mask, 'NORM_B32')
    S.vsts(acc_ub[base_off + 256], acc_reg[1], mask, 'NORM_B32')
    S.vsts(acc_ub[base_off + 512], acc_reg[2], mask, 'NORM_B32')


@T.macro
def _fold_acc3_quad_to_reg3(acc_ub, acc_reg, mask):
    acc_reg[0] = S.vld(acc_ub[0], 'NORM')
    acc_reg[1] = S.vld(acc_ub[256], 'NORM')
    acc_reg[2] = S.vld(acc_ub[512], 'NORM')
    for q_idx in T.serial(3):
        off = (q_idx + 1) * 64
        _merge_df_into_reg3(acc_reg, S.vld(acc_ub[off], 'NORM'), S.vld(acc_ub[off + 256], 'NORM'), mask)
        acc_reg[2] = S.vadd(acc_reg[2], S.vld(acc_ub[off + 512], 'NORM'), mask)


@T.macro
def _merge_t3_into_acc3_slot(acc_ub, base_off, t0, t1, t2, mask):
    acc_reg = S.alloc_local(3, 'float32')
    acc_reg[0] = S.vld(acc_ub[base_off], 'NORM')
    acc_reg[1] = S.vld(acc_ub[base_off + 256], 'NORM')
    acc_reg[2] = S.vld(acc_ub[base_off + 512], 'NORM')
    _merge_df_into_reg3(acc_reg, t0, t1, mask)
    acc_reg[2] = S.vadd(acc_reg[2], t2, mask)
    S.vsts(acc_ub[base_off], acc_reg[0], mask, 'NORM_B32')
    S.vsts(acc_ub[base_off + 256], acc_reg[1], mask, 'NORM_B32')
    S.vsts(acc_ub[base_off + 512], acc_reg[2], mask, 'NORM_B32')


@T.macro
def _fold_acc3_quad_to_vec0(acc_ub, mask):
    acc_reg = S.alloc_local(3, 'float32')
    _fold_acc3_quad_to_reg3(acc_ub, acc_reg, mask)
    S.vsts(acc_ub[0], acc_reg[0], mask, 'NORM_B32')
    S.vsts(acc_ub[256], acc_reg[1], mask, 'NORM_B32')
    S.vsts(acc_ub[512], acc_reg[2], mask, 'NORM_B32')


@T.macro
def _collapse_vec0_fp32_3limb(acc_ub, out_pack_ub):
    s0 = T.alloc_var(T.float32, init=0.0)
    s1 = T.alloc_var(T.float32, init=0.0)
    s2 = T.alloc_var(T.float32, init=0.0)
    for limb in T.serial(3):
        base = limb * 256
        for ii in T.serial(64):
            val = acc_ub[base + ii]
            if val != T.float32(0.0):
                t1 = s0 + val
                v1 = t1 - s0
                e1 = (s0 - (t1 - v1)) + (val - v1)
                t2 = s1 + e1
                v2 = t2 - s1
                e2 = (s1 - (t2 - v2)) + (e1 - v2)
                s0 = t1
                s1 = t2
                s2 = s2 + e2
    out_pack_ub[0] = T.reinterpret(s0, 'int32')
    out_pack_ub[3] = T.reinterpret(s1, 'int32')
    out_pack_ub[4] = T.reinterpret(s2, 'int32')


@T.macro
def _collapse_vec0_exact_to_pack(acc_ub, out_pack_ub, q_ub):
    for qi in T.serial(6):
        q_ub[qi] = T.int64(0)
    for flat_i in T.serial(192):
        idx = (flat_i // 64) * 256 + (flat_i % 64)
        _update_emax_from_bits(T.reinterpret(acc_ub[idx], 'int32'), 0, 1, q_ub)
    if q_ub[5] == T.int64(0):
        out_pack_ub[0] = 0
        out_pack_ub[3] = 0
        out_pack_ub[4] = 0
    if q_ub[5] != T.int64(0):
        for flat_i in T.serial(192):
            idx = (flat_i // 64) * 256 + (flat_i % 64)
            _add_fp32_bits_to_q90(T.reinterpret(acc_ub[idx], 'int32'), 0, 1, q_ub)
        _pack_q90_to_df(q_ub, out_pack_ub)


@T.macro
def collapse_acc_mx_ub(acc_ub, mx_ub, out_pack_ub, q_ub, norm_mode):
    T.ascend_pipe_barrier('PIPE_V')
    with T.SimdVF():
        mask = S.pset(32, 'PAT_ALL')
        S.vsts(mx_ub[0], S.vcmax(S.vld(mx_ub[0], 'NORM'), mask), dist='ONEPT_B32')
        if norm_mode != 'linf':
            _fold_acc3_quad_to_vec0(acc_ub, mask)
    T.ascend_pipe_barrier('PIPE_ALL')
    out_pack_ub[0] = 0
    out_pack_ub[3] = 0
    out_pack_ub[4] = 0
    if norm_mode != 'linf' and mx_ub[0] > 0 and mx_ub[0] < INF_BITS:
        _collapse_vec0_fp32_3limb(acc_ub, out_pack_ub)


@T.macro
def collapse_acc_quad_only(acc_ub, out_pack_ub, q_ub):
    T.ascend_pipe_barrier('PIPE_V')
    with T.SimdVF():
        mask = S.pset(32, 'PAT_ALL')
        _fold_acc3_quad_to_vec0(acc_ub, mask)
    T.ascend_pipe_barrier('PIPE_ALL')
    _collapse_vec0_exact_to_pack(acc_ub, out_pack_ub, q_ub)


@T.macro
def compute_rescale_flag(core_max, norm_mode):
    flag = T.alloc_var(T.int32, init=0)
    if norm_mode == 'l2':
        if core_max > 0 and core_max < L2_FAST_LO_BITS:
            flag = 1
        if core_max > L2_FAST_HI_BITS and core_max < INF_BITS:
            flag = 1
    elif norm_mode == 'l1':
        if core_max > 0 and core_max < L1_FAST_LO_BITS:
            flag = 1
        if core_max > L1_FAST_HI_BITS and core_max < INF_BITS:
            flag = 1
    return flag


@T.macro
def init_idx_64(idx_ub):
    for ii in T.serial(64):
        idx_ub[ii] = ii


@T.macro
def _add_3limb_lane(t0, t1, t2, idx, term, mask):
    a0 = t0[idx]
    s1 = S.vadd(a0, term, mask)
    v1 = S.vsub(s1, a0, mask)
    e1 = S.vadd(S.vsub(a0, S.vsub(s1, v1, mask), mask), S.vsub(term, v1, mask), mask)
    a1 = t1[idx]
    s2 = S.vadd(a1, e1, mask)
    v2 = S.vsub(s2, a1, mask)
    e2 = S.vadd(S.vsub(a1, S.vsub(s2, v2, mask), mask), S.vsub(e1, v2, mask), mask)
    t0[idx] = s1
    t1[idx] = s2
    t2[idx] = S.vadd(t2[idx], e2, mask)


@T.macro
def _add_exact_sq_3limb_lane(t0, t1, t2, idx, v, split_c, two_v, mask):
    c = S.vmul(split_c, v, mask)
    x_hi = S.vsub(c, S.vsub(c, v, mask), mask)
    x_lo = S.vsub(v, x_hi, mask)
    sq_hi = S.vmul(v, v, mask)
    p_hi = S.vsub(S.vmul(x_hi, x_hi, mask), sq_hi, mask)
    p_mid = S.vmul(S.vmul(two_v, x_hi, mask), x_lo, mask)
    sq_lo = S.vadd(S.vadd(p_hi, p_mid, mask), S.vmul(x_lo, x_lo, mask), mask)
    _add_3limb_lane(t0, t1, t2, idx, sq_hi, mask)
    _add_3limb_lane(t0, t1, t2, idx, sq_lo, mask)


@T.macro
def _zero_t3_quad(t0, t1, t2, mask):
    z = S.vdup(T.float32(0.0), T.float32, mask)
    t0[0] = z
    t1[0] = z
    t2[0] = z
    t0[1] = z
    t1[1] = z
    t2[1] = z
    t0[2] = z
    t1[2] = z
    t2[2] = z
    t0[3] = z
    t1[3] = z
    t2[3] = z


@T.macro
def _flush_t3_quad(acc_ub, t0, t1, t2, mask):
    _merge_t3_into_acc3_slot(acc_ub, 0, t0[0], t1[0], t2[0], mask)
    _merge_t3_into_acc3_slot(acc_ub, 64, t0[1], t1[1], t2[1], mask)
    _merge_t3_into_acc3_slot(acc_ub, 128, t0[2], t1[2], t2[2], mask)
    _merge_t3_into_acc3_slot(acc_ub, 192, t0[3], t1[3], t2[3], mask)


@T.macro
def _zero_a2_quad(a_hi, a_lo, mask):
    z = S.vdup(T.float32(0.0), T.float32, mask)
    a_hi[0] = z
    a_lo[0] = z
    a_hi[1] = z
    a_lo[1] = z
    a_hi[2] = z
    a_lo[2] = z
    a_hi[3] = z
    a_lo[3] = z


@T.macro
def _add_2limb_lane(a_hi, a_lo, idx, term, mask):
    a0 = a_hi[idx]
    s1 = S.vadd(a0, term, mask)
    v1 = S.vsub(s1, a0, mask)
    e1 = S.vadd(S.vsub(a0, S.vsub(s1, v1, mask), mask), S.vsub(term, v1, mask), mask)
    a_hi[idx] = s1
    a_lo[idx] = S.vadd(a_lo[idx], e1, mask)


@T.macro
def _flush_a1_to_a2_quad(a_hi, a_lo, s_quad, mask):
    _add_2limb_lane(a_hi, a_lo, 0, s_quad[0], mask)
    _add_2limb_lane(a_hi, a_lo, 1, s_quad[1], mask)
    _add_2limb_lane(a_hi, a_lo, 2, s_quad[2], mask)
    _add_2limb_lane(a_hi, a_lo, 3, s_quad[3], mask)


@T.macro
def _zero_s1_quad(s_quad, mask):
    z = S.vdup(T.float32(0.0), T.float32, mask)
    s_quad[0] = z
    s_quad[1] = z
    s_quad[2] = z
    s_quad[3] = z


@T.macro
def _accum_s1_quad_l2(s_q, v0, v1, v2, v3, mask):
    s_q[0] = S.vadd(s_q[0], S.vmul(v0, v0, mask), mask)
    s_q[1] = S.vadd(s_q[1], S.vmul(v1, v1, mask), mask)
    s_q[2] = S.vadd(s_q[2], S.vmul(v2, v2, mask), mask)
    s_q[3] = S.vadd(s_q[3], S.vmul(v3, v3, mask), mask)


@T.macro
def _accum_s1_quad_l1(s_q, b0, b1, b2, b3, mask):
    s_q[0] = S.vadd(s_q[0], T.reinterpret(b0, 'float32x64'), mask)
    s_q[1] = S.vadd(s_q[1], T.reinterpret(b1, 'float32x64'), mask)
    s_q[2] = S.vadd(s_q[2], T.reinterpret(b2, 'float32x64'), mask)
    s_q[3] = S.vadd(s_q[3], T.reinterpret(b3, 'float32x64'), mask)


def _make_quad_accum_block(load_v, norm_mode: str):
    @T.macro
    def run_block(q_start, q_cnt, clear_sign, mx_pair, s_q, mask):
        for qi in T.serial(q_cnt):
            base = (q_start + qi) * 256
            v0, v1, v2, v3 = load_v(base), load_v(base + 64), load_v(base + 128), load_v(base + 192)
            b0 = S.vand(T.reinterpret(v0, 'int32x64'), clear_sign, mask)
            b1 = S.vand(T.reinterpret(v1, 'int32x64'), clear_sign, mask)
            b2 = S.vand(T.reinterpret(v2, 'int32x64'), clear_sign, mask)
            b3 = S.vand(T.reinterpret(v3, 'int32x64'), clear_sign, mask)
            mx_pair[0] = S.vmax(mx_pair[0], S.vmax(b0, b1, mask), mask)
            mx_pair[1] = S.vmax(mx_pair[1], S.vmax(b2, b3, mask), mask)
            if norm_mode == 'l2':
                _accum_s1_quad_l2(s_q, v0, v1, v2, v3, mask)
            elif norm_mode == 'l1':
                _accum_s1_quad_l1(s_q, b0, b1, b2, b3, mask)

    return run_block


def _make_reduce_quad_vf(load_v, norm_mode: str, acc_ub, mx_ub):
    run_block = _make_quad_accum_block(load_v, norm_mode)

    @T.macro
    def run_quad(n_quad):
        with T.SimdVF():
            mask = S.pset(32, 'PAT_ALL')
            clear_sign = S.vdup(0x7FFFFFFF, T.int32, mask)
            mx_pair = S.alloc_local(2, 'int32')
            mx_pair[0] = S.vld(mx_ub[0], 'NORM')
            mx_pair[1] = S.vdup(0, T.int32, mask)
            a_hi = S.alloc_local(4, 'float32')
            a_lo = S.alloc_local(4, 'float32')
            s_q = S.alloc_local(4, 'float32')
            if norm_mode != 'linf':
                _zero_a2_quad(a_hi, a_lo, mask)
            n_blk = (n_quad + 7) // 8
            for blk in T.serial(n_blk):
                q_start = blk * 8
                q_cnt = T.min(8, n_quad - q_start)
                if norm_mode != 'linf':
                    _zero_s1_quad(s_q, mask)
                run_block(q_start, q_cnt, clear_sign, mx_pair, s_q, mask)
                if norm_mode != 'linf':
                    _flush_a1_to_a2_quad(a_hi, a_lo, s_q, mask)
            if norm_mode != 'linf':
                _merge_df_into_acc3_slot(acc_ub, 0, a_hi[0], a_lo[0], mask)
                _merge_df_into_acc3_slot(acc_ub, 64, a_hi[1], a_lo[1], mask)
                _merge_df_into_acc3_slot(acc_ub, 128, a_hi[2], a_lo[2], mask)
                _merge_df_into_acc3_slot(acc_ub, 192, a_hi[3], a_lo[3], mask)
            S.vsts(mx_ub[0], S.vmax(mx_pair[0], mx_pair[1], mask), mask, 'NORM_B32')

    return run_quad


def _make_reduce_vec_vf(load_v, norm_mode: str, acc_ub, mx_ub):
    @T.macro
    def run_vec(start_off, n_vec):
        with T.SimdVF():
            mask = S.pset(32, 'PAT_ALL')
            clear_sign = S.vdup(0x7FFFFFFF, T.int32, mask)
            mx0 = S.alloc_var(T.int32)
            mx0 = S.vld(mx_ub[0], 'NORM')
            a_hi = S.alloc_local(1, 'float32')
            a_lo = S.alloc_local(1, 'float32')
            if norm_mode != 'linf':
                z = S.vdup(T.float32(0.0), T.float32, mask)
                a_hi[0] = z
                a_lo[0] = z
            for vi in T.serial(n_vec):
                v0 = load_v(start_off + vi * 64)
                b0 = S.vand(T.reinterpret(v0, 'int32x64'), clear_sign, mask)
                mx0 = S.vmax(mx0, b0, mask)
                if norm_mode == 'l2':
                    _add_2limb_lane(a_hi, a_lo, 0, S.vmul(v0, v0, mask), mask)
                elif norm_mode == 'l1':
                    _add_2limb_lane(a_hi, a_lo, 0, T.reinterpret(b0, 'float32x64'), mask)
            if norm_mode != 'linf':
                _merge_df_into_acc3_slot(acc_ub, 0, a_hi[0], a_lo[0], mask)
            S.vsts(mx_ub[0], mx0, mask, 'NORM_B32')

    return run_vec


def _make_reduce_partial_vf(load_v, norm_mode: str, acc_ub, mx_ub, idx_ub):
    @T.macro
    def run_partial(tail_off, tail_rem):
        with T.SimdVF():
            mask = S.pset(32, 'PAT_ALL')
            clear_sign = S.vdup(0x7FFFFFFF, T.int32, mask)
            mx0 = S.vld(mx_ub[0], 'NORM')
            v_raw = load_v(tail_off)
            pm = S.vcmp(S.vld(idx_ub[0], 'NORM'), S.vdup(tail_rem, T.int32, mask), mask, op='lt')
            z = S.vdup(T.float32(0.0), T.float32, mask)
            v0 = S.vsel(v_raw, z, pm)
            b0 = S.vand(T.reinterpret(v0, 'int32x64'), clear_sign, mask)
            S.vsts(mx_ub[0], S.vmax(mx0, b0, mask), mask, 'NORM_B32')
            if norm_mode == 'l2':
                _merge_df_into_acc3_slot(acc_ub, 0, S.vmul(v0, v0, mask), z, mask)
            elif norm_mode == 'l1':
                _merge_df_into_acc3_slot(acc_ub, 0, T.reinterpret(b0, 'float32x64'), z, mask)

    return run_partial


def make_simd_reduce_tile(buf, buf_slot: int, width: int, dtype: str, norm_mode: str, acc_ub, mx_ub):
    load_v = make_load_vec_2d(buf, buf_slot, dtype)
    if width >= 256 and width % 256 == 0:
        n_quad = width // 256
        run_q = _make_reduce_quad_vf(load_v, norm_mode, acc_ub, mx_ub)

        @T.macro
        def run_tile():
            run_q(n_quad)

        return run_tile

    n_vec = width // 64
    run_v = _make_reduce_vec_vf(load_v, norm_mode, acc_ub, mx_ub)

    @T.macro
    def run_tile():
        run_v(0, n_vec)

    return run_tile


def make_simd_reduce_var(buf, buf_slot: int, dtype: str, norm_mode: str, acc_ub, mx_ub, idx_ub):
    load_v = make_load_vec_2d(buf, buf_slot, dtype)
    return make_simd_reduce_var_from_loader(load_v, norm_mode, acc_ub, mx_ub, idx_ub)


def _make_var_chunk_runner(run_q, run_v, run_p):
    @T.macro
    def run(chunk):
        n_quad = chunk // 256
        rem_base = n_quad * 256
        rem_vec = (chunk - rem_base) // 64
        tail_off = rem_base + rem_vec * 64
        tail_rem = chunk - tail_off
        if n_quad != 0:
            run_q(n_quad)
            T.ascend_pipe_barrier('PIPE_V')
        if rem_vec != 0:
            run_v(rem_base, rem_vec)
            T.ascend_pipe_barrier('PIPE_V')
        if tail_rem != 0:
            run_p(tail_off, tail_rem)

    return run


def make_simd_reduce_var_from_loader(load_v, norm_mode: str, acc_ub, mx_ub, idx_ub):
    run_q = _make_reduce_quad_vf(load_v, norm_mode, acc_ub, mx_ub)
    run_v = _make_reduce_vec_vf(load_v, norm_mode, acc_ub, mx_ub)
    run_p = _make_reduce_partial_vf(load_v, norm_mode, acc_ub, mx_ub, idx_ub)
    return _make_var_chunk_runner(run_q, run_v, run_p)


def _make_rescale_quad_vf(load_v, norm_mode: str, acc_ub, scale_bits_ub):
    @T.macro
    def run_quad(n_quad):
        with T.SimdVF():
            mask = S.pset(32, 'PAT_ALL')
            clear_sign = S.vdup(0x7FFFFFFF, T.int32, mask)
            split_c = S.vdup(T.float32(4097.0), T.float32, mask)
            two_v = S.vdup(T.float32(2.0), T.float32, mask)
            inv_s = T.reinterpret(S.vld(scale_bits_ub[0], dist='BRC_B32'), 'float32x64')
            t0 = S.alloc_local(4, 'float32')
            t1 = S.alloc_local(4, 'float32')
            t2 = S.alloc_local(4, 'float32')
            _zero_t3_quad(t0, t1, t2, mask)
            for q in T.serial(n_quad):
                base = q * 256
                v0 = S.vmul(load_v(base), inv_s, mask)
                if norm_mode == 'l2':
                    _add_exact_sq_3limb_lane(t0, t1, t2, 0, v0, split_c, two_v, mask)
                else:
                    b0 = S.vand(T.reinterpret(v0, 'int32x64'), clear_sign, mask)
                    _add_3limb_lane(t0, t1, t2, 0, T.reinterpret(b0, 'float32x64'), mask)
                v1 = S.vmul(load_v(base + 64), inv_s, mask)
                if norm_mode == 'l2':
                    _add_exact_sq_3limb_lane(t0, t1, t2, 1, v1, split_c, two_v, mask)
                else:
                    b1 = S.vand(T.reinterpret(v1, 'int32x64'), clear_sign, mask)
                    _add_3limb_lane(t0, t1, t2, 1, T.reinterpret(b1, 'float32x64'), mask)
                v2 = S.vmul(load_v(base + 128), inv_s, mask)
                if norm_mode == 'l2':
                    _add_exact_sq_3limb_lane(t0, t1, t2, 2, v2, split_c, two_v, mask)
                else:
                    b2 = S.vand(T.reinterpret(v2, 'int32x64'), clear_sign, mask)
                    _add_3limb_lane(t0, t1, t2, 2, T.reinterpret(b2, 'float32x64'), mask)
                v3 = S.vmul(load_v(base + 192), inv_s, mask)
                if norm_mode == 'l2':
                    _add_exact_sq_3limb_lane(t0, t1, t2, 3, v3, split_c, two_v, mask)
                else:
                    b3 = S.vand(T.reinterpret(v3, 'int32x64'), clear_sign, mask)
                    _add_3limb_lane(t0, t1, t2, 3, T.reinterpret(b3, 'float32x64'), mask)
            _flush_t3_quad(acc_ub, t0, t1, t2, mask)

    return run_quad


def _make_rescale_vec_vf(load_v, norm_mode: str, acc_ub, scale_bits_ub):
    @T.macro
    def run_vec(start_off, n_vec):
        with T.SimdVF():
            mask = S.pset(32, 'PAT_ALL')
            clear_sign = S.vdup(0x7FFFFFFF, T.int32, mask)
            split_c = S.vdup(T.float32(4097.0), T.float32, mask)
            two_v = S.vdup(T.float32(2.0), T.float32, mask)
            inv_s = T.reinterpret(S.vld(scale_bits_ub[0], dist='BRC_B32'), 'float32x64')
            t0 = S.alloc_local(1, 'float32')
            t1 = S.alloc_local(1, 'float32')
            t2 = S.alloc_local(1, 'float32')
            z = S.vdup(T.float32(0.0), T.float32, mask)
            t0[0] = z
            t1[0] = z
            t2[0] = z
            for vi in T.serial(n_vec):
                v0 = S.vmul(load_v(start_off + vi * 64), inv_s, mask)
                if norm_mode == 'l2':
                    _add_exact_sq_3limb_lane(t0, t1, t2, 0, v0, split_c, two_v, mask)
                else:
                    b0 = S.vand(T.reinterpret(v0, 'int32x64'), clear_sign, mask)
                    _add_3limb_lane(t0, t1, t2, 0, T.reinterpret(b0, 'float32x64'), mask)
            _merge_t3_into_acc3_slot(acc_ub, 0, t0[0], t1[0], t2[0], mask)

    return run_vec


def _make_rescale_partial_vf(load_v, norm_mode: str, acc_ub, scale_bits_ub, idx_ub):
    @T.macro
    def run_partial(tail_off, tail_rem):
        with T.SimdVF():
            mask = S.pset(32, 'PAT_ALL')
            clear_sign = S.vdup(0x7FFFFFFF, T.int32, mask)
            inv_s = T.reinterpret(S.vld(scale_bits_ub[0], dist='BRC_B32'), 'float32x64')
            v_raw = load_v(tail_off)
            pm = S.vcmp(S.vld(idx_ub[0], 'NORM'), S.vdup(tail_rem, T.int32, mask), mask, op='lt')
            z = S.vdup(T.float32(0.0), T.float32, mask)
            v0 = S.vmul(S.vsel(v_raw, z, pm), inv_s, mask)
            if norm_mode == 'l2':
                c = S.vmul(S.vdup(T.float32(4097.0), T.float32, mask), v0, mask)
                x_hi = S.vsub(c, S.vsub(c, v0, mask), mask)
                x_lo = S.vsub(v0, x_hi, mask)
                sq_hi = S.vmul(v0, v0, mask)
                p_hi = S.vsub(S.vmul(x_hi, x_hi, mask), sq_hi, mask)
                p_mid = S.vmul(S.vmul(S.vdup(T.float32(2.0), T.float32, mask), x_hi, mask), x_lo, mask)
                sq_lo = S.vadd(S.vadd(p_hi, p_mid, mask), S.vmul(x_lo, x_lo, mask), mask)
                _merge_df_into_acc3_slot(acc_ub, 0, sq_hi, sq_lo, mask)
            else:
                b0 = S.vand(T.reinterpret(v0, 'int32x64'), clear_sign, mask)
                _merge_df_into_acc3_slot(acc_ub, 0, T.reinterpret(b0, 'float32x64'), z, mask)

    return run_partial


def make_simd_rescale_tile(buf, buf_slot: int, width: int, dtype: str, norm_mode: str, acc_ub, scale_bits_ub):
    load_v = make_load_vec_2d(buf, buf_slot, dtype)
    if width >= 256 and width % 256 == 0:
        n_quad = width // 256
        run_q = _make_rescale_quad_vf(load_v, norm_mode, acc_ub, scale_bits_ub)

        @T.macro
        def run_tile():
            run_q(n_quad)

        return run_tile

    n_vec = width // 64
    run_v = _make_rescale_vec_vf(load_v, norm_mode, acc_ub, scale_bits_ub)

    @T.macro
    def run_tile():
        run_v(0, n_vec)

    return run_tile


def make_simd_rescale_var(buf, buf_slot: int, dtype: str, norm_mode: str, acc_ub, scale_bits_ub, idx_ub):
    load_v = make_load_vec_2d(buf, buf_slot, dtype)
    return make_simd_rescale_var_from_loader(load_v, norm_mode, acc_ub, scale_bits_ub, idx_ub)


def make_simd_rescale_var_from_loader(load_v, norm_mode: str, acc_ub, scale_bits_ub, idx_ub):
    run_q = _make_rescale_quad_vf(load_v, norm_mode, acc_ub, scale_bits_ub)
    run_v = _make_rescale_vec_vf(load_v, norm_mode, acc_ub, scale_bits_ub)
    run_p = _make_rescale_partial_vf(load_v, norm_mode, acc_ub, scale_bits_ub, idx_ub)
    return _make_var_chunk_runner(run_q, run_v, run_p)


def _make_scale_pairs_vf(load_v, store_v, ctrl_ub):
    @T.macro
    def run_pairs(n_pair, rem_vec):
        with T.SimdVF():
            mask = S.pset(32, 'PAT_ALL')
            coef = S.vld(ctrl_ub[0], dist='BRC_B32')
            for p_i in T.serial(n_pair):
                o0 = p_i * 128
                o1 = o0 + 64
                store_v(o0, S.vmul(load_v(o0), coef, mask))
                store_v(o1, S.vmul(load_v(o1), coef, mask))
            if rem_vec != 0:
                o_last = n_pair * 128
                store_v(o_last, S.vmul(load_v(o_last), coef, mask))

    return run_pairs


def make_simd_scale_tile(buf, buf_slot: int, width: int, dtype: str, ctrl_ub):
    load_v = make_load_vec_2d(buf, buf_slot, dtype)
    store_v = make_store_vec_2d(buf, buf_slot, dtype)
    run_pairs = _make_scale_pairs_vf(load_v, store_v, ctrl_ub)
    n_vec = width // 64
    n_pair = n_vec // 2
    rem_vec = n_vec - n_pair * 2

    @T.macro
    def run_tile():
        run_pairs(n_pair, rem_vec)

    return run_tile


def make_simd_scale_var(buf, buf_slot: int, dtype: str, ctrl_ub):
    load_v = make_load_vec_2d(buf, buf_slot, dtype)
    store_v = make_store_vec_2d(buf, buf_slot, dtype)
    return make_simd_scale_var_from_io(load_v, store_v, ctrl_ub)


def make_simd_scale_var_from_io(load_v, store_v, ctrl_ub):
    run_pairs = _make_scale_pairs_vf(load_v, store_v, ctrl_ub)

    @T.macro
    def run(chunk):
        n_vec_ceil = (chunk + 63) // 64
        n_pair = n_vec_ceil // 2
        rem_vec = n_vec_ceil - n_pair * 2
        run_pairs(n_pair, rem_vec)

    return run


@T.macro
def _unpack_positive_fp32(val, p64, scratch_i, out_idx):
    u = T.alloc_var(T.int32, init=T.reinterpret(val, 'int32') & 0x7FFFFFFF)
    sh = T.alloc_var(T.int32, init=0)
    if u < 0x00800000:
        u = T.reinterpret(val * p64, 'int32') & 0x7FFFFFFF
        sh = -64
    scratch_i[out_idx] = (u & 0x007FFFFF) | 0x00800000
    scratch_i[out_idx + 1] = (u // 8388608) - 127 + sh


@T.macro
def _adjust_subnormal_quotient(q0, lhs, md64):
    res = T.alloc_var(T.int64, init=q0)
    if res > T.int64(0):
        mid_dn = ((res << T.int64(1)) - T.int64(1)) * md64
        if lhs < mid_dn or (lhs == mid_dn and (res & T.int64(1)) != T.int64(0)):
            res = res - T.int64(1)
    mid_up = ((res << T.int64(1)) + T.int64(1)) * md64
    if lhs > mid_up or (lhs == mid_up and (res & T.int64(1)) != T.int64(0)):
        res = res + T.int64(1)
    return res


@T.macro
def _fix_subnormal_coef(eff_num_s, eff_den_s, c_u, p64, scratch_i):
    _unpack_positive_fp32(eff_num_s, p64, scratch_i, 0)
    _unpack_positive_fp32(eff_den_s, p64, scratch_i, 2)
    mn64 = T.cast(scratch_i[0], T.int64)
    md64 = T.cast(scratch_i[2], T.int64)
    sh = scratch_i[1] - scratch_i[3] + 149
    q0 = T.alloc_var(T.int64, init=T.cast(c_u, T.int64))
    if sh < -1:
        q0 = T.int64(0)
    elif sh <= 24:
        lhs = T.alloc_var(T.int64, init=mn64)
        if sh >= 0:
            lhs = _barrel_shift_left_i64(mn64, sh + 1)
        q0 = _adjust_subnormal_quotient(q0, lhs, md64)
    return T.reinterpret(T.cast(q0, T.int32), 'float32')


@T.macro
def _prepare_prescaled_div(eff_num, eff_den, tmp_f_ub):
    p64 = T.float32(2.0**64)
    m64 = T.float32(2.0**-64)
    p60 = T.float32(2.0**60)
    m60 = T.float32(2.0**-60)
    tmp_f_ub[0] = eff_num * m64
    tmp_f_ub[1] = eff_den * m64
    tmp_f_ub[2] = T.float32(1.0)
    if eff_num < p60 and eff_den < m60:
        tmp_f_ub[0] = eff_num * p64
        tmp_f_ub[1] = eff_den * p64
        tmp_f_ub[2] = T.float32(1.0)
    if eff_num < p60 and eff_den >= m60:
        tmp_f_ub[0] = eff_num * p64
        tmp_f_ub[1] = eff_den
        tmp_f_ub[2] = m64
    T.ascend_pipe_barrier('PIPE_ALL')
    with T.SimdVF():
        m = S.pset(32, 'PAT_ALL')
        nv = S.vld(tmp_f_ub[0], dist='BRC_B32')
        dv = S.vld(tmp_f_ub[1], dist='BRC_B32')
        pv = S.vld(tmp_f_ub[2], dist='BRC_B32')
        S.vsts(tmp_f_ub[3], S.vmul(S.vdiv(nv, dv, m), pv, m), dist='ONEPT_B32')
    T.ascend_pipe_barrier('PIPE_ALL')


@T.macro
def simd_compute_coef_from_tn(tn, max_norm, eps, ctrl_ub, tmp_f_ub, scratch_i):
    tn_u = T.reinterpret(tn, 'int32') & 0x7FFFFFFF
    p64 = T.float32(2.0**64)
    do_div = T.alloc_var(T.int32, init=0)
    eff_num = T.alloc_var(T.float32, init=max_norm)
    eff_den = T.alloc_var(T.float32, init=1.0)
    if tn_u > INF_BITS:
        ctrl_ub[0] = tn
        ctrl_ub[1] = T.float32(0.0)
    if tn_u == INF_BITS:
        ctrl_ub[0] = T.float32(0.0)
        ctrl_ub[1] = T.float32(0.0)
    if tn_u < INF_BITS:
        denom = tn + eps
        eff_den = denom
        if (T.reinterpret(denom, 'int32') & 0x7FFFFFFF) >= INF_BITS:
            eff_den = tn * T.float32(0.5) + eps * T.float32(0.5)
            eff_num = max_norm * T.float32(0.5)
        eff_den_u = T.reinterpret(eff_den, 'int32') & 0x7FFFFFFF
        if eff_den_u == 0 or eff_num >= eff_den:
            ctrl_ub[0] = T.float32(1.0)
            ctrl_ub[1] = T.float32(1.0)
        if eff_den_u != 0 and eff_num < eff_den:
            do_div = 1
    if do_div != 0:
        _prepare_prescaled_div(eff_num, eff_den, tmp_f_ub)
        c = T.alloc_var(T.float32, init=tmp_f_ub[3])
        c_u = T.reinterpret(c, 'int32') & 0x7FFFFFFF
        eff_num_u = T.reinterpret(eff_num, 'int32') & 0x7FFFFFFF
        if c_u <= 0x00800000 and eff_num_u != 0:
            c = _fix_subnormal_coef(eff_num, eff_den, c_u, p64, scratch_i)
        ctrl_ub[0] = c
        ctrl_ub[1] = T.float32(0.0)
        if c >= T.float32(1.0):
            ctrl_ub[0] = T.float32(1.0)
            ctrl_ub[1] = T.float32(1.0)


@T.macro
def load_ctrl_or_compute_coef(ctrl_or_norm, from_norm_tensor, max_norm, eps, ctrl_ub, tmp_f_ub, state_i):
    if from_norm_tensor:
        T.copy(ctrl_or_norm[:1], tmp_f_ub[:1])
        T.ascend_pipe_barrier('PIPE_ALL')
        tn_val = tmp_f_ub[0]
        simd_compute_coef_from_tn(tn_val, max_norm, eps, ctrl_ub, tmp_f_ub, state_i)
    else:
        T.copy(ctrl_or_norm[:8], ctrl_ub[:8])
    T.ascend_pipe_barrier('PIPE_ALL')


@T.macro
def _select_active_limb_bits(p_ub, off, ps_hi_u, li):
    cur_bits = T.alloc_var(T.int32, init=ps_hi_u)
    if li == 1:
        cur_bits = p_ub[off + 3]
    if li == 2:
        cur_bits = p_ub[off + 4]
    return cur_bits


@T.macro
def _scan_active_slot_emax(p_ub, off, ps_hi_u, k_pow, q_ub):
    pe = p_ub[off + 1]
    for li in T.serial(3):
        _update_emax_from_bits(_select_active_limb_bits(p_ub, off, ps_hi_u, li), pe, k_pow, q_ub)


@T.macro
def scan_partial_chunk_max(p_ub, count, norm_mode, state_i, q_ub):
    k_pow = 2 if norm_mode == 'l2' else 1
    for i in T.serial(count):
        off = i * PARTIAL_STRIDE
        pm = p_ub[off + 2]
        if pm > state_i[0]:
            state_i[0] = pm
        if norm_mode != 'linf':
            ps_hi_u = p_ub[off] & 0x7FFFFFFF
            if ps_hi_u >= INF_BITS:
                state_i[0] = T.max(state_i[0], ps_hi_u)
            if ps_hi_u != 0 and ps_hi_u < INF_BITS:
                _scan_active_slot_emax(p_ub, off, ps_hi_u, k_pow, q_ub)


@T.macro
def accumulate_partial_chunk_q90(p_ub, count, norm_mode, q_ub):
    k_pow = 2 if norm_mode == 'l2' else 1
    for i in T.serial(count):
        off = i * PARTIAL_STRIDE
        ps_hi_u = p_ub[off] & 0x7FFFFFFF
        if ps_hi_u != 0 and ps_hi_u < INF_BITS:
            pe = p_ub[off + 1]
            for li in T.serial(3):
                _add_fp32_bits_to_q90(_select_active_limb_bits(p_ub, off, ps_hi_u, li), pe, k_pow, q_ub)


@T.macro
def _round_mantissa_to_fp32(val, st, shift_r, e_val):
    res_bits = T.alloc_var(T.int32, init=0)
    if e_val > 127:
        res_bits = INF_BITS
    if e_val >= -126 and e_val <= 127:
        m24 = T.alloc_var(T.int64, init=_rshift_rne_i64(val, st, shift_r))
        e_out = T.alloc_var(T.int32, init=e_val)
        if m24 == T.int64(16777216):
            m24 = T.int64(8388608)
            e_out = e_out + 1
        res_bits = INF_BITS
        if e_out <= 127:
            res_bits = ((e_out + 127) * 8388608) | (T.cast(m24, T.int32) & 0x007FFFFF)
    if e_val >= -150 and e_val < -126:
        shr = (-126 - e_val) + shift_r
        m = _rshift_rne_i64(val, st, shr)
        res_bits = T.cast(m, T.int32)
    return T.reinterpret(res_bits, 'float32')


@T.macro
def _finalize_q90_l2(sig56, st, e_top):
    x_val = T.alloc_var(T.int64, init=sig56 << T.int64(1))
    e_out = T.alloc_var(T.int32, init=e_top // 2)
    if (e_top & 1) != 0:
        x_val = sig56 << T.int64(2)
        e_out = (e_top - 1) // 2
    r = T.alloc_var(T.int64, init=T.int64(0))
    rem = T.alloc_var(T.int64, init=x_val)
    bit = T.alloc_var(T.int64, init=T.int64(72057594037927936))
    for _step in T.serial(29):
        trial = r + bit
        if rem >= trial:
            rem = rem - trial
            r = (r >> T.int64(1)) + bit
        else:
            r = r >> T.int64(1)
        bit = bit >> T.int64(2)
    rem_nz = T.alloc_var(T.int64, init=st)
    if rem != T.int64(0):
        rem_nz = T.int64(1)
    return _round_mantissa_to_fp32(r, rem_nz, 5, e_out)


@T.macro
def finalize_merged_state(
    n_slots, norm_mode, compute_coef, max_norm, eps, state_i, q_ub, tmp_f_ub, out_norm_ub, ctrl_ub
):
    g_max = state_i[0]
    tn = T.alloc_var(T.float32, init=0.0)
    active = T.alloc_var(T.int32, init=0)
    if n_slots > 0 and g_max != 0:
        active = 1
    use_direct = T.alloc_var(T.int32, init=0)
    if active != 0 and (g_max >= INF_BITS or norm_mode == 'linf'):
        tn = T.reinterpret(g_max, 'float32')
        use_direct = 1
    if active != 0 and use_direct == 0 and q_ub[5] != T.int64(0):
        _normalize_q90_to_sig56(q_ub)
        if q_ub[6] != T.int64(0):
            e_top = T.cast(q_ub[7], T.int32)
            if norm_mode == 'l2':
                tn = _finalize_q90_l2(q_ub[6], q_ub[3], e_top)
            else:
                tn = _round_mantissa_to_fp32(q_ub[6], q_ub[3], 32, e_top)
    out_norm_ub[0] = tn
    if compute_coef:
        simd_compute_coef_from_tn(tn, max_norm, eps, ctrl_ub, tmp_f_ub, state_i)


@T.macro
def init_merge_state(state_i, q_ub):
    state_i[0] = 0
    for qi in T.serial(8):
        q_ub[qi] = T.int64(0)


@T.macro
def merge_ub_partials_and_finalize(
    p_ub, n_slots, norm_mode, compute_coef, max_norm, eps, state_i, tmp_f_ub, out_norm_ub, ctrl_ub
):
    q_ub = T.alloc_shared((8,), T.int64)
    init_merge_state(state_i, q_ub)
    scan_partial_chunk_max(p_ub, n_slots, norm_mode, state_i, q_ub)
    if norm_mode != 'linf':
        g_max = state_i[0]
        if g_max > 0 and g_max < INF_BITS and q_ub[5] != T.int64(0):
            accumulate_partial_chunk_q90(p_ub, n_slots, norm_mode, q_ub)
    finalize_merged_state(
        n_slots, norm_mode, compute_coef, max_norm, eps, state_i, q_ub, tmp_f_ub, out_norm_ub, ctrl_ub
    )


@T.macro
def sync_and_merge_fused_partials(
    out_pack_ub, partial_buf, ws_ctrl, out_norm, core, cores, norm_mode, do_clip, max_norm, eps
):
    p_ub = T.alloc_shared((cores * PARTIAL_STRIDE,), T.int32)
    out_norm_ub = T.alloc_shared((8,), T.float32)
    ctrl_ub = T.alloc_shared((8,), T.float32)
    tmp_f_ub = T.alloc_shared((64,), T.float32)
    state_i = T.alloc_shared((8,), T.int32)
    T.ascend_pipe_barrier('PIPE_ALL')
    dst = core * PARTIAL_STRIDE
    dst_end = dst + 8
    T.copy(out_pack_ub[:8], partial_buf[dst:dst_end])
    T.ascend_pipe_barrier('PIPE_MTE3')
    T.ascend_sync_inter_arrive('PIPE_MTE3', 0)
    T.ascend_sync_inter_wait('PIPE_S', 0)
    if core == 0:
        p_len = cores * PARTIAL_STRIDE
        T.copy(partial_buf[:p_len], p_ub[:p_len])
        T.ascend_pipe_barrier('PIPE_ALL')
        merge_ub_partials_and_finalize(
            p_ub, cores, norm_mode, do_clip, max_norm, eps, state_i, tmp_f_ub, out_norm_ub, ctrl_ub
        )
        T.ascend_pipe_barrier('PIPE_ALL')
        T.copy(out_norm_ub[:1], out_norm[:1])
        if do_clip:
            T.copy(ctrl_ub[:8], ws_ctrl[:8])
        T.ascend_pipe_barrier('PIPE_MTE3')
    if do_clip:
        T.ascend_sync_inter_arrive('PIPE_MTE3', 1)
        T.ascend_sync_inter_wait('PIPE_S', 1)
