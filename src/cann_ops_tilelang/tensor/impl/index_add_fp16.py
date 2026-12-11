# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import tilelang
import tilelang.ascend.language as T

_PASS_CONFIGS = {
    tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}

_SIMT_THREADS = 256
_MASK40 = 0xFFFFFFFFFF
_OVF_U26 = 4396972769280
_OVF_I64 = 1099243192320


def _make_bitcast_macros():
    @T.macro
    def u32_to_f32(bits_in):
        tmp = T.alloc_var('uint32')
        tmp = bits_in
        return T.reinterpret(tmp, 'float32')

    @T.macro
    def f32_to_u32(val_in):
        tmp = T.alloc_var('float32')
        tmp = val_in
        return T.reinterpret(tmp, 'uint32')

    return u32_to_f32, f32_to_u32


def _make_fp16_accum_macro(f32_to_u32):
    @T.macro
    def accum_f16_val(vf, s_hi_in, s_lo_in, flg):
        s_hi = T.alloc_var('int64')
        s_lo = T.alloc_var('uint64')
        vb = T.alloc_var('uint32')
        is_fin = T.alloc_var('int32')
        add_bit = T.alloc_var('int32')
        sgn_bit = T.alloc_var('int32')
        s_hi = s_hi_in
        s_lo = s_lo_in
        vb = f32_to_u32(vf)
        is_fin = T.Select((vb & T.uint32(0x7F800000)) < T.uint32(0x7F800000), 1, 0)
        if is_fin != 0:
            s_lo = T.cast(T.cast(s_lo, 'int64') + T.cast(vf * T.float32(16777216.0), 'int64'), 'uint64')
            s_hi = s_hi + (T.cast(s_lo, 'int64') >> T.int64(40))
            s_lo = s_lo & T.uint64(_MASK40)
            flg[1] = T.Select(vb == T.uint32(0x80000000), flg[1], 0)
            sgn_bit = T.Select((vb >> T.uint32(31)) == T.uint32(0), 64, 128)
            add_bit = T.Select((vb >> T.uint32(31)) == T.uint32(0), 16, 32)
            add_bit = T.Select((vb & T.uint32(0x7FFFFFFF)) == T.uint32(0), 8, add_bit)
            flg[0] = flg[0] | add_bit | sgn_bit
        if is_fin == 0:
            flg[1] = 0
            add_bit = T.Select((vb >> T.uint32(31)) == T.uint32(0), 2, 4)
            add_bit = T.Select((vb & T.uint32(0x007FFFFF)) != T.uint32(0), 1, add_bit)
            flg[0] = flg[0] | add_bit
        return s_hi, s_lo

    return accum_f16_val


def _make_u26_to_f16_macro(u32_to_f32):
    @T.macro
    def u26_mag_to_f32(abs_in):
        abs_t = T.alloc_var('uint64')
        q11 = T.alloc_var('uint64')
        q21 = T.alloc_var('uint64')
        f_lo = T.alloc_var('float32')
        f_mid = T.alloc_var('float32')
        f_hi = T.alloc_var('float32')
        mag = T.alloc_var('float32')
        abs_t = abs_in
        q11 = (abs_t >> T.uint64(11)) | T.Select((abs_t & T.uint64(0x7FF)) != T.uint64(0), T.uint64(1), T.uint64(0))
        q21 = (abs_t >> T.uint64(21)) | T.Select((abs_t & T.uint64(0x1FFFFF)) != T.uint64(0), T.uint64(1), T.uint64(0))
        f_lo = T.cast(T.cast(abs_t, 'int64'), 'float32') * T.float32(2.0**-26)
        f_mid = T.cast(T.cast(q11, 'int64'), 'float32') * T.float32(2.0**-15)
        f_hi = T.cast(T.cast(q21, 'int64'), 'float32') * T.float32(2.0**-5)
        mag = T.Select(abs_t < T.uint64(1 << 34), f_mid, f_hi)
        mag = T.Select(abs_t < T.uint64(1 << 24), f_lo, mag)
        return mag

    @T.macro
    def u26_to_f16(t_in, neg_zero_flag):
        t_val = T.alloc_var('int64')
        abs_t = T.alloc_var('uint64')
        is_neg = T.alloc_var('int32')
        z_f = T.alloc_var('float32')
        inf_f = T.alloc_var('float32')
        fin_f = T.alloc_var('float32')
        out_f = T.alloc_var('float32')
        t_val = t_in
        is_neg = T.Select(t_val < T.int64(0), 1, 0)
        abs_t = T.cast(T.Select(is_neg != 0, -t_val, t_val), 'uint64')
        z_f = u32_to_f32(T.Select(neg_zero_flag != 0, T.uint32(0x80000000), T.uint32(0)))
        inf_f = u32_to_f32(T.Select(is_neg != 0, T.uint32(0xFF800000), T.uint32(0x7F800000)))
        fin_f = u26_mag_to_f32(abs_t)
        fin_f = T.Select(is_neg != 0, -fin_f, fin_f)
        out_f = T.Select(abs_t >= T.uint64(_OVF_U26), inf_f, fin_f)
        out_f = T.Select(t_val == T.int64(0), z_f, out_f)
        return T.cast(out_f, 'float16')

    return u26_to_f16


def _make_barrel_rshift_macro():
    @T.macro
    def rshift_step(h1, h0, sh, flg, s):
        do_sh = T.alloc_var('int32')
        dropped = T.alloc_var('int32')
        h0_n = T.alloc_var('uint64')
        do_sh = T.Select((sh & T.int32(s)) != T.int32(0), 1, 0)
        dropped = T.Select((h0 & T.uint64((1 << s) - 1)) != T.uint64(0), 1, 0)
        flg[2] = flg[2] | (do_sh & dropped)
        h0_n = (h0 >> T.uint64(s)) | ((h1 & T.uint64((1 << s) - 1)) << T.uint64(40 - s))
        return T.Select(do_sh != 0, h1 >> T.uint64(s), h1), T.Select(do_sh != 0, h0_n, h0)

    @T.macro
    def barrel_rshift_80(h1_in, h0_in, shift_amt, flg):
        h1 = T.alloc_var('uint64')
        h0 = T.alloc_var('uint64')
        sh = T.alloc_var('int32')
        h1 = h1_in
        h0 = h0_in
        sh = shift_amt
        h1, h0 = rshift_step(h1, h0, sh, flg, 32)
        h1, h0 = rshift_step(h1, h0, sh, flg, 16)
        h1, h0 = rshift_step(h1, h0, sh, flg, 8)
        h1, h0 = rshift_step(h1, h0, sh, flg, 4)
        h1, h0 = rshift_step(h1, h0, sh, flg, 2)
        h1, h0 = rshift_step(h1, h0, sh, flg, 1)
        return h1, h0

    return barrel_rshift_80


def _make_barrel_lshift_macro():
    @T.macro
    def lshift_step(val, sh, flg, s):
        do_sh = T.alloc_var('int32')
        too_big = T.alloc_var('int32')
        do_sh = T.Select((sh & T.int32(s)) != T.int32(0), 1, 0)
        too_big = T.Select(val >= T.uint64(1 << (42 - s)), 1, 0)
        flg[2] = flg[2] | (do_sh & too_big)
        return T.Select((do_sh != 0) and (too_big == 0), val << T.uint64(s), val)

    @T.macro
    def barrel_lshift_42(val_in, shift_amt, flg):
        val = T.alloc_var('uint64')
        sh = T.alloc_var('int32')
        val = val_in
        sh = shift_amt
        flg[2] = 0
        val = lshift_step(val, sh, flg, 32)
        val = lshift_step(val, sh, flg, 16)
        val = lshift_step(val, sh, flg, 8)
        val = lshift_step(val, sh, flg, 4)
        val = lshift_step(val, sh, flg, 2)
        val = lshift_step(val, sh, flg, 1)
        return val

    return barrel_lshift_42


def _make_barrel_shift_macros():
    return _make_barrel_rshift_macro(), _make_barrel_lshift_macro()


def _make_select_rshift_macro():
    @T.macro
    def select_rshift_words(d2, d1, d0, sh, flg):
        h2 = T.alloc_var('uint64')
        h1 = T.alloc_var('uint64')
        h0 = T.alloc_var('uint64')
        h2 = T.uint64(0)
        h1 = T.uint64(0)
        h0 = d2 >> T.uint64(40)
        flg[2] = T.Select((d0 | d1 | (d2 & T.uint64(_MASK40))) != T.uint64(0), 1, 0)
        flg[3] = sh - 120
        if (sh >= 80) and (sh < 120):
            h0 = d2
            flg[2] = T.Select((d0 | d1) != T.uint64(0), 1, 0)
            flg[3] = sh - 80
        if (sh >= 40) and (sh < 80):
            h1 = d2
            h0 = d1
            flg[2] = T.Select(d0 != T.uint64(0), 1, 0)
            flg[3] = sh - 40
        if sh < 40:
            h2 = d2
            h1 = d1
            h0 = d0
            flg[2] = 0
            flg[3] = sh
        return h2, h1, h0

    return select_rshift_words


def _make_sum_prod_nf_macros():
    @T.macro
    def classify_sum_nf(s_hi, flg):
        nf = T.alloc_var('int32')
        is_nan = T.alloc_var('int32')
        nf = flg[0] & 7
        is_nan = T.Select(((nf & 1) != 0) or (((nf & 2) != 0) and ((nf & 4) != 0)), 1, 0)
        flg[2] = T.Select(is_nan != 0, 2, T.Select(nf != 0, 1, 0))
        flg[3] = T.Select(nf == 0, T.Select(s_hi < T.int64(0), 1, 0), T.Select((nf & 4) != 0, 1, 0))

    @T.macro
    def combine_alpha_nf(ab, flg):
        s_state = T.alloc_var('int32')
        s_neg = T.alloc_var('int32')
        a_state = T.alloc_var('int32')
        a_zero = T.alloc_var('int32')
        f0 = T.alloc_var('int32')
        has_pos = T.alloc_var('int32')
        has_neg = T.alloc_var('int32')
        inf_nan = T.alloc_var('int32')
        is_nan = T.alloc_var('int32')
        s_state = flg[2]
        s_neg = flg[3]
        f0 = flg[0]
        a_state = T.Select(
            (ab & T.uint32(0x7F800000)) == T.uint32(0x7F800000),
            T.Select((ab & T.uint32(0x007FFFFF)) != T.uint32(0), 2, 1),
            0,
        )
        a_zero = T.Select((ab & T.uint32(0x7FFFFFFF)) == T.uint32(0), 1, 0)
        has_pos = T.Select((f0 & 18) != 0, 1, 0)
        has_neg = T.Select((f0 & 36) != 0, 1, 0)
        inf_nan = T.Select(((f0 & 8) != 0) or ((has_pos != 0) and (has_neg != 0)), 1, 0)
        is_nan = T.Select((a_state == 2) or (s_state == 2), 1, 0)
        is_nan = T.Select((a_state == 1) and (inf_nan != 0), 1, is_nan)
        is_nan = T.Select((a_zero == 1) and (s_state == 1), 1, is_nan)
        s_neg = T.Select((a_state == 1) and (s_state == 0), has_neg, s_neg)
        flg[2] = T.Select(is_nan != 0, 2, T.Select((a_state == 1) or (s_state == 1), 1, 0))
        flg[3] = (T.cast(ab >> T.uint32(31), 'int32') + s_neg) & 1

    return classify_sum_nf, combine_alpha_nf


def _make_fp16_resolve_macros(f32_to_u32):
    classify_sum_nf, combine_alpha_nf = _make_sum_prod_nf_macros()

    @T.macro
    def combine_self_nf(tb, flg):
        p_state = T.alloc_var('int32')
        p_neg = T.alloc_var('int32')
        t_state = T.alloc_var('int32')
        t_neg = T.alloc_var('int32')
        is_cancel = T.alloc_var('int32')
        out_neg = T.alloc_var('int32')
        inf_bits = T.alloc_var('uint32')
        out_bits = T.alloc_var('uint32')
        p_state = flg[2]
        p_neg = flg[3]
        t_state = T.Select(
            (tb & T.uint32(0x7F800000)) == T.uint32(0x7F800000),
            T.Select((tb & T.uint32(0x007FFFFF)) != T.uint32(0), 2, 1),
            0,
        )
        t_neg = T.cast(tb >> T.uint32(31), 'int32')
        is_cancel = T.Select((p_state == 1) and (t_state == 1) and (p_neg != t_neg), 1, 0)
        out_neg = T.Select(t_state == 1, t_neg, p_neg)
        inf_bits = T.Select(out_neg != 0, T.uint32(0xFF800000), T.uint32(0x7F800000))
        out_bits = T.Select((p_state == 2) or (t_state == 2) or (is_cancel != 0), T.uint32(0x7FC00000), inf_bits)
        return out_bits

    @T.macro
    def classify_nonfinite(self_f32, alpha_val, s_hi, flg):
        tb = T.alloc_var('uint32')
        ab = T.alloc_var('uint32')
        all_fin = T.alloc_var('int32')
        tb = f32_to_u32(self_f32)
        ab = f32_to_u32(alpha_val)
        all_fin = T.Select(
            ((tb & T.uint32(0x7F800000)) < T.uint32(0x7F800000))
            and ((ab & T.uint32(0x7F800000)) < T.uint32(0x7F800000))
            and ((flg[0] & 7) == 0),
            1,
            0,
        )
        flg[2] = 0
        if all_fin == 0:
            classify_sum_nf(s_hi, flg)
            combine_alpha_nf(ab, flg)
            bits = T.alloc_var('uint32')
            bits = combine_self_nf(tb, flg)
            flg[2] = 1
            flg[3] = T.cast(bits, 'int32')

    return classify_nonfinite


def _make_mul_abs_macro():
    @T.macro
    def mul_abs_sum_alpha(s_hi, s_lo, m_alpha, flg):
        u_hi = T.alloc_var('uint64')
        u_lo = T.alloc_var('uint64')
        ma64 = T.alloc_var('uint64')
        w0 = T.alloc_var('uint64')
        w1 = T.alloc_var('uint64')
        d2 = T.alloc_var('uint64')
        d1 = T.alloc_var('uint64')
        d0 = T.alloc_var('uint64')
        is_neg = T.alloc_var('int32')
        is_neg = T.Select(s_hi < T.int64(0), 1, 0)
        flg[3] = is_neg
        u_hi = T.cast(
            T.Select(is_neg == 0, s_hi, T.Select(s_lo == T.uint64(0), -s_hi, -(s_hi + T.int64(1)))),
            'uint64',
        )
        u_lo = T.Select((is_neg == 0) or (s_lo == T.uint64(0)), s_lo, T.uint64(1 << 40) - s_lo)
        ma64 = T.cast(m_alpha, 'uint64')
        w0 = u_lo * ma64
        w1 = (u_hi & T.uint64(_MASK40)) * ma64 + (w0 >> T.uint64(40))
        d2 = (u_hi >> T.uint64(40)) * ma64 + (w1 >> T.uint64(40))
        d1 = w1 & T.uint64(_MASK40)
        d0 = w0 & T.uint64(_MASK40)
        return d2, d1, d0

    return mul_abs_sum_alpha


def _make_shift_neg_exp_macro(barrel_rshift_80, select_rshift_words):
    @T.macro
    def shift_prod_neg_exp(d2, d1, d0, sh, flg):
        h2 = T.alloc_var('uint64')
        h1 = T.alloc_var('uint64')
        h0 = T.alloc_var('uint64')
        q_val = T.alloc_var('uint64')
        mag = T.alloc_var('uint64')
        early_ovf = T.alloc_var('int32')
        too_hi = T.alloc_var('int32')
        mag = T.uint64(0)
        h2, h1, h0 = select_rshift_words(d2, d1, d0, sh, flg)
        early_ovf = T.Select((h2 >= T.uint64(2)) or ((h2 == T.uint64(1)) and (flg[3] < 39)), 1, 0)
        if early_ovf != 0:
            flg[2] = 1
        if early_ovf == 0:
            h1, h0 = barrel_rshift_80(h1, h0, flg[3], flg)
            q_val = (h1 << T.uint64(40)) + h0 + T.Select(h2 == T.uint64(1), T.uint64(1 << 41), T.uint64(0))
            too_hi = T.Select(
                h2 == T.uint64(1),
                T.Select(h1 >= T.uint64(2), 1, 0),
                T.Select(h1 >= T.uint64(4), 1, 0),
            )
            mag = (q_val << T.uint64(1)) | T.cast(flg[2], 'uint64')
            flg[2] = T.Select((too_hi != 0) or (q_val >= T.uint64(1 << 42)), 1, 0)
        return mag

    return shift_prod_neg_exp


def _make_fp16_scale_macros(f32_to_u32):
    barrel_rshift_80, barrel_lshift_42 = _make_barrel_shift_macros()
    select_rshift_words = _make_select_rshift_macro()
    mul_abs_sum_alpha = _make_mul_abs_macro()
    shift_prod_neg_exp = _make_shift_neg_exp_macro(barrel_rshift_80, select_rshift_words)

    @T.macro
    def scale_sum_to_u26(s_hi, s_lo, alpha_val, flg):
        ab = T.alloc_var('uint32')
        a_exp = T.alloc_var('int32')
        m_alpha = T.alloc_var('uint32')
        e = T.alloc_var('int32')
        term_neg = T.alloc_var('int32')
        d2 = T.alloc_var('uint64')
        d1 = T.alloc_var('uint64')
        d0 = T.alloc_var('uint64')
        mag = T.alloc_var('uint64')
        ab = f32_to_u32(alpha_val)
        a_exp = T.cast((ab >> T.uint32(23)) & T.uint32(0xFF), 'int32')
        m_alpha = T.Select(a_exp == 0, ab & T.uint32(0x7FFFFF), (ab & T.uint32(0x7FFFFF)) | T.uint32(0x800000))
        e = T.Select(a_exp == 0, T.int32(-148), a_exp - T.int32(149))
        d2, d1, d0 = mul_abs_sum_alpha(s_hi, s_lo, m_alpha, flg)
        term_neg = (T.cast(ab >> T.uint32(31), 'int32') + flg[3]) & 1
        mag = T.uint64(0)
        flg[2] = T.Select(e >= 42, 1, 0)
        if (e >= 0) and (e < 42):
            hi_ovf = T.alloc_var('int32')
            hi_ovf = T.Select((d2 != T.uint64(0)) or (d1 >= T.uint64(4)), 1, 0)
            flg[2] = hi_ovf
            if hi_ovf == 0:
                sh_v = T.alloc_var('uint64')
                sh_v = barrel_lshift_42((d1 << T.uint64(40)) | d0, e, flg)
                mag = sh_v << T.uint64(1)
        if e < 0:
            mag = shift_prod_neg_exp(d2, d1, d0, -e, flg)
        flg[3] = term_neg
        return mag

    return scale_sum_to_u26


def _make_fp16_finish_macro(u32_to_f32, f32_to_u32, u26_to_f16):
    scale_sum_to_u26 = _make_fp16_scale_macros(f32_to_u32)

    @T.macro
    def finish_fp16_finite(self_f32, alpha_val, s_hi, s_lo, flg):
        ab = T.alloc_var('uint32')
        self_nz = T.alloc_var('int32')
        s_zero = T.alloc_var('int32')
        a_zero = T.alloc_var('int32')
        is_zero_term = T.alloc_var('int32')
        a_u26 = T.alloc_var('int64')
        t_val = T.alloc_var('int64')
        a_sgn = T.alloc_var('int32')
        all_zero_src = T.alloc_var('int32')
        all_neg_terms = T.alloc_var('int32')
        nz_out = T.alloc_var('int32')
        mag = T.alloc_var('uint64')
        res = T.alloc_var('float16')
        ab = f32_to_u32(alpha_val)
        self_nz = T.Select(f32_to_u32(self_f32) == T.uint32(0x80000000), 1, 0)
        s_zero = T.Select((s_hi == T.int64(0)) and (s_lo == T.uint64(0)), 1, 0)
        a_zero = T.Select((ab & T.uint32(0x7FFFFFFF)) == T.uint32(0), 1, 0)
        is_zero_term = T.Select((s_zero == 1) or (a_zero == 1), 1, 0)
        a_u26 = T.cast(self_f32 * T.float32(16777216.0), 'int64') << T.int64(2)
        t_val = a_u26
        a_sgn = T.cast(ab >> T.uint32(31), 'int32')
        all_zero_src = T.Select((flg[0] & 48) == 0, 1, 0)
        all_neg_terms = T.Select(a_sgn == 0, T.Select((flg[0] & 64) == 0, 1, 0), T.Select((flg[0] & 128) == 0, 1, 0))
        nz_out = self_nz & T.Select((a_zero == 1) or (all_zero_src == 1), all_neg_terms, 0)
        flg[2] = 0
        flg[3] = 0
        if is_zero_term == 0:
            mag = scale_sum_to_u26(s_hi, s_lo, alpha_val, flg)
            if flg[2] == 0:
                t_val = T.Select(flg[3] != 0, a_u26 - T.cast(mag, 'int64'), a_u26 + T.cast(mag, 'int64'))
                nz_out = 0
        res = T.cast(u32_to_f32(T.Select(flg[3] != 0, T.uint32(0xFF800000), T.uint32(0x7F800000))), 'float16')
        if flg[2] == 0:
            res = u26_to_f16(t_val, nz_out)
        return res

    return finish_fp16_finite


def _make_fp16_scan_macro(u32_to_f32, accum_f16_val, classify_nonfinite, finish_fp16_finite):
    @T.macro
    def scan_fp16_index_add(source, sorted_idx, perm, target, alpha_val, coords, num_indices, flg):
        outer_idx, pos, dst_pos, col = coords
        s_hi = T.alloc_var('int64')
        s_lo = T.alloc_var('uint64')
        k = T.alloc_var('int64')
        cont = T.alloc_var('int32')
        s_hi = T.int64(0)
        s_lo = T.uint64(0)
        flg[0] = 0
        flg[1] = 1
        k = pos
        cont = T.int32(1)
        while cont == T.int32(1):
            vf = T.alloc_var('float32')
            vf = T.cast(source[outer_idx, perm[k], col], 'float32')
            s_hi, s_lo = accum_f16_val(vf, s_hi, s_lo, flg)
            k = k + T.int64(1)
            k_safe = T.min(k, num_indices - T.int64(1))
            cont = T.Select((k < num_indices) and (sorted_idx[k_safe] == dst_pos), T.int32(1), T.int32(0))
        self_f32 = T.alloc_var('float32')
        self_f32 = T.cast(target[outer_idx, dst_pos, col], 'float32')
        classify_nonfinite(self_f32, alpha_val, s_hi, flg)
        if flg[2] != 0:
            target[outer_idx, dst_pos, col] = T.cast(u32_to_f32(T.cast(flg[3], 'uint32')), 'float16')
        if flg[2] == 0:
            target[outer_idx, dst_pos, col] = finish_fp16_finite(self_f32, alpha_val, s_hi, s_lo, flg)

    return scan_fp16_index_add


def _make_fp16_col_macro(scan_fp16_index_add):
    @T.macro
    def run_fp16_col(source, sorted_idx, perm, target, alpha_val, row_flat, col, dims, flg):
        num_indices, inner = dims
        if col < inner:
            outer_idx = T.alloc_var('int64')
            pos = T.alloc_var('int64')
            dst_pos = T.alloc_var('int64')
            outer_idx = row_flat // num_indices
            pos = row_flat - outer_idx * num_indices
            dst_pos = sorted_idx[pos]
            prev_pos = T.max(pos - T.int64(1), T.int64(0))
            if (pos == T.int64(0)) or (sorted_idx[prev_pos] != dst_pos):
                scan_fp16_index_add(
                    source,
                    sorted_idx,
                    perm,
                    target,
                    alpha_val,
                    (outer_idx, pos, dst_pos, col),
                    num_indices,
                    flg,
                )

    return run_fp16_col


def _make_fp16_index_add_macros(cores: int, threads: int):
    u32_to_f32, f32_to_u32 = _make_bitcast_macros()
    accum_f16_val = _make_fp16_accum_macro(f32_to_u32)
    u26_to_f16 = _make_u26_to_f16_macro(u32_to_f32)
    classify_nonfinite = _make_fp16_resolve_macros(f32_to_u32)
    finish_fp16_finite = _make_fp16_finish_macro(u32_to_f32, f32_to_u32, u26_to_f16)
    scan_fp16_index_add = _make_fp16_scan_macro(u32_to_f32, accum_f16_val, classify_nonfinite, finish_fp16_finite)
    run_fp16_col = _make_fp16_col_macro(scan_fp16_index_add)

    @T.macro
    def run_fp16_index_add(source, sorted_idx, perm, target, alpha_val, core_id, dims):
        outer, num_indices, inner = dims
        with T.SimtVF(threads=threads):
            tid = T.get_thread_binding()
            flg = T.alloc_local((4,), 'int32')
            col_blocks = (inner + T.int64(threads - 1)) // T.int64(threads)
            n_tasks = outer * num_indices * col_blocks
            n_steps = (n_tasks + T.int64(cores - 1)) // T.int64(cores)
            for step in T.serial(n_steps):
                task_id = T.alloc_var('int64')
                task_id = step * T.int64(cores) + T.int64(core_id)
                if task_id < n_tasks:
                    row_flat = T.alloc_var('int64')
                    col = T.alloc_var('int64')
                    row_flat = task_id // col_blocks
                    col = (task_id - row_flat * col_blocks) * T.int64(threads) + T.int64(tid)
                    run_fp16_col(
                        source,
                        sorted_idx,
                        perm,
                        target,
                        alpha_val,
                        row_flat,
                        col,
                        (num_indices, inner),
                        flg,
                    )

    return run_fp16_index_add


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS)
def get_index_add_grouped_fp16_kernel(cores: int):
    outer = T.dynamic('outer', dtype='int64')
    axis_len = T.dynamic('axis_len', dtype='int64')
    num_indices = T.dynamic('num_indices', dtype='int64')
    inner = T.dynamic('inner', dtype='int64')
    threads = _SIMT_THREADS
    run_fp16_index_add = _make_fp16_index_add_macros(cores, threads)

    @T.prim_func
    def index_add_grouped_fp16_kernel(
        source: T.Tensor((outer, num_indices, inner), 'float16'),
        sorted_idx: T.Tensor((num_indices,), 'int64'),
        perm: T.Tensor((num_indices,), 'int64'),
        target: T.Tensor((outer, axis_len, inner), 'float16'),
        alpha_val: T.float32,
    ):
        with T.Kernel(cores) as core_id:
            dims = (outer, num_indices, inner)
            run_fp16_index_add(source, sorted_idx, perm, target, alpha_val, core_id, dims)

    return index_add_grouped_fp16_kernel


def _make_fp16_unit_finish_macro(u32_to_f32, f32_to_u32, u26_to_f16):
    @T.macro
    def finish_fp16_unit(self_f32, s_hi, s_lo, flg):
        self_nz = T.alloc_var('int32')
        tot_lo = T.alloc_var('uint64')
        tot_hi = T.alloc_var('int64')
        tot = T.alloc_var('int64')
        is_pos_ovf = T.alloc_var('int32')
        is_neg_ovf = T.alloc_var('int32')
        res = T.alloc_var('float16')
        self_nz = T.Select(f32_to_u32(self_f32) == T.uint32(0x80000000), 1, 0)
        tot_lo = T.cast(T.cast(s_lo, 'int64') + T.cast(self_f32 * T.float32(16777216.0), 'int64'), 'uint64')
        tot_hi = s_hi + (T.cast(tot_lo, 'int64') >> T.int64(40))
        tot_lo = tot_lo & T.uint64(_MASK40)
        tot = T.Select(tot_hi == T.int64(0), T.cast(tot_lo, 'int64'), T.cast(tot_lo, 'int64') - T.int64(1 << 40))
        is_pos_ovf = T.Select((tot_hi >= T.int64(1)) or ((tot_hi == T.int64(0)) and (tot >= T.int64(_OVF_I64))), 1, 0)
        is_neg_ovf = T.Select(
            (tot_hi <= T.int64(-2)) or ((tot_hi == T.int64(-1)) and (tot <= T.int64(-_OVF_I64))), 1, 0
        )
        res = u26_to_f16(tot << T.int64(2), self_nz & flg[1])
        if is_pos_ovf != 0:
            res = T.cast(u32_to_f32(T.uint32(0x7F800000)), 'float16')
        if is_neg_ovf != 0:
            res = T.cast(u32_to_f32(T.uint32(0xFF800000)), 'float16')
        return res

    return finish_fp16_unit


def _make_fp16_scatter_scan_macro(u32_to_f32, accum_f16_val, classify_nonfinite, finish_fp16_unit):
    @T.macro
    def scan_fp16_scatter_run(src_2d, sorted_idx, perm, out_2d, coords, idx_axis, flg):
        fiber, pos, dst_pos = coords
        flg[0] = 0
        flg[1] = 1
        s_hi = T.alloc_var('int64')
        s_lo = T.alloc_var('uint64')
        s_hi = T.int64(0)
        s_lo = T.uint64(0)
        k = T.alloc_var('int64')
        cont = T.alloc_var('int32')
        k = pos
        cont = T.int32(1)
        while cont == T.int32(1):
            vf = T.alloc_var('float32')
            vf = T.cast(src_2d[fiber, perm[fiber, k]], 'float32')
            s_hi, s_lo = accum_f16_val(vf, s_hi, s_lo, flg)
            k = k + T.int64(1)
            k_safe = T.min(k, idx_axis - T.int64(1))
            cont = T.Select((k < idx_axis) and (sorted_idx[fiber, k_safe] == dst_pos), T.int32(1), T.int32(0))
        self_f32 = T.alloc_var('float32')
        self_f32 = T.cast(out_2d[fiber, dst_pos], 'float32')
        classify_nonfinite(self_f32, T.float32(1.0), s_hi, flg)
        if flg[2] != 0:
            out_2d[fiber, dst_pos] = T.cast(u32_to_f32(T.cast(flg[3], 'uint32')), 'float16')
        if flg[2] == 0:
            out_2d[fiber, dst_pos] = finish_fp16_unit(self_f32, s_hi, s_lo, flg)

    return scan_fp16_scatter_run


def _make_fp16_scatter_add_macros(cores: int, threads: int):
    u32_to_f32, f32_to_u32 = _make_bitcast_macros()
    accum_f16_val = _make_fp16_accum_macro(f32_to_u32)
    u26_to_f16 = _make_u26_to_f16_macro(u32_to_f32)
    classify_nonfinite = _make_fp16_resolve_macros(f32_to_u32)
    finish_fp16_unit = _make_fp16_unit_finish_macro(u32_to_f32, f32_to_u32, u26_to_f16)
    scan_fp16_scatter_run = _make_fp16_scatter_scan_macro(
        u32_to_f32, accum_f16_val, classify_nonfinite, finish_fp16_unit
    )
    total_threads = cores * threads

    @T.macro
    def run_fp16_scatter_task(src_2d, sorted_idx, perm, out_2d, task, idx_axis, flg):
        fiber = T.alloc_var('int64')
        pos = T.alloc_var('int64')
        dst_pos = T.alloc_var('int64')
        fiber = task // idx_axis
        pos = task - fiber * idx_axis
        dst_pos = sorted_idx[fiber, pos]
        prev_pos = T.max(pos - T.int64(1), T.int64(0))
        if (pos == T.int64(0)) or (sorted_idx[fiber, prev_pos] != dst_pos):
            scan_fp16_scatter_run(src_2d, sorted_idx, perm, out_2d, (fiber, pos, dst_pos), idx_axis, flg)

    @T.macro
    def run_fp16_scatter(src_2d, sorted_idx, perm, out_2d, core_id, num_fibers, idx_axis):
        with T.SimtVF(threads=threads):
            tid = T.get_thread_binding()
            flg = T.alloc_local((4,), 'int32')
            tt64 = T.int64(total_threads)
            total_tasks = num_fibers * idx_axis
            iters = (total_tasks + tt64 - T.int64(1)) // tt64
            for step in T.serial(iters):
                task = T.alloc_var('int64')
                task = step * tt64 + T.int64(core_id) * T.int64(threads) + T.int64(tid)
                if task < total_tasks:
                    run_fp16_scatter_task(src_2d, sorted_idx, perm, out_2d, task, idx_axis, flg)

    return run_fp16_scatter


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS)
def get_scatter_add_grouped_fp16_kernel(cores: int):
    num_fibers = T.dynamic('num_fibers', dtype='int64')
    dst_axis = T.dynamic('dst_axis', dtype='int64')
    idx_axis = T.dynamic('idx_axis', dtype='int64')
    threads = _SIMT_THREADS
    run_fp16_scatter = _make_fp16_scatter_add_macros(cores, threads)

    @T.prim_func
    def scatter_add_grouped_fp16_kernel(
        out_2d: T.Tensor((num_fibers, dst_axis), 'float16'),
        sorted_idx: T.Tensor((num_fibers, idx_axis), 'int64'),
        perm: T.Tensor((num_fibers, idx_axis), 'int64'),
        src_2d: T.Tensor((num_fibers, idx_axis), 'float16'),
    ):
        with T.Kernel(cores) as core_id:
            run_fp16_scatter(src_2d, sorted_idx, perm, out_2d, core_id, num_fibers, idx_axis)

    return scatter_add_grouped_fp16_kernel
