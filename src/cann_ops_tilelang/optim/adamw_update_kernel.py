# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

from functools import cache

import tilelang
import tilelang.ascend.language as T

SIMT_BLOCK = 256
_STAGED_BLOCK = 6144
_STAGED_STAGES = 2
_FLT_MAX = 3.4028234663852886e38
_LIM_S1 = _FLT_MAX * (2.0**-64)
_GUARD_S1 = _LIM_S1 * (1.0 + 2.0**-18)
_S58_MASK29 = (1 << 29) - 1
_S58_BIT57 = 1 << 57
_S58_BIT58 = 1 << 58


def _default_target_key():
    return str(tilelang.env.get_default_target())


def _one_minus_exp_neg_macro():
    @T.macro
    def one_minus_exp_neg(q):
        result = T.alloc_var('float32', init=1.0)
        if q < T.float32(0.125):
            result = q * (1.0 + q * (-0.5 + q * (1.0 / 6.0 + q * (-1.0 / 24.0 + q * (1.0 / 120.0 - q / 720.0)))))
        else:
            result = 1.0 - T.exp(-q)
        return result

    return one_minus_exp_neg


def _bias_correction_macro():
    one_minus_exp_neg = _one_minus_exp_neg_macro()

    @T.macro
    def compute_correction(update_number, b_val):
        corr = T.alloc_var('float32', init=1.0)
        if b_val > 0:
            u = T.float32(1.0) - b_val
            neg_log = T.alloc_var('float32', init=0.0)
            if u < T.float32(0.125):
                neg_log = u * (1.0 + u * (0.5 + u * (1.0 / 3.0 + u * (0.25 + u * (0.2 + u * (1.0 / 6.0 + u / 7.0))))))
            else:
                neg_log = -T.log(b_val)
            corr = one_minus_exp_neg(update_number * neg_log)
        return corr

    return compute_correction


def _scale_pack_macro():
    compute_correction = _bias_correction_macro()

    @T.macro
    def compute_scale_pack(step_buf, lr, beta1, beta2):
        update_number = T.cast(step_buf[0], 'float32') + T.float32(1.0)
        correction1 = compute_correction(update_number, beta1 + T.float32(0.0))
        correction2 = compute_correction(update_number, beta2 + T.float32(0.0))
        root_correction = T.alloc_var('float32', init=1.0)
        step_scale = T.alloc_var('float32', init=0.0)
        if lr != 0:
            root_correction = T.sqrt(correction2)
            step_scale = lr / correction1
        m_lim = T.if_then_else(
            step_scale > T.float32(1.0),
            T.float32(2.0**124) / step_scale,
            T.float32(2.0**124),
        )
        sqrt_one_beta2 = T.sqrt(T.float32(1.0) - beta2)
        sqrt_beta2 = T.sqrt(beta2)
        return root_correction, step_scale, m_lim, sqrt_one_beta2, sqrt_beta2

    return compute_scale_pack


def _fast_root_v_macro():
    @T.macro
    def compute_root_v(old_v, scaled_g, sqrt_beta2):
        old_root = T.alloc_var('float32', init=0.0)
        if old_v < T.float32(2.0**-126):
            old_root = T.sqrt(old_v * T.float32(2.0**64)) * T.float32(2.0**-32)
        else:
            old_root = T.sqrt(old_v)
        weighted_root = sqrt_beta2 * old_root
        abs_grad = T.max(scaled_g, -scaled_g)
        root_scale = T.alloc_var('float32', init=T.max(weighted_root, abs_grad))
        root_v = T.alloc_var('float32', init=0.0)
        if root_scale >= T.float32(2.0**-114):
            unit_old = weighted_root / root_scale
            unit_grad = scaled_g / root_scale
            root_v = root_scale * T.sqrt(unit_old * unit_old + unit_grad * unit_grad)
        return root_v

    return compute_root_v


def _fast_new_v_macro():
    @T.macro
    def compute_new_v(old_v, beta2, scaled_g, root_v):
        raw_v = beta2 * old_v + scaled_g * scaled_g
        return T.if_then_else(
            root_v <= T.float32(2.0**64 * (1.0 + 2.0**-23)),
            T.min(raw_v, T.float32(_FLT_MAX)),
            raw_v,
        )

    return compute_new_v


def _fast_scaled_param_macro():
    @T.macro
    def compute_scaled_param(p, new_m, decay_factor, step_scale, denom):
        p_s = (p * T.float32(2.0**-64)) * decay_factor
        d_s = T.alloc_var('float32', init=T.float32(0.0))
        if denom < T.float32(2.0**-60):
            d_s = (new_m * step_scale) / (denom * T.float32(2.0**64))
        else:
            d_s = (new_m * (step_scale * T.float32(2.0**-64))) / denom
        res_s = T.alloc_var('float32', init=p_s - d_s)
        abs_v = T.max(res_s, -res_s)
        out = T.alloc_var('float32', init=T.float32(0.0))
        if abs_v <= T.float32(_LIM_S1):
            out = res_s * T.float32(2.0**64)
        elif abs_v <= T.float32(_GUARD_S1):
            out = T.if_then_else(res_s > T.float32(0.0), T.float32(_FLT_MAX), T.float32(-_FLT_MAX))
        else:
            out = res_s * T.float32(2.0**64)
        return out

    return compute_scaled_param


def _fast_new_param_macro():
    compute_scaled_param = _fast_scaled_param_macro()

    @T.macro
    def compute_new_param(p, new_m, root_v, lr_cfg, scale_cfg):
        lr, decay_factor, eps = lr_cfg
        root_correction, step_scale, m_lim = scale_cfg
        new_p = T.alloc_var('float32', init=p)
        if lr != 0:
            denom = T.alloc_var('float32', init=root_v / root_correction + eps)
            abs_df = T.max(decay_factor, -decay_factor)
            p_lim = T.if_then_else(abs_df > T.float32(0.5), T.float32(2.0**124) / abs_df, T.float32(_FLT_MAX))
            m_cap = T.min(denom, T.float32(8.0)) * m_lim
            if T.max(p, -p) > p_lim or T.max(new_m, -new_m) > m_cap:
                new_p = compute_scaled_param(p, new_m, decay_factor, step_scale, denom)
            else:
                new_p = p * decay_factor - (new_m / denom) * step_scale
        return new_p

    return compute_new_param


def _fast_update_element_macro():
    compute_root_v = _fast_root_v_macro()
    compute_new_param = _fast_new_param_macro()
    compute_new_v = _fast_new_v_macro()

    @T.macro
    def update_element(bufs, index, base_cfg, derived_cfg):
        var_b, first_b, second_b, grad_b = bufs
        lr, beta1, beta2, decay_factor, eps = base_cfg
        root_correction, step_scale, m_lim, sqrt_one_beta2, sqrt_beta2 = derived_cfg
        p = var_b[index]
        g = grad_b[index]
        new_m = beta1 * first_b[index] + (T.float32(1.0) - beta1) * g
        scaled_g = sqrt_one_beta2 * g
        old_v = second_b[index]
        root_v = compute_root_v(old_v, scaled_g, sqrt_beta2)
        new_p = compute_new_param(p, new_m, root_v, (lr, decay_factor, eps), (root_correction, step_scale, m_lim))
        var_b[index] = new_p
        first_b[index] = new_m
        second_b[index] = compute_new_v(old_v, beta2, scaled_g, root_v)

    return update_element


def _s58_shr_sticky_macro():
    @T.macro
    def shr_sticky(val_in, sh_in):
        v = T.alloc_var('int64', init=val_in)
        rem = T.alloc_var('int64', init=sh_in)
        st = T.alloc_var('int64', init=T.int64(0))
        for _ in T.serial(60):
            if rem > T.int64(0):
                st = st | (v & T.int64(1))
                v = v >> T.int64(1)
                rem = rem - T.int64(1)
        out = T.alloc_var('int64', init=v | st)
        return out

    return shr_sticky


def _s58_norm_pos_macro():
    @T.macro
    def norm_pos(a_in, e_in):
        a = T.alloc_var('int64', init=a_in)
        e = T.alloc_var('int64', init=e_in)
        for _ in T.serial(57):
            if a < T.int64(_S58_BIT57):
                a = a << T.int64(1)
                e = e - T.int64(1)
        return a, e

    return norm_pos


def _s58_unpack_macro(norm_pos):
    @T.macro
    def unpack(x_in):
        u = T.alloc_var('uint32', init=T.reinterpret(x_in, 'uint32'))
        be = T.alloc_var('int64', init=T.cast((u >> T.uint32(23)) & T.uint32(0xFF), 'int64'))
        frac = T.alloc_var('int64', init=T.cast(u & T.uint32(0x7FFFFF), 'int64'))
        m = T.alloc_var('int64', init=T.int64(0))
        e = T.alloc_var('int64', init=T.int64(0))
        if be != T.int64(0):
            m = (T.int64(1 << 23) | frac) << T.int64(34)
            e = be - T.int64(184)
        elif frac != T.int64(0):
            m, e = norm_pos(frac << T.int64(34), T.int64(-183))
        if (u >> T.uint32(31)) != T.uint32(0):
            m = -m
        return m, e

    return unpack


def _s58_mul_round_macro():
    @T.macro
    def mul_round(hi_in, lo_in, e_in):
        hi = T.alloc_var('int64', init=hi_in)
        lo = T.alloc_var('int64', init=lo_in)
        re = T.alloc_var('int64', init=e_in)
        rm = T.alloc_var('int64', init=hi)
        if hi >= T.int64(_S58_BIT57):
            inc = lo > T.int64(_S58_BIT57) or (lo == T.int64(_S58_BIT57) and ((hi & T.int64(1)) != T.int64(0)))
            rm = hi + T.if_then_else(inc, T.int64(1), T.int64(0))
        else:
            rm = (hi << T.int64(1)) | (lo >> T.int64(57))
            re = re - T.int64(1)
            rem = T.alloc_var('int64', init=lo & T.int64(_S58_BIT57 - 1))
            inc = rem > T.int64(1 << 56) or (rem == T.int64(1 << 56) and ((rm & T.int64(1)) != T.int64(0)))
            rm = rm + T.if_then_else(inc, T.int64(1), T.int64(0))
        if rm >= T.int64(_S58_BIT58):
            rm = rm >> T.int64(1)
            re = re + T.int64(1)
        return rm, re

    return mul_round


def _s58_mul_macro():
    mul_round = _s58_mul_round_macro()

    @T.macro
    def mul58(ma_in, ea_in, mb_in, eb_in):
        ma = T.alloc_var('int64', init=ma_in)
        mb = T.alloc_var('int64', init=mb_in)
        rm = T.alloc_var('int64', init=T.int64(0))
        re = T.alloc_var('int64', init=T.int64(0))
        if ma != T.int64(0) and mb != T.int64(0):
            a = T.alloc_var('int64', init=T.if_then_else(ma < T.int64(0), -ma, ma))
            b = T.alloc_var('int64', init=T.if_then_else(mb < T.int64(0), -mb, mb))
            ah = T.alloc_var('int64', init=a >> T.int64(29))
            al = T.alloc_var('int64', init=a & T.int64(_S58_MASK29))
            bh = T.alloc_var('int64', init=b >> T.int64(29))
            bl = T.alloc_var('int64', init=b & T.int64(_S58_MASK29))
            p_ll = T.alloc_var('int64', init=al * bl)
            mid = T.alloc_var('int64', init=ah * bl + al * bh + (p_ll >> T.int64(29)))
            hi = T.alloc_var('int64', init=ah * bh + (mid >> T.int64(29)))
            lo = T.alloc_var(
                'int64',
                init=((mid & T.int64(_S58_MASK29)) << T.int64(29)) | (p_ll & T.int64(_S58_MASK29)),
            )
            rm, re = mul_round(hi, lo, ea_in + eb_in + T.int64(58))
            if (ma < T.int64(0)) != (mb < T.int64(0)):
                rm = -rm
        return rm, re

    return mul58


def _s58_round_down_macro():
    @T.macro
    def round_down(ar_in, e_in):
        ar = T.alloc_var('int64', init=ar_in)
        e = T.alloc_var('int64', init=e_in)
        st = T.alloc_var('int64', init=T.int64(0))
        for _ in T.serial(3):
            if ar >= T.int64(_S58_BIT58 << 1):
                st = st | (ar & T.int64(1))
                ar = ar >> T.int64(1)
                e = e + T.int64(1)
        lsb = T.alloc_var('int64', init=ar & T.int64(1))
        ar = ar >> T.int64(1)
        e = e + T.int64(1)
        if lsb != T.int64(0) and (st != T.int64(0) or (ar & T.int64(1)) != T.int64(0)):
            ar = ar + T.int64(1)
        if ar >= T.int64(_S58_BIT58):
            ar = ar >> T.int64(1)
            e = e + T.int64(1)
        return ar, e

    return round_down


def _s58_add_core_macro(shr_sticky, norm_pos, round_down):
    @T.macro
    def add_core(hi_m, hi_e, lo_m, diff):
        ab = T.alloc_var('int64', init=T.if_then_else(lo_m < T.int64(0), -lo_m, lo_m))
        sb = shr_sticky(ab << T.int64(3), diff)
        s_sum = T.alloc_var('int64', init=hi_m * T.int64(8) + T.if_then_else(lo_m < T.int64(0), -sb, sb))
        rm = T.alloc_var('int64', init=T.int64(0))
        re = T.alloc_var('int64', init=T.int64(0))
        if s_sum != T.int64(0):
            ar = T.alloc_var('int64', init=T.if_then_else(s_sum < T.int64(0), -s_sum, s_sum))
            re = hi_e - T.int64(3)
            if ar >= T.int64(_S58_BIT58):
                ar, re = round_down(ar, re)
            else:
                ar, re = norm_pos(ar, re)
            rm = T.if_then_else(s_sum < T.int64(0), -ar, ar)
        return rm, re

    return add_core


def _s58_add_macro(shr_sticky, norm_pos):
    add_core = _s58_add_core_macro(shr_sticky, norm_pos, _s58_round_down_macro())

    @T.macro
    def add58(ma_in, ea_in, mb_in, eb_in):
        ma = T.alloc_var('int64', init=ma_in)
        ea = T.alloc_var('int64', init=ea_in)
        mb = T.alloc_var('int64', init=mb_in)
        eb = T.alloc_var('int64', init=eb_in)
        rm = T.alloc_var('int64', init=T.if_then_else(ma == T.int64(0), mb, ma))
        re = T.alloc_var('int64', init=T.if_then_else(ma == T.int64(0), eb, ea))
        if ma != T.int64(0) and mb != T.int64(0):
            if ea < eb:
                tmp = T.alloc_var('int64', init=ma)
                ma = mb
                mb = tmp
                tmp = ea
                ea = eb
                eb = tmp
            diff = T.alloc_var('int64', init=ea - eb)
            if diff >= T.int64(60):
                rm = ma
                re = ea
            else:
                rm, re = add_core(ma, ea, mb, diff)
        return rm, re

    return add58


def _s58_div_loop_macro():
    @T.macro
    def div_loop(an, ad):
        sh = T.alloc_var('int64', init=T.if_then_else(an < ad, T.int64(1), T.int64(0)))
        r = T.alloc_var('int64', init=T.if_then_else(an < ad, (an << T.int64(1)) - ad, an - ad))
        q = T.alloc_var('int64', init=T.int64(1))
        for _ in T.serial(57):
            r = r << T.int64(1)
            q = q << T.int64(1)
            if r >= ad:
                r = r - ad
                q = q + T.int64(1)
        return q, r, sh

    return div_loop


def _s58_div_macro():
    div_loop = _s58_div_loop_macro()

    @T.macro
    def div58(mn_in, en_in, md_in, ed_in):
        mn = T.alloc_var('int64', init=mn_in)
        md = T.alloc_var('int64', init=md_in)
        rm = T.alloc_var('int64', init=T.int64(0))
        re = T.alloc_var('int64', init=T.int64(0))
        if mn != T.int64(0):
            an = T.alloc_var('int64', init=T.if_then_else(mn < T.int64(0), -mn, mn))
            ad = T.alloc_var('int64', init=T.if_then_else(md < T.int64(0), -md, md))
            q_raw, r, sh = div_loop(an, ad)
            q = T.alloc_var('int64', init=q_raw)
            re = en_in - ed_in - T.int64(57) - sh
            two_r = T.alloc_var('int64', init=r << T.int64(1))
            if two_r > ad or (two_r == ad and ((q & T.int64(1)) != T.int64(0))):
                q = q + T.int64(1)
            if q >= T.int64(_S58_BIT58):
                q = q >> T.int64(1)
                re = re + T.int64(1)
            rm = T.if_then_else((mn < T.int64(0)) != (md < T.int64(0)), -q, q)
        return rm, re

    return div58


def _s58_sqrt_loop_macro():
    @T.macro
    def sqrt_loop(ma, odd):
        rem = T.alloc_var('int64', init=T.if_then_else(odd != T.int64(0), (ma >> T.int64(56)) - T.int64(1), T.int64(0)))
        src = T.alloc_var(
            'int64',
            init=T.if_then_else(
                odd != T.int64(0),
                (ma & T.int64((1 << 56) - 1)) << T.int64(2),
                (ma - T.int64(_S58_BIT57)) << T.int64(1),
            ),
        )
        s = T.alloc_var('int64', init=T.int64(1))
        for _ in T.serial(57):
            rem = (rem << T.int64(2)) | (src >> T.int64(56))
            src = (src & T.int64((1 << 56) - 1)) << T.int64(2)
            trial = T.alloc_var('int64', init=(s << T.int64(2)) | T.int64(1))
            s = s << T.int64(1)
            if rem >= trial:
                rem = rem - trial
                s = s | T.int64(1)
        return s, rem

    return sqrt_loop


def _s58_sqrt_macro():
    sqrt_loop = _s58_sqrt_loop_macro()

    @T.macro
    def sqrt58(ma_in, ea_in):
        ma = T.alloc_var('int64', init=ma_in)
        rm = T.alloc_var('int64', init=T.int64(0))
        re = T.alloc_var('int64', init=T.int64(0))
        if ma > T.int64(0):
            e_big = T.alloc_var('int64', init=ea_in + T.int64(57))
            odd = T.alloc_var('int64', init=e_big & T.int64(1))
            re = (e_big - odd) // T.int64(2) - T.int64(57)
            s_raw, rem = sqrt_loop(ma, odd)
            s = T.alloc_var('int64', init=s_raw)
            if rem > s:
                s = s + T.int64(1)
            if s >= T.int64(_S58_BIT58):
                s = s >> T.int64(1)
                re = re + T.int64(1)
            rm = s
        return rm, re

    return sqrt58


def _s58_corr_macro(unpack, mul58, add58):
    @T.macro
    def corr58(beta_f, step_val):
        mb, eb = unpack(beta_f)
        m1b, e1b = add58(T.int64(_S58_BIT57), T.int64(-57), -mb, eb)
        ms_cur = T.alloc_var('int64', init=m1b)
        es_cur = T.alloc_var('int64', init=e1b)
        ms_acc = T.alloc_var('int64', init=T.int64(0))
        es_acc = T.alloc_var('int64', init=T.int64(0))
        rem_t = T.alloc_var('int64', init=step_val)
        for _ in T.serial(31):
            if (rem_t & T.int64(1)) != T.int64(0):
                prm, pre = mul58(ms_acc, es_acc, ms_cur, es_cur)
                dfm, dfe = add58(ms_cur, es_cur, -prm, pre)
                ms_acc, es_acc = add58(ms_acc, es_acc, dfm, dfe)
            tm, te = add58(T.int64(_S58_BIT57), T.int64(-56), -ms_cur, es_cur)
            ms_cur, es_cur = mul58(ms_cur, es_cur, tm, te)
            rem_t = rem_t >> T.int64(1)
        return (ms_acc, es_acc), (mb, eb), (m1b, e1b)

    return corr58


def _s58_pack_f32_macro(shr_sticky):
    @T.macro
    def pack_f32(m_in, e_in):
        m = T.alloc_var('int64', init=m_in)
        exp_u = T.alloc_var('int64', init=e_in + T.int64(57))
        a = T.alloc_var('int64', init=T.if_then_else(m < T.int64(0), -m, m))
        sh2 = T.alloc_var(
            'int64',
            init=T.if_then_else(exp_u >= T.int64(-126), T.int64(32), T.min(T.int64(-94) - exp_u, T.int64(58))),
        )
        x = shr_sticky(a, sh2)
        q = T.alloc_var('int64', init=x >> T.int64(2))
        r = T.alloc_var('int64', init=x & T.int64(3))
        if r > T.int64(2) or (r == T.int64(2) and ((q & T.int64(1)) != T.int64(0))):
            q = q + T.int64(1)
        exp_c = T.alloc_var('int64', init=T.min(T.max(exp_u, T.int64(-126)), T.int64(128)))
        mag = T.alloc_var(
            'int64',
            init=T.if_then_else(
                exp_u > T.int64(127),
                T.int64(0x7F800000),
                T.if_then_else(exp_u >= T.int64(-126), ((exp_c + T.int64(126)) << T.int64(23)) + q, q),
            ),
        )
        sign = T.if_then_else(m < T.int64(0), T.uint32(0x80000000), T.uint32(0))
        u_bits = T.alloc_var('uint32', init=T.if_then_else(m == T.int64(0), T.uint32(0), sign | T.cast(mag, 'uint32')))
        out = T.alloc_var('float32', init=T.reinterpret(u_bits, 'float32'))
        return out

    return pack_f32


def _build_s58_ops():
    shr_sticky = _s58_shr_sticky_macro()
    norm_pos = _s58_norm_pos_macro()
    unpack = _s58_unpack_macro(norm_pos)
    mul58 = _s58_mul_macro()
    add58 = _s58_add_macro(shr_sticky, norm_pos)
    div58 = _s58_div_macro()
    sqrt58 = _s58_sqrt_macro()
    corr58 = _s58_corr_macro(unpack, mul58, add58)
    pack_f32 = _s58_pack_f32_macro(shr_sticky)
    return (unpack, mul58, add58, div58), (sqrt58, corr58, pack_f32)


def _safe_beta_scales_macro(corr58):
    @T.macro
    def compute_beta_scales(v_b1, v_b2, t_step):
        mc1 = T.alloc_var('int64', init=T.int64(0))
        ec1 = T.alloc_var('int64', init=T.int64(0))
        mb1 = T.alloc_var('int64', init=T.int64(0))
        eb1 = T.alloc_var('int64', init=T.int64(0))
        m1b1 = T.alloc_var('int64', init=T.int64(0))
        e1b1 = T.alloc_var('int64', init=T.int64(0))
        mc2 = T.alloc_var('int64', init=T.int64(0))
        ec2 = T.alloc_var('int64', init=T.int64(0))
        mb2 = T.alloc_var('int64', init=T.int64(0))
        eb2 = T.alloc_var('int64', init=T.int64(0))
        m1b2 = T.alloc_var('int64', init=T.int64(0))
        e1b2 = T.alloc_var('int64', init=T.int64(0))
        for idx in T.serial(2):
            b_cur = T.alloc_var('float32', init=T.if_then_else(idx == 0, v_b1, v_b2))
            corr_p, beta_p, one_beta_p = corr58(b_cur, t_step)
            cm, ce = corr_p
            bm, be = beta_p
            obm, obe = one_beta_p
            if idx == 0:
                mc1 = cm
                ec1 = ce
                mb1 = bm
                eb1 = be
                m1b1 = obm
                e1b1 = obe
            else:
                mc2 = cm
                ec2 = ce
                mb2 = bm
                eb2 = be
                m1b2 = obm
                e1b2 = obe
        return (mc1, ec1, mc2, ec2), (mb1, eb1, m1b1, e1b1, mb2, eb2, m1b2, e1b2)

    return compute_beta_scales


def _safe_scales_macro(s58_ops):
    basic_ops, extra_ops = s58_ops
    unpack, mul58, add58, div58 = basic_ops
    sqrt58, corr58, _ = extra_ops
    compute_beta_scales = _safe_beta_scales_macro(corr58)

    @T.macro
    def compute_safe_scales(step_buf, base_cfg):
        lr, beta1, beta2, wd, eps = base_cfg
        v_lr = T.alloc_var('float32', init=lr)
        v_b1 = T.alloc_var('float32', init=beta1)
        v_b2 = T.alloc_var('float32', init=beta2)
        v_wd = T.alloc_var('float32', init=wd)
        v_ep = T.alloc_var('float32', init=eps)
        t_step = T.alloc_var('int64', init=T.cast(step_buf[0], 'int64') + T.int64(1))
        corr_cfg, beta_scales = compute_beta_scales(v_b1, v_b2, t_step)
        mc1, ec1, mc2, ec2 = corr_cfg
        msc2, esc2 = sqrt58(mc2, ec2)
        mlr, elr = unpack(v_lr)
        mwd, ewd = unpack(v_wd)
        mep, eep = unpack(v_ep)
        mlw, elw = mul58(mlr, elr, mwd, ewd)
        mdec, edec = add58(T.int64(_S58_BIT57), T.int64(-57), -mlw, elw)
        mlsc, elsc = mul58(mlr, elr, msc2, esc2)
        mss, ess = div58(mlsc, elsc, mc1, ec1)
        mes, ees = mul58(mep, eep, msc2, esc2)
        return (mdec, edec, mss, ess, mes, ees), beta_scales

    return compute_safe_scales


def _safe_update_element_macro(s58_ops):
    basic_ops, extra_ops = s58_ops
    unpack, mul58, add58, div58 = basic_ops
    sqrt58, _, pack_f32 = extra_ops

    @T.macro
    def update_element(bufs, index, lr, step_scales, beta_scales):
        var_b, first_b, second_b, grad_b = bufs
        mdec, edec, mss, ess, mes, ees = step_scales
        mb1, eb1, m1b1, e1b1, mb2, eb2, m1b2, e1b2 = beta_scales
        mp, ep = unpack(var_b[index])
        mm, em = unpack(first_b[index])
        mv, ev = unpack(second_b[index])
        mg, eg = unpack(grad_b[index])
        t1m, t1e = mul58(mb1, eb1, mm, em)
        t2m, t2e = mul58(m1b1, e1b1, mg, eg)
        mn_m, mn_e = add58(t1m, t1e, t2m, t2e)
        g2m, g2e = mul58(mg, eg, mg, eg)
        v1m, v1e = mul58(mb2, eb2, mv, ev)
        v2m, v2e = mul58(m1b2, e1b2, g2m, g2e)
        vn_m, vn_e = add58(v1m, v1e, v2m, v2e)
        if lr != T.float32(0.0):
            sv_m, sv_e = sqrt58(vn_m, vn_e)
            den_m, den_e = add58(sv_m, sv_e, mes, ees)
            num_m, num_e = mul58(mss, ess, mn_m, mn_e)
            del_m, del_e = div58(num_m, num_e, den_m, den_e)
            dt_m, dt_e = mul58(mdec, edec, mp, ep)
            pn_m, pn_e = add58(dt_m, dt_e, -del_m, del_e)
            var_b[index] = pack_f32(pn_m, pn_e)
        first_b[index] = pack_f32(mn_m, mn_e)
        second_b[index] = pack_f32(vn_m, vn_e)

    return update_element


def _safe_init_scales_macro(compute_safe_scales):
    @T.macro
    def init_safe_scales(scales, step_buf, base_cfg):
        with T.SimtVF(threads=32):
            for lane in T.Parallel(32):
                if lane == 0:
                    step_s, beta_s = compute_safe_scales(step_buf, base_cfg)
                    mdec, edec, mss, ess, mes, ees = step_s
                    mb1, eb1, m1b1, e1b1, mb2, eb2, m1b2, e1b2 = beta_s
                    scales[0] = mdec
                    scales[1] = edec
                    scales[2] = mss
                    scales[3] = ess
                    scales[4] = mes
                    scales[5] = ees
                    scales[6] = mb1
                    scales[7] = eb1
                    scales[8] = m1b1
                    scales[9] = e1b1
                    scales[10] = mb2
                    scales[11] = eb2
                    scales[12] = m1b2
                    scales[13] = e1b2

    return init_safe_scales


def _safe_grid_macro(cores, update_element):
    @T.macro
    def run_safe_waves(bufs, scales, lr, lane_base, n):
        step_s = (scales[0], scales[1], scales[2], scales[3], scales[4], scales[5])
        beta_s = (scales[6], scales[7], scales[8], scales[9], scales[10], scales[11], scales[12], scales[13])
        stride = cores * SIMT_BLOCK
        for wave in T.serial(T.ceildiv(n, stride)):
            index = wave * stride + lane_base
            if index < n:
                update_element(bufs, index, lr, step_s, beta_s)

    @T.macro
    def run_safe_grid(bufs, scales, lr, core, n):
        with T.SimtVF(threads=SIMT_BLOCK):
            for lane in T.Parallel(SIMT_BLOCK):
                lane_base = core * SIMT_BLOCK + lane
                if lane_base < n:
                    run_safe_waves(bufs, scales, lr, lane_base, n)

    return run_safe_grid


def _safe_body_macro(cores):
    s58_ops = _build_s58_ops()
    init_safe_scales = _safe_init_scales_macro(_safe_scales_macro(s58_ops))
    run_safe_grid = _safe_grid_macro(cores, _safe_update_element_macro(s58_ops))

    @T.macro
    def run_safe_body(bufs, step_buf, base_cfg, n):
        lr = base_cfg[0]
        with T.Kernel(cores) as core:
            scales = T.alloc_shared((16,), 'int64')
            init_safe_scales(scales, step_buf, base_cfg)
            run_safe_grid(bufs, scales, lr, core, n)

    return run_safe_body


def _checked_update_macro(update_element):
    @T.macro
    def update_element_checked(bufs, index, limit, base_cfg, derived_cfg):
        if index < limit:
            update_element(bufs, index, base_cfg, derived_cfg)

    return update_element_checked


def _small_body_macro(cores, single_wave):
    compute_scale_pack = _scale_pack_macro()
    update_element = _fast_update_element_macro()

    @T.macro
    def run_small_lane(bufs, step_buf, base_cfg, index, limit):
        lr, beta1, beta2, _, _ = base_cfg
        if index < limit:
            derived_cfg = compute_scale_pack(step_buf, lr, beta1, beta2)
            update_element(bufs, index, base_cfg, derived_cfg)

    @T.macro
    def run_small_body(bufs, step_buf, base_cfg, n):
        with T.Kernel(cores) as core, T.SimtVF(threads=SIMT_BLOCK):
            waves = 1 if single_wave else T.ceildiv(n, cores * SIMT_BLOCK)
            for wave in T.serial(waves):
                for lane in T.Parallel(SIMT_BLOCK):
                    index = lane if single_wave else (wave * cores + core) * SIMT_BLOCK + lane
                    run_small_lane(bufs, step_buf, base_cfg, index, n)

    return run_small_body


def _reuse_body_macro(cores):
    compute_scale_pack = _scale_pack_macro()
    update_element_checked = _checked_update_macro(_fast_update_element_macro())

    @T.macro
    def run_reuse_waves(bufs, step_buf, base_cfg, lane_base, n):
        lr, beta1, beta2, _, _ = base_cfg
        derived_cfg = compute_scale_pack(step_buf, lr, beta1, beta2)
        stride = cores * SIMT_BLOCK
        for wave in T.serial(T.ceildiv(n, stride)):
            update_element_checked(bufs, wave * stride + lane_base, n, base_cfg, derived_cfg)

    @T.macro
    def run_reuse_body(bufs, step_buf, base_cfg, n):
        with T.Kernel(cores) as core, T.SimtVF(threads=SIMT_BLOCK):
            for lane in T.Parallel(SIMT_BLOCK):
                lane_base = core * SIMT_BLOCK + lane
                if lane_base < n:
                    run_reuse_waves(bufs, step_buf, base_cfg, lane_base, n)

    return run_reuse_body


def _staged_tile_macro():
    update_element = _fast_update_element_macro()
    update_element_checked = _checked_update_macro(update_element)

    @T.macro
    def run_full_tile(bufs, scales, base_cfg):
        with T.SimtVF(threads=1024):
            for lane in T.Parallel(1024):
                derived_cfg = (scales[0], scales[1], scales[2], scales[3], scales[4])
                for vec in T.serial(_STAGED_BLOCK // 1024):
                    update_element(bufs, vec * 1024 + lane, base_cfg, derived_cfg)

    @T.macro
    def run_tail_tile(bufs, scales, valid, base_cfg):
        with T.SimtVF(threads=1024):
            for lane in T.Parallel(1024):
                derived_cfg = (scales[0], scales[1], scales[2], scales[3], scales[4])
                for vec in T.serial(T.ceildiv(valid, 1024)):
                    update_element_checked(bufs, vec * 1024 + lane, valid, base_cfg, derived_cfg)

    @T.macro
    def run_staged_tile(bufs, scales, valid, base_cfg):
        if valid == _STAGED_BLOCK:
            run_full_tile(bufs, scales, base_cfg)
        else:
            run_tail_tile(bufs, scales, valid, base_cfg)

    return run_staged_tile


def _staged_body_macro(cores):
    compute_scale_pack = _scale_pack_macro()
    run_staged_tile = _staged_tile_macro()

    @T.macro
    def init_scales(scales, step_buf, lr, beta1, beta2):
        with T.SimtVF(threads=32):
            for lane in T.Parallel(32):
                if lane == 0:
                    s0, s1, s2, s3, s4 = compute_scale_pack(step_buf, lr, beta1, beta2)
                    scales[0] = s0
                    scales[1] = s1
                    scales[2] = s2
                    scales[3] = s3
                    scales[4] = s4

    @T.macro
    def run_staged_body(bufs, step_buf, base_cfg, n):
        var_b, first_b, second_b, grad_b = bufs
        lr, beta1, beta2, _, _ = base_cfg
        with T.Kernel(cores) as core:
            p = T.alloc_shared((_STAGED_BLOCK,), 'float32')
            m = T.alloc_shared((_STAGED_BLOCK,), 'float32')
            v = T.alloc_shared((_STAGED_BLOCK,), 'float32')
            g = T.alloc_shared((_STAGED_BLOCK,), 'float32')
            scales = T.alloc_shared((8,), 'float32')
            T.annotate_buffer_versions({p: _STAGED_STAGES, m: _STAGED_STAGES, v: _STAGED_STAGES, g: _STAGED_STAGES})
            init_scales(scales, step_buf, lr, beta1, beta2)
            for wave in T.Pipelined(T.ceildiv(n, cores * _STAGED_BLOCK), num_stages=_STAGED_STAGES):
                offset = (wave * cores + core) * _STAGED_BLOCK
                if offset < n:
                    valid = T.min(T.int64(_STAGED_BLOCK), n - offset)
                    T.copy(var_b[offset], p[:valid])
                    T.copy(first_b[offset], m[:valid])
                    T.copy(second_b[offset], v[:valid])
                    T.copy(grad_b[offset], g[:valid])
                    run_staged_tile((p, m, v, g), scales, valid, base_cfg)
                    T.copy(p[:valid], var_b[offset])
                    T.copy(m[:valid], first_b[offset])
                    T.copy(v[:valid], second_b[offset])

    return run_staged_body


def _select_1d_body(cores, mode):
    if mode == 'single':
        return _small_body_macro(cores, True)
    if mode == 'small':
        return _small_body_macro(cores, False)
    if mode == 'reuse':
        return _reuse_body_macro(cores)
    if mode == 'safe':
        return _safe_body_macro(cores)
    return _staged_body_macro(cores)


@cache
def _compile_1d_kernel(step_dtype, cores, mode, target_key):
    _ = target_key
    size = T.dynamic('size', dtype='int64')
    run_body = _select_1d_body(cores, mode)

    @T.prim_func
    def adamw_update_kernel(
        var: T.Tensor((size,), 'float32'),
        first: T.Tensor((size,), 'float32'),
        second: T.Tensor((size,), 'float32'),
        grad: T.Tensor((size,), 'float32'),
        step: T.Tensor((1,), step_dtype),
        lr: T.float32,
        beta1: T.float32,
        beta2: T.float32,
        decay_factor: T.float32,
        eps: T.float32,
    ):
        run_body((var, first, second, grad), step, (lr, beta1, beta2, decay_factor, eps), size)

    return tilelang.compile(adamw_update_kernel)


@cache
def _compile_rank2_kernel(step_dtype, cores, target_key):
    _ = target_key
    rows = T.dynamic('rows', dtype='int64')
    cols = T.dynamic('cols', dtype='int64')
    run_body = _staged_body_macro(cores)

    @T.prim_func
    def adamw_update_rank2_kernel(
        var2: T.Tensor((rows, cols), 'float32'),
        first2: T.Tensor((rows, cols), 'float32'),
        second2: T.Tensor((rows, cols), 'float32'),
        grad2: T.Tensor((rows, cols), 'float32'),
        step: T.Tensor((1,), step_dtype),
        lr: T.float32,
        beta1: T.float32,
        beta2: T.float32,
        decay_factor: T.float32,
        eps: T.float32,
    ):
        n = rows * cols
        var = T.Tensor((n,), 'float32', var2.data)
        first = T.Tensor((n,), 'float32', first2.data)
        second = T.Tensor((n,), 'float32', second2.data)
        grad = T.Tensor((n,), 'float32', grad2.data)
        run_body((var, first, second, grad), step, (lr, beta1, beta2, decay_factor, eps), n)

    return tilelang.compile(adamw_update_rank2_kernel)


def get_adamw_small_kernel(step_dtype, cores, single_wave=False):
    mode = 'single' if single_wave else 'small'
    return _compile_1d_kernel(step_dtype, cores, mode, _default_target_key())


def get_adamw_reused_kernel(step_dtype, cores):
    return _compile_1d_kernel(step_dtype, cores, 'reuse', _default_target_key())


def get_adamw_staged_kernel(step_dtype, cores):
    return _compile_1d_kernel(step_dtype, cores, 'staged', _default_target_key())


def get_adamw_rank2_kernel(step_dtype, cores):
    return _compile_rank2_kernel(step_dtype, cores, _default_target_key())


def get_adamw_safe_kernel(step_dtype, cores):
    return _compile_1d_kernel(step_dtype, cores, 'safe', _default_target_key())
