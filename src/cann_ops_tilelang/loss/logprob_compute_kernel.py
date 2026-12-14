# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import struct

import tilelang
import tilelang.ascend.language as T

VOCAB_BYTES = 98304
SPLIT_V_MAX_ROWS = 192
SPLIT_V_MAX_SLOTS = 16
SPLIT_V_MAX_UB_BYTES = 216 * 1024
DIV_SMALL_SHIFT = 4294967296.0
_PIPELINE_STAGES = 2
_FLT_MAX = 3.4028234663852886e38
_PASS_CONFIGS = {
    tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}


def _half_block_maximum(dtype: str):
    half_dtype = T.bfloat16 if dtype == 'bfloat16' else T.float16
    min_lit = -3.3895313892515355e38 if dtype == 'bfloat16' else -65504.0

    @T.macro
    def block_maximum(x_ub, valid, full, neg):
        half_full = T.simd.pset(16)
        half_neg = T.simd.vdup(half_dtype(min_lit), half_dtype, half_full)
        h = T.simd.alloc_local((4,), half_dtype)
        for i in T.unroll(4, explicit=True):
            h[i] = half_neg
        if valid >= 512:
            for vec in T.serial(valid // 512):
                for i in T.unroll(4, explicit=True):
                    h[i] = T.simd.vmax(h[i], T.simd.vld(x_ub[vec * 512 + i * 128]), half_full)
        for i in T.unroll(2, explicit=True):
            h[i] = T.simd.vmax(h[2 * i], h[2 * i + 1], half_full)
        h[0] = T.simd.vmax(h[0], h[1], half_full)
        if valid // 128 % 4 > 0:
            for vec in T.serial(valid // 128 % 4):
                h[0] = T.simd.vmax(h[0], T.simd.vld(x_ub[(valid // 512 * 4 + vec) * 128]), half_full)
        if valid % 128 != 0:
            half_tail = T.simd.update_mask(valid % 128, 16)
            half_val = T.simd.vld(x_ub[valid // 128 * 128])
            h[0] = T.simd.vmax(h[0], T.simd.vsel(half_val, half_neg, half_tail), half_full)
        max_even = T.simd.vcvt(h[0], T.float32, part=0)
        max_odd = T.simd.vcvt(h[0], T.float32, part=1)
        return T.simd.vdupv(T.simd.vcmax(T.simd.vmax(max_even, max_odd, full), full), full)

    return block_maximum


def _float_block_maximum():
    @T.macro
    def block_maximum(x_ub, valid, full, neg):
        lm = T.simd.alloc_local((4,), T.float32)
        for i in T.unroll(4, explicit=True):
            lm[i] = neg
        if valid >= 256:
            for vec in T.serial(valid // 256):
                for i in T.unroll(4, explicit=True):
                    lm[i] = T.simd.vmax(lm[i], T.simd.vld(x_ub[(vec * 4 + i) * 64]), full)
        for i in T.unroll(2, explicit=True):
            lm[i] = T.simd.vmax(lm[2 * i], lm[2 * i + 1], full)
        lm[0] = T.simd.vmax(lm[0], lm[1], full)
        if valid // 64 % 4 > 0:
            for vec in T.serial(valid // 64 % 4):
                lm[0] = T.simd.vmax(lm[0], T.simd.vld(x_ub[(valid // 256 * 4 + vec) * 64]), full)
        if valid % 64 != 0:
            tail_val = T.simd.vld(x_ub[valid // 64 * 64])
            tail = T.simd.update_mask(valid % 64, 32)
            lm[0] = T.simd.vmax(lm[0], T.simd.vsel(tail_val, neg, tail), full)
        return T.simd.vdupv(T.simd.vcmax(lm[0], full), full)

    return block_maximum


def _make_block_maximum(dtype: str):
    if dtype == 'float32':
        return _float_block_maximum()
    return _half_block_maximum(dtype)


def _make_simd_scaled_exp(dtype: str, temp_mode: str, fast_mul: bool = False):
    if temp_mode == 'unit' and dtype in ('float16', 'bfloat16'):

        @T.macro
        def scaled_exp(val, m, m_scaled, scale_vec, aux_vec, full):
            return T.simd.vexpdif(val, m, full)

        return scaled_exp
    if temp_mode == 'unit':

        @T.macro
        def scaled_exp(val, m, m_scaled, scale_vec, aux_vec, full):
            return T.simd.vexp(T.simd.vsub(val, m, full), full)

        return scaled_exp
    if temp_mode == 'mul' and fast_mul:

        @T.macro
        def scaled_exp(val, m, m_scaled, scale_vec, aux_vec, full):
            return T.simd.vexpdif(T.simd.vmul(val, scale_vec, full), m_scaled, full)

        return scaled_exp
    if temp_mode == 'mul':

        @T.macro
        def scaled_exp(val, m, m_scaled, scale_vec, aux_vec, full):
            return T.simd.vexp(T.simd.vmul(T.simd.vsub(val, m, full), scale_vec, full), full)

        return scaled_exp
    if temp_mode == 'div_small':

        @T.macro
        def scaled_exp(val, m, m_scaled, scale_vec, aux_vec, full):
            shifted = T.simd.vmul(T.simd.vsub(val, m, full), aux_vec, full)
            return T.simd.vexp(T.simd.vdiv(shifted, scale_vec, full), full)

        return scaled_exp

    @T.macro
    def scaled_exp(val, m, m_scaled, scale_vec, aux_vec, full):
        half_diff = T.simd.vsub(T.simd.vmul(val, aux_vec, full), T.simd.vmul(m, aux_vec, full), full)
        return T.simd.vexp(T.simd.vdiv(half_diff, scale_vec, full), full)

    return scaled_exp


def _make_exp_helpers(narrow: bool, scaled_exp):
    if narrow:

        @T.macro
        def load_lane(x_ub, offset):
            return T.simd.vcvt(T.simd.vld(x_ub[offset], dist='UNPK_B16'), T.float32, part=0)

        @T.macro
        def accum_oct(x_ub, base, ls, m, m_scaled, scale_vec, aux_vec, full):
            for grp in T.unroll(4, explicit=True):
                packed = T.simd.vld(x_ub[base + grp * 128])
                v_even = T.simd.vcvt(packed, T.float32, part=0)
                v_odd = T.simd.vcvt(packed, T.float32, part=1)
                ls[2 * grp] = T.simd.vadd(ls[2 * grp], scaled_exp(v_even, m, m_scaled, scale_vec, aux_vec, full), full)
                ls[2 * grp + 1] = T.simd.vadd(
                    ls[2 * grp + 1], scaled_exp(v_odd, m, m_scaled, scale_vec, aux_vec, full), full
                )

        return load_lane, accum_oct

    @T.macro
    def load_lane(x_ub, offset):
        return T.simd.vld(x_ub[offset])

    @T.macro
    def accum_oct(x_ub, base, ls, m, m_scaled, scale_vec, aux_vec, full):
        for lane in T.unroll(8, explicit=True):
            val = T.simd.vld(x_ub[base + lane * 64])
            ls[lane] = T.simd.vadd(ls[lane], scaled_exp(val, m, m_scaled, scale_vec, aux_vec, full), full)

    return load_lane, accum_oct


def _make_block_exp_sum(dtype: str, temp_mode: str, fast_mul: bool = False):
    narrow = dtype != 'float32'
    scaled_exp = _make_simd_scaled_exp(dtype, temp_mode, fast_mul=fast_mul)
    load_lane, accum_oct = _make_exp_helpers(narrow, scaled_exp)

    @T.macro
    def block_exp_sum(x_ub, valid, m, m_scaled, scale_vec, aux_vec, full):
        zero = T.simd.vdup(0.0, T.float32, full)
        ls = T.simd.alloc_local((8,), T.float32)
        for i in T.unroll(8, explicit=True):
            ls[i] = zero
        if valid >= 512:
            for vec in T.serial(valid // 512):
                accum_oct(x_ub, vec * 512, ls, m, m_scaled, scale_vec, aux_vec, full)
        for i in T.unroll(4, explicit=True):
            ls[i] = T.simd.vadd(ls[2 * i], ls[2 * i + 1], full)
        for i in T.unroll(2, explicit=True):
            ls[i] = T.simd.vadd(ls[2 * i], ls[2 * i + 1], full)
        ls[0] = T.simd.vadd(ls[0], ls[1], full)
        if valid // 64 % 8 > 0:
            for vec in T.serial(valid // 64 % 8):
                v_rem = load_lane(x_ub, (valid // 512 * 8 + vec) * 64)
                ls[0] = T.simd.vadd(ls[0], scaled_exp(v_rem, m, m_scaled, scale_vec, aux_vec, full), full)
        if valid % 64 != 0:
            tail_val = load_lane(x_ub, valid // 64 * 64)
            tail_mask = T.simd.update_mask(valid % 64, 32)
            safe_tail = T.simd.vsel(tail_val, m, tail_mask)
            tail_exp = T.simd.vsel(scaled_exp(safe_tail, m, m_scaled, scale_vec, aux_vec, full), zero, tail_mask)
            ls[0] = T.simd.vadd(ls[0], tail_exp, full)
        return T.simd.vdupv(T.simd.vcadd(ls[0], full), full)

    return block_exp_sum


def _make_simd_target_diff(temp_mode: str):
    if temp_mode == 'unit':

        @T.macro
        def simd_target_diff(x_vec, m_vec, scale, scale_vec, aux_vec, full):
            return T.simd.vsub(x_vec, m_vec, full)

        return simd_target_diff
    if temp_mode == 'mul':

        @T.macro
        def simd_target_diff(x_vec, m_vec, scale, scale_vec, aux_vec, full):
            out = T.simd.alloc_var(T.float32)
            if scale <= T.float32(1.0):
                half = T.simd.vdup(0.5, T.float32, full)
                two = T.simd.vdup(2.0, T.float32, full)
                hd = T.simd.vsub(T.simd.vmul(x_vec, half, full), T.simd.vmul(m_vec, half, full), full)
                out = T.simd.vmul(T.simd.vmul(hd, scale_vec, full), two, full)
            else:
                out = T.simd.vmul(T.simd.vsub(x_vec, m_vec, full), scale_vec, full)
            return out

        return simd_target_diff
    if temp_mode == 'div_small':

        @T.macro
        def simd_target_diff(x_vec, m_vec, scale, scale_vec, aux_vec, full):
            shifted = T.simd.vmul(T.simd.vsub(x_vec, m_vec, full), aux_vec, full)
            return T.simd.vdiv(shifted, scale_vec, full)

        return simd_target_diff

    @T.macro
    def simd_target_diff(x_vec, m_vec, scale, scale_vec, aux_vec, full):
        hd = T.simd.vsub(T.simd.vmul(x_vec, aux_vec, full), T.simd.vmul(m_vec, aux_vec, full), full)
        return T.simd.vdiv(hd, scale_vec, full)

    return simd_target_diff


def _make_aux_vec(temp_mode: str):
    if temp_mode == 'div_small':

        @T.macro
        def make_aux(neg, full):
            return T.simd.vdup(T.float32(DIV_SMALL_SHIFT), T.float32, full)

        return make_aux
    if temp_mode == 'div_large':

        @T.macro
        def make_aux(neg, full):
            return T.simd.vdup(0.5, T.float32, full)

        return make_aux

    @T.macro
    def make_aux(neg, full):
        return neg

    return make_aux


def _make_gather_target(dtype: str, block: int):
    if dtype != 'float32':

        @T.macro
        def gather_target(x_ub, safe_off, full):
            g_full = T.simd.pset(16)
            g_idx = T.simd.vdupv(T.simd.vcvt(safe_off, T.uint16, full), g_full)
            return T.simd.vcvt(
                T.simd.vgather2(T.access_ptr(x_ub[0], 'r', extent=block), g_idx, g_full),
                T.float32,
                part=0,
            )

        return gather_target

    @T.macro
    def gather_target(x_ub, safe_off, full):
        return T.simd.vgather2(
            T.access_ptr(x_ub[0], 'r', extent=block),
            T.reinterpret(safe_off, 'uint32x64'),
            full,
        )

    return gather_target


def _make_label_helpers(block: int):
    @T.macro
    def match_in_block(low, high, part, valid, full):
        ps = T.cast(part, 'int64') * T.int64(block)
        ps_lo = T.cast(ps, 'int32')
        ps_hi = T.cast(ps >> 32, 'int32')
        last_hi = T.cast((ps + T.cast(valid, 'int64') - 1) >> 32, 'int32')
        off_i32 = T.simd.vsub(low, T.simd.vdup(ps_lo, T.int32, full), full)
        in_off = T.simd.pand(
            T.simd.vcmps(off_i32, 0, full, 'ge'),
            T.simd.vcmps(off_i32, T.cast(valid, 'int32'), full, 'lt'),
            full,
        )
        hi_lo = T.simd.vcmps(high, ps_hi, full, 'eq')
        hi_hi = T.simd.vcmps(high, last_hi, full, 'eq')
        hi_ok = T.simd.por(
            T.simd.pand(T.simd.vcmps(low, 0, full, 'ge'), hi_hi, full),
            T.simd.pand(T.simd.vcmps(low, 0, full, 'lt'), hi_lo, full),
            full,
        )
        in_block = T.simd.pand(in_off, hi_ok, full)
        safe_off = T.simd.vsel(off_i32, T.simd.vdup(0, T.int32, full), in_block)
        return in_block, safe_off

    @T.macro
    def ignored_mask(low, high, ignore, full):
        return T.simd.pand(
            T.simd.vcmps(low, T.cast(ignore, 'int32'), full, 'eq'),
            T.simd.vcmps(high, T.cast(ignore >> 32, 'int32'), full, 'eq'),
            full,
        )

    return match_in_block, ignored_mask


def _make_finalize_ppl():
    @T.macro
    def finalize_ppl(total_s, total_comp, total_c, n_f32, full):
        ratio = T.simd.vdiv(T.simd.vdup(n_f32, T.float32, full), total_c, full)
        hi = T.simd.vmul(total_s, ratio, full)
        lo = T.simd.vmul(total_comp, ratio, full)
        c64 = T.simd.vdup(T.float32(64.0), T.float32, full)
        exp64 = T.simd.vexp(c64, full)
        normal = T.simd.vexp(T.simd.vsub(hi, lo, full), full)
        shifted = T.simd.vmul(T.simd.vexp(T.simd.vsub(T.simd.vsub(hi, c64, full), lo, full), full), exp64, full)
        ppl = T.simd.vsel(shifted, normal, T.simd.vcmps(hi, T.float32(64.0), full, 'gt'))
        return T.simd.vsel(
            T.simd.vdup(T.float32(float('nan')), T.float32, full),
            ppl,
            T.simd.vcmps(total_c, T.float32(0.0), full, 'eq'),
        )

    return finalize_ppl


def _make_kahan_add_fin():
    @T.macro
    def kahan_add_fin(old_sum, old_comp, val, zero_v, full):
        corrected = T.simd.vsub(val, old_comp, full)
        updated = T.simd.vadd(old_sum, corrected, full)
        is_fin = T.simd.pand(
            T.simd.vcmps(updated, T.float32(_FLT_MAX), full, 'le'),
            T.simd.vcmps(updated, T.float32(-_FLT_MAX), full, 'ge'),
            full,
        )
        raw_comp = T.simd.vsub(T.simd.vsub(updated, old_sum, full), corrected, full)
        new_comp = T.simd.vsel(raw_comp, zero_v, is_fin)
        return updated, new_comp

    return kahan_add_fin


def _make_update_kahan_stat():
    kahan_add_fin = _make_kahan_add_fin()

    @T.macro
    def update_kahan_stat(lp, ignored, partial_stat, inv_n_scalar, zero_v, full):
        one_v = T.simd.vdup(1.0, T.float32, full)
        base_v = T.simd.vdup(T.float32(65536.0), T.float32, full)
        valid_f = T.simd.vsel(zero_v, one_v, ignored)
        old_lo = T.simd.vld(partial_stat[1], dist='BRC_B32')
        old_hi = T.simd.vld(partial_stat[3], dist='BRC_B32')
        new_lo = T.simd.vadd(old_lo, valid_f, full)
        carry = T.simd.vcmps(new_lo, T.float32(65536.0), full, 'ge')
        cnt_lo = T.simd.vsel(T.simd.vsub(new_lo, base_v, full), new_lo, carry)
        cnt_hi = T.simd.vadd(old_hi, T.simd.vsel(one_v, zero_v, carry), full)
        T.simd.vsts(partial_stat[1], cnt_lo, full, 'ONEPT_B32')
        T.simd.vsts(partial_stat[3], cnt_hi, full, 'ONEPT_B32')
        inv_n_v = T.simd.vdup(inv_n_scalar, T.float32, full)
        nll_scaled = T.simd.vsel(zero_v, T.simd.vmul(T.simd.vsub(zero_v, lp, full), inv_n_v, full), ignored)
        old_sum = T.simd.vld(partial_stat[0], dist='BRC_B32')
        comp = T.simd.vld(partial_stat[2], dist='BRC_B32')
        updated, new_comp = kahan_add_fin(old_sum, comp, nll_scaled, zero_v, full)
        T.simd.vsts(partial_stat[0], updated, full, 'ONEPT_B32')
        T.simd.vsts(partial_stat[2], new_comp, full, 'ONEPT_B32')

    return update_kahan_stat


def _make_eval_block_exp(dtype: str, temp_mode: str):
    block_exp_sum_std = _make_block_exp_sum(dtype, temp_mode, fast_mul=False)
    block_exp_sum_fast = (
        _make_block_exp_sum(dtype, temp_mode, fast_mul=True) if temp_mode == 'mul' else block_exp_sum_std
    )

    @T.macro
    def eval_block_exp(x_ub, valid, m, row_state, scale_vec, aux_vec, zero_v, full, use_fast_mul):
        b_sum = T.simd.alloc_var(T.float32)
        if temp_mode == 'mul' and use_fast_mul:
            m_scaled = T.simd.vmul(m, scale_vec, full)
            abs_m_scaled = T.simd.vmax(m_scaled, T.simd.vsub(zero_v, m_scaled, full), full)
            is_safe = T.simd.vcmps(abs_m_scaled, T.float32(48.0), full, 'lt')
            old_bad = T.simd.vld(row_state[3], dist='BRC_B32')
            new_bad = T.simd.vmax(old_bad, T.simd.vsel(zero_v, T.simd.vdup(1.0, T.float32, full), is_safe), full)
            T.simd.vsts(row_state[3], new_bad, full, 'ONEPT_B32')
            b_sum = block_exp_sum_fast(x_ub, valid, m, m_scaled, scale_vec, aux_vec, full)
        else:
            b_sum = block_exp_sum_std(x_ub, valid, m, m, scale_vec, aux_vec, full)
        return b_sum

    return eval_block_exp


def _make_merge_block_lazy(dtype: str, temp_mode: str):
    scaled_exp_std = _make_simd_scaled_exp(dtype, temp_mode, fast_mul=False)

    @T.macro
    def merge_block_lazy(row_state, b_max, b_sum, scale_vec, aux_vec, full):
        anchor_m = T.simd.vld(row_state[0], dist='BRC_B32')
        run_sum = T.simd.vld(row_state[1], dist='BRC_B32')
        run_comp = T.simd.vld(row_state[4], dist='BRC_B32')
        is_gt = T.simd.vcmp(b_max, anchor_m, full, 'gt')
        hi_m = T.simd.vsel(b_max, anchor_m, is_gt)
        lo_m = T.simd.vsel(anchor_m, b_max, is_gt)
        rescale = scaled_exp_std(lo_m, hi_m, hi_m, scale_vec, aux_vec, full)
        need_reanchor = T.simd.pand(is_gt, T.simd.vcmps(rescale, T.float32(0.25), full, 'lt'), full)
        lazy_grow = T.simd.pand(is_gt, T.simd.vcmps(rescale, T.float32(0.25), full, 'ge'), full)
        safe_r = T.simd.vsel(rescale, T.simd.vdup(1.0, T.float32, full), lazy_grow)
        term_stay = T.simd.vsel(T.simd.vdiv(b_sum, safe_r, full), T.simd.vmul(b_sum, rescale, full), lazy_grow)
        base_s = T.simd.vsel(T.simd.vmul(run_sum, rescale, full), run_sum, need_reanchor)
        base_c = T.simd.vsel(T.simd.vmul(run_comp, rescale, full), run_comp, need_reanchor)
        add_v = T.simd.vsel(b_sum, term_stay, need_reanchor)
        y_s = T.simd.vsub(add_v, base_c, full)
        s = T.simd.vadd(base_s, y_s, full)
        s_comp = T.simd.vsub(T.simd.vsub(s, base_s, full), y_s, full)
        m = T.simd.vsel(b_max, anchor_m, need_reanchor)
        return m, s, s_comp

    return merge_block_lazy


def _make_update_block_stats(dtype: str, temp_mode: str):
    block_maximum = _make_block_maximum(dtype)
    eval_block_exp = _make_eval_block_exp(dtype, temp_mode)
    merge_block_lazy = _make_merge_block_lazy(dtype, temp_mode)

    @T.macro
    def update_block_stats(x_ub, valid, part, row_state, scale_vec, aux_vec, neg, zero_v, full, use_fast_mul):
        b_max = block_maximum(x_ub, valid, full, neg)
        b_sum = eval_block_exp(x_ub, valid, b_max, row_state, scale_vec, aux_vec, zero_v, full, use_fast_mul)
        m = T.simd.alloc_var(T.float32)
        s = T.simd.alloc_var(T.float32)
        s_comp = T.simd.alloc_var(T.float32)
        if part == 0:
            m = b_max
            s = b_sum
            s_comp = zero_v
        else:
            m, s, s_comp = merge_block_lazy(row_state, b_max, b_sum, scale_vec, aux_vec, full)
        return m, s, s_comp

    return update_block_stats


def _make_finalize_or_store(block: int, temp_mode: str, return_perplexity: bool):
    simd_target_diff = _make_simd_target_diff(temp_mode)
    make_aux = _make_aux_vec(temp_mode)
    _, ignored_mask = _make_label_helpers(block)
    update_kahan_stat = _make_update_kahan_stat()

    @T.macro
    def finalize_or_store(part_pack, stat_pack, ub_pack, partial_stat, scalar_pack):
        _, part, np_v = part_pack
        m, s, s_comp, ans = stat_pack
        _, row_state, label_ub, out_val_ub = ub_pack
        ignore, scale, inv_n_scalar = scalar_pack
        full = T.simd.pset(32)
        neg = T.simd.vdup(-T.infinity('float32'), T.float32, full)
        zero_v = T.simd.vdup(0.0, T.float32, full)
        scale_vec = T.simd.vdup(scale, T.float32, full) if temp_mode != 'unit' else neg
        aux_vec = make_aux(neg, full)
        low = T.simd.vld(label_ub[0], dist='BRC_B32')
        high = T.simd.vld(label_ub[1], dist='BRC_B32')
        if part + 1 == np_v:
            ignored = ignored_mask(low, high, ignore, full)
            delta_y = simd_target_diff(ans, m, scale, scale_vec, aux_vec, full)
            final_s = T.simd.vsub(s, s_comp, full)
            raw_lp = T.simd.vsub(delta_y, T.simd.vln(final_s, full), full)
            lp = T.simd.vsel(zero_v, raw_lp, ignored)
            T.simd.vsts(out_val_ub[0], lp, full, 'ONEPT_B32')
            if return_perplexity:
                update_kahan_stat(lp, ignored, partial_stat, inv_n_scalar, zero_v, full)
        else:
            T.simd.vsts(row_state[0], m, full, 'ONEPT_B32')
            T.simd.vsts(row_state[1], s, full, 'ONEPT_B32')
            T.simd.vsts(row_state[2], ans, full, 'ONEPT_B32')
            T.simd.vsts(row_state[4], s_comp, full, 'ONEPT_B32')

    return finalize_or_store


def _make_process_row_block(dtype: str, block: int, temp_mode: str, return_perplexity: bool):
    update_block_stats = _make_update_block_stats(dtype, temp_mode)
    finalize_or_store = _make_finalize_or_store(block, temp_mode, return_perplexity)
    make_aux = _make_aux_vec(temp_mode)
    gather_target = _make_gather_target(dtype, block)
    match_in_block, _ = _make_label_helpers(block)

    @T.macro
    def process_row_block(ub_pack, part_pack, partial_stat, scalar_pack, use_fast_mul):
        x_ub, row_state, label_ub, _ = ub_pack
        valid, part, _ = part_pack
        _, scale, _ = scalar_pack
        with T.SimdVF():
            full = T.simd.pset(32)
            neg = T.simd.vdup(-T.infinity('float32'), T.float32, full)
            zero_v = T.simd.vdup(0.0, T.float32, full)
            scale_vec = T.simd.vdup(scale, T.float32, full) if temp_mode != 'unit' else neg
            aux_vec = make_aux(neg, full)
            m, s, s_comp = update_block_stats(
                x_ub, valid, part, row_state, scale_vec, aux_vec, neg, zero_v, full, use_fast_mul
            )
            low = T.simd.vld(label_ub[0], dist='BRC_B32')
            high = T.simd.vld(label_ub[1], dist='BRC_B32')
            in_block, safe_off = match_in_block(low, high, part, valid, full)
            gathered = gather_target(x_ub, safe_off, full)
            ans = T.simd.alloc_var(T.float32)
            if part == 0:
                ans = T.simd.vsel(gathered, zero_v, in_block)
            else:
                ans = T.simd.vsel(gathered, T.simd.vld(row_state[2], dist='BRC_B32'), in_block)
            finalize_or_store(part_pack, (m, s, s_comp, ans), ub_pack, partial_stat, scalar_pack)

    return process_row_block


def _make_finalize_single_core_ppl():
    finalize_ppl = _make_finalize_ppl()

    @T.macro
    def finalize_single_core_ppl(partial_stat, out_ppl_ub, n_f32):
        with T.SimdVF():
            full = T.simd.pset(32)
            base_v = T.simd.vdup(T.float32(65536.0), T.float32, full)
            s0 = T.simd.vld(partial_stat[0], dist='BRC_B32')
            c0_lo = T.simd.vld(partial_stat[1], dist='BRC_B32')
            k0 = T.simd.vld(partial_stat[2], dist='BRC_B32')
            c0_hi = T.simd.vld(partial_stat[3], dist='BRC_B32')
            total_c = T.simd.vadd(T.simd.vmul(c0_hi, base_v, full), c0_lo, full)
            ppl = finalize_ppl(s0, k0, total_c, n_f32, full)
            T.simd.vsts(out_ppl_ub[0], ppl, full, 'ONEPT_B32')

    return finalize_single_core_ppl


def _make_merge_multi_core_ppl(cores: int):
    finalize_ppl = _make_finalize_ppl()
    kahan_add_fin = _make_kahan_add_fin()

    @T.macro
    def merge_multi_core_ppl(merged_ub, out_ppl_ub, n_f32):
        with T.SimdVF():
            full = T.simd.pset(32)
            zero_v = T.simd.vdup(0.0, T.float32, full)
            one_v = T.simd.vdup(1.0, T.float32, full)
            base_v = T.simd.vdup(T.float32(65536.0), T.float32, full)
            s_acc = T.simd.alloc_var(T.float32)
            s_comp = T.simd.alloc_var(T.float32)
            c_lo_acc = T.simd.alloc_var(T.float32)
            c_hi_acc = T.simd.alloc_var(T.float32)
            s_acc = zero_v
            s_comp = zero_v
            c_lo_acc = zero_v
            c_hi_acc = zero_v
            for c_idx in T.serial(cores):
                si = T.simd.vld(merged_ub[c_idx * 8], dist='BRC_B32')
                ci_lo = T.simd.vld(merged_ub[c_idx * 8 + 1], dist='BRC_B32')
                ki = T.simd.vld(merged_ub[c_idx * 8 + 2], dist='BRC_B32')
                ci_hi = T.simd.vld(merged_ub[c_idx * 8 + 3], dist='BRC_B32')
                s_acc, s_comp = kahan_add_fin(s_acc, s_comp, si, zero_v, full)
                s_acc, s_comp = kahan_add_fin(s_acc, s_comp, T.simd.vsub(zero_v, ki, full), zero_v, full)
                new_lo = T.simd.vadd(c_lo_acc, ci_lo, full)
                carry = T.simd.vcmps(new_lo, T.float32(65536.0), full, 'ge')
                c_lo_acc = T.simd.vsel(T.simd.vsub(new_lo, base_v, full), new_lo, carry)
                c_hi_acc = T.simd.vadd(T.simd.vadd(c_hi_acc, ci_hi, full), T.simd.vsel(one_v, zero_v, carry), full)
            total_c = T.simd.vadd(T.simd.vmul(c_hi_acc, base_v, full), c_lo_acc, full)
            ppl = finalize_ppl(s_acc, s_comp, total_c, n_f32, full)
            T.simd.vsts(out_ppl_ub[0], ppl, full, 'ONEPT_B32')

    return merge_multi_core_ppl


def _make_reset_partial_stat():
    @T.macro
    def reset_partial_stat(partial_stat):
        with T.SimdVF():
            full_r = T.simd.pset(32)
            z_r = T.simd.vdup(0.0, T.float32, full_r)
            T.simd.vsts(partial_stat[0], z_r, full_r, 'ONEPT_B32')
            T.simd.vsts(partial_stat[1], z_r, full_r, 'ONEPT_B32')
            T.simd.vsts(partial_stat[2], z_r, full_r, 'ONEPT_B32')
            T.simd.vsts(partial_stat[3], z_r, full_r, 'ONEPT_B32')

    return reset_partial_stat


def _make_run_row_loop(n, v, block: int, cores: int, process_row_block):
    stages = _PIPELINE_STAGES

    @T.macro
    def run_row_loop(buffer_x, buffer_y, buffer_logprobs, ub_pack, partial_stat, scalar_pack, core, use_fast_mul):
        x_ub, _, label_ub, out_val_ub = ub_pack
        tw = T.alloc_var('int64', init=T.ceildiv(n, cores))
        np_v = T.alloc_var('int64', init=T.ceildiv(v, block))
        for wave in T.serial(tw):
            row = wave * cores + core
            if row < n:
                T.copy(buffer_y[slice(2 * row, 2 * row + 2)], label_ub[0:2])
                for part in T.Pipelined(np_v, num_stages=stages):
                    valid = T.min(T.int64(block), v - part * block)
                    T.copy(buffer_x[row, part * block], x_ub[:valid])
                    process_row_block(ub_pack, (valid, part, np_v), partial_stat, scalar_pack, use_fast_mul)
                T.copy(out_val_ub[0:1], buffer_logprobs[slice(row, row + 1)], l2_cache_ctrl=0)

    return run_row_loop


def _make_row_mul_fallback(temp_mode: str, return_perplexity: bool, reset_partial_stat, run_row_loop):
    if temp_mode != 'mul':

        @T.macro
        def maybe_fallback(buffer_x, buffer_y, buffer_logprobs, ub_pack, partial_stat, scalar_pack, core):
            pass

        return maybe_fallback

    @T.macro
    def maybe_fallback(buffer_x, buffer_y, buffer_logprobs, ub_pack, partial_stat, scalar_pack, core):
        _, row_state, _, _ = ub_pack
        if row_state[3] > T.float32(0.0):
            if return_perplexity:
                reset_partial_stat(partial_stat)
            run_row_loop(buffer_x, buffer_y, buffer_logprobs, ub_pack, partial_stat, scalar_pack, core, False)

    return maybe_fallback


def _make_row_body_core(n, v, dtype: str, block: int, cores: int, temp_mode: str, return_perplexity: bool):
    stages = _PIPELINE_STAGES
    process_row_block = _make_process_row_block(dtype, block, temp_mode, return_perplexity)
    reset_partial_stat = _make_reset_partial_stat()
    run_row_loop = _make_run_row_loop(n, v, block, cores, process_row_block)
    maybe_fallback = _make_row_mul_fallback(temp_mode, return_perplexity, reset_partial_stat, run_row_loop)

    @T.macro
    def row_body_core(buffer_x, buffer_y, buffer_logprobs, scalar_pack, core, partial_stat):
        x_ub = T.alloc_shared((block + 128,), dtype)
        row_state = T.alloc_shared((8,), 'float32')
        label_ub = T.alloc_shared((8,), 'int32')
        out_val_ub = T.alloc_shared((8,), 'float32')
        T.annotate_buffer_versions({x_ub: stages, row_state: 1, label_ub: stages, out_val_ub: stages})
        ub_pack = (x_ub, row_state, label_ub, out_val_ub)
        if temp_mode == 'mul':
            with T.SimdVF():
                full_i = T.simd.pset(32)
                T.simd.vsts(row_state[3], T.simd.vdup(0.0, T.float32, full_i), full_i, 'ONEPT_B32')
        if return_perplexity:
            reset_partial_stat(partial_stat)
        run_row_loop(buffer_x, buffer_y, buffer_logprobs, ub_pack, partial_stat, scalar_pack, core, True)
        maybe_fallback(buffer_x, buffer_y, buffer_logprobs, ub_pack, partial_stat, scalar_pack, core)

    return row_body_core


def _make_row_ppl_program(n, v, stride, dtype: str, cores: int, row_body_core):
    finalize_single_core_ppl = _make_finalize_single_core_ppl()
    merge_multi_core_ppl = _make_merge_multi_core_ppl(cores)

    @T.prim_func
    def row_logprob_ppl(
        buffer_x: T.StridedTensor((n, v), (stride, 1), dtype),
        buffer_y: T.Tensor((2 * n,), 'int32'),
        buffer_logprobs: T.Tensor((n,), 'float32'),
        buffer_partial: T.Tensor((cores * 8,), 'float32'),
        buffer_ppl: T.Tensor((1,), 'float32'),
        ignore: T.int64,
        scale: T.float32,
        inv_n: T.float32,
        n_f32: T.float32,
    ):
        with T.Kernel(cores) as core:
            partial_stat = T.alloc_shared((8,), 'float32')
            merged_ub = T.alloc_shared((cores * 8,), 'float32')
            out_ppl_ub = T.alloc_shared((8,), 'float32')
            T.annotate_buffer_versions({partial_stat: 1, merged_ub: 1, out_ppl_ub: 1})
            row_body_core(buffer_x, buffer_y, buffer_logprobs, (ignore, scale, inv_n), core, partial_stat)
            if cores == 1:
                finalize_single_core_ppl(partial_stat, out_ppl_ub, n_f32)
                T.copy(out_ppl_ub[0:1], buffer_ppl[0:1], l2_cache_ctrl=0)
            else:
                with T.PerCoreTask():
                    T.copy(partial_stat[:8], buffer_partial[slice(core * 8, core * 8 + 8)], l2_cache_ctrl=0)
                    T.ascend_sync_inter_arrive('PIPE_MTE3', 15)
                T.ascend_sync_inter_wait('PIPE_S', 15)
                if core == 0:
                    T.copy(buffer_partial[slice(0, cores * 8)], merged_ub[slice(0, cores * 8)])
                    merge_multi_core_ppl(merged_ub, out_ppl_ub, n_f32)
                    T.copy(out_ppl_ub[0:1], buffer_ppl[0:1], l2_cache_ctrl=0)

    return row_logprob_ppl


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS)
def get_logprob_row_kernel(
    dtype: str,
    block: int,
    cores: int,
    temp_mode: str,
    return_perplexity: bool,
):
    n = T.dynamic('n', dtype='int64')
    v = T.dynamic('v', dtype='int64')
    stride = T.dynamic('stride', dtype='int64')
    row_body_core = _make_row_body_core(n, v, dtype, block, cores, temp_mode, return_perplexity)
    if return_perplexity:
        return _make_row_ppl_program(n, v, stride, dtype, cores, row_body_core)

    @T.prim_func
    def row_logprob(
        buffer_x: T.StridedTensor((n, v), (stride, 1), dtype),
        buffer_y: T.Tensor((2 * n,), 'int32'),
        buffer_logprobs: T.Tensor((n,), 'float32'),
        ignore: T.int64,
        scale: T.float32,
    ):
        with T.Kernel(cores) as core:
            row_body_core(buffer_x, buffer_y, buffer_logprobs, (ignore, scale, T.float32(0.0)), core, None)

    return row_logprob


def _make_split_v_cursor_macros(cores: int, slots: int):
    inv_cores_lit = float(struct.unpack('>f', struct.pack('>f', 1.0 / cores))[0])

    @T.macro
    def init_cursor(rows, k, full):
        task0 = T.simd.vmul(rows, T.simd.vdup(k, T.int32, full), full)
        q0 = T.simd.vcvt(
            T.simd.vmul(
                T.simd.vcvt(task0, T.float32, full),
                T.simd.vdup(T.float32(inv_cores_lit), T.float32, full),
                full,
            ),
            T.int32,
            full,
            round='ROUND_Z',
        )
        rem0 = T.simd.vsub(task0, T.simd.vmul(q0, T.simd.vdup(cores, T.int32, full), full), full)
        q0 = T.simd.vsel(
            T.simd.vadd(q0, T.simd.vdup(1, T.int32, full), full), q0, T.simd.vcmps(rem0, cores, full, 'ge')
        )
        q0 = T.simd.vsel(T.simd.vsub(q0, T.simd.vdup(1, T.int32, full), full), q0, T.simd.vcmps(rem0, 0, full, 'lt'))
        owner0 = T.simd.vsub(task0, T.simd.vmul(q0, T.simd.vdup(cores, T.int32, full), full), full)
        index0 = T.simd.vadd(
            T.simd.vmul(owner0, T.simd.vdup(slots * 8, T.int32, full), full),
            T.simd.vmul(q0, T.simd.vdup(8, T.int32, full), full),
            full,
        )
        return owner0, index0

    @T.macro
    def step_cursor(owner, index, full):
        next_owner = T.simd.vadd(owner, T.simd.vdup(1, T.int32, full), full)
        wrap = T.simd.vcmps(next_owner, cores, full, 'ge')
        next_owner = T.simd.vsel(T.simd.vsub(next_owner, T.simd.vdup(cores, T.int32, full), full), next_owner, wrap)
        next_index = T.simd.vadd(index, T.simd.vdup(slots * 8, T.int32, full), full)
        next_index = T.simd.vsel(
            T.simd.vsub(next_index, T.simd.vdup(cores * slots * 8 - 8, T.int32, full), full),
            next_index,
            wrap,
        )
        return next_owner, next_index

    return init_cursor, step_cursor


def _make_gather_label_words(label_cap: int):
    @T.macro
    def gather_label_words(labels, label_idx, full):
        low = T.simd.vgather2(
            T.access_ptr(labels[0], 'r', extent=label_cap),
            T.reinterpret(label_idx, 'uint32x64'),
            full,
        )
        high = T.simd.vgather2(
            T.access_ptr(labels[0], 'r', extent=label_cap),
            T.reinterpret(T.simd.vadd(label_idx, T.simd.vdup(1, T.int32, full), full), 'uint32x64'),
            full,
        )
        return low, high

    return gather_label_words


def _make_reduce_group_max(cores: int, slots: int, step_cursor):
    @T.macro
    def reduce_group_max(merged, cursor0, k, neg, full):
        maximum = T.simd.alloc_var(T.float32)
        owner = T.simd.alloc_var(T.int32)
        index = T.simd.alloc_var(T.int32)
        maximum = neg
        owner, index = cursor0
        for _ in T.serial(k):
            chunk_max = T.simd.vgather2(
                T.access_ptr(merged[0, 0], 'r', extent=cores * slots * 8),
                T.reinterpret(index, 'uint32x64'),
                full,
            )
            maximum = T.simd.vmax(maximum, chunk_max, full)
            owner, index = step_cursor(owner, index, full)
        return maximum

    return reduce_group_max


def _make_reduce_group_sum(cores: int, slots: int, dtype: str, temp_mode: str, step_cursor):
    scaled_exp_std = _make_simd_scaled_exp(dtype, temp_mode, fast_mul=False)

    @T.macro
    def reduce_group_sum(merged, cursor0, k, maximum, scale_vec, aux_vec, zero_v, full):
        total = T.simd.alloc_var(T.float32)
        comp = T.simd.alloc_var(T.float32)
        answer = T.simd.alloc_var(T.float32)
        cur_owner = T.simd.alloc_var(T.int32)
        cur_index = T.simd.alloc_var(T.int32)
        total = zero_v
        comp = zero_v
        answer = zero_v
        cur_owner, cur_index = cursor0
        for _ in T.serial(k):
            c_max = T.simd.vgather2(
                T.access_ptr(merged[0, 0], 'r', extent=cores * slots * 8),
                T.reinterpret(cur_index, 'uint32x64'),
                full,
            )
            c_sum = T.simd.vgather2(
                T.access_ptr(merged[0, 0], 'r', extent=cores * slots * 8),
                T.reinterpret(T.simd.vadd(cur_index, T.simd.vdup(1, T.int32, full), full), 'uint32x64'),
                full,
            )
            c_ans = T.simd.vgather2(
                T.access_ptr(merged[0, 0], 'r', extent=cores * slots * 8),
                T.reinterpret(T.simd.vadd(cur_index, T.simd.vdup(2, T.int32, full), full), 'uint32x64'),
                full,
            )
            rescale = scaled_exp_std(c_max, maximum, maximum, scale_vec, aux_vec, full)
            term = T.simd.vmul(c_sum, rescale, full)
            y_t = T.simd.vsub(term, comp, full)
            updated = T.simd.vadd(total, y_t, full)
            comp = T.simd.vsub(T.simd.vsub(updated, total, full), y_t, full)
            total = updated
            answer = T.simd.vadd(answer, c_ans, full)
            cur_owner, cur_index = step_cursor(cur_owner, cur_index, full)
        return T.simd.vsub(total, comp, full), answer

    return reduce_group_sum


def _make_split_v_chunk_scan(dtype: str, block: int, temp_mode: str, label_cap: int):
    block_maximum = _make_block_maximum(dtype)
    block_exp_sum = _make_block_exp_sum(dtype, temp_mode, fast_mul=False)
    make_aux = _make_aux_vec(temp_mode)
    gather_target = _make_gather_target(dtype, block)
    match_in_block, _ = _make_label_helpers(block)
    gather_label_words = _make_gather_label_words(label_cap)

    @T.macro
    def chunk_scan_vf(x_ub, labels, stats, row, part, valid, wave, scale):
        with T.SimdVF():
            full = T.simd.pset(32)
            neg = T.simd.vdup(-T.infinity('float32'), T.float32, full)
            zero_v = T.simd.vdup(0.0, T.float32, full)
            scale_vec = T.simd.vdup(scale, T.float32, full) if temp_mode != 'unit' else neg
            aux_vec = make_aux(neg, full)
            b_max = block_maximum(x_ub, valid, full, neg)
            b_sum = block_exp_sum(x_ub, valid, b_max, b_max, scale_vec, aux_vec, full)
            low, high = gather_label_words(labels, T.simd.vdup(row * 2, T.int32, full), full)
            in_block, safe_off = match_in_block(low, high, part, valid, full)
            ans = T.simd.vsel(gather_target(x_ub, safe_off, full), zero_v, in_block)
            T.simd.vsts(stats[wave * 8], b_max, full, 'ONEPT_B32')
            T.simd.vsts(stats[wave * 8 + 1], b_sum, full, 'ONEPT_B32')
            T.simd.vsts(stats[wave * 8 + 2], ans, full, 'ONEPT_B32')

    return chunk_scan_vf


def _make_split_v_merge_group(n, k, dtype: str, block: int, cores: int, slots: int, temp_mode: str, label_cap: int):
    init_cursor, step_cursor = _make_split_v_cursor_macros(cores, slots)
    gather_label_words = _make_gather_label_words(label_cap)
    reduce_group_max = _make_reduce_group_max(cores, slots, step_cursor)
    reduce_group_sum = _make_reduce_group_sum(cores, slots, dtype, temp_mode, step_cursor)
    simd_target_diff = _make_simd_target_diff(temp_mode)
    _, ignored_mask = _make_label_helpers(block)

    @T.macro
    def merge_group_output(merged, labels, output, group, ignore, scale, scale_vec, aux_vec, neg, zero_v):
        full = T.simd.pset(32)
        active = T.simd.update_mask(T.min(T.int32(64), n - group * 64), 32)
        rows = T.simd.vadd(T.simd.vci(0, 'int32'), T.simd.vdup(group * 64, T.int32, full), full)
        rows = T.simd.vsel(rows, T.simd.vdup(0, T.int32, full), active)
        cursor0 = init_cursor(rows, k, full)
        maximum = reduce_group_max(merged, cursor0, k, neg, full)
        total, answer = reduce_group_sum(merged, cursor0, k, maximum, scale_vec, aux_vec, zero_v, full)
        delta_y = simd_target_diff(answer, maximum, scale, scale_vec, aux_vec, full)
        raw_lp = T.simd.vsub(delta_y, T.simd.vln(total, full), full)
        low, high = gather_label_words(labels, T.simd.vmul(rows, T.simd.vdup(2, T.int32, full), full), full)
        ignored = ignored_mask(low, high, ignore, full)
        lp = T.simd.vsel(zero_v, raw_lp, ignored)
        T.simd.vsts(output[group * 64], lp, active)

    return merge_group_output


def _make_split_v_kahan_ppl(n, block: int):
    _, ignored_mask = _make_label_helpers(block)
    kahan_add_fin = _make_kahan_add_fin()
    finalize_ppl = _make_finalize_ppl()

    @T.macro
    def split_v_kahan_ppl(labels, output, out_ppl_ub, ignore, inv_n, n_f32):
        with T.SimdVF():
            full = T.simd.pset(32)
            zero_v = T.simd.vdup(0.0, T.float32, full)
            one_v = T.simd.vdup(1.0, T.float32, full)
            inv_n_v = T.simd.vdup(inv_n, T.float32, full)
            s_acc = T.simd.alloc_var(T.float32)
            s_comp = T.simd.alloc_var(T.float32)
            c_acc = T.simd.alloc_var(T.float32)
            s_acc = zero_v
            s_comp = zero_v
            c_acc = zero_v
            for r_idx in T.serial(n):
                low_r = T.simd.vld(labels[r_idx * 2], dist='BRC_B32')
                high_r = T.simd.vld(labels[r_idx * 2 + 1], dist='BRC_B32')
                ign_r = ignored_mask(low_r, high_r, ignore, full)
                lp_r = T.simd.vld(output[r_idx], dist='BRC_B32')
                c_acc = T.simd.vadd(c_acc, T.simd.vsel(zero_v, one_v, ign_r), full)
                nll_s = T.simd.vsel(zero_v, T.simd.vmul(T.simd.vsub(zero_v, lp_r, full), inv_n_v, full), ign_r)
                s_acc, s_comp = kahan_add_fin(s_acc, s_comp, nll_s, zero_v, full)
            ppl = finalize_ppl(s_acc, s_comp, c_acc, n_f32, full)
            T.simd.vsts(out_ppl_ub[0], ppl, full, 'ONEPT_B32')

    return split_v_kahan_ppl


def _make_split_v_core0_merge(
    n, k, dtype: str, block: int, cores: int, slots: int, temp_mode: str, return_perplexity: bool, label_cap: int
):
    make_aux = _make_aux_vec(temp_mode)
    merge_group_output = _make_split_v_merge_group(n, k, dtype, block, cores, slots, temp_mode, label_cap)
    split_v_kahan_ppl = _make_split_v_kahan_ppl(n, block)

    @T.macro
    def core0_merge_vf(merged, labels, output, out_ppl_ub, ignore, scale, inv_n, n_f32):
        with T.SimdVF():
            full = T.simd.pset(32)
            neg = T.simd.vdup(-T.infinity('float32'), T.float32, full)
            zero_v = T.simd.vdup(0.0, T.float32, full)
            scale_vec = T.simd.vdup(scale, T.float32, full) if temp_mode != 'unit' else neg
            aux_vec = make_aux(neg, full)
            for group in T.serial(T.ceildiv(n, 64)):
                merge_group_output(merged, labels, output, group, ignore, scale, scale_vec, aux_vec, neg, zero_v)
        if return_perplexity:
            split_v_kahan_ppl(labels, output, out_ppl_ub, ignore, inv_n, n_f32)

    return core0_merge_vf


def _make_split_v_body(
    n, v, k, dtype: str, block: int, cores: int, slots: int, temp_mode: str, return_perplexity: bool
):
    stages = _PIPELINE_STAGES
    label_cap = SPLIT_V_MAX_ROWS * 2 + 64
    out_cap = SPLIT_V_MAX_ROWS
    chunk_scan_vf = _make_split_v_chunk_scan(dtype, block, temp_mode, label_cap)
    core0_merge_vf = _make_split_v_core0_merge(
        n, k, dtype, block, cores, slots, temp_mode, return_perplexity, label_cap
    )

    @T.macro
    def split_v_body(buffer_x, buffer_y, buffer_ws, buffer_logprobs, buffer_ppl, scalar_pack, core):
        ignore, scale, inv_n, n_f32 = scalar_pack
        x_ub = T.alloc_shared((block + 128,), dtype)
        stats = T.alloc_shared((slots * 8,), 'float32')
        labels = T.alloc_shared((label_cap,), 'int32')
        merged = T.alloc_shared((cores, slots * 8), 'float32')
        output = T.alloc_shared((out_cap,), 'float32')
        out_ppl_ub = T.alloc_shared((8,), 'float32')
        T.annotate_buffer_versions({x_ub: stages, stats: 1, labels: 1, merged: 1, output: 1, out_ppl_ub: 1})
        T.copy(buffer_y[slice(0, 2 * n)], labels[slice(0, 2 * n)])
        for wave in T.Pipelined(T.ceildiv(n * k, cores), num_stages=stages):
            task = wave * cores + core
            if task < n * k:
                row = T.alloc_var('int32', init=task // k)
                part = T.alloc_var('int32', init=task % k)
                valid = T.alloc_var('int32', init=T.min(T.int32(block), v - part * block))
                T.copy(buffer_x[row, part * block], x_ub[:valid])
                chunk_scan_vf(x_ub, labels, stats, row, part, valid, wave, scale)
        with T.PerCoreTask():
            T.copy(stats[slice(0, slots * 8)], buffer_ws[core, slice(0, slots * 8)], l2_cache_ctrl=0)
            T.ascend_sync_inter_arrive('PIPE_MTE3', 15)
        T.ascend_sync_inter_wait('PIPE_S', 15)
        if core == 0:
            T.copy(buffer_ws[:cores, slice(0, slots * 8)], merged)
            core0_merge_vf(merged, labels, output, out_ppl_ub, ignore, scale, inv_n, n_f32)
            T.copy(output[:n], buffer_logprobs[:n], l2_cache_ctrl=0)
            if return_perplexity:
                T.copy(out_ppl_ub[0:1], buffer_ppl[0:1], l2_cache_ctrl=0)

    return split_v_body


def _make_split_v_ppl_program(n, v, stride, dtype: str, cores: int, slots: int, split_v_body):
    @T.prim_func
    def split_v_logprob_ppl(
        buffer_x: T.StridedTensor((n, v), (stride, 1), dtype),
        buffer_y: T.Tensor((2 * n,), 'int32'),
        buffer_ws: T.Tensor((cores, slots * 8), 'float32'),
        buffer_logprobs: T.Tensor((n,), 'float32'),
        buffer_ppl: T.Tensor((1,), 'float32'),
        ignore: T.int64,
        scale: T.float32,
        inv_n: T.float32,
        n_f32: T.float32,
    ):
        with T.Kernel(cores) as core:
            split_v_body(
                buffer_x, buffer_y, buffer_ws, buffer_logprobs, buffer_ppl, (ignore, scale, inv_n, n_f32), core
            )

    return split_v_logprob_ppl


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS)
def get_logprob_split_v_kernel(
    dtype: str,
    block: int,
    cores: int,
    slots: int,
    temp_mode: str,
    return_perplexity: bool,
):
    n = T.dynamic('n', dtype='int32')
    v = T.dynamic('v', dtype='int32')
    k = T.ceildiv(v, block)
    stride = T.dynamic('stride', dtype='int64')
    split_v_body = _make_split_v_body(n, v, k, dtype, block, cores, slots, temp_mode, return_perplexity)
    if return_perplexity:
        return _make_split_v_ppl_program(n, v, stride, dtype, cores, slots, split_v_body)

    @T.prim_func
    def split_v_logprob(
        buffer_x: T.StridedTensor((n, v), (stride, 1), dtype),
        buffer_y: T.Tensor((2 * n,), 'int32'),
        buffer_ws: T.Tensor((cores, slots * 8), 'float32'),
        buffer_logprobs: T.Tensor((n,), 'float32'),
        ignore: T.int64,
        scale: T.float32,
    ):
        with T.Kernel(cores) as core:
            split_v_body(
                buffer_x,
                buffer_y,
                buffer_ws,
                buffer_logprobs,
                None,
                (ignore, scale, T.float32(0.0), T.float32(0.0)),
                core,
            )

    return split_v_logprob
