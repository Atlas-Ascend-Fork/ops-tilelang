# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Ascend TileLang kernel for fused DiT residual + LayerNorm + adaLN scale/shift."""

from typing import Any, NamedTuple

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

_BLOCK_M = 2
_NUM_STAGES = 2
_VEC = 64

OUTPUT_BF16 = 0
OUTPUT_NVFP4 = 1
OUTPUT_MXFP8 = 2


class _DitBuffers(NamedTuple):
    x_ub: object
    res_ub: object
    scale_ub: object
    shift_ub: object
    ro_ub: object
    out_ub: object
    y_ub: object
    bias_ub: object
    stats_ub: object
    amax_ub: object
    sf_ub: object
    sf_inv_ub: object
    sf_ub_i32: object
    global_scale_ub: object
    input_scale_ub: object
    sf_zero_ub: object


def _alloc_dit_buffers(block_m, d, out_dtype, alloc_sf_slots, sf_ktiles):
    def bf16_row():
        return T.alloc_shared((block_m, d), 'bfloat16')

    sf_ub = T.alloc_shared((block_m, alloc_sf_slots), 'uint8')
    return _DitBuffers(
        x_ub=bf16_row(),
        res_ub=bf16_row(),
        scale_ub=bf16_row(),
        shift_ub=bf16_row(),
        ro_ub=bf16_row(),
        out_ub=bf16_row(),
        y_ub=T.alloc_shared((block_m, d), out_dtype),
        bias_ub=T.alloc_shared((2, d), 'float32'),
        stats_ub=T.alloc_shared((block_m, 2), 'float32'),
        amax_ub=T.alloc_shared((block_m, alloc_sf_slots), 'float32'),
        sf_ub=sf_ub,
        sf_inv_ub=T.alloc_shared((block_m, alloc_sf_slots), 'float32'),
        sf_ub_i32=T.Tensor((block_m, alloc_sf_slots // 4), 'int32', sf_ub.data),
        global_scale_ub=T.alloc_shared((64,), 'float32'),
        input_scale_ub=T.alloc_shared((64,), 'float32'),
        sf_zero_ub=T.alloc_shared((sf_ktiles,), 'int32'),
    )


@tilelang.jit(
    out_idx=None,
    pass_configs={
        tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def get_fused_dit_residual_layernorm_scale_shift_kernel(
    d: int,
    has_residual: bool,
    has_input_scale: bool,
    output_format: int,
    scale_stride_s: int,
    shift_stride_s: int,
    num_cores: int,
    has_scale_bias: bool,
    has_shift_bias: bool,
) -> Any:
    if d % 64 != 0:
        raise ValueError(f'hidden dimension must be a multiple of 64, got {d}')
    block_m, num_stages = _BLOCK_M, _NUM_STAGES
    batch = T.dynamic('batch')
    seqlen = T.dynamic('seqlen')
    m_tiles = T.dynamic('m_tiles')
    scale_stride_b = T.dynamic('scale_stride_b')
    shift_stride_b = T.dynamic('shift_stride_b')

    num_vecs = d // _VEC
    inv_d, inv_6, inv_448 = d**-1, 6**-1, 448**-1
    is_quant = output_format != OUTPUT_BF16
    is_fp4 = output_format == OUTPUT_NVFP4
    if is_fp4:
        num_groups = d // 16
    elif is_quant:
        num_groups = d // 32
    else:
        num_groups = 0
    num_sf_slots = ((num_groups + 63) // 64) * 64 if is_quant else 0
    alloc_sf_slots = num_sf_slots if is_quant else 4
    sf_ktiles = (num_groups + 3) // 4 if is_quant else 1

    out_dtype = 'bfloat16' if not is_quant else (T.float4_e2m1fn if is_fp4 else T.float8_e4m3fn)

    @T.macro
    def load_tile(x, residual, scale, shift, x_ub, res_ub, scale_ub, shift_ub, row_base):
        b_id = row_base // seqlen
        s_id0 = row_base % seqlen
        if s_id0 + block_m <= seqlen:
            s_end = s_id0 + block_m
            T.copy(x[b_id, s_id0:s_end, :d], x_ub[:block_m, :d])
            if has_residual:
                T.copy(residual[b_id, s_id0:s_end, :d], res_ub[:block_m, :d])
            T.copy(scale[b_id, s_id0:s_end, :d], scale_ub[:block_m, :d])
            T.copy(shift[b_id, s_id0:s_end, :d], shift_ub[:block_m, :d])
        else:
            valid_rows = T.min(block_m, batch * seqlen - row_base)
            for r in T.serial(valid_rows):
                row = row_base + r
                b_i = row // seqlen
                s_i = row % seqlen
                T.copy(x[b_i, s_i, :d], x_ub[r, :d])
                if has_residual:
                    T.copy(residual[b_i, s_i, :d], res_ub[r, :d])
                T.copy(scale[b_i, s_i, :d], scale_ub[r, :d])
                T.copy(shift[b_i, s_i, :d], shift_ub[r, :d])

    @T.macro
    def store_tile(ro_ub, out_ub, y_ub, sf_ub_i32, residual_out, norm_out, sf_out, row_base):
        b_id = row_base // seqlen
        s_id0 = row_base % seqlen
        if s_id0 + block_m <= seqlen:
            s_end = s_id0 + block_m
            T.copy(ro_ub[:block_m, :d], residual_out[b_id, s_id0:s_end, :d])
            if is_quant:
                T.copy(y_ub[:block_m, :d], norm_out[b_id, s_id0:s_end, :d])
                for r in T.serial(block_m):
                    s_id = s_id0 + r
                    m_tile = s_id // 128
                    outer_m = s_id % 32
                    inner_m = (s_id % 128) // 32
                    T.copy(sf_ub_i32[r, :sf_ktiles], sf_out[b_id, m_tile, :, outer_m, inner_m])
            else:
                T.copy(out_ub[:block_m, :d], norm_out[b_id, s_id0:s_end, :d])
        else:
            valid_rows = T.min(block_m, batch * seqlen - row_base)
            for r in T.serial(valid_rows):
                row = row_base + r
                b_i = row // seqlen
                s_i = row % seqlen
                T.copy(ro_ub[r, :d], residual_out[b_i, s_i, :d])
                if is_quant:
                    T.copy(y_ub[r, :d], norm_out[b_i, s_i, :d])
                else:
                    T.copy(out_ub[r, :d], norm_out[b_i, s_i, :d])
            if is_quant:
                for r in T.serial(valid_rows):
                    row = row_base + r
                    b_i = row // seqlen
                    s_i = row % seqlen
                    m_tile = s_i // 128
                    outer_m = s_i % 32
                    inner_m = (s_i % 128) // 32
                    T.copy(sf_ub_i32[r, :sf_ktiles], sf_out[b_i, m_tile, :, outer_m, inner_m])

    @T.macro
    def pass1_scale_add_sum(x_ub, res_ub, ro_ub, stats_ub, input_scale_ub, valid_rows):
        S.mem_bar('VLD_VST')
        vec_full = S.pset(32, 'PAT_ALL')
        zero = S.vdup(0.0, T.float32, vec_full)
        if has_input_scale:
            iscale_vec = S.vdup(input_scale_ub[0], T.float32, vec_full)
        for r in T.serial(valid_rows):
            acc = S.alloc_var(T.float32)
            acc = zero
            for vec in T.serial(num_vecs):
                off = vec * _VEC
                v = S.vcvt(S.vld(x_ub[r, off], dist='UNPK_B16'), T.float32, part=0)
                if has_input_scale:
                    v = S.vmul(v, iscale_vec, vec_full)
                if has_residual:
                    rv = S.vcvt(S.vld(res_ub[r, off], dist='UNPK_B16'), T.float32, part=0)
                    v = S.vadd(v, rv, vec_full)
                S.vsts(ro_ub[r, off], S.vcvt(v, T.bfloat16), dist='PK_B32')
                acc = S.vadd(acc, v, vec_full)
            S.vsts(stats_ub[r, 0], S.vdupv(S.vcadd(acc), vec_full), dist='ONEPT_B32')

    @T.macro
    def pass2_variance(x_ub, res_ub, stats_ub, input_scale_ub, valid_rows):
        S.mem_bar('VST_VLD')
        vec_full = S.pset(32, 'PAT_ALL')
        zero = S.vdup(0.0, T.float32, vec_full)
        if has_input_scale:
            iscale_vec = S.vdup(input_scale_ub[0], T.float32, vec_full)
        for r in T.serial(valid_rows):
            mean = S.vmuls(S.vld(stats_ub[r, 0], dist='BRC_B32'), inv_d)
            acc_sq = S.alloc_var(T.float32)
            acc_sq = zero
            for vec in T.serial(num_vecs):
                off = vec * _VEC
                v = S.vcvt(S.vld(x_ub[r, off], dist='UNPK_B16'), T.float32, part=0)
                if has_input_scale:
                    v = S.vmul(v, iscale_vec, vec_full)
                if has_residual:
                    rv = S.vcvt(S.vld(res_ub[r, off], dist='UNPK_B16'), T.float32, part=0)
                    v = S.vadd(v, rv, vec_full)
                dv = S.vsub(v, mean, vec_full)
                acc_sq = S.vadd(acc_sq, S.vmul(dv, dv, vec_full), vec_full)
            S.vsts(stats_ub[r, 1], S.vdupv(S.vcadd(acc_sq), vec_full), dist='ONEPT_B32')

    @T.macro
    def pass3_normalize(x_ub, res_ub, out_ub, scale_ub, shift_ub, bias_ub, stats_ub, input_scale_ub, valid_rows, eps):
        S.mem_bar('VST_VLD')
        vec_full = S.pset(32, 'PAT_ALL')
        if has_input_scale:
            iscale_vec = S.vdup(input_scale_ub[0], T.float32, vec_full)
        for r in T.serial(valid_rows):
            mean = S.vmuls(S.vld(stats_ub[r, 0], dist='BRC_B32'), inv_d)
            total_sq = S.vld(stats_ub[r, 1], dist='BRC_B32')
            rstd = S.vdiv(
                S.vdup(1.0, T.float32, vec_full),
                S.vsqrt(S.vadds(S.vmuls(total_sq, inv_d, vec_full), eps)),
            )
            for vec in T.serial(num_vecs):
                off = vec * _VEC
                v = S.vcvt(S.vld(x_ub[r, off], dist='UNPK_B16'), T.float32, part=0)
                if has_input_scale:
                    v = S.vmul(v, iscale_vec, vec_full)
                if has_residual:
                    rv = S.vcvt(S.vld(res_ub[r, off], dist='UNPK_B16'), T.float32, part=0)
                    v = S.vadd(v, rv, vec_full)
                dv = S.vsub(v, mean, vec_full)
                n = S.vmul(dv, rstd, vec_full)
                sc = S.vcvt(S.vld(scale_ub[r, off], dist='UNPK_B16'), T.float32, part=0)
                if has_scale_bias:
                    sc = S.vadd(sc, S.vld(bias_ub[0, off]), vec_full)
                sc = S.vadds(sc, 1.0, vec_full)
                sh = S.vcvt(S.vld(shift_ub[r, off], dist='UNPK_B16'), T.float32, part=0)
                if has_shift_bias:
                    sh = S.vadd(sh, S.vld(bias_ub[1, off]), vec_full)
                out = S.vadd(S.vmul(n, sc, vec_full), sh, vec_full)
                S.vsts(out_ub[r, off], S.vcvt(out, T.bfloat16), dist='PK_B32')

    @T.macro
    def quant_amax_vf(out_ub, amax_ub, valid_rows):
        S.mem_bar('VST_VLD')
        vec_full = S.pset(32, 'PAT_ALL')
        zero = S.vdup(0.0, T.float32, vec_full)
        for r in T.serial(valid_rows):
            for s in T.serial(num_sf_slots // 64):
                S.vsts(amax_ub[r, s * 64], zero)
            for vec in T.serial(num_vecs):
                vals = S.vabs(S.vcvt(S.vld(out_ub[r, vec * _VEC], dist='UNPK_B16'), T.float32, part=0))
                idx = S.vci(0, T.int32)
                if is_fp4:
                    m0 = S.vcmps(idx, 15, op='le')
                    m1 = S.pand(S.vcmps(idx, 16, op='ge'), S.vcmps(idx, 31, op='le'), vec_full)
                    m2 = S.pand(S.vcmps(idx, 32, op='ge'), S.vcmps(idx, 47, op='le'), vec_full)
                    m3 = S.vcmps(idx, 48, op='ge')
                    S.vsts(amax_ub[r, vec * 4], S.vcmax(vals, m0), dist='ONEPT_B32')
                    S.vsts(amax_ub[r, vec * 4 + 1], S.vcmax(vals, m1), dist='ONEPT_B32')
                    S.vsts(amax_ub[r, vec * 4 + 2], S.vcmax(vals, m2), dist='ONEPT_B32')
                    S.vsts(amax_ub[r, vec * 4 + 3], S.vcmax(vals, m3), dist='ONEPT_B32')
                else:
                    low_mask = S.pset(32, 'PAT_VL32')
                    high_mask = S.vcmps(idx, 31, op='gt')
                    S.vsts(amax_ub[r, vec * 2], S.vcmax(vals, low_mask), dist='ONEPT_B32')
                    S.vsts(amax_ub[r, vec * 2 + 1], S.vcmax(vals, high_mask), dist='ONEPT_B32')

    @T.macro
    def quant_scale_factors_vf(amax_ub, sf_ub, sf_inv_ub, global_scale_ub, valid_rows):
        S.mem_bar('VST_VLD')
        vec_full = S.pset(32, 'PAT_ALL')
        zero = S.vdup(0.0, T.float32, vec_full)
        for r in T.serial(valid_rows):
            if is_fp4:
                gs_vec = S.vdup(global_scale_ub[0], T.float32, vec_full)
                for b in T.serial(num_sf_slots // 64):
                    off = b * 64
                    amax = S.vld(amax_ub[r, off])
                    sf = S.vmuls(S.vmul(amax, gs_vec, vec_full), inv_6, vec_full)
                    e4 = S.vcvt(sf, T.float8_e4m3fn)
                    S.vsts(sf_ub[r, off], e4, dist='PK4_B32')
                    sf_r = S.vcvt(e4, T.float32, part=0)
                    inv = S.vdiv(gs_vec, sf_r, vec_full)
                    nz = S.vcmps(sf_r, 0.0, op='gt')
                    inv = S.vsel(inv, zero, nz)
                    S.vsts(sf_inv_ub[r, off], inv)
            else:
                for b in T.serial(num_sf_slots // 64):
                    off = b * 64
                    amax = S.vld(amax_ub[r, off])
                    bits = T.reinterpret(S.vmul(amax, S.vdup(inv_448, T.float32)), 'uint32x64')
                    exponent = S.vadds(S.vshrs(S.vsub(bits, S.vdup(1, T.uint32)), 23), 1)
                    zero_bits = S.vcmps(bits, 0, op='eq')
                    exponent = S.vsel(S.vdup(0, T.uint32), exponent, zero_bits)
                    exponent = S.vmins(exponent, 254)
                    scale_inv = T.reinterpret(S.vshls(S.vsub(S.vdup(254, T.uint32), exponent), 23), 'float32x64')
                    S.vsts(sf_ub[r, off], exponent, dist='PK4_B32')
                    S.vsts(sf_inv_ub[r, off], scale_inv)

    @T.macro
    def pack_fp4_pair(out_ub, y_ub, sf_inv_ub, scaled, r, pair, vec_full):
        for half in T.unroll(2, explicit=True):
            vec = pair * 2 + half
            idx = S.vci(0, T.int32)
            ge16 = S.vcmps(idx, 16, op='ge')
            ge32 = S.vcmps(idx, 32, op='ge')
            ge48 = S.vcmps(idx, 48, op='ge')
            inv0 = S.vld(sf_inv_ub[r, vec * 4], dist='BRC_B32')
            inv1 = S.vld(sf_inv_ub[r, vec * 4 + 1], dist='BRC_B32')
            inv2 = S.vld(sf_inv_ub[r, vec * 4 + 2], dist='BRC_B32')
            inv3 = S.vld(sf_inv_ub[r, vec * 4 + 3], dist='BRC_B32')
            inverse = S.vsel(inv1, inv0, ge16)
            inverse = S.vsel(inv2, inverse, ge32)
            inverse = S.vsel(inv3, inverse, ge48)
            vals = S.vcvt(S.vld(out_ub[r, vec * _VEC], dist='UNPK_B16'), T.float32, part=0)
            scaled[half] = S.vmul(vals, inverse, vec_full)
        low, high = S.vdintlv(
            T.reinterpret(scaled[0], 'uint16x128'),
            T.reinterpret(scaled[1], 'uint16x128'),
        )
        scaled_bf16 = T.reinterpret(S.vor(high, S.vmins(low, 1)), 'bfloat16x128')
        S.vsts(y_ub[r, pair * 128], S.vcvt(scaled_bf16, T.float4_e2m1fn), dist='PK4_B32')

    @T.macro
    def quant_pack_vf(out_ub, y_ub, sf_inv_ub, valid_rows):
        S.mem_bar('VST_VLD')
        vec_full = S.pset(32, 'PAT_ALL')
        if is_fp4:
            scaled = S.alloc_local((2,), T.float32)
        for r in T.serial(valid_rows):
            if is_fp4:
                for pair in T.serial(num_vecs // 2):
                    pack_fp4_pair(out_ub, y_ub, sf_inv_ub, scaled, r, pair, vec_full)
            else:
                for vec in T.serial(num_vecs):
                    low_mask = S.pset(32, 'PAT_VL32')
                    inv0 = S.vld(sf_inv_ub[r, vec * 2], dist='BRC_B32')
                    inv1 = S.vld(sf_inv_ub[r, vec * 2 + 1], dist='BRC_B32')
                    inverse = S.vsel(inv0, inv1, low_mask)
                    vals = S.vcvt(S.vld(out_ub[r, vec * _VEC], dist='UNPK_B16'), T.float32, part=0)
                    S.vsts(
                        y_ub[r, vec * _VEC],
                        S.vcvt(S.vmul(vals, inverse, vec_full), T.float8_e4m3fn),
                        dist='PK4_B32',
                    )

    @T.macro
    def quantize_tile(out_ub, y_ub, amax_ub, sf_ub, sf_inv_ub, global_scale_ub, valid_rows):
        if is_quant:
            with T.SimdVF():
                quant_amax_vf(out_ub, amax_ub, valid_rows)
            with T.SimdVF():
                quant_scale_factors_vf(amax_ub, sf_ub, sf_inv_ub, global_scale_ub, valid_rows)
            with T.SimdVF():
                quant_pack_vf(out_ub, y_ub, sf_inv_ub, valid_rows)

    @T.macro
    def load_bias_and_scales(scale_bias, shift_bias, global_scaling_factor, input_global_scaling_factor, buf):
        if has_scale_bias:
            T.copy(scale_bias[:d], buf.bias_ub[0, :d])
        if has_shift_bias:
            T.copy(shift_bias[:d], buf.bias_ub[1, :d])
        if is_fp4:
            T.copy(global_scaling_factor[:1], buf.global_scale_ub[0:1])
        if has_input_scale:
            T.copy(input_global_scaling_factor[:1], buf.input_scale_ub[0:1])

    @T.macro
    def zero_sf_padding(sf_out, sf_zero_ub, core_id):
        T.clear(sf_zero_ub)
        pad_rows = m_tiles * 128 - seqlen
        for pad_idx in T.Persistent([batch * pad_rows], num_cores, core_id, group_size=1, num_stages=1):
            pad_batch = pad_idx // pad_rows
            pad_row = seqlen + pad_idx % pad_rows
            pad_outer = pad_row % 32
            pad_inner = (pad_row % 128) // 32
            T.copy(sf_zero_ub[:sf_ktiles], sf_out[pad_batch, m_tiles - 1, :sf_ktiles, pad_outer, pad_inner])

    @T.prim_func
    def fused_dit_residual_layernorm_scale_shift_kernel(
        x: T.Tensor((batch, seqlen, d), 'bfloat16'),
        residual: T.Tensor((batch, seqlen, d), 'bfloat16'),
        scale: T.StridedTensor((batch, seqlen, d), (scale_stride_b, scale_stride_s, 1), 'bfloat16'),
        shift: T.StridedTensor((batch, seqlen, d), (shift_stride_b, shift_stride_s, 1), 'bfloat16'),
        *,
        scale_bias: T.Tensor((d,), 'float32'),
        shift_bias: T.Tensor((d,), 'float32'),
        residual_out: T.Tensor((batch, seqlen, d), 'bfloat16'),
        norm_out: T.Tensor((batch, seqlen, d), out_dtype),
        sf_out: T.Tensor((batch, m_tiles, sf_ktiles, 32, 4), 'int32'),
        eps: T.float32,
        global_scaling_factor: T.Tensor((1,), 'float32'),
        input_global_scaling_factor: T.Tensor((1,), 'float32'),
    ) -> None:
        with T.Kernel(num_cores) as core_id:
            buf = _alloc_dit_buffers(block_m, d, out_dtype, alloc_sf_slots, sf_ktiles)
            T.annotate_buffer_versions(
                dict.fromkeys((buf.x_ub, buf.res_ub, buf.scale_ub, buf.shift_ub, buf.ro_ub, buf.y_ub), num_stages)
            )
            num_tasks = T.ceildiv(batch * seqlen, block_m)
            if core_id < num_tasks:
                load_bias_and_scales(scale_bias, shift_bias, global_scaling_factor, input_global_scaling_factor, buf)
            if is_quant:
                zero_sf_padding(sf_out, buf.sf_zero_ub, core_id)
            for task_id in T.Persistent(
                [num_tasks],
                num_cores,
                core_id,
                group_size=1,
                num_stages=num_stages,
                annotations={'enable_offset': True},
            ):
                row_base = task_id * block_m
                valid_rows = T.min(block_m, batch * seqlen - row_base)
                load_tile(x, residual, scale, shift, buf.x_ub, buf.res_ub, buf.scale_ub, buf.shift_ub, row_base)
                with T.SimdVF():
                    pass1_scale_add_sum(buf.x_ub, buf.res_ub, buf.ro_ub, buf.stats_ub, buf.input_scale_ub, valid_rows)
                    pass2_variance(buf.x_ub, buf.res_ub, buf.stats_ub, buf.input_scale_ub, valid_rows)
                    pass3_normalize(
                        buf.x_ub,
                        buf.res_ub,
                        buf.out_ub,
                        buf.scale_ub,
                        buf.shift_ub,
                        buf.bias_ub,
                        buf.stats_ub,
                        buf.input_scale_ub,
                        valid_rows,
                        eps,
                    )
                quantize_tile(
                    buf.out_ub, buf.y_ub, buf.amax_ub, buf.sf_ub, buf.sf_inv_ub, buf.global_scale_ub, valid_rows
                )
                store_tile(buf.ro_ub, buf.out_ub, buf.y_ub, buf.sf_ub_i32, residual_out, norm_out, sf_out, row_base)

    return fused_dit_residual_layernorm_scale_shift_kernel
