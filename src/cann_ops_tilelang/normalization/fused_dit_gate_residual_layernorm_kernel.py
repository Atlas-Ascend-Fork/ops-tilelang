# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""TileLang Ascend kernel for the fused DiT gated residual LayerNorm.

Computes, per row of ``[batch, seqlen, d]`` (d is the hidden dimension):

    residual_out = residual + input_tensor * (gate + gate_bias)
    shifted      = residual_out - anchor  # FP32 row anchor
    mean_shifted = E[shifted]
    var          = E[(shifted - mean_shifted) ** 2]
    norm_out     = (shifted - mean_shifted) * rsqrt(var + eps) * gamma + beta

``residual_out`` and ``norm_out`` are written in BF16. The LayerNorm statistics and
the normalized value are computed from the FP32 gated residual (before the BF16
rounding of ``residual_out``), matching the FlashInfer CUDA kernel
(``meta_fused_layernorm`` with ``GATE_RESIDUAL_GAMMA_BETA``).
"""

from typing import Any

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S


def _dit_fused_vector(sources, off, has_gate_bias, has_input_scale, iscale_vec):
    input_vec = S.vcvt(S.vld(sources[0][off], dist='UNPK_B16'), T.float32, part=0)
    residual_vec = S.vcvt(S.vld(sources[1][off], dist='UNPK_B16'), T.float32, part=0)
    gate_vec = S.vcvt(S.vld(sources[2][off], dist='UNPK_B16'), T.float32, part=0)
    if has_gate_bias:
        gate_vec = S.vadd(gate_vec, S.vld(sources[3][off]))
    if has_input_scale:
        gate_vec = S.vmul(gate_vec, iscale_vec)
    return T.bind(S.vadd(S.vmul(input_vec, gate_vec), residual_vec))


def _dit_row_anchor(first, vec_full):
    """Project zero onto the first vector's range to avoid unnecessary shifts."""
    lower = S.vdupv(S.vcmin(first, vec_full), vec_full)
    upper = S.vdupv(S.vcmax(first, vec_full), vec_full)
    return T.bind(S.vmax(lower, S.vmins(upper, 0.0)))


@T.macro
def _emit_gate_residual_layernorm(values, options):
    """Shared (emit inside caller's SimdVF): gated residual + two-pass LayerNorm."""
    gamma_ub, beta_ub, iscale_ub = values[4:7]
    residual_f32_ub, residual_out_ub, norm_ub = values[7:]
    num_vecs, inv_d, eps, has_gate_bias = options
    stats_off = num_vecs * 64
    vec_full = S.pset(32, 'PAT_ALL')
    sources = values[:4]
    iscale_vec = S.vdup(iscale_ub[0], T.float32, vec_full)
    first = _dit_fused_vector(sources, 0, has_gate_bias, True, iscale_vec)
    anchor = _dit_row_anchor(first, vec_full)
    sum_acc = S.alloc_var(T.float32)
    sum_acc = S.vdup(0.0, T.float32, vec_full)
    for vec in range(num_vecs):
        off = vec * 64
        fused_vec = _dit_fused_vector(sources, off, has_gate_bias, True, iscale_vec)
        S.vsts(residual_out_ub[off], S.vcvt(fused_vec, T.bfloat16), dist='PK_B32')
        shifted = S.vsub(fused_vec, anchor)
        S.vsts(residual_f32_ub[off], shifted)
        sum_acc = S.vadd(sum_acc, shifted, vec_full)
    S.vsts(residual_f32_ub[stats_off], S.vdupv(S.vcadd(sum_acc), vec_full), dist='ONEPT_B32')
    S.mem_bar('VST_VLD')
    mean_shifted = S.vmuls(S.vld(residual_f32_ub[stats_off], dist='BRC_B32'), inv_d)
    sq_acc = S.alloc_var(T.float32)
    sq_acc = S.vdup(0.0, T.float32, vec_full)
    for vec in range(num_vecs):
        off = vec * 64
        dev = S.vsub(S.vld(residual_f32_ub[off]), mean_shifted)
        sq_acc = S.vadd(sq_acc, S.vmul(dev, dev), vec_full)
    S.vsts(residual_f32_ub[stats_off + 1], S.vdupv(S.vcadd(sq_acc), vec_full), dist='ONEPT_B32')
    S.mem_bar('VST_VLD')
    variance = S.vmuls(S.vld(residual_f32_ub[stats_off + 1], dist='BRC_B32'), inv_d)
    rstd = S.vdiv(S.vdup(1.0, T.float32, vec_full), S.vsqrt(S.vadds(variance, eps)))
    for vec in range(num_vecs):
        off = vec * 64
        centered = S.vsub(S.vld(residual_f32_ub[off]), mean_shifted)
        normalized = S.vmul(S.vmul(centered, rstd), S.vld(gamma_ub[off]))
        normalized = S.vadd(normalized, S.vld(beta_ub[off]))
        S.vsts(norm_ub[off], S.vcvt(normalized, T.bfloat16), dist='PK_B32')


@T.macro
def _emit_mxfp8_quant(norm_bf16_ub, amax_ub, sfword_ub, packed_ub, *, num_vecs):
    """Shared (emit inside caller's SimdVF): MXFP8 per-32 UE8M0 + E4M3 packed."""
    low_mask = S.pset(32, 'PAT_VL32')
    high_mask = S.vcmps(S.vci(0, T.int32), 31, op='gt')
    S.mem_bar('VST_VLD')
    for vec in range(num_vecs):
        off = vec * 64
        norm_vec = S.vcvt(S.vld(norm_bf16_ub[off], dist='UNPK_B16'), T.float32, part=0)
        abs_vec = S.vabs(norm_vec)
        S.vsts(amax_ub[2 * vec], S.vcmax(abs_vec, low_mask), dist='ONEPT_B32')
        S.vsts(amax_ub[2 * vec + 1], S.vcmax(abs_vec, high_mask), dist='ONEPT_B32')
    S.mem_bar('VST_VLD')
    for g in range(num_vecs // 2):
        off0 = (2 * g) * 64
        exp0, inv0 = _e8m0_scale(S.vld(amax_ub[4 * g], dist='BRC_B32'))
        exp1, inv1 = _e8m0_scale(S.vld(amax_ub[4 * g + 1], dist='BRC_B32'))
        inverse0 = S.vsel(inv0, inv1, low_mask)
        norm_vec0 = S.vcvt(S.vld(norm_bf16_ub[off0], dist='UNPK_B16'), T.float32, part=0)
        S.vsts(packed_ub[off0], S.vcvt(S.vmul(norm_vec0, inverse0), T.float8_e4m3fn), dist='PK4_B32')
        off1 = off0 + 64
        exp2, inv2 = _e8m0_scale(S.vld(amax_ub[4 * g + 2], dist='BRC_B32'))
        exp3, inv3 = _e8m0_scale(S.vld(amax_ub[4 * g + 3], dist='BRC_B32'))
        inverse1 = S.vsel(inv2, inv3, low_mask)
        norm_vec1 = S.vcvt(S.vld(norm_bf16_ub[off1], dist='UNPK_B16'), T.float32, part=0)
        S.vsts(packed_ub[off1], S.vcvt(S.vmul(norm_vec1, inverse1), T.float8_e4m3fn), dist='PK4_B32')
        word = S.vor(
            S.vor(exp0, S.vshls(exp1, 8)),
            S.vor(S.vshls(exp2, 16), S.vshls(exp3, 24)),
        )
        S.vsts(sfword_ub[g], word, dist='ONEPT_B32')
    S.mem_bar('VST_VLD')


@T.macro
def _emit_nvfp4_quant(norm_bf16_ub, packed_ub, sfword_ub, gss_ub, *, num_chunks):
    """Shared (emit inside caller's SimdVF): NVFP4 per-16 E4M3 + E2M1 for one row.

    Each chunk writes two packed swizzled scale words (4 E4M3 bytes per 16-lane
    group) straight into ``sfword_ub`` from the vector unit.
    """
    vec_full = S.pset(32, 'PAT_ALL')
    zero_bf16 = S.vdup(0.0, T.bfloat16)
    gs_vec = S.vdup(gss_ub[0], T.float32, vec_full)
    inv_six = S.vdup(1.0 / 6.0, T.float32, vec_full)
    zero_f = S.vdup(0.0, T.float32, vec_full)
    idx = S.vci(0, T.int32)
    S.mem_bar('VST_VLD')
    for chunk in range(num_chunks):
        col = chunk * 128
        low, high = S.vintlv(zero_bf16, S.vld(norm_bf16_ub[col]))
        low = T.reinterpret(low, 'float32x64')
        high = T.reinterpret(high, 'float32x64')
        # Window/merge masks are derived per 64-lane half inside the loop: the
        # 3510 vector unit has 8 predicate registers, so hoisting the 11 masks
        # across the chunk loop spills them to UB and forces VLD/VST barriers.
        os_low, word_low = _nvfp4_block_scale(low, gs_vec, inv_six, zero_f, vec_full, idx)
        os_high, word_high = _nvfp4_block_scale(high, gs_vec, inv_six, zero_f, vec_full, idx)
        packed = S.vcvt(_f32_pair_to_bf16(S.vmul(low, os_low), S.vmul(high, os_high)), T.float4_e2m1fn)
        S.vsts(packed_ub[col], packed, dist='PK4_B32')
        S.vsts(sfword_ub[2 * chunk], word_low, dist='ONEPT_B32')
        S.vsts(sfword_ub[2 * chunk + 1], word_high, dist='ONEPT_B32')
    S.mem_bar('VST_VLD')


@T.macro
def _load_dit_constants(sources, targets, d, has_gate_bias):
    T.copy(sources[0][:d], targets[0][:d])
    T.copy(sources[1][:1], targets[1][:1])
    T.copy(sources[2][:d], targets[2][:d])
    if has_gate_bias:
        T.copy(sources[3][:d], targets[3][:d])


@T.macro
def _compute_dit_row(values, options):
    _emit_gate_residual_layernorm(values, options)


def _dit_buffer_versions(buffers):
    return dict.fromkeys(buffers, 2)


@T.macro
def _run_dit_bf16_rows(values):
    for row in T.Persistent(
        [values[23]], values[15], values[1], group_size=1, num_stages=2, annotations={'enable_offset': True}
    ):
        batch_id = row // values[22]
        seq_id = row % values[22]
        T.copy(values[9][batch_id, seq_id, : values[2]], values[10][: values[2]])
        T.copy(values[17][batch_id, seq_id, : values[2]], values[21][: values[2]])
        T.copy(values[5][batch_id, seq_id, : values[2]], values[7][: values[2]])
        with T.SimdVF():
            _compute_dit_row(
                (
                    values[10],
                    values[21],
                    values[7],
                    values[6],
                    values[4],
                    values[0],
                    values[12],
                    values[18],
                    values[20],
                    values[14],
                ),
                (values[16], values[11], values[3], values[8]),
            )
        T.copy(values[20][: values[2]], values[19][batch_id, seq_id, : values[2]])
        T.copy(values[14][: values[2]], values[13][batch_id, seq_id, : values[2]])


@T.macro
def _run_dit_mxfp8_rows(values):
    for row in T.Persistent(
        [values[28]], values[16], values[2], group_size=1, num_stages=2, annotations={'enable_offset': True}
    ):
        batch_id = row // values[25]
        seq_id = row % values[25]
        T.copy(values[10][batch_id, seq_id, : values[3]], values[11][: values[3]])
        T.copy(values[20][batch_id, seq_id, : values[3]], values[24][: values[3]])
        T.copy(values[6][batch_id, seq_id, : values[3]], values[8][: values[3]])
        with T.SimdVF():
            _compute_dit_row(
                (
                    values[11],
                    values[24],
                    values[8],
                    values[7],
                    values[5],
                    values[1],
                    values[13],
                    values[21],
                    values[23],
                    values[14],
                ),
                (values[18], values[12], values[4], values[9]),
            )
            _emit_mxfp8_quant(values[14], values[0], values[27], values[19], num_vecs=values[18])
        inner_m = seq_id % 128 // 32
        outer_m = seq_id % 32
        m_tile = seq_id // 128
        T.copy(values[23][: values[3]], values[22][batch_id, seq_id, : values[3]])
        T.copy(values[19][: values[3]], values[15][batch_id, seq_id, : values[3]])
        T.copy(values[27][: values[17]], values[26][batch_id, m_tile, : values[17], outer_m, inner_m])


@T.macro
def _run_dit_nvfp4_rows(values):
    for row in T.Persistent(
        [values[26]], values[17], values[1], group_size=1, num_stages=2, annotations={'enable_offset': True}
    ):
        T.copy(values[10][row, : values[2]], values[11][: values[2]])
        T.copy(values[21][row, : values[2]], values[25][: values[2]])
        T.copy(values[5][row, : values[2]], values[7][: values[2]])
        with T.SimdVF():
            _compute_dit_row(
                (
                    values[11],
                    values[25],
                    values[7],
                    values[6],
                    values[4],
                    values[0],
                    values[13],
                    values[22],
                    values[24],
                    values[14],
                ),
                (values[19], values[12], values[3], values[9]),
            )
            _emit_nvfp4_quant(values[14], values[20], values[29], values[8], num_chunks=values[16])
        batch_id = row // values[27]
        seq_id = row % values[27]
        inner_m = seq_id % 128 // 32
        outer_m = seq_id % 32
        m_tile = seq_id // 128
        T.copy(values[24][: values[2]], values[23][row, : values[2]])
        T.copy(values[20][: values[2]], values[15][row, : values[2]])
        T.copy(values[29][: values[18]], values[28][batch_id, m_tile, : values[18], outer_m, inner_m])


@tilelang.jit(
    out_idx=None,
    pass_configs={
        tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def get_fused_dit_gate_residual_layernorm_gamma_beta_kernel(
    d: int,
    dtype: str,
    has_gate_bias: bool,
    eps: float,
    input_stride_s: int,
    residual_stride_s: int,
    gate_stride_s: int,
    residual_out_stride_s: int,
    norm_out_stride_s: int,
    num_cores: int,
) -> Any:
    if d % 64 != 0:
        raise ValueError(f'hidden dimension must be a multiple of 64, got {d}')
    inv_d = 1.0 / d
    num_vecs = d // 64

    batch = T.dynamic('batch')
    seqlen = T.dynamic('seqlen')
    input_stride_b = T.dynamic('input_stride_b')
    residual_stride_b = T.dynamic('residual_stride_b')
    gate_stride_b = T.dynamic('gate_stride_b')
    residual_out_stride_b = T.dynamic('residual_out_stride_b')
    norm_out_stride_b = T.dynamic('norm_out_stride_b')

    @T.prim_func
    def _fused_dit_gate_residual_layernorm_ascend(
        input_tensor: T.StridedTensor((batch, seqlen, d), (input_stride_b, input_stride_s, 1), dtype),  # type: ignore
        residual: T.StridedTensor((batch, seqlen, d), (residual_stride_b, residual_stride_s, 1), dtype),  # type: ignore
        gate: T.StridedTensor((batch, seqlen, d), (gate_stride_b, gate_stride_s, 1), dtype),  # type: ignore
        gate_bias: T.Tensor((d,), 'float32'),  # type: ignore
        gamma: T.Tensor((d,), 'float32'),  # type: ignore
        beta: T.Tensor((d,), 'float32'),  # type: ignore
        input_sf_scale: T.Tensor((1,), 'float32'),  # type: ignore
        residual_out: T.StridedTensor(  # type: ignore
            (batch, seqlen, d), (residual_out_stride_b, residual_out_stride_s, 1), 'bfloat16'
        ),
        norm_out: T.StridedTensor(  # type: ignore
            (batch, seqlen, d), (norm_out_stride_b, norm_out_stride_s, 1), 'bfloat16'
        ),
    ) -> None:
        with T.Kernel(num_cores) as core_id:
            input_ub = T.alloc_shared((d,), dtype)
            residual_ub = T.alloc_shared((d,), dtype)
            gate_ub = T.alloc_shared((d,), dtype)
            residual_f32_ub = T.alloc_shared((d + 8,), 'float32')
            residual_out_ub = T.alloc_shared((d,), 'bfloat16')
            norm_out_ub = T.alloc_shared((d,), 'bfloat16')
            gamma_ub = T.alloc_shared((d,), 'float32')
            beta_ub = T.alloc_shared((d,), 'float32')
            gate_bias_ub = T.alloc_shared((d,), 'float32')
            # Pipelined double-buffering: overlap next row's DMA with this row's compute.
            T.annotate_buffer_versions(
                _dit_buffer_versions((input_ub, residual_ub, gate_ub, residual_f32_ub, residual_out_ub, norm_out_ub))
            )

            # Resident per-channel vectors: loaded once per core.
            iscale_ub = T.alloc_shared((1,), 'float32')
            _load_dit_constants(
                (gamma, input_sf_scale, beta, gate_bias),
                (gamma_ub, iscale_ub, beta_ub, gate_bias_ub),
                d,
                has_gate_bias,
            )

            total_rows = batch * seqlen
            _run_dit_bf16_rows(
                (beta_ub, core_id, d, eps, gamma_ub, gate, gate_bias_ub, gate_ub, has_gate_bias)
                + (input_tensor, input_ub, inv_d, iscale_ub, norm_out, norm_out_ub, num_cores, num_vecs)
                + (residual, residual_f32_ub, residual_out, residual_out_ub, residual_ub, seqlen, total_rows)
            )

    return _fused_dit_gate_residual_layernorm_ascend


def _e8m0_scale(amax):
    # Double amax/448 before exponent extraction. The minimum UE8M0 scale
    # then lands at normal FP32 2**-126; smaller ratios correctly use code 0.
    scaled = S.vmul(amax, S.vdup(2.0 / 448.0, T.float32))
    bits = S.vmaxs(T.reinterpret(scaled, 'int32x64'), 1)
    exponent = T.bind(T.reinterpret(S.vshrs(S.vadds(bits, -1), 23), 'uint32x64'))
    inverse = T.reinterpret(S.vshls(S.vsub(S.vdup(254, T.uint32), exponent), 23), 'float32x64')
    return exponent, inverse


@tilelang.jit(
    out_idx=None,
    pass_configs={
        tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def get_fused_dit_gate_residual_layernorm_gamma_beta_quant_mxfp8_kernel(
    d: int,
    eps: float,
    has_gate_bias: bool,
    input_stride_s: int,
    residual_stride_s: int,
    gate_stride_s: int,
    residual_out_stride_s: int,
    norm_out_stride_s: int,
    num_cores: int,
) -> Any:
    if d % 128 != 0:
        raise ValueError(f'hidden dimension must be a multiple of 128, got {d}')
    inv_d = 1.0 / d
    num_vecs = d // 64  # 64-element SIMD vectors per row
    num_col_vecs = d // 32  # 32-element MXFP8 blocks per row
    num_k_tiles = num_col_vecs // 4  # swizzle k-tiles = d // 128

    batch = T.dynamic('batch')
    seqlen = T.dynamic('seqlen')
    input_stride_b = T.dynamic('input_stride_b')
    residual_stride_b = T.dynamic('residual_stride_b')
    gate_stride_b = T.dynamic('gate_stride_b')
    residual_out_stride_b = T.dynamic('residual_out_stride_b')
    norm_out_stride_b = T.dynamic('norm_out_stride_b')
    sf_m_tiles = T.dynamic('sf_m_tiles')
    sf_stride_b = T.dynamic('sf_stride_b')
    sf_stride_m = T.dynamic('sf_stride_m')

    @T.prim_func
    def _kernel(
        input_tensor: T.StridedTensor((batch, seqlen, d), (input_stride_b, input_stride_s, 1), 'bfloat16'),
        residual: T.StridedTensor((batch, seqlen, d), (residual_stride_b, residual_stride_s, 1), 'bfloat16'),
        gate: T.StridedTensor((batch, seqlen, d), (gate_stride_b, gate_stride_s, 1), 'bfloat16'),
        gate_bias: T.Tensor((d,), 'float32'),  # type: ignore
        gamma: T.Tensor((d,), 'float32'),  # type: ignore
        beta: T.Tensor((d,), 'float32'),  # type: ignore
        input_sf_scale: T.Tensor((1,), 'float32'),  # type: ignore
        residual_out: T.StridedTensor(
            (batch, seqlen, d), (residual_out_stride_b, residual_out_stride_s, 1), 'bfloat16'
        ),  # type: ignore
        norm_out: T.StridedTensor((batch, seqlen, d), (norm_out_stride_b, norm_out_stride_s, 1), 'uint8'),
        sf_view: T.StridedTensor(
            (batch, sf_m_tiles, num_k_tiles, 32, 4), (sf_stride_b, sf_stride_m, 128, 4, 1), 'uint32'
        ),  # type: ignore
    ) -> None:
        with T.Kernel(num_cores) as core_id:
            input_ub = T.alloc_shared((d,), 'bfloat16')
            residual_ub = T.alloc_shared((d,), 'bfloat16')
            gate_ub = T.alloc_shared((d,), 'bfloat16')
            residual_f32_ub = T.alloc_shared((d + 8,), 'float32')
            residual_out_ub = T.alloc_shared((d,), 'bfloat16')
            norm_bf16_ub = T.alloc_shared((d,), 'bfloat16')
            packed_ub = T.alloc_shared((d,), 'uint8')
            gamma_ub = T.alloc_shared((d,), 'float32')
            beta_ub = T.alloc_shared((d,), 'float32')
            gate_bias_ub = T.alloc_shared((d,), 'float32')
            amax_ub = T.alloc_shared((num_col_vecs,), 'float32')
            sfword_ub = T.alloc_shared((num_k_tiles,), 'uint32')
            # Pipelined double-buffering for MXFP8 (overlap next row's DMA with compute).
            T.annotate_buffer_versions(
                _dit_buffer_versions(
                    (input_ub, residual_ub, gate_ub, residual_f32_ub, residual_out_ub, norm_bf16_ub, packed_ub)
                    + (amax_ub, sfword_ub)
                )
            )

            iscale_ub = T.alloc_shared((1,), 'float32')
            _load_dit_constants(
                (gamma, input_sf_scale, beta, gate_bias),
                (gamma_ub, iscale_ub, beta_ub, gate_bias_ub),
                d,
                has_gate_bias,
            )

            total_rows = batch * seqlen
            _run_dit_mxfp8_rows(
                (amax_ub, beta_ub, core_id, d, eps, gamma_ub, gate, gate_bias_ub, gate_ub, has_gate_bias)
                + (input_tensor, input_ub, inv_d, iscale_ub, norm_bf16_ub, norm_out, num_cores, num_k_tiles, num_vecs)
                + (packed_ub, residual, residual_f32_ub, residual_out, residual_out_ub, residual_ub, seqlen)
                + (sf_view, sfword_ub, total_rows)
            )

    return _kernel


def _f32_pair_to_bf16(x0, x1):
    """Recombine f32 halves into 128-lane bf16 with round-to-odd for fp4 rounding."""
    low, high = S.vdintlv(T.reinterpret(x0, 'uint16x128'), T.reinterpret(x1, 'uint16x128'))
    high = S.vor(high, S.vmins(low, 1))
    return T.reinterpret(high, 'bfloat16x128')


def _nvfp4_block_scale(vec64, gs_vec, inv_six, zero_f, vec_full, idx):
    """Per-lane outputScale and packed E4M3 scale word for four 16-element blocks.

    Faithful to FlashInfer NVFP4: sf = e4m3(gs * max/6); outputScale = gs/float(sf).
    Per-block sf are merged to per-lane first, so one vector divide computes the
    whole 64-lane outputScale (0 where float(sf) == 0). Window/merge predicates
    are created and consumed locally to keep predicate register pressure bounded
    (the vector unit only has 8 predicate registers; long-lived masks spill).
    The four raw E4M3 bytes (low byte of each lane after reinterpret) are packed
    into a uint32 word in-register, avoiding a scalar UB byte-pack loop.
    """
    abs_vec = T.bind(S.vabs(vec64))
    # Only three boundary predicates are needed: prefix masks m_k = abs & (idx < 16(k+1))
    # are subtracted to isolate each 16-lane window (non-negative abs values), so each
    # window max reduces over the full vector with no extra predicate. Keeping just
    # lt16/lt32/lt48 live also avoids predicate-register spills (8 predicates total).
    lt16 = T.bind(S.vcmps(idx, 16, op='lt'))
    lt32 = T.bind(S.vcmps(idx, 32, op='lt'))
    lt48 = T.bind(S.vcmps(idx, 48, op='lt'))
    m0 = T.bind(S.vsel(abs_vec, zero_f, lt16))
    m1 = T.bind(S.vsel(abs_vec, zero_f, lt32))
    m2 = T.bind(S.vsel(abs_vec, zero_f, lt48))
    win_vecs = (
        m0,
        T.bind(S.vsub(m1, m0)),
        T.bind(S.vsub(m2, m1)),
        T.bind(S.vsub(abs_vec, m2)),
    )
    byte_blk = []
    sfv_blk = []
    for win_vec in win_vecs:
        amax = S.vdupv(S.vcmax(win_vec, vec_full), vec_full)
        # Preserve the reference order: global_scale * (amax * reciprocal(6)).
        scaled_amax = T.bind(S.vmul(amax, inv_six))
        sf8 = T.bind(S.vcvt(S.vmul(gs_vec, scaled_amax), T.float8_e4m3fn))
        byte_blk.append(T.bind(T.reinterpret(sf8, 'uint32x64')))
        sfv_blk.append(T.bind(S.vcvt(sf8, T.float32)))
    word = T.bind(
        S.vor(
            S.vor(byte_blk[0], S.vshls(byte_blk[1], 8)),
            S.vor(S.vshls(byte_blk[2], 16), S.vshls(byte_blk[3], 24)),
        )
    )
    sfv = sfv_blk[3]
    sfv = T.bind(S.vsel(sfv_blk[2], sfv, lt48))
    sfv = T.bind(S.vsel(sfv_blk[1], sfv, lt32))
    sfv = T.bind(S.vsel(sfv_blk[0], sfv, lt16))
    os = S.vsel(zero_f, S.vdiv(gs_vec, sfv), S.vcmps(sfv, 0.0, op='eq'))
    return os, word


@tilelang.jit(
    out_idx=None,
    pass_configs={
        tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def get_fused_dit_gate_residual_layernorm_gamma_beta_quant_nvfp4_kernel(
    d: int,
    eps: float,
    has_gate_bias: bool,
    input_stride_s: int,
    residual_stride_s: int,
    gate_stride_s: int,
    residual_out_stride_s: int,
    num_cores: int,
) -> Any:
    if d % 128 != 0:
        raise ValueError(f'hidden dimension must be a multiple of 128, got {d}')
    inv_d = 1.0 / d
    num_vecs = d // 64
    num_chunks = d // 128
    num_col_vecs = d // 16
    num_k_tiles = num_col_vecs // 4  # = d // 64

    rows = T.dynamic('rows')
    batch = T.dynamic('batch')
    sf_m_tiles = T.dynamic('sf_m_tiles')
    sf_stride_b = T.dynamic('sf_stride_b')
    sf_stride_m = T.dynamic('sf_stride_m')
    # Both dimensions are bound by input and SF metadata; empty inputs return before launch.
    seqlen = rows // batch

    @T.prim_func
    def _kernel(
        input_tensor: T.StridedTensor((rows, d), (input_stride_s, 1), 'bfloat16'),  # type: ignore
        residual: T.StridedTensor((rows, d), (residual_stride_s, 1), 'bfloat16'),  # type: ignore
        gate: T.StridedTensor((rows, d), (gate_stride_s, 1), 'bfloat16'),  # type: ignore
        gate_bias: T.Tensor((d,), 'float32'),  # type: ignore
        gamma: T.Tensor((d,), 'float32'),  # type: ignore
        beta: T.Tensor((d,), 'float32'),  # type: ignore
        scales: T.Tensor((2,), 'float32'),  # type: ignore
        residual_out: T.StridedTensor((rows, d), (residual_out_stride_s, 1), 'bfloat16'),  # type: ignore
        norm_out: T.Tensor((rows, d), 'float4_e2m1fn'),  # type: ignore
        sf_view: T.StridedTensor(
            (batch, sf_m_tiles, num_k_tiles, 32, 4), (sf_stride_b, sf_stride_m, 128, 4, 1), 'uint32'
        ),  # type: ignore
    ) -> None:
        with T.Kernel(num_cores) as core_id:
            gamma_ub = T.alloc_shared((d,), 'float32')
            beta_ub = T.alloc_shared((d,), 'float32')
            gate_bias_ub = T.alloc_shared((d,), 'float32')
            input_ub = T.alloc_shared((d,), 'bfloat16')
            residual_ub = T.alloc_shared((d,), 'bfloat16')
            gate_ub = T.alloc_shared((d,), 'bfloat16')
            residual_f32_ub = T.alloc_shared((d + 8,), 'float32')
            residual_out_ub = T.alloc_shared((d,), 'bfloat16')
            norm_bf16_ub = T.alloc_shared((d,), 'bfloat16')
            packed_ub = T.alloc_shared((d,), 'float4_e2m1fn')
            gss_ub = T.alloc_shared((1,), 'float32')
            sfword_ub = T.alloc_shared((num_k_tiles,), 'uint32')
            # Pipelined double-buffering: overlap next row's DMA with this row's compute.
            T.annotate_buffer_versions(
                _dit_buffer_versions(
                    (input_ub, residual_ub, gate_ub, residual_f32_ub, residual_out_ub, norm_bf16_ub, packed_ub)
                    + (sfword_ub,)
                )
            )

            iscale_ub = T.alloc_shared((1,), 'float32')
            _load_dit_constants(
                (gamma, scales, beta, gate_bias),
                (gamma_ub, iscale_ub, beta_ub, gate_bias_ub),
                d,
                has_gate_bias,
            )
            T.copy(scales[1:2], gss_ub[:1])

            _run_dit_nvfp4_rows(
                (beta_ub, core_id, d, eps, gamma_ub, gate, gate_bias_ub, gate_ub, gss_ub, has_gate_bias)
                + (input_tensor, input_ub, inv_d, iscale_ub, norm_bf16_ub, norm_out, num_chunks, num_cores)
                + (num_k_tiles, num_vecs, packed_ub, residual, residual_f32_ub, residual_out, residual_out_ub)
                + (residual_ub, rows, seqlen, sf_view, sfword_ub)
            )

    return _kernel


@tilelang.jit(out_idx=None)
def get_dit_scale_workspace_kernel(has_input_scale: bool):
    """Pack runtime scales on device; absent input scale has the value one."""

    @T.prim_func
    def dit_scale_workspace_kernel(
        input_scale: T.Tensor((1,), 'float32'),
        global_scale: T.Tensor((1,), 'float32'),
        scales: T.Tensor((2,), 'float32'),
    ):
        with T.Kernel(1), T.SimtVF(threads=32):
            for i in T.Parallel(1):
                if has_input_scale:
                    scales[i] = input_scale[i]
                else:
                    scales[i] = 1.0
                scales[i + 1] = global_scale[i]

    return dit_scale_workspace_kernel


@tilelang.jit(out_idx=None)
def get_dit_bias_workspace_kernel(d: int, stride: int):
    """Materialize the first bias row without a host-side tensor computation."""

    @T.prim_func
    def dit_bias_workspace_kernel(
        bias: T.StridedTensor((d,), (stride,), 'float32'),
        workspace: T.Tensor((d,), 'float32'),
    ):
        with T.Kernel(1), T.SimtVF(threads=128):
            for i in T.Parallel(d):
                workspace[i] = bias[i]

    return dit_bias_workspace_kernel


@tilelang.jit(out_idx=None)
def get_dit_default_scale_kernel():
    """Write the omitted input-scale value on device."""

    @T.prim_func
    def dit_default_scale_kernel(scale: T.Tensor((1,), 'float32')):
        with T.Kernel(1), T.SimtVF(threads=32):
            for i in T.Parallel(1):
                scale[i] = 1.0

    return dit_default_scale_kernel
