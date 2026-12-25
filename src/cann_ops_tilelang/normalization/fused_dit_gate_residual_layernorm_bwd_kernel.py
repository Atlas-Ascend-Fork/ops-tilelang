# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Ascend SIMD backward kernels for the BF16 DiT gated residual LayerNorm."""

from typing import Any, NamedTuple

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from .fused_dit_gate_residual_layernorm_kernel import _dit_fused_vector, _dit_row_anchor

# This whole-row UB implementation is validated through the WAN hidden size.
# At d=3072 with gate bias and input scale, the aligned UB layout is:
# 8 BF16 row buffers x 2 versions: 98,304 bytes; shifted/xhat FP32 x 2: 24,576;
# gamma + gate bias: 24,576; three FP32 gradient accumulators: 36,864;
# stats: 2 x 32 bytes; input scale: 32 bytes. Total: 184,416 bytes.
# Generated C++ places stats at byte 184,320 and input scale at byte 184,384.
# Each allocation/version is 32-byte aligned. Recheck the generated layout
# before adding buffers or raising MAX_DIT_BWD_HIDDEN.
MAX_DIT_BWD_HIDDEN = 3072


class _BackwardPlan(NamedTuple):
    hidden: int
    eps: float
    has_gate_bias: bool
    has_input_scale: bool
    num_cores: int

    @property
    def num_vecs(self):
        return self.hidden // 64

    @property
    def inv_d(self):
        return 1.0 / self.hidden


class _SourceBuffers(NamedTuple):
    x: Any
    residual: Any
    gate: Any
    grad_residual: Any
    grad_norm: Any


class _WeightBuffers(NamedTuple):
    gamma: Any
    gate_bias: Any
    scale: Any


class _GradientBuffers(NamedTuple):
    x: Any
    residual: Any
    gate: Any
    gamma: Any
    beta: Any
    gate_bias: Any


class _BackwardBuffers(NamedTuple):
    source: _SourceBuffers
    weight: _WeightBuffers
    grad: _GradientBuffers
    fused: Any
    stats: Any


@T.macro
def _emit_bwd_fused_sum(ub, plan, vec_full, zero, iscale_vec):
    sum_acc = S.alloc_var(T.float32)
    sum_acc = zero
    sources = (ub.source.x, ub.source.residual, ub.source.gate, ub.weight.gate_bias)
    first = _dit_fused_vector(sources, 0, plan.has_gate_bias, plan.has_input_scale, iscale_vec)
    anchor = _dit_row_anchor(first, vec_full)
    for vec in range(plan.num_vecs):
        off = vec * 64
        fused_vec = _dit_fused_vector(sources, off, plan.has_gate_bias, plan.has_input_scale, iscale_vec)
        shifted = S.vsub(fused_vec, anchor)
        S.vsts(ub.fused[off], shifted)
        sum_acc = S.vadd(sum_acc, shifted, vec_full)
    S.vsts(ub.stats[0], S.vdupv(S.vcadd(sum_acc), vec_full), dist='ONEPT_B32')
    S.mem_bar('VST_VLD')


@T.macro
def _emit_bwd_variance(ub, plan, vec_full, zero, mean_shifted):
    sq_acc = S.alloc_var(T.float32)
    sq_acc = zero
    for vec in range(plan.num_vecs):
        off = vec * 64
        dev = S.vsub(S.vld(ub.fused[off]), mean_shifted)
        sq_acc = S.vadd(sq_acc, S.vmul(dev, dev), vec_full)
    S.vsts(ub.stats[1], S.vdupv(S.vcadd(sq_acc), vec_full), dist='ONEPT_B32')
    S.mem_bar('VST_VLD')


@T.macro
def _emit_bwd_parameter_sums(ub, plan, vec_full, zero, mean_shifted, rstd):
    # Shift h as well: a uniform upstream gradient must produce zero LN gradient.
    grad_first = S.vcvt(S.vld(ub.source.grad_norm[0], dist='UNPK_B16'), T.float32, part=0)
    dxhat_anchor = _dit_row_anchor(S.vmul(grad_first, S.vld(ub.weight.gamma[0])), vec_full)
    sum_dxhat = S.alloc_var(T.float32)
    sum_dxhat = zero
    sum_dxhat_xhat = S.alloc_var(T.float32)
    sum_dxhat_xhat = zero
    for vec in range(plan.num_vecs):
        off = vec * 64
        shifted_vec = S.vld(ub.fused[off])
        xhat = S.vmul(S.vsub(shifted_vec, mean_shifted), rstd)
        S.vsts(ub.fused[off], xhat)
        grad_norm = S.vcvt(S.vld(ub.source.grad_norm[off], dist='UNPK_B16'), T.float32, part=0)
        gamma_vec = S.vld(ub.weight.gamma[off])
        dxhat = S.vmul(grad_norm, gamma_vec)
        dxhat = S.vsub(dxhat, dxhat_anchor)
        sum_dxhat = S.vadd(sum_dxhat, dxhat, vec_full)
        sum_dxhat_xhat = S.vadd(sum_dxhat_xhat, S.vmul(dxhat, xhat), vec_full)
        S.vsts(ub.grad.gamma[off], S.vadd(S.vld(ub.grad.gamma[off]), S.vmul(grad_norm, xhat), vec_full))
        S.vsts(ub.grad.beta[off], S.vadd(S.vld(ub.grad.beta[off]), grad_norm, vec_full))
    # Slot 0's shifted-input sum is no longer needed after all xhat values exist.
    S.vsts(ub.stats[0], dxhat_anchor, dist='ONEPT_B32')
    S.vsts(ub.stats[2], S.vdupv(S.vcadd(sum_dxhat), vec_full), dist='ONEPT_B32')
    S.vsts(ub.stats[3], S.vdupv(S.vcadd(sum_dxhat_xhat), vec_full), dist='ONEPT_B32')
    S.mem_bar('VST_VLD')


@T.macro
def _emit_bwd_input_gradients(ub, plan, vec_full, rstd, mean_dxhat, mean_dxhat_xhat, iscale_vec, dxhat_anchor):
    for vec in range(plan.num_vecs):
        off = vec * 64
        xhat = S.vld(ub.fused[off])
        grad_norm = S.vcvt(S.vld(ub.source.grad_norm[off], dist='UNPK_B16'), T.float32, part=0)
        gamma_vec = S.vld(ub.weight.gamma[off])
        dxhat = S.vsub(S.vmul(grad_norm, gamma_vec), dxhat_anchor)
        dx = S.vmul(rstd, S.vsub(S.vsub(dxhat, mean_dxhat), S.vmul(xhat, mean_dxhat_xhat)))
        grad_out = S.vcvt(S.vld(ub.source.grad_residual[off], dist='UNPK_B16'), T.float32, part=0)
        grad_fused = S.vadd(dx, grad_out)
        input_vec = S.vcvt(S.vld(ub.source.x[off], dist='UNPK_B16'), T.float32, part=0)
        gate_vec = S.vcvt(S.vld(ub.source.gate[off], dist='UNPK_B16'), T.float32, part=0)
        if plan.has_gate_bias:
            gate_vec = S.vadd(gate_vec, S.vld(ub.weight.gate_bias[off]))
        gate_scaled = gate_vec
        if plan.has_input_scale:
            gate_scaled = S.vmul(gate_vec, iscale_vec)
        grad_input = S.vmul(grad_fused, gate_scaled)
        grad_gate = S.vmul(grad_fused, input_vec)
        if plan.has_input_scale:
            grad_gate = S.vmul(grad_gate, iscale_vec)
        S.vsts(ub.grad.x[off], S.vcvt(grad_input, T.bfloat16), dist='PK_B32')
        S.vsts(ub.grad.residual[off], S.vcvt(grad_fused, T.bfloat16), dist='PK_B32')
        S.vsts(ub.grad.gate[off], S.vcvt(grad_gate, T.bfloat16), dist='PK_B32')
        if plan.has_gate_bias:
            S.vsts(ub.grad.gate_bias[off], S.vadd(S.vld(ub.grad.gate_bias[off]), grad_gate, vec_full))
    S.mem_bar('VST_VLD')


@T.macro
def _emit_gate_residual_layernorm_bwd(ub, plan):
    vec_full = S.pset(32, 'PAT_ALL')
    zero = S.vdup(0.0, T.float32, vec_full)
    if plan.has_input_scale:
        iscale_vec = S.vdup(ub.weight.scale[0], T.float32, vec_full)
    S.mem_bar('VST_VLD')
    _emit_bwd_fused_sum(ub, plan, vec_full, zero, iscale_vec if plan.has_input_scale else zero)
    mean_shifted = S.vmuls(S.vld(ub.stats[0], dist='BRC_B32'), plan.inv_d)
    _emit_bwd_variance(ub, plan, vec_full, zero, mean_shifted)
    variance = S.vmuls(S.vld(ub.stats[1], dist='BRC_B32'), plan.inv_d)
    rstd = S.vdiv(S.vdup(1.0, T.float32, vec_full), S.vsqrt(S.vadds(variance, plan.eps)))
    _emit_bwd_parameter_sums(ub, plan, vec_full, zero, mean_shifted, rstd)
    mean_dxhat = S.vmuls(S.vld(ub.stats[2], dist='BRC_B32'), plan.inv_d)
    mean_dxhat_xhat = S.vmuls(S.vld(ub.stats[3], dist='BRC_B32'), plan.inv_d)
    dxhat_anchor = S.vld(ub.stats[0], dist='BRC_B32')
    _emit_bwd_input_gradients(
        ub,
        plan,
        vec_full,
        rstd,
        mean_dxhat,
        mean_dxhat_xhat,
        iscale_vec if plan.has_input_scale else zero,
        dxhat_anchor,
    )


def _alloc_bwd_buffers(d):
    source = _SourceBuffers(
        T.alloc_shared((d,), 'bfloat16'),
        T.alloc_shared((d,), 'bfloat16'),
        T.alloc_shared((d,), 'bfloat16'),
        T.alloc_shared((d,), 'bfloat16'),
        T.alloc_shared((d,), 'bfloat16'),
    )
    fused = T.alloc_shared((d,), 'float32')
    grad_input = T.alloc_shared((d,), 'bfloat16')
    grad_residual = T.alloc_shared((d,), 'bfloat16')
    grad_gate = T.alloc_shared((d,), 'bfloat16')
    weight = _WeightBuffers(
        T.alloc_shared((d,), 'float32'), T.alloc_shared((d,), 'float32'), T.alloc_shared((1,), 'float32')
    )
    grad = _GradientBuffers(
        grad_input,
        grad_residual,
        grad_gate,
        T.alloc_shared((d,), 'float32'),
        T.alloc_shared((d,), 'float32'),
        T.alloc_shared((d,), 'float32'),
    )
    stats = T.alloc_shared((4,), 'float32')
    return _BackwardBuffers(source, weight, grad, fused, stats)


def _bwd_buffer_versions(ub):
    return {
        ub.source.x: 2,
        ub.source.residual: 2,
        ub.source.gate: 2,
        ub.source.grad_residual: 2,
        ub.source.grad_norm: 2,
        ub.fused: 2,
        ub.grad.x: 2,
        ub.grad.residual: 2,
        ub.grad.gate: 2,
        ub.stats: 2,
    }


@T.macro
def _init_bwd_buffers(ub, params, plan):
    d = plan.hidden
    scale_start = 2 * d
    scale_end = scale_start + 1
    T.copy(params[:d], ub.weight.gamma[:d])
    if plan.has_input_scale:
        T.copy(params[scale_start:scale_end], ub.weight.scale[:1])
    if plan.has_gate_bias:
        T.copy(params[d:scale_start], ub.weight.gate_bias[:d])
    with T.SimdVF():
        vec_full = S.pset(32, 'PAT_ALL')
        zero = S.vdup(0.0, T.float32, vec_full)
        for vec in range(plan.num_vecs):
            off = vec * 64
            S.vsts(ub.grad.gamma[off], zero, vec_full)
            S.vsts(ub.grad.beta[off], zero, vec_full)
            if plan.has_gate_bias:
                S.vsts(ub.grad.gate_bias[off], zero, vec_full)
        S.mem_bar('VST_VLD')


@T.macro
def _run_bwd_rows(ub, plan, inputs, outputs, core_id):
    grad_residual_out, grad_norm_out, input_tensor, residual, gate = inputs
    grad_input, grad_residual, grad_gate = outputs
    d = plan.hidden
    for row in T.Persistent(
        [input_tensor.shape[0]],
        plan.num_cores,
        core_id,
        group_size=1,
        num_stages=2,
        annotations={'enable_offset': True},
    ):
        T.copy(input_tensor[row, :d], ub.source.x[:d])
        T.copy(residual[row, :d], ub.source.residual[:d])
        T.copy(gate[row, :d], ub.source.gate[:d])
        T.copy(grad_residual_out[row, :d], ub.source.grad_residual[:d])
        T.copy(grad_norm_out[row, :d], ub.source.grad_norm[:d])
        with T.SimdVF():
            _emit_gate_residual_layernorm_bwd(ub, plan)
        T.copy(ub.grad.x[:d], grad_input[row, :d])
        T.copy(ub.grad.residual[:d], grad_residual[row, :d])
        T.copy(ub.grad.gate[:d], grad_gate[row, :d])


@T.macro
def _store_bwd_parameter_gradients(ub, grad_params, plan):
    d = plan.hidden
    T.set_atomic('add', 'float32')
    T.copy(ub.grad.gamma[:d], grad_params[0, :d])
    T.copy(ub.grad.beta[:d], grad_params[1, :d])
    if plan.has_gate_bias:
        T.copy(ub.grad.gate_bias[:d], grad_params[2, :d])
    T.set_atomic_none()


def _make_backward_plan(d, eps, has_gate_bias, has_input_scale, num_cores):
    if d <= 0 or d % 64 != 0 or d > MAX_DIT_BWD_HIDDEN:
        raise ValueError(f'hidden must be a positive multiple of 64 up to {MAX_DIT_BWD_HIDDEN}, got {d}')
    return _BackwardPlan(d, eps, has_gate_bias, has_input_scale, num_cores)


@tilelang.jit(
    out_idx=None,
    pass_configs={
        tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def get_fused_dit_gate_residual_layernorm_gamma_beta_bwd_kernel(
    d: int,
    eps: float,
    has_gate_bias: bool,
    input_stride_s: int,
    residual_stride_s: int,
    gate_stride_s: int,
    grad_residual_out_stride_s: int,
    grad_norm_out_stride_s: int,
    num_cores: int,
    has_input_scale: bool = True,
) -> Any:
    plan = _make_backward_plan(d, eps, has_gate_bias, has_input_scale, num_cores)
    rows = T.dynamic('rows')

    @T.prim_func
    def _fused_dit_gate_residual_layernorm_gamma_beta_bwd(
        grad_residual_out: T.StridedTensor((rows, d), (grad_residual_out_stride_s, 1), 'bfloat16'),
        grad_norm_out: T.StridedTensor((rows, d), (grad_norm_out_stride_s, 1), 'bfloat16'),
        input_tensor: T.StridedTensor((rows, d), (input_stride_s, 1), 'bfloat16'),
        residual: T.StridedTensor((rows, d), (residual_stride_s, 1), 'bfloat16'),
        gate: T.StridedTensor((rows, d), (gate_stride_s, 1), 'bfloat16'),
        params: T.Tensor((2 * d + 1,), 'float32'),
        grad_input: T.Tensor((rows, d), 'bfloat16'),
        grad_residual: T.Tensor((rows, d), 'bfloat16'),
        grad_gate: T.Tensor((rows, d), 'bfloat16'),
        grad_params: T.Tensor((3, d), 'float32'),
    ) -> None:
        with T.Kernel(plan.num_cores) as core_id:
            ub = _alloc_bwd_buffers(d)
            T.annotate_buffer_versions(_bwd_buffer_versions(ub))
            _init_bwd_buffers(ub, params, plan)
            _run_bwd_rows(
                ub,
                plan,
                (grad_residual_out, grad_norm_out, input_tensor, residual, gate),
                (grad_input, grad_residual, grad_gate),
                core_id,
            )
            _store_bwd_parameter_gradients(ub, grad_params, plan)

    return _fused_dit_gate_residual_layernorm_gamma_beta_bwd


@tilelang.jit(out_idx=None)
def get_dit_bwd_workspace_kernel(d: int, has_gate_bias: bool, has_input_scale: bool):
    """Pack parameters and zero atomic destinations with vector stores and DMA."""

    @T.prim_func
    def dit_bwd_workspace_kernel(
        gamma: T.Tensor((d,), 'float32'),
        bias: T.Tensor((d,), 'float32'),
        scale: T.Tensor((1,), 'float32'),
        params: T.Tensor((2 * d + 1,), 'float32'),
        grad_params: T.Tensor((3, d), 'float32'),
    ):
        with T.Kernel(1):
            params_ub = T.alloc_shared((2 * d + 8,), 'float32')
            zero_ub = T.alloc_shared((d,), 'float32')
            scale_start = 2 * d
            scale_end = scale_start + 1
            with T.SimdVF():
                zero = S.vdup(0.0, T.float32)
                for vec in range(d // 64):
                    S.vsts(zero_ub[vec * 64], zero)
                    S.vsts(params_ub[d + vec * 64], zero)
                S.vsts(params_ub[scale_start], S.vdup(1.0, T.float32), dist='ONEPT_B32')
            T.copy(gamma[:d], params_ub[:d])
            if has_gate_bias:
                T.copy(bias[:d], params_ub[d:scale_start])
            if has_input_scale:
                T.copy(scale[:1], params_ub[scale_start:scale_end])
            T.copy(params_ub[:scale_end], params[:scale_end])
            for group in range(3):
                T.copy(zero_ub[:d], grad_params[group, :d])

    return dit_bwd_workspace_kernel


@tilelang.jit(out_idx=None)
def get_dit_bwd_parameter_outputs_kernel(d: int, bias_size: int, has_rows: bool):
    """Write independent gradient outputs with DMA, including zero bias tails."""

    @T.prim_func
    def dit_bwd_parameter_outputs_kernel(
        grad_params: T.Tensor((3, d), 'float32'),
        grad_gamma: T.Tensor((d,), 'float32'),
        grad_beta: T.Tensor((d,), 'float32'),
        grad_bias: T.Tensor((max(d, bias_size),), 'float32'),
    ):
        with T.Kernel(1):
            values_ub = T.alloc_shared((d,), 'float32')
            zero_ub = T.alloc_shared((d,), 'float32')
            with T.SimdVF():
                zero = S.vdup(0.0, T.float32)
                for vec in range(d // 64):
                    S.vsts(zero_ub[vec * 64], zero)
            if has_rows:
                T.copy(grad_params[0, :d], values_ub[:d])
                T.copy(values_ub[:d], grad_gamma[:d])
                T.copy(grad_params[1, :d], values_ub[:d])
                T.copy(values_ub[:d], grad_beta[:d])
            else:
                T.copy(zero_ub[:d], grad_gamma[:d])
                T.copy(zero_ub[:d], grad_beta[:d])
            if bias_size > 0:
                if has_rows:
                    T.copy(grad_params[2, :d], values_ub[:d])
                    T.copy(values_ub[:d], grad_bias[:d])
                else:
                    T.copy(zero_ub[:d], grad_bias[:d])
                for row in range(1, bias_size // d):
                    row_start = row * d
                    row_end = row_start + d
                    T.copy(zero_ub[:d], grad_bias[row_start:row_end])

    return dit_bwd_parameter_outputs_kernel
