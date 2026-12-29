# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.
"""TileLang Ascend kernels for ``fused_dit_gate_residual_layernorm_scale_shift_bwd``."""

from typing import NamedTuple

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

_VEC = 64
# Row inputs are read once: do not allocate their lines in L2.
_LOAD_L2_HINT = 'notalloc_clean'
# Row outputs are written once: normal write-back eviction avoids L2 dirty-line thrash on large rows.
_STORE_L2_HINT = 'NORMAL_FV'
_UB_BUDGET_BYTES = 240 * 1024  # 248 KiB physical UB with an 8 KiB margin


def _plan_num_stages(hidden: int, num_biases: int) -> int:
    """Return the pipeline depth for ``hidden`` columns and ``num_biases`` resident fp32 biases.

    One row is processed per task. Ten bf16 row buffers (six inputs and four outputs) are
    multi-versioned by ``num_stages``; ``xhat`` / ``gh`` and the fp32 bias vectors and
    accumulators stay single-versioned.
    """
    single_bytes = (28 + 8 * num_biases) * hidden + 16
    two_stage_bytes = (48 + 8 * num_biases) * hidden + 16
    if two_stage_bytes <= _UB_BUDGET_BYTES:
        return 2
    if single_bytes <= _UB_BUDGET_BYTES:
        return 1
    raise ValueError(
        f'hidden={hidden} with {num_biases} biases needs {single_bytes} bytes of UB, '
        f'exceeding the {_UB_BUDGET_BYTES} byte budget.'
    )


def max_hidden_size(num_biases: int = 0) -> int:
    """Return the largest 64-aligned hidden size whose single-stage row buffers fit the UB budget."""
    bytes_per_hidden = 28 + 8 * num_biases
    return _UB_BUDGET_BYTES // bytes_per_hidden // _VEC * _VEC


class _RowBuffers(NamedTuple):
    """UB buffers holding one row of every tensor the main kernel reads or writes."""

    grad_norm: object
    grad_residual_out: object
    x: object
    residual: object
    gate: object
    scale: object
    grad_input: object
    grad_residual: object
    grad_gate: object
    grad_scale: object
    xhat: object  # fp32 x in the first sweeps, then x_hat
    gh: object  # fp32 gh
    gate_bias: object
    scale_bias: object
    acc_gate_bias: object
    acc_scale_bias: object
    acc_shift_bias: object
    stats: object  # four fp32 scalars


def _check_args(hidden: int, num_cores: int, num_stages: int) -> None:
    if hidden % _VEC != 0:
        raise ValueError(f'hidden must be a multiple of {_VEC}, got {hidden}.')
    if num_cores <= 0:
        raise ValueError(f'num_cores must be positive, got {num_cores}.')
    if num_stages <= 0:
        raise ValueError(f'num_stages must be positive, got {num_stages}.')


def _alloc_row_buffers(
    hidden: int,
    has_gate_bias: bool,
    has_scale_bias: bool,
    has_shift_bias: bool,
) -> _RowBuffers:
    def bf16_row():
        return T.alloc_shared((hidden,), T.bfloat16)

    def fp32_row():
        return T.alloc_shared((hidden,), T.float32)

    return _RowBuffers(
        grad_norm=bf16_row(),
        grad_residual_out=bf16_row(),
        x=bf16_row(),
        residual=bf16_row(),
        gate=bf16_row(),
        scale=bf16_row(),
        grad_input=bf16_row(),
        grad_residual=bf16_row(),
        grad_gate=bf16_row(),
        grad_scale=bf16_row(),
        xhat=fp32_row(),
        gh=fp32_row(),
        gate_bias=fp32_row() if has_gate_bias else None,
        scale_bias=fp32_row() if has_scale_bias else None,
        acc_gate_bias=fp32_row() if has_gate_bias else None,
        acc_scale_bias=fp32_row() if has_scale_bias else None,
        acc_shift_bias=fp32_row() if has_shift_bias else None,
        stats=T.alloc_shared((4,), T.float32),
    )


def _define_stat_sweeps(hidden: int, has_gate_bias: bool):
    """Sweeps 1 and 2 of a row: the fp32 gated residual sum and the statistics for ``rstd``."""
    num_vec = hidden // _VEC

    @T.macro
    def gate_residual_sum(row):
        vec_full = S.pset(32, 'PAT_ALL')
        acc = S.alloc_var(T.float32)
        acc = S.vdup(0.0, T.float32, vec_full)
        for vec in range(num_vec):
            off = vec * _VEC
            x = S.vcvt(S.vld(row.x[off], dist='UNPK_B16'), T.float32, part=0)
            gate = S.vcvt(S.vld(row.gate[off], dist='UNPK_B16'), T.float32, part=0)
            if has_gate_bias:
                gate = S.vadd(gate, S.vld(row.gate_bias[off]), vec_full)
            residual = S.vcvt(S.vld(row.residual[off], dist='UNPK_B16'), T.float32, part=0)
            r = S.vadd(S.vmul(x, gate, vec_full), residual, vec_full)
            S.vsts(row.xhat[off], r)
            acc = S.vadd(acc, r, vec_full)
        return acc

    @T.macro
    def centered_square_sum(row, mean):
        vec_full = S.pset(32, 'PAT_ALL')
        acc = S.alloc_var(T.float32)
        acc = S.vdup(0.0, T.float32, vec_full)
        for vec in range(num_vec):
            off = vec * _VEC
            centered = S.vsub(S.vld(row.xhat[off]), mean)
            acc = S.vadd(acc, S.vmul(centered, centered, vec_full), vec_full)
        return acc

    return gate_residual_sum, centered_square_sum


def _define_grad_sweeps(
    hidden: int,
    has_gate_bias: bool,
    has_scale_bias: bool,
    has_shift_bias: bool,
):
    """Sweeps 3 and 4 of a row: ``grad_scale`` with the bias accumulation, then input/gate grads."""
    num_vec = hidden // _VEC

    @T.macro
    def modulation_sweep(row, mean, rstd):
        vec_full = S.pset(32, 'PAT_ALL')
        zero = S.vdup(0.0, T.float32, vec_full)
        c1 = S.alloc_var(T.float32)
        c2 = S.alloc_var(T.float32)
        c1 = zero
        c2 = zero
        for vec in range(num_vec):
            off = vec * _VEC
            xh = S.vmul(S.vsub(S.vld(row.xhat[off]), mean), rstd, vec_full)
            gn = S.vcvt(S.vld(row.grad_norm[off], dist='UNPK_B16'), T.float32, part=0)
            gs = S.vmul(gn, xh, vec_full)
            if has_scale_bias:
                S.vsts(row.acc_scale_bias[off], S.vadd(S.vld(row.acc_scale_bias[off]), gs, vec_full))
            if has_shift_bias:
                S.vsts(row.acc_shift_bias[off], S.vadd(S.vld(row.acc_shift_bias[off]), gn, vec_full))
            scale = S.vcvt(S.vld(row.scale[off], dist='UNPK_B16'), T.float32, part=0)
            if has_scale_bias:
                scale = S.vadd(scale, S.vld(row.scale_bias[off]), vec_full)
            weight = S.vadds(scale, 1.0)
            gh = S.vmul(gn, weight, vec_full)
            c1 = S.vadd(c1, gh, vec_full)
            c2 = S.vadd(c2, S.vmul(gh, xh, vec_full), vec_full)
            S.vsts(row.grad_scale[off], S.vcvt(gs, T.bfloat16, sat=False), dist='PK_B32')
            S.vsts(row.xhat[off], xh)
            S.vsts(row.gh[off], gh)
        # stats[2] is sum(gh) and stats[3] is sum(gh * x_hat).
        S.vsts(row.stats[2], S.vdupv(S.vcadd(c1), vec_full), dist='ONEPT_B32')
        S.vsts(row.stats[3], S.vdupv(S.vcadd(c2), vec_full), dist='ONEPT_B32')

    @T.macro
    def input_gate_grad_sweep(row, rstd, k1, k2):
        vec_full = S.pset(32, 'PAT_ALL')
        for vec in range(num_vec):
            off = vec * _VEC
            t = S.vsub(S.vsub(S.vld(row.gh[off]), k1), S.vmul(S.vld(row.xhat[off]), k2, vec_full), vec_full)
            gro = S.vcvt(S.vld(row.grad_residual_out[off], dist='UNPK_B16'), T.float32, part=0)
            dr = S.vadd(gro, S.vmul(t, rstd, vec_full), vec_full)
            x = S.vcvt(S.vld(row.x[off], dist='UNPK_B16'), T.float32, part=0)
            gate = S.vcvt(S.vld(row.gate[off], dist='UNPK_B16'), T.float32, part=0)
            if has_gate_bias:
                gate = S.vadd(gate, S.vld(row.gate_bias[off]), vec_full)
            S.vsts(row.grad_input[off], S.vcvt(S.vmul(dr, gate, vec_full), T.bfloat16, sat=False), dist='PK_B32')
            S.vsts(row.grad_residual[off], S.vcvt(dr, T.bfloat16, sat=False), dist='PK_B32')
            ggate = S.vmul(dr, x, vec_full)
            S.vsts(row.grad_gate[off], S.vcvt(ggate, T.bfloat16, sat=False), dist='PK_B32')
            if has_gate_bias:
                S.vsts(row.acc_gate_bias[off], S.vadd(S.vld(row.acc_gate_bias[off]), ggate, vec_full))

    return modulation_sweep, input_gate_grad_sweep


def _define_row_copies(hidden: int, has_gate_bias: bool, has_scale_bias: bool):
    """Macros moving one row between GM and the staged UB buffers."""

    @T.macro
    def copy_row_in(grad_norm_out, grad_residual_out, x_in, residual, gate, scale, task, row):
        T.copy(grad_norm_out[task, :hidden], row.grad_norm[:hidden], l2_cache_ctrl=_LOAD_L2_HINT)
        T.copy(grad_residual_out[task, :hidden], row.grad_residual_out[:hidden], l2_cache_ctrl=_LOAD_L2_HINT)
        T.copy(x_in[task, :hidden], row.x[:hidden], l2_cache_ctrl=_LOAD_L2_HINT)
        T.copy(residual[task, :hidden], row.residual[:hidden], l2_cache_ctrl=_LOAD_L2_HINT)
        T.copy(gate[task, :hidden], row.gate[:hidden], l2_cache_ctrl=_LOAD_L2_HINT)
        T.copy(scale[task, :hidden], row.scale[:hidden], l2_cache_ctrl=_LOAD_L2_HINT)

    @T.macro
    def copy_row_out(grad_input, grad_residual, grad_gate, grad_scale, grad_shift, task, row):
        T.copy(row.grad_input[:hidden], grad_input[task, :hidden], l2_cache_ctrl=_STORE_L2_HINT)
        T.copy(row.grad_residual[:hidden], grad_residual[task, :hidden], l2_cache_ctrl=_STORE_L2_HINT)
        T.copy(row.grad_gate[:hidden], grad_gate[task, :hidden], l2_cache_ctrl=_STORE_L2_HINT)
        T.copy(row.grad_scale[:hidden], grad_scale[task, :hidden], l2_cache_ctrl=_STORE_L2_HINT)
        # grad_shift is bit-identical to grad_norm_out: copy the loaded row without a cast.
        T.copy(row.grad_norm[:hidden], grad_shift[task, :hidden], l2_cache_ctrl=_STORE_L2_HINT)

    return copy_row_in, copy_row_out


@tilelang.jit(
    out_idx=None,
    pass_configs={
        tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def get_fused_dit_gate_residual_layernorm_scale_shift_bwd_kernel(
    hidden: int,
    gss_row_stride: int,
    has_gate_bias: bool,
    has_scale_bias: bool,
    has_shift_bias: bool,
    eps: float,
    num_cores: int,
    num_stages: int,
):
    """Build the per-row backward kernel.

    Every core walks a persistent sequence of rows. Each row is processed in four sweeps of
    64-wide vector instructions:

    1. ``r = fp32(x) * (fp32(gate) + gate_bias) + fp32(residual)`` and the row sum, giving the mean.
    2. The sum of ``(r - mean)^2``, giving ``rstd`` (two-pass variance).
    3. ``x_hat``, ``grad_scale``, the per-core scale/shift bias-gradient accumulation and the
       row sums of ``gh`` and ``gh * x_hat``; ``x_hat`` and ``gh`` stay in UB for the last sweep.
    4. ``grad_input``, ``grad_residual``, ``grad_gate`` and the gate-bias accumulation.

    The fp32 partial sums of the bias gradients are written to ``grad_bias_partial[core_id]``.
    """
    _check_args(hidden, num_cores, num_stages)
    has_gate_bias = bool(has_gate_bias)
    has_scale_bias = bool(has_scale_bias)
    has_shift_bias = bool(has_shift_bias)
    has_any_bias = has_gate_bias or has_scale_bias or has_shift_bias

    # int64 keeps the Persistent loop bound ``num_rows + num_cores - 1`` from overflowing int32.
    num_rows = T.dynamic('num_rows', 'int64')
    num_vec = hidden // _VEC
    inv_hidden = 1.0 / hidden
    gate_residual_sum, centered_square_sum = _define_stat_sweeps(hidden, has_gate_bias)
    modulation_sweep, input_gate_grad_sweep = _define_grad_sweeps(hidden, has_gate_bias, has_scale_bias, has_shift_bias)
    copy_row_in, copy_row_out = _define_row_copies(hidden, has_gate_bias, has_scale_bias)

    @T.macro
    def zero_accumulators(row):
        with T.SimdVF():
            vec_full = S.pset(32, 'PAT_ALL')
            zero = S.vdup(0.0, T.float32, vec_full)
            for vec in range(num_vec):
                off = vec * _VEC
                if has_gate_bias:
                    S.vsts(row.acc_gate_bias[off], zero)
                if has_scale_bias:
                    S.vsts(row.acc_scale_bias[off], zero)
                if has_shift_bias:
                    S.vsts(row.acc_shift_bias[off], zero)

    @T.macro
    def compute_row(row):
        with T.SimdVF():
            vec_full = S.pset(32, 'PAT_ALL')
            one = S.vdup(1.0, T.float32, vec_full)
            S.vsts(row.stats[0], S.vdupv(S.vcadd(gate_residual_sum(row)), vec_full), dist='ONEPT_B32')
            S.mem_bar('VST_VLD')
            mean = S.vmuls(S.vld(row.stats[0], dist='BRC_B32'), inv_hidden)
            S.vsts(row.stats[1], S.vdupv(S.vcadd(centered_square_sum(row, mean)), vec_full), dist='ONEPT_B32')
            S.mem_bar('VST_VLD')
            var = S.vmuls(S.vld(row.stats[1], dist='BRC_B32'), inv_hidden)
            rstd = S.vdiv(one, S.vsqrt(S.vadds(var, eps)))
            modulation_sweep(row, mean, rstd)
            S.mem_bar('VST_VLD')
            k1 = S.vmuls(S.vld(row.stats[2], dist='BRC_B32'), inv_hidden)
            k2 = S.vmuls(S.vld(row.stats[3], dist='BRC_B32'), inv_hidden)
            input_gate_grad_sweep(row, rstd, k1, k2)

    grid_cores = min(num_cores, num_vec)

    @T.macro
    def reduce_bias_grad_slice(partial, kind: int, vec, grad_bias, row):
        begin = vec * _VEC
        end = begin + _VEC
        with T.SimdVF():
            vec_full = S.pset(32, 'PAT_ALL')
            S.vsts(row.gh[0], S.vdup(0.0, T.float32, vec_full))
        for c in T.serial(num_cores):
            T.copy(partial[c, kind, begin:end], row.xhat[0:_VEC], l2_cache_ctrl=_LOAD_L2_HINT)
            with T.SimdVF():
                vec_full = S.pset(32, 'PAT_ALL')
                S.vsts(row.gh[0], S.vadd(S.vld(row.gh[0]), S.vld(row.xhat[0]), vec_full))
        T.copy(row.gh[0:_VEC], grad_bias[begin:end])

    @T.macro
    def reduce_bias_grads(partial, grad_gate_bias, grad_scale_bias, grad_shift_bias, row, core_id):
        T.ascend_pipe_barrier('PIPE_MTE3')
        T.ascend_sync_inter_arrive('PIPE_MTE3', 0)
        T.ascend_sync_inter_wait('PIPE_S', 0)
        if core_id < grid_cores:
            for idx in T.serial(T.ceildiv(num_vec - core_id, grid_cores)):
                vec = core_id + idx * grid_cores
                if has_gate_bias:
                    reduce_bias_grad_slice(partial, 0, vec, grad_gate_bias, row)
                if has_scale_bias:
                    reduce_bias_grad_slice(partial, 1, vec, grad_scale_bias, row)
                if has_shift_bias:
                    reduce_bias_grad_slice(partial, 2, vec, grad_shift_bias, row)

    @T.prim_func
    def fused_dit_gate_residual_layernorm_scale_shift_bwd_kernel(
        grad_norm_out: T.Tensor[(num_rows, hidden), T.bfloat16],
        grad_residual_out: T.Tensor[(num_rows, hidden), T.bfloat16],
        x_in: T.Tensor[(num_rows, hidden), T.bfloat16],
        residual: T.Tensor[(num_rows, hidden), T.bfloat16],
        gate: T.StridedTensor[(num_rows, hidden), (gss_row_stride, 1), T.bfloat16],
        scale: T.StridedTensor[(num_rows, hidden), (gss_row_stride, 1), T.bfloat16],
        gate_bias: T.Tensor[(hidden,), T.float32],
        scale_bias: T.Tensor[(hidden,), T.float32],
        grad_bias_partial: T.Tensor[(num_cores, 3, hidden), T.float32],
        *,
        grad_input: T.Tensor[(num_rows, hidden), T.bfloat16],
        grad_residual: T.Tensor[(num_rows, hidden), T.bfloat16],
        grad_gate: T.Tensor[(num_rows, hidden), T.bfloat16],
        grad_scale: T.Tensor[(num_rows, hidden), T.bfloat16],
        grad_shift: T.Tensor[(num_rows, hidden), T.bfloat16],
        grad_gate_bias: T.Tensor[(hidden,), T.float32],
        grad_scale_bias: T.Tensor[(hidden,), T.float32],
        grad_shift_bias: T.Tensor[(hidden,), T.float32],
    ):
        with T.Kernel(num_cores) as core_id:
            row = _alloc_row_buffers(hidden, has_gate_bias, has_scale_bias, has_shift_bias)
            versions = {buf: num_stages for buf in row[:10] if buf is not None}
            T.annotate_buffer_versions(versions)

            if has_gate_bias:
                T.copy(gate_bias[:hidden], row.gate_bias[:hidden])
            if has_scale_bias:
                T.copy(scale_bias[:hidden], row.scale_bias[:hidden])
            if has_any_bias:
                zero_accumulators(row)

            for task in T.Persistent([num_rows], num_cores, core_id, group_size=1, num_stages=num_stages):
                copy_row_in(grad_norm_out, grad_residual_out, x_in, residual, gate, scale, task, row)
                compute_row(row)
                copy_row_out(grad_input, grad_residual, grad_gate, grad_scale, grad_shift, task, row)

            if has_gate_bias:
                T.copy(row.acc_gate_bias[:hidden], grad_bias_partial[core_id, 0, :hidden], l2_cache_ctrl=_STORE_L2_HINT)
            if has_scale_bias:
                T.copy(
                    row.acc_scale_bias[:hidden], grad_bias_partial[core_id, 1, :hidden], l2_cache_ctrl=_STORE_L2_HINT
                )
            if has_shift_bias:
                T.copy(
                    row.acc_shift_bias[:hidden], grad_bias_partial[core_id, 2, :hidden], l2_cache_ctrl=_STORE_L2_HINT
                )

            if has_any_bias:
                reduce_bias_grads(grad_bias_partial, grad_gate_bias, grad_scale_bias, grad_shift_bias, row, core_id)

    return fused_dit_gate_residual_layernorm_scale_shift_bwd_kernel
