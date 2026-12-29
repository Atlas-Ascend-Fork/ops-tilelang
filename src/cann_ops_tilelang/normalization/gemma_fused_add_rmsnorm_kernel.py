# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""TileLang Ascend kernel for the Gemma fused add + RMSNorm operator."""

from __future__ import annotations

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

from cann_ops_tilelang.utils import ceil_div

_UB_BUDGET_BYTES = 240 * 1024
_VECTOR_LANES = 64
_MAX_BLOCK_M = 4
_DTYPE_BYTES = {'float32': 4, 'float16': 2, 'bfloat16': 2}


def pad_to_vector_lanes(d: int) -> int:
    """Round a hidden size up to a multiple of the SIMD vector length."""

    return ceil_div(d, _VECTOR_LANES) * _VECTOR_LANES


def derive_tiling(d: int, dtype_bytes: int) -> tuple[int, int]:
    """Return (block_m upper bound, num_stages) for one row tile under the UB budget.

    Rows are double-buffered when two versions fit; very wide rows fall back to a single version.
    """

    if d <= 0 or dtype_bytes <= 0:
        raise ValueError(f'hidden dim and dtype_bytes must be positive, got {d} and {dtype_bytes}')
    resident = d * dtype_bytes + d * 4
    row_bytes = 4 * d * dtype_bytes
    bm_ub = 0
    for candidate in range(_MAX_BLOCK_M, 0, -1):
        if resident + 2 * row_bytes * candidate <= _UB_BUDGET_BYTES:
            bm_ub = candidate
            break
    if bm_ub < 1:
        if resident + row_bytes > _UB_BUDGET_BYTES:
            raise ValueError(f'hidden dim {d} does not fit the UB budget with dtype_bytes={dtype_bytes}')
        return 1, 1
    num_stages = 2
    if bm_ub == 1 and resident + 3 * row_bytes <= _UB_BUDGET_BYTES:
        num_stages = 3
    return bm_ub, num_stages


@tilelang.jit(
    out_idx=None,
    pass_configs={
        tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    },
)
def get_gemma_fused_add_rmsnorm_kernel(
    num_tokens: int,
    d: int,
    dtype: str,
    eps: float,
    block_m: int,
    num_stages: int,
    num_cores: int,
):
    """Build the TileLang kernel for one Gemma fused add + RMSNorm configuration."""
    if min(num_tokens, d, block_m, num_cores) <= 0:
        raise ValueError(
            f'num_tokens, d, block_m and num_cores must be positive, got {num_tokens}, {d}, {block_m}, {num_cores}'
        )
    inv_d = d**-1
    is_16bit = dtype in ('float16', 'bfloat16')
    tl_dtype = T.float32 if dtype == 'float32' else (T.float16 if dtype == 'float16' else T.bfloat16)
    # Buffers are padded to whole SIMD vectors. When d is not a multiple of the vector length, the last
    # vector of each row is a tail block whose lanes beyond d are masked out; the padding is never copied
    # back to global memory.
    padded_d = pad_to_vector_lanes(d)
    num_vecs = ceil_div(padded_d, _VECTOR_LANES)
    tail_valid = d - (num_vecs - 1) * _VECTOR_LANES
    tail_off = (num_vecs - 1) * _VECTOR_LANES
    num_tasks = ceil_div(num_tokens, block_m)
    full_tiles = num_tokens == ceil_div(num_tokens, block_m) * block_m
    # T.Persistent keeps its wave count and pipelined loop bound in the domain dtype, and the pipeline
    # pass can extend the loop bound by an op-specific stage difference; use int64 so task indices and
    # guards never overflow int32 for very large token counts.
    task_domain = T.cast(num_tasks, T.int64)

    @T.macro
    def load_as_f32(buf, r, off: int):
        """Load one SIMD vector from UB and widen 16-bit data to float32."""
        if is_16bit:
            return S.vcvt(S.vld(buf[r, off], dist='UNPK_B16'), T.float32, part=0)
        return S.vld(buf[r, off])

    @T.macro
    def add_rows(xb, rb, r, off: int, mask):
        """Add the x and residual vectors at one vector offset."""
        return S.vadd(load_as_f32(xb, r, off), load_as_f32(rb, r, off), mask)

    @T.macro
    def add_tail_rows(xb, rb, r, off: int, tail_invalid, zero):
        """Add the tail vectors and zero the lanes at or beyond the valid hidden size."""
        return S.vsel(zero, S.vadd(load_as_f32(xb, r, off), load_as_f32(rb, r, off)), tail_invalid)

    @T.macro
    def store_as_dtype(buf, r, off: int, v):
        """Round a float32 vector to the output dtype and store it to UB."""
        if is_16bit:
            S.vsts(buf[r, off], S.vcvt(v, tl_dtype, sat=False), dist='PK_B32')
        else:
            S.vsts(buf[r, off], v)

    @T.macro
    def load_vec_as_f32(buf, off: int):
        """Load one SIMD vector from a 1D UB buffer and widen 16-bit data to float32."""
        if is_16bit:
            return S.vcvt(S.vld(buf[off], dist='UNPK_B16'), T.float32, part=0)
        return S.vld(buf[off])

    @T.macro
    def store_masked_as_dtype(buf, r, off, v, mask):
        """Round a float32 vector to the output dtype and store it under a lane mask."""
        if is_16bit:
            S.vsts(buf[r, off], S.vcvt(v, tl_dtype), mask=mask, dist='PK_B32')
        else:
            S.vsts(buf[r, off], v, mask=mask)

    @T.macro
    def store_masked_1d(buf, off, v, mask):
        """Round a float32 vector to the output dtype and store a 1D UB vector under a lane mask."""
        if is_16bit:
            S.vsts(buf[off], S.vcvt(v, tl_dtype), mask=mask, dist='PK_B32')
        else:
            S.vsts(buf[off], v, mask=mask)

    @T.macro
    def prepare_weight_vf(weight_ub, w32_ub):
        """Widen and increment the weight vector once per core."""
        mask_w = S.pset(32, 'PAT_ALL')
        tail_invalid_w = S.vcmps(S.vci(0, T.int32), tail_valid, op='ge')
        zero_w = S.vdup(0.0, T.float32, mask_w)
        if padded_d > d:
            store_masked_1d(weight_ub, tail_off, zero_w, tail_invalid_w)
            S.mem_bar('VST_VLD')
        for vec in range(num_vecs):
            off_w = vec * _VECTOR_LANES
            w_vec = load_vec_as_f32(weight_ub, off_w)
            S.vsts(w32_ub[off_w], S.vadds(w_vec, 1.0))

    @T.macro
    def zero_tail_rows(x_ub, r_ub, valid_rows):
        """Zero the lanes at or beyond the valid hidden size in each row's tail vector."""
        mask_rows = S.pset(32, 'PAT_ALL')
        tail_invalid_rows = S.vcmps(S.vci(0, T.int32), tail_valid, op='ge')
        zero_rows = S.vdup(0.0, T.float32, mask_rows)
        if padded_d > d:
            for r_zero in T.serial(valid_rows):
                store_masked_as_dtype(x_ub, r_zero, tail_off, zero_rows, tail_invalid_rows)
                store_masked_as_dtype(r_ub, r_zero, tail_off, zero_rows, tail_invalid_rows)
            S.mem_bar('VST_VLD')

    @T.macro
    def add_and_reduce_rows(x_ub, r_ub, ro_ub, stats_ub, valid_rows):
        """Compute x + residual, store the residual output, and accumulate sum of squares."""
        mask_rows = S.pset(32, 'PAT_ALL')
        tail_invalid_rows = S.vcmps(S.vci(0, T.int32), tail_valid, op='ge')
        zero_rows = S.vdup(0.0, T.float32, mask_rows)
        for r_add in T.serial(valid_rows):
            acc = S.alloc_var(T.float32)
            acc = zero_rows
            for vec in range(num_vecs - 1):
                off_add = vec * _VECTOR_LANES
                v_add = add_rows(x_ub, r_ub, r_add, off_add, mask_rows)
                store_as_dtype(ro_ub, r_add, off_add, v_add)
                acc = S.vadd(acc, S.vmul(v_add, v_add, mask_rows), mask_rows)
            v_tail_add = add_tail_rows(x_ub, r_ub, r_add, tail_off, tail_invalid_rows, zero_rows)
            store_as_dtype(ro_ub, r_add, tail_off, v_tail_add)
            acc = S.vadd(acc, S.vmul(v_tail_add, v_tail_add, mask_rows), mask_rows)
            S.vsts(stats_ub[r_add, 0], S.vdupv(S.vcadd(acc, mask_rows), mask_rows), dist='ONEPT_B32')

    @T.macro
    def normalize_rows(x_ub, r_ub, y_ub, w32_ub, stats_ub, valid_rows):
        """Normalize each row by its RMS and apply the incremented weight."""
        S.mem_bar('VST_VLD')
        mask_rows = S.pset(32, 'PAT_ALL')
        tail_invalid_rows = S.vcmps(S.vci(0, T.int32), tail_valid, op='ge')
        zero_rows = S.vdup(0.0, T.float32, mask_rows)
        for r_norm in T.serial(valid_rows):
            total_sq = S.vld(stats_ub[r_norm, 0], dist='BRC_B32')
            rstd = S.vdiv(
                S.vdup(1.0, T.float32, mask_rows),
                S.vsqrt(S.vadds(S.vmuls(total_sq, inv_d, mask_rows), eps, mask_rows), mask_rows),
            )
            for vec in range(num_vecs - 1):
                off_norm = vec * _VECTOR_LANES
                v_norm = add_rows(x_ub, r_ub, r_norm, off_norm, mask_rows)
                y_norm = S.vmul(S.vmul(v_norm, rstd, mask_rows), S.vld(w32_ub[off_norm]), mask_rows)
                store_as_dtype(y_ub, r_norm, off_norm, y_norm)
            v_tail_norm = add_tail_rows(x_ub, r_ub, r_norm, tail_off, tail_invalid_rows, zero_rows)
            y_tail = S.vmul(S.vmul(v_tail_norm, rstd, mask_rows), S.vld(w32_ub[tail_off]), mask_rows)
            store_as_dtype(y_ub, r_norm, tail_off, y_tail)

    @T.prim_func
    def _gemma_fused_add_rmsnorm(
        inp: T.Tensor((num_tokens, d), dtype),
        residual: T.Tensor((num_tokens, d), dtype),
        weight: T.Tensor((d,), dtype),
    ) -> None:
        with T.Kernel(num_cores) as core_id:
            weight_ub = T.alloc_shared((padded_d,), dtype)
            w32_ub = T.alloc_shared((padded_d,), 'float32')
            x_ub = T.alloc_shared((block_m, padded_d), dtype)
            r_ub = T.alloc_shared((block_m, padded_d), dtype)
            ro_ub = T.alloc_shared((block_m, padded_d), dtype)
            y_ub = T.alloc_shared((block_m, padded_d), dtype)
            stats_ub = T.alloc_shared((block_m, 1), 'float32')
            T.annotate_buffer_versions({x_ub: num_stages, r_ub: num_stages, ro_ub: num_stages, y_ub: num_stages})

            T.copy(weight[:d], weight_ub[:d])
            with T.SimdVF():
                prepare_weight_vf(weight_ub, w32_ub)

            for task_id in T.Persistent(
                [task_domain],
                num_cores,
                core_id,
                group_size=1,
                num_stages=num_stages,
                annotations={'enable_offset': True},
            ):
                row_base = T.cast(task_id, T.int64) * block_m
                valid_rows = (
                    block_m
                    if full_tiles
                    else T.cast(T.min(T.cast(block_m, T.int64), T.cast(num_tokens, T.int64) - row_base), T.int32)
                )
                row_end = row_base + valid_rows
                T.copy(inp[row_base:row_end, :d], x_ub[:valid_rows, :d])
                T.copy(residual[row_base:row_end, :d], r_ub[:valid_rows, :d])

                with T.SimdVF():
                    zero_tail_rows(x_ub, r_ub, valid_rows)
                    add_and_reduce_rows(x_ub, r_ub, ro_ub, stats_ub, valid_rows)
                    normalize_rows(x_ub, r_ub, y_ub, w32_ub, stats_ub, valid_rows)

                T.copy(y_ub[:valid_rows, :d], inp[row_base:row_end, :d], l2_cache_ctrl='NORMAL_FV')
                T.copy(ro_ub[:valid_rows, :d], residual[row_base:row_end, :d], l2_cache_ctrl='NORMAL_FV')

    return _gemma_fused_add_rmsnorm
