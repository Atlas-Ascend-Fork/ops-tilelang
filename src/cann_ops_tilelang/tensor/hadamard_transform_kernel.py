# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

from functools import cache

import tilelang
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S

CUBE_TILE_ROWS = 256
CUBE_MIN_BLOCKS_PER_CORE = 16


def _default_target_key():
    return str(tilelang.env.get_default_target())


def _compile(program, automatic):
    return tilelang.compile(
        program,
        pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: automatic},
    )


def _simd_shape(rank):
    if rank == 2:
        n = T.dynamic('n', dtype='int64')
        return (n, 128), n
    batch = T.dynamic('batch', dtype='int64')
    length = T.dynamic('length', dtype='int64')
    if rank == 3:
        return (batch, length, 128), batch * length
    heads = T.dynamic('heads', dtype='int64')
    return (batch, length, heads, 128), batch * length * heads


def _paired_rows_macro(dtype):
    @T.macro
    def compute_paired_rows(x_ub, y_ub, scale, first_row, group_size):
        values = S.alloc_local((2 * group_size,), T.float32)
        for member in T.unroll(group_size, explicit=True):
            packed = S.vld(x_ub[first_row + member, 0])
            even = S.vcvt(packed, T.float32, part=0)
            odd = S.vcvt(packed, T.float32, part=1)
            values[2 * member] = S.vadd(even, odd)
            values[2 * member + 1] = S.vsub(even, odd)
        for _ in T.unroll(6, explicit=True):
            for member in T.unroll(group_size, explicit=True):
                lo, hi = S.vdintlv(values[2 * member], values[2 * member + 1])
                values[2 * member] = S.vadd(lo, hi)
                values[2 * member + 1] = S.vsub(lo, hi)
        for member in T.unroll(group_size, explicit=True):
            out_lo = S.vcvt(S.vmuls(values[2 * member], scale), dtype, part=0, sat=False)
            out_hi = S.vcvt(S.vmuls(values[2 * member + 1], scale), dtype, part=0, sat=False)
            S.vsts(y_ub[first_row + member, 0], out_lo, dist='PK_B32')
            S.vsts(y_ub[first_row + member, 64], out_hi, dist='PK_B32')

    return compute_paired_rows


def _paired_tile_macro(dtype):
    compute_paired_rows = _paired_rows_macro(dtype)

    @T.macro
    def compute_paired_tile(x_ub, y_ub, scale, count):
        with T.SimdVF():
            for group in T.serial(count // 4):
                compute_paired_rows(x_ub, y_ub, scale, 4 * group, 4)
            for tail in T.serial(count % 4):
                compute_paired_rows(x_ub, y_ub, scale, count - count % 4 + tail, 1)

    return compute_paired_tile


def _shuffle_row_macro(dtype):
    @T.macro
    def compute_shuffle_row(x_ub, y_ub, scale, row, lane):
        packed = S.vld(x_ub[row, 0])
        even = S.vcvt(packed, T.float32, part=0)
        odd = S.vcvt(packed, T.float32, part=1)
        values = S.alloc_local((2,), T.float32)
        values[0] = S.vadd(even, odd)
        values[1] = S.vsub(even, odd)
        for stage in T.unroll(6, explicit=True):
            distance = 1 << stage
            indices = S.vxor(lane, S.vdup(distance, T.uint32))
            low = S.vcmps(S.vand(lane, S.vdup(distance, T.uint32)), 0, op='eq')
            for parity in T.unroll(2, explicit=True):
                partner = S.vselr(values[parity], indices)
                values[parity] = S.vsel(
                    S.vadd(values[parity], partner),
                    S.vsub(partner, values[parity]),
                    low,
                )
        out_even = S.vcvt(S.vmuls(values[0], scale), dtype, part=0, sat=False)
        out_odd = S.vcvt(S.vmuls(values[1], scale), dtype, part=1, sat=False)
        merged = S.vor(T.reinterpret(out_even, 'uint16x128'), T.reinterpret(out_odd, 'uint16x128'))
        S.vsts(y_ub[row, 0], T.reinterpret(merged, dtype + 'x128'))

    return compute_shuffle_row


def _shuffle_tile_macro(dtype):
    compute_shuffle_row = _shuffle_row_macro(dtype)

    @T.macro
    def compute_shuffle_tile(x_ub, y_ub, scale, count):
        with T.SimdVF():
            lane = T.reinterpret(S.vci(0, T.int32), 'uint32x64')
            for row in T.serial(count):
                compute_shuffle_row(x_ub, y_ub, scale, row, lane)

    return compute_shuffle_tile


@T.macro
def _simd_two_sum(dst, first, second):
    total = S.vadd(first, second)
    delta = S.vsub(total, first)
    err = S.vadd(S.vsub(first, S.vsub(total, delta)), S.vsub(second, delta))
    dst[0] = total
    dst[1] = err


@T.macro
def _simd_fp16_step(v_hi, v_lo, tmp):
    a_hi, b_hi = S.vdintlv(v_hi[0], v_hi[1])
    a_lo, b_lo = S.vdintlv(v_lo[0], v_lo[1])
    _simd_two_sum(tmp, a_hi, b_hi)
    _simd_two_sum(tmp, tmp[0], S.vadd(tmp[1], S.vadd(a_lo, b_lo)))
    v_hi[0] = tmp[0]
    v_lo[0] = tmp[1]
    _simd_two_sum(tmp, a_hi, S.vneg(b_hi))
    _simd_two_sum(tmp, tmp[0], S.vadd(tmp[1], S.vsub(a_lo, b_lo)))
    v_hi[1] = tmp[0]
    v_lo[1] = tmp[1]


@T.macro
def _simd_fp16_scale(dst, s_hi, s_lo, scale, scale_vec, zero_vec):
    all_lanes = S.pset(32)
    prod = S.vmuls(s_hi, scale)
    in_range = S.vcmps(S.vmax(prod, S.vneg(prod)), 65536.0, op='le')
    prod_s = S.vsel(prod, zero_vec, in_range)
    hi_s = S.vsel(s_hi, zero_vec, in_range)
    lo_s = S.vsel(s_lo, zero_vec, in_range)
    acc = S.alloc_local((2,), T.float32)
    acc[0] = hi_s
    S.vmadd(acc[0], scale_vec, S.vneg(prod_s))
    prod2 = S.vmuls(lo_s, scale)
    acc[1] = lo_s
    S.vmadd(acc[1], scale_vec, S.vneg(prod2))
    r1 = S.alloc_local((2,), T.float32)
    r2 = S.alloc_local((2,), T.float32)
    u = S.alloc_local((2,), T.float32)
    w = S.alloc_local((2,), T.float32)
    res = S.alloc_local((2,), T.float32)
    _simd_two_sum(r1, prod_s, acc[0])
    _simd_two_sum(r2, r1[0], prod2)
    _simd_two_sum(u, r1[1], r2[1])
    _simd_two_sum(w, u[0], acc[1])
    _simd_two_sum(res, r2[0], w[0])
    tail = S.vadd(res[1], S.vadd(u[1], w[1]))
    clamp_pos = S.pand(S.vcmps(res[0], 65520.0, op='eq'), S.vcmps(tail, 0.0, op='lt'), all_lanes)
    clamp_neg = S.pand(S.vcmps(res[0], -65520.0, op='eq'), S.vcmps(tail, 0.0, op='gt'), all_lanes)
    guarded = S.vsel(S.vdup(65504.0, T.float32), res[0], clamp_pos)
    guarded = S.vsel(S.vdup(-65504.0, T.float32), guarded, clamp_neg)
    dst[0] = S.vsel(guarded, prod, in_range)


@T.macro
def _simd_fp16_row(x_ub, y_ub, scale, row, scale_vec, zero_vec):
    v_hi = S.alloc_local((2,), T.float32)
    v_lo = S.alloc_local((2,), T.float32)
    tmp = S.alloc_local((2,), T.float32)
    out_f = S.alloc_local((1,), T.float32)
    packed = S.vld(x_ub[row, 0])
    even = S.vcvt(packed, T.float32, part=0)
    odd = S.vcvt(packed, T.float32, part=1)
    _simd_two_sum(tmp, even, odd)
    v_hi[0] = tmp[0]
    v_lo[0] = tmp[1]
    _simd_two_sum(tmp, even, S.vneg(odd))
    v_hi[1] = tmp[0]
    v_lo[1] = tmp[1]
    for _ in T.serial(6):
        _simd_fp16_step(v_hi, v_lo, tmp)
    _simd_fp16_scale(out_f, v_hi[0], v_lo[0], scale, scale_vec, zero_vec)
    S.vsts(y_ub[row, 0], S.vcvt(out_f[0], T.float16, part=0, sat=False), dist='PK_B32')
    _simd_fp16_scale(out_f, v_hi[1], v_lo[1], scale, scale_vec, zero_vec)
    S.vsts(y_ub[row, 64], S.vcvt(out_f[0], T.float16, part=0, sat=False), dist='PK_B32')


def _fp16_tile_macro():
    @T.macro
    def compute_fp16_tile(x_ub, y_ub, scale, count):
        with T.SimdVF():
            scale_vec = S.vdup(scale, T.float32)
            zero_vec = S.vdup(0.0, T.float32)
            for row in T.serial(count):
                _simd_fp16_row(x_ub, y_ub, scale, row, scale_vec, zero_vec)

    return compute_fp16_tile


@cache
def _simd128_compiled(spec, target_key):
    _ = target_key
    dtype, cores, rows, rank, mode = spec
    shape, n = _simd_shape(rank)
    if dtype == 'float16':
        compute_tile = _fp16_tile_macro()
    elif mode == 'paired':
        compute_tile = _paired_tile_macro(dtype)
    else:
        compute_tile = _shuffle_tile_macro(dtype)

    @T.prim_func
    def hadamard_simd128_kernel(
        x_input: T.Tensor(shape, dtype),
        y_output: T.Tensor(shape, dtype),
        scale: T.float32,
    ):
        x_rows = T.reshape(x_input, (n, 128))
        y_rows = T.reshape(y_output, (n, 128))
        with T.Kernel(cores) as core:
            x_ub = T.alloc_shared((rows, 128), dtype)
            y_ub = T.alloc_shared((rows, 128), dtype)
            T.annotate_buffer_versions({x_ub: 2, y_ub: 2})
            for wave in T.Pipelined(T.ceildiv(n, cores * rows), num_stages=2):
                start = (wave * cores + core) * rows
                if start < n:
                    count = T.min(T.int64(rows), n - start)
                    T.copy(x_rows[slice(start, start + count), :], x_ub[:count, :])
                    compute_tile(x_ub, y_ub, scale, count)
                    T.copy(y_ub[:count, :], y_rows[slice(start, start + count), :])

    return _compile(hadamard_simd128_kernel, True)


def get_hadamard_simd128_paired_kernel(dtype, cores, rows, rank):
    return _simd128_compiled((dtype, cores, rows, rank, 'paired'), _default_target_key())


def get_hadamard_simd128_shuffle_kernel(dtype, cores, rows, rank=2):
    return _simd128_compiled((dtype, cores, rows, rank, 'shuffle'), _default_target_key())


def _cube_scale_macro(tile):
    @T.macro
    def scale_and_store(temp_ub, out_ub, scale):
        with T.SimdVF():
            for row in T.serial(tile // 2):
                for part in T.unroll(2, explicit=True):
                    values = S.vld(temp_ub[row, part * 64])
                    scaled = S.vmuls(values, scale)
                    converted = S.vcvt(scaled, T.bfloat16, part=0, sat=False)
                    S.vsts(out_ub[row, part * 64], converted, dist='PK_B32')

    return scale_and_store


@cache
def _cube128_compiled(cores, tile, target_key):
    _ = target_key
    batch = T.dynamic('batch', dtype='int32')
    length = T.dynamic('length', dtype='int32')
    heads = T.dynamic('heads', dtype='int32')
    n = batch * length * heads
    shape = (batch, length, heads, 128)
    scale_and_store = _cube_scale_macro(tile)

    @T.prim_func
    def hadamard_cube128_kernel(
        x_input: T.Tensor(shape, T.bfloat16),
        signs: T.Tensor((128, 128), T.bfloat16),
        y_output: T.Tensor(shape, T.bfloat16),
        scale: T.float32,
    ):
        x_rows = T.reshape(x_input, (n, 128))
        y_rows = T.reshape(y_output, (n, 128))
        with T.Kernel(cores) as core:
            a_l1 = T.alloc_l1((tile, 128), T.bfloat16)
            w_l1 = T.alloc_l1((128, 128), T.bfloat16)
            c_l0 = T.alloc_l0c((tile, 128), T.float32)
            temp_ub = T.alloc_shared((tile // 2, 128), T.float32)
            out_ub = T.alloc_shared((tile // 2, 128), T.bfloat16)
            T.copy(signs, w_l1)
            for wave in T.Pipelined(T.ceildiv(n // tile, cores), num_stages=2):
                start = (wave * cores + core) * tile
                if start + tile <= n:
                    T.assume(start >= 0)
                    T.assume(start + tile <= n)
                    T.copy(x_rows[slice(start, start + tile), :], a_l1)
                    T.gemm(a_l1, w_l1, c_l0, transpose_B=True, clear_accum=True)
                    T.dual_copy(c_l0, temp_ub)
                    scale_and_store(temp_ub, out_ub, scale)
                    T.dual_copy(out_ub, y_rows[slice(start, start + tile), :])

    return _compile(hadamard_cube128_kernel, True)


def get_hadamard_cube128_kernel(cores):
    return _cube128_compiled(cores, CUBE_TILE_ROWS, _default_target_key())


@T.macro
def _pow2_u64(exp_i32):
    return T.cast(T.reinterpret('float32', T.cast(exp_i32 + T.int32(127), 'uint32') * T.uint32(8388608)), 'uint64')


@T.macro
def _simt_u64_edge_finite(val_i64, scale):
    bits = T.reinterpret('uint32', scale)
    exp_raw = T.cast((bits >> T.uint32(23)) & T.uint32(0xFF), 'int32')
    mant = T.alloc_var(T.uint64)
    mant = T.cast((bits & T.uint32(0x7FFFFF)) | T.uint32(0x800000), 'uint64')
    abs_v = T.alloc_var(T.uint64)
    abs_v = T.cast(T.if_then_else(val_i64 < T.int64(0), -val_i64, val_i64), 'uint64')
    p_lo = T.alloc_var(T.uint64)
    p_lo = (abs_v & T.uint64(0xFFFFFFFF)) * mant
    ph = T.alloc_var(T.uint64)
    ph = (abs_v >> T.uint64(32)) * mant + (p_lo >> T.uint64(32))
    prod_hi = ph >> T.uint64(32)
    prod_lo = ((ph & T.uint64(0xFFFFFFFF)) << T.uint64(32)) | (p_lo & T.uint64(0xFFFFFFFF))
    k = T.alloc_var(T.int32)
    k = T.int32(178) - exp_raw
    k_lo = T.max(T.min(k, T.int32(63)), T.int32(0))
    k_r = T.max(T.min(T.int32(64) - k, T.int32(63)), T.int32(0))
    k_hi = T.max(T.min(k - T.int32(64), T.int32(51)), T.int32(0))
    rhs_hi = T.if_then_else(
        k < T.int32(52),
        T.uint64(0),
        T.if_then_else(k < T.int32(64), T.uint64(4095) // _pow2_u64(k_r), T.uint64(4095) * _pow2_u64(k_hi)),
    )
    rhs_lo = T.if_then_else(k < T.int32(64), T.uint64(4095) * _pow2_u64(k_lo), T.uint64(0))
    lt_rhs = (prod_hi < rhs_hi) or ((prod_hi == rhs_hi) and (prod_lo < rhs_lo))
    return (k >= T.int32(116)) or ((k >= T.int32(0)) and lt_rhs)


@T.macro
def _cast_int64_to_fp16(val_i64, scale):
    inv24 = T.float32(2.0**-24)
    val = T.alloc_var(T.int64)
    val = val_i64
    hi_f = T.alloc_var(T.float32)
    hi_f = T.cast(val, 'float32')
    lo_f = T.cast(val - T.cast(hi_f, 'int64'), 'float32')
    p_hi = T.alloc_var(T.float32)
    p_hi = (hi_f * inv24) * scale
    res = T.alloc_var(T.float32)
    res = T.if_then_else(T.max(p_hi, -p_hi) <= T.float32(65536.0), p_hi + (lo_f * inv24) * scale, p_hi)
    abs_res = T.max(res, -res)
    if (abs_res >= T.float32(65512.0)) and (abs_res <= T.float32(65528.0)):
        pos_out = T.if_then_else(_simt_u64_edge_finite(val, scale), T.float32(65504.0), T.float32(65520.0))
        res = T.if_then_else(res < T.float32(0.0), -pos_out, pos_out)
    return T.cast(res, 'float16')


def _unit_row_macro(dtype):
    if dtype == 'float16':

        @T.macro
        def run_unit_fp16_row(x_input, y_output, row, scale):
            for _ in T.Parallel(1):
                val = T.cast(T.cast(x_input[row, 0], 'float32') * T.float32(16777216.0), 'int64')
                y_output[row, 0] = _cast_int64_to_fp16(val, scale)

        return run_unit_fp16_row

    @T.macro
    def run_unit_row(x_input, y_output, row, scale):
        for _ in T.Parallel(1):
            y_output[row, 0] = T.cast(T.cast(x_input[row, 0], 'float32') * scale, dtype)

    return run_unit_row


@cache
def _generic_unit_compiled(dtype, cores, target_key):
    _ = target_key
    n = T.dynamic('n', dtype='int64')
    run_unit_row = _unit_row_macro(dtype)

    @T.prim_func
    def hadamard_generic_unit_kernel(
        x_input: T.Tensor((n, 1), dtype),
        y_output: T.Tensor((n, 1), dtype),
        scale: T.float32,
    ):
        with T.Kernel(cores) as core, T.SimtVF(threads=32):
            for wave in T.serial(T.ceildiv(n, cores)):
                row = wave * cores + core
                if row < n:
                    run_unit_row(x_input, y_output, row, scale)

    return _compile(hadamard_generic_unit_kernel, False)


def _small_butterfly_macro(dtype, dim, levels):
    @T.macro
    def run_small_row(x_input, y_output, work, row, scale):
        for _ in T.Parallel(1):
            for col in T.serial(dim):
                work[col] = T.cast(x_input[row, col], 'float32')
            for stage in T.unroll(levels, explicit=True):
                distance = 1 << stage
                for pair in T.serial(dim // 2):
                    low = (pair // distance) * (2 * distance) + pair % distance
                    high = low + distance
                    first = work[low]
                    second = work[high]
                    work[low] = first + second
                    work[high] = first - second
            for col in T.serial(dim):
                y_output[row, col] = T.cast(work[col] * scale, dtype)

    return run_small_row


def _shared_butterfly_macro(dtype, dim, levels):
    @T.macro
    def run_shared_row(x_input, y_output, work, row, scale):
        for col in T.Parallel(dim):
            work[col] = T.cast(x_input[row, col], 'float32')
        T.sync_threads()
        distance = T.alloc_var(T.int32)
        distance = 1
        for _ in T.serial(levels):
            for pair in T.Parallel(dim // 2):
                low = (pair // distance) * (2 * distance) + pair % distance
                high = low + distance
                first = work[low]
                second = work[high]
                work[low] = first + second
                work[high] = first - second
            T.sync_threads()
            distance = distance * 2
        for col in T.Parallel(dim):
            y_output[row, col] = T.cast(work[col] * scale, dtype)
        T.sync_threads()

    return run_shared_row


def _fp16_stage_macro(half_pairs, threads):
    if half_pairs <= threads:

        @T.macro
        def run_fp16_stage_direct(work, distance):
            for pair in T.Parallel(half_pairs):
                low = (pair // distance) * (2 * distance) + pair % distance
                high = low + distance
                first = work[low]
                second = work[high]
                work[low] = first + second
                work[high] = first - second
            T.sync_threads()

        return run_fp16_stage_direct

    @T.macro
    def run_fp16_stage_chunked(work, distance):
        for blk in T.serial(half_pairs // threads):
            for tid in T.Parallel(threads):
                pair = blk * threads + tid
                low = (pair // distance) * (2 * distance) + pair % distance
                high = low + distance
                first = work[low]
                second = work[high]
                work[low] = first + second
                work[high] = first - second
        T.sync_threads()

    return run_fp16_stage_chunked


def _fp16_store_macro(size, threads):
    if size <= 256:

        @T.macro
        def store_fp16_direct(work, y_output, row, out_offset, scale):
            for col in T.Parallel(size):
                y_output[row, out_offset + col] = _cast_int64_to_fp16(work[col], scale)
            T.sync_threads()

        return store_fp16_direct

    @T.macro
    def store_fp16_chunked(work, y_output, row, out_offset, scale):
        for blk in T.serial(size // threads):
            for tid in T.Parallel(threads):
                col = blk * threads + tid
                y_output[row, out_offset + col] = _cast_int64_to_fp16(work[col], scale)
        T.sync_threads()

    return store_fp16_chunked


def _fp16_load_macro(size, threads):
    if size <= 256:

        @T.macro
        def load_fp16_direct(x_input, work, row):
            for col in T.Parallel(size):
                work[col] = T.cast(T.cast(x_input[row, col], 'float32') * T.float32(16777216.0), 'int64')
            T.sync_threads()

        return load_fp16_direct

    @T.macro
    def load_fp16_chunked(x_input, work, row):
        for blk in T.serial(size // threads):
            for tid in T.Parallel(threads):
                col = blk * threads + tid
                work[col] = T.cast(T.cast(x_input[row, col], 'float32') * T.float32(16777216.0), 'int64')
        T.sync_threads()

    return load_fp16_chunked


def _shared_fp16_split_load_macro(half_dim, threads):
    @T.macro
    def load_fp16_split(x_input, work, row, half_idx):
        for blk in T.serial(half_dim // threads):
            for tid in T.Parallel(threads):
                col = blk * threads + tid
                left = T.cast(T.cast(x_input[row, col], 'float32') * T.float32(16777216.0), 'int64')
                right = T.cast(T.cast(x_input[row, col + half_dim], 'float32') * T.float32(16777216.0), 'int64')
                work[col] = T.if_then_else(half_idx == 0, left + right, left - right)
        T.sync_threads()

    return load_fp16_split


def _shared_fp16_butterfly_macro(dim, threads):
    if dim == 32768:
        half_dim = 16384
        levels = 14
        load_split = _shared_fp16_split_load_macro(half_dim, threads)
        run_stage = _fp16_stage_macro(half_dim // 2, threads)
        store_half = _fp16_store_macro(half_dim, threads)

        @T.macro
        def run_fp16_split_row(x_input, y_output, work, row, scale):
            for half_idx in T.serial(2):
                load_split(x_input, work, row, half_idx)
                distance = T.alloc_var(T.int32)
                distance = 1
                for _ in T.serial(levels):
                    run_stage(work, distance)
                    distance = distance * 2
                store_half(work, y_output, row, half_idx * half_dim, scale)

        return run_fp16_split_row

    levels = dim.bit_length() - 1
    load_row = _fp16_load_macro(dim, threads)
    run_stage = _fp16_stage_macro(dim // 2, threads)
    store_half = _fp16_store_macro(dim, threads)

    @T.macro
    def run_fp16_shared_row(x_input, y_output, work, row, scale):
        load_row(x_input, work, row)
        distance = T.alloc_var(T.int32)
        distance = 1
        for _ in T.serial(levels):
            run_stage(work, distance)
            distance = distance * 2
        store_half(work, y_output, row, 0, scale)

    return run_fp16_shared_row


def _generic_row_spec(dtype, dim):
    if dtype == 'float16':
        work_dim = 16384 if dim == 32768 else dim
        threads = min(256, max(32, work_dim // 2))
        run_row = _shared_fp16_butterfly_macro(dim, threads)
        return work_dim, threads, T.alloc_shared, 'int64', run_row
    levels = dim.bit_length() - 1
    use_shared = dim >= 64
    threads = min(256, dim // 2) if use_shared else 32
    alloc_work = T.alloc_shared if use_shared else T.alloc_local
    run_row = _shared_butterfly_macro(dtype, dim, levels) if use_shared else _small_butterfly_macro(dtype, dim, levels)
    return dim, threads, alloc_work, 'float32', run_row


@cache
def _generic_row_compiled(dtype, dim, cores, target_key):
    _ = target_key
    n = T.dynamic('n', dtype='int64')
    work_dim, threads, alloc_work, work_dtype, run_row = _generic_row_spec(dtype, dim)

    @T.prim_func
    def hadamard_generic_kernel(
        x_input: T.Tensor((n, dim), dtype),
        y_output: T.Tensor((n, dim), dtype),
        scale: T.float32,
    ):
        with T.Kernel(cores) as core, T.SimtVF(threads=threads):
            work = alloc_work((work_dim,), work_dtype)
            for wave in T.serial(T.ceildiv(n, cores)):
                row = wave * cores + core
                if row < n:
                    run_row(x_input, y_output, work, row, scale)

    return _compile(hadamard_generic_kernel, False)


def get_hadamard_generic_kernel(dtype, dim, cores):
    target_key = _default_target_key()
    if dim == 1:
        return _generic_unit_compiled(dtype, cores, target_key)
    return _generic_row_compiled(dtype, dim, cores, target_key)
