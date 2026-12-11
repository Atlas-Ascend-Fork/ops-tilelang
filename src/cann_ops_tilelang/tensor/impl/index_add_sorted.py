# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import math

import tilelang
import tilelang.ascend.language as T

_PASS_CONFIGS = {
    tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: True,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}


def _make_wave_load_macro(cols: int, block_cols: int, exact_div: bool, num_col_blocks: int):
    static_vec64 = block_cols // 64
    align_rows = 8

    @T.macro
    def load_wave_chunk(sorted_dst, perm, dst_ub, perm_ub, task_info, out_meta):
        task = task_info[0]
        num_chunks = task_info[1]
        num_indices = task_info[2]
        ch = task // num_col_blocks
        cb = task % num_col_blocks
        col_start = cb * block_cols
        copy_len = block_cols if exact_div else T.min(block_cols, cols - col_start)
        v_iters = static_vec64 if exact_div else (copy_len // 64)
        s0 = T.cast((T.cast(ch, 'int64') * T.cast(num_indices, 'int64')) // T.cast(num_chunks, 'int64'), 'int32')
        s1 = T.cast((T.cast(ch + 1, 'int64') * T.cast(num_indices, 'int64')) // T.cast(num_chunks, 'int64'), 'int32')
        c_len = s1 - s0
        aligned_s0 = (s0 // align_rows) * align_rows
        ub_off = s0 - aligned_s0
        load_len = c_len + ub_off
        T.copy(sorted_dst[slice(aligned_s0, aligned_s0 + load_len)], dst_ub[:load_len])
        T.copy(perm[slice(aligned_s0, aligned_s0 + load_len)], perm_ub[:load_len])
        out_meta[0] = col_start
        out_meta[1] = copy_len
        out_meta[2] = v_iters
        out_meta[3] = s0
        out_meta[4] = s1
        out_meta[5] = c_len
        out_meta[6] = ub_off

    return load_wave_chunk


def _make_grid_bounds_macro(chunk_cap: int, cores_per_chunk: int, num_col_blocks: int, cores: int):
    @T.macro
    def init_grid_waves(core_id, num_indices, task_info):
        m32 = T.cast(num_indices, 'int32')
        raw_chunks = T.ceildiv(m32, chunk_cap)
        aligned_chunks = T.ceildiv(raw_chunks, cores_per_chunk) * cores_per_chunk
        num_chunks = T.min(m32, aligned_chunks)
        total_tasks = num_chunks * num_col_blocks
        my_waves = T.if_then_else(core_id < total_tasks, (total_tasks - 1 - core_id) // cores + 1, 0)
        task_info[1] = num_chunks
        task_info[2] = m32
        task_info[3] = my_waves

    return init_grid_waves


def _make_fp32_simd_macro(block_cols: int, exact_div: bool):
    use_unroll2 = exact_div and ((block_cols % 128) == 0)
    static_vec128 = block_cols // 128
    static_vec64 = block_cols // 64

    @T.macro
    def simd_add_fp32(acc, src_ub, v_iters):
        with T.SimdVF():
            mask = T.simd.pset(32)
            if use_unroll2:
                for vi in range(static_vec128):
                    a0 = T.simd.vld(acc[vi * 128])
                    a1 = T.simd.vld(acc[vi * 128 + 64])
                    b0 = T.simd.vld(src_ub[vi * 128])
                    b1 = T.simd.vld(src_ub[vi * 128 + 64])
                    T.simd.vsts(acc[vi * 128], T.simd.vadd(a0, b0, mask), mask)
                    T.simd.vsts(acc[vi * 128 + 64], T.simd.vadd(a1, b1, mask), mask)
            elif exact_div:
                for vi in range(static_vec64):
                    a0 = T.simd.vld(acc[vi * 64])
                    b0 = T.simd.vld(src_ub[vi * 64])
                    T.simd.vsts(acc[vi * 64], T.simd.vadd(a0, b0, mask), mask)
            else:
                for vi in T.serial(v_iters):
                    a0 = T.simd.vld(acc[vi * 64])
                    b0 = T.simd.vld(src_ub[vi * 64])
                    T.simd.vsts(acc[vi * 64], T.simd.vadd(a0, b0, mask), mask)

    @T.macro
    def accum_fp32_run(source, perm_ub, acc, src_ub, col_meta, start, length):
        col_start = col_meta[0]
        copy_len = col_meta[1]
        v_iters = col_meta[2]
        for k in T.Pipelined(length, num_stages=4):
            src_pos = perm_ub[start + k]
            T.copy(source[src_pos, slice(col_start, col_start + copy_len)], src_ub[:copy_len])
            simd_add_fp32(acc, src_ub, v_iters)

    return accum_fp32_run


def _make_fp32_scan_macros(index_dtype: str):
    @T.macro
    def scan_runs_fp32(dst_ub, ub_off, c_len, run_bufs, num_runs):
        run_dst, run_start, run_len = run_bufs
        num_runs[0] = 0
        cur_start = T.alloc_var('int32')
        cur_start = 0
        cur_d = T.alloc_var(index_dtype)
        cur_d = dst_ub[ub_off]
        for i in T.serial(1, c_len):
            nxt = dst_ub[ub_off + i]
            if nxt != cur_d:
                idx = num_runs[0]
                run_dst[idx] = cur_d
                run_start[idx] = ub_off + cur_start
                run_len[idx] = i - cur_start
                num_runs[0] = idx + 1
                cur_d = nxt
                cur_start = i
        last_idx = num_runs[0]
        run_dst[last_idx] = cur_d
        run_start[last_idx] = ub_off + cur_start
        run_len[last_idx] = c_len - cur_start
        num_runs[0] = last_idx + 1

    @T.macro
    def split_interior_runs(run_bufs, int_lo, int_hi, multi_bufs, single_bufs, counts):
        run_dst, run_start, run_len = run_bufs
        m_dst, m_start, m_len = multi_bufs
        s_dst, s_start = single_bufs
        counts[0] = 0
        counts[1] = 0
        for r in T.serial(int_lo, int_hi):
            rl = run_len[r]
            if rl == 1:
                s_idx = counts[1]
                s_dst[s_idx] = run_dst[r]
                s_start[s_idx] = run_start[r]
                counts[1] = s_idx + 1
            else:
                m_idx = counts[0]
                m_dst[m_idx] = run_dst[r]
                m_start[m_idx] = run_start[r]
                m_len[m_idx] = rl
                counts[0] = m_idx + 1

    return scan_runs_fp32, split_interior_runs


def _make_fp32_phase_macros(block_cols: int, exact_div: bool):
    accum_fp32_run = _make_fp32_simd_macro(block_cols, exact_div)

    @T.macro
    def run_fp32_interior(source, perm_ub, out, acc_pair, src_ub, multi_bufs, num_multi, col_meta):
        acc0, acc1 = acc_pair
        m_dst, m_start, m_len = multi_bufs
        col_start = col_meta[0]
        copy_len = col_meta[1]
        num_pairs = num_multi // 2
        for rp in T.serial(num_pairs):
            d_a = T.cast(m_dst[rp * 2], 'int64')
            d_b = T.cast(m_dst[rp * 2 + 1], 'int64')
            T.copy(out[d_a, slice(col_start, col_start + copy_len)], acc0[:copy_len])
            T.copy(out[d_b, slice(col_start, col_start + copy_len)], acc1[:copy_len])
            accum_fp32_run(source, perm_ub, acc0, src_ub, col_meta, m_start[rp * 2], m_len[rp * 2])
            T.copy(acc0[:copy_len], out[d_a, slice(col_start, col_start + copy_len)])
            accum_fp32_run(source, perm_ub, acc1, src_ub, col_meta, m_start[rp * 2 + 1], m_len[rp * 2 + 1])
            T.copy(acc1[:copy_len], out[d_b, slice(col_start, col_start + copy_len)])
        if num_multi - num_pairs * 2 != 0:
            odd = num_multi - 1
            d_o = T.cast(m_dst[odd], 'int64')
            T.copy(out[d_o, slice(col_start, col_start + copy_len)], acc0[:copy_len])
            accum_fp32_run(source, perm_ub, acc0, src_ub, col_meta, m_start[odd], m_len[odd])
            T.copy(acc0[:copy_len], out[d_o, slice(col_start, col_start + copy_len)])

    @T.macro
    def run_fp32_singles(source, perm_ub, out, src_ub, s_dst, s_start, num_single, col_meta):
        col_start = col_meta[0]
        copy_len = col_meta[1]
        if num_single > 0:
            T.set_atomic('add', 'float32')
            for s in T.Pipelined(num_single, num_stages=4):
                p_s = perm_ub[s_start[s]]
                d_s = T.cast(s_dst[s], 'int64')
                T.copy(source[p_s, slice(col_start, col_start + copy_len)], src_ub[:copy_len])
                T.copy(src_ub[:copy_len], out[d_s, slice(col_start, col_start + copy_len)])
            T.set_atomic_none()

    @T.macro
    def run_fp32_bnd(source, perm_ub, out, acc, src_ub, bnd_info, col_meta):
        d_raw, s_bnd, l_bnd = bnd_info
        d_bnd = T.cast(d_raw, 'int64')
        col_start = col_meta[0]
        copy_len = col_meta[1]
        p0 = perm_ub[s_bnd]
        T.copy(source[p0, slice(col_start, col_start + copy_len)], acc[:copy_len])
        accum_fp32_run(source, perm_ub, acc, src_ub, col_meta, s_bnd + 1, l_bnd - 1)
        T.set_atomic('add', 'float32')
        T.copy(acc[:copy_len], out[d_bnd, slice(col_start, col_start + copy_len)])
        T.set_atomic_none()

    return run_fp32_interior, run_fp32_singles, run_fp32_bnd


def _make_fp32_wave_macro(spec: tuple[int, int, bool, int, int, str]):
    cols, block_cols, exact_div, num_col_blocks, chunk_cap, index_dtype = spec
    load_wave_chunk = _make_wave_load_macro(cols, block_cols, exact_div, num_col_blocks)
    scan_runs_fp32, split_interior_runs = _make_fp32_scan_macros(index_dtype)
    run_fp32_interior, run_fp32_singles, run_fp32_bnd = _make_fp32_phase_macros(block_cols, exact_div)

    @T.macro
    def run_fp32_wave(source, sorted_dst, perm, out, acc_pair, src_ub, meta_ubs, task_info):
        dst_ub, perm_ub = meta_ubs
        wave_meta = T.alloc_local((7,), 'int32')
        load_wave_chunk(sorted_dst, perm, dst_ub, perm_ub, task_info, wave_meta)
        s0 = wave_meta[3]
        s1 = wave_meta[4]
        num_indices = task_info[2]
        left_dst = T.if_then_else(s0 > 0, sorted_dst[s0 - 1], T.cast(-1, index_dtype))
        right_dst = T.if_then_else(s1 < num_indices, sorted_dst[s1], T.cast(-1, index_dtype))

        run_dst = T.alloc_shared((chunk_cap,), index_dtype)
        run_start = T.alloc_shared((chunk_cap,), 'int32')
        run_len = T.alloc_shared((chunk_cap,), 'int32')
        m_dst = T.alloc_shared((chunk_cap,), index_dtype)
        m_start = T.alloc_shared((chunk_cap,), 'int32')
        m_len = T.alloc_shared((chunk_cap,), 'int32')
        s_dst = T.alloc_shared((chunk_cap,), index_dtype)
        s_start = T.alloc_shared((chunk_cap,), 'int32')
        num_runs = T.alloc_local((1,), 'int32')
        counts = T.alloc_local((2,), 'int32')
        run_bufs = (run_dst, run_start, run_len)
        multi_bufs = (m_dst, m_start, m_len)
        single_bufs = (s_dst, s_start)

        scan_runs_fp32(dst_ub, wave_meta[6], wave_meta[5], run_bufs, num_runs)
        n_runs = num_runs[0]
        first_info = (run_dst[0], run_start[0], run_len[0])
        last_info = (run_dst[n_runs - 1], run_start[n_runs - 1], run_len[n_runs - 1])
        first_bnd = T.if_then_else(
            (first_info[0] == left_dst) or ((n_runs == 1) and (first_info[0] == right_dst)), 1, 0
        )
        last_bnd = T.if_then_else((n_runs > 1) and (last_info[0] == right_dst), 1, 0)

        split_interior_runs(run_bufs, first_bnd, n_runs - last_bnd, multi_bufs, single_bufs, counts)
        run_fp32_interior(source, perm_ub, out, acc_pair, src_ub, multi_bufs, counts[0], wave_meta)
        run_fp32_singles(source, perm_ub, out, src_ub, s_dst, s_start, counts[1], wave_meta)
        if first_bnd != 0:
            run_fp32_bnd(source, perm_ub, out, acc_pair[0], src_ub, first_info, wave_meta)
        if last_bnd != 0:
            run_fp32_bnd(source, perm_ub, out, acc_pair[1], src_ub, last_info, wave_meta)

    return run_fp32_wave


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS)
def get_index_add_sorted_chunked_fp32_kernel(cols: int, index_dtype: str, cores: int):
    if cols % 64 != 0:
        raise ValueError('sorted fp32 kernel requires cols divisible by 64')
    if cols <= 4096:
        block_cols = cols
    elif cols <= 8192 and (cols // 2) % 64 == 0:
        block_cols = cols // 2
    else:
        block_cols = 4096
    num_col_blocks = (cols + block_cols - 1) // block_cols
    exact_div = (cols % block_cols) == 0
    chunk_cap = 64 if num_col_blocks == 1 else 16
    ub_meta_cap = chunk_cap + 8
    cores_per_chunk = cores // math.gcd(cores, num_col_blocks)
    init_grid_waves = _make_grid_bounds_macro(chunk_cap, cores_per_chunk, num_col_blocks, cores)
    run_fp32_wave = _make_fp32_wave_macro((cols, block_cols, exact_div, num_col_blocks, chunk_cap, index_dtype))

    num_rows = T.dynamic('num_rows', dtype='int64')
    num_indices = T.dynamic('num_indices', dtype='int64')

    @T.prim_func
    def index_add_sorted_chunked_fp32_kernel(
        source: T.Tensor((num_indices, cols), 'float32'),
        sorted_dst: T.Tensor((num_indices,), index_dtype),
        perm: T.Tensor((num_indices,), 'int64'),
        out: T.Tensor((num_rows, cols), 'float32'),
    ):
        with T.Kernel(cores) as core_id:
            acc0 = T.alloc_shared((block_cols,), 'float32')
            acc1 = T.alloc_shared((block_cols,), 'float32')
            src_ub = T.alloc_shared((block_cols,), 'float32')
            dst_ub = T.alloc_shared((ub_meta_cap,), index_dtype)
            perm_ub = T.alloc_shared((ub_meta_cap,), 'int64')
            T.annotate_buffer_versions({src_ub: 4})
            task_info = T.alloc_local((4,), 'int32')
            init_grid_waves(core_id, num_indices, task_info)
            for wave in T.serial(task_info[3]):
                task_info[0] = wave * cores + core_id
                run_fp32_wave(source, sorted_dst, perm, out, (acc0, acc1), src_ub, (dst_ub, perm_ub), task_info)

    return index_add_sorted_chunked_fp32_kernel


def _make_lowp_unpack_macro(block_cols: int, exact_div: bool):
    use_wide128 = exact_div and ((block_cols % 128) == 0)
    static_vec128 = block_cols // 128
    static_vec64 = block_cols // 64

    @T.macro
    def unpack_to_acc(out_ub, acc, v_iters):
        with T.SimdVF():
            m16 = T.simd.pset(16)
            m32 = T.simd.pset(32)
            if use_wide128:
                for vi in range(static_vec128):
                    v16 = T.simd.vld(out_ub[vi * 128])
                    T.simd.vsts(acc[vi * 128], T.simd.vcvt(v16, 'float32', m16, part=0), m32)
                    T.simd.vsts(acc[vi * 128 + 64], T.simd.vcvt(v16, 'float32', m16, part=1), m32)
            elif exact_div:
                for vi in range(static_vec64):
                    v32 = T.simd.vcvt(T.simd.vld(out_ub[vi * 64], 'UNPK_B16'), 'float32', m16)
                    T.simd.vsts(acc[vi * 64], v32, m32)
            else:
                for vi in T.serial(v_iters):
                    v32 = T.simd.vcvt(T.simd.vld(out_ub[vi * 64], 'UNPK_B16'), 'float32', m16)
                    T.simd.vsts(acc[vi * 64], v32, m32)

    return unpack_to_acc


def _make_lowp_add_macro(block_cols: int, exact_div: bool):
    use_wide128 = exact_div and ((block_cols % 128) == 0)
    static_vec128 = block_cols // 128
    static_vec64 = block_cols // 64

    @T.macro
    def simd_add_lowp(acc, src_ub, v_iters):
        with T.SimdVF():
            m16 = T.simd.pset(16)
            m32 = T.simd.pset(32)
            if use_wide128:
                for vi in range(static_vec128):
                    v16 = T.simd.vld(src_ub[vi * 128])
                    ve = T.simd.vcvt(v16, 'float32', m16, part=0)
                    vo = T.simd.vcvt(v16, 'float32', m16, part=1)
                    ae = T.simd.vld(acc[vi * 128])
                    ao = T.simd.vld(acc[vi * 128 + 64])
                    T.simd.vsts(acc[vi * 128], T.simd.vadd(ae, ve, m32), m32)
                    T.simd.vsts(acc[vi * 128 + 64], T.simd.vadd(ao, vo, m32), m32)
            elif exact_div:
                for vi in range(static_vec64):
                    vs = T.simd.vcvt(T.simd.vld(src_ub[vi * 64], 'UNPK_B16'), 'float32', m16)
                    T.simd.vsts(acc[vi * 64], T.simd.vadd(T.simd.vld(acc[vi * 64]), vs, m32), m32)
            else:
                for vi in T.serial(v_iters):
                    vs = T.simd.vcvt(T.simd.vld(src_ub[vi * 64], 'UNPK_B16'), 'float32', m16)
                    T.simd.vsts(acc[vi * 64], T.simd.vadd(T.simd.vld(acc[vi * 64]), vs, m32), m32)

    return simd_add_lowp


def _make_lowp_pack_macro(src_dtype: str, block_cols: int, exact_div: bool):
    use_wide128 = exact_div and ((block_cols % 128) == 0)
    static_vec128 = block_cols // 128
    static_vec64 = block_cols // 64
    vec_src_dtype = f'{src_dtype}x128'

    @T.macro
    def pack_from_acc(acc, out_ub, v_iters):
        with T.SimdVF():
            m16 = T.simd.pset(16)
            m32 = T.simd.pset(32)
            if use_wide128:
                for vi in range(static_vec128):
                    pe = T.reinterpret(T.simd.vcvt(T.simd.vld(acc[vi * 128]), src_dtype, m16, part=0), 'uint16x128')
                    po = T.reinterpret(
                        T.simd.vcvt(T.simd.vld(acc[vi * 128 + 64]), src_dtype, m16, part=1), 'uint16x128'
                    )
                    merged = T.reinterpret(T.simd.vor(pe, po, m16), vec_src_dtype)
                    T.simd.vsts(out_ub[vi * 128], merged, m16, dist='NORM_B16')
            elif exact_div:
                for vi in range(static_vec64):
                    v16 = T.simd.vcvt(T.simd.vld(acc[vi * 64]), src_dtype, m16)
                    T.simd.vsts(out_ub[vi * 64], v16, m32, dist='PK_B32')
            else:
                for vi in T.serial(v_iters):
                    v16 = T.simd.vcvt(T.simd.vld(acc[vi * 64]), src_dtype, m16)
                    T.simd.vsts(out_ub[vi * 64], v16, m32, dist='PK_B32')

    return pack_from_acc


def _make_lowp_scan_macros(index_dtype: str):
    @T.macro
    def scan_runs_lowp(dst_ub, ub_off, c_len, prev_dst, run_bufs, num_runs):
        run_dst, run_start, run_len = run_bufs
        num_runs[0] = 0
        has_cur = T.alloc_var('int32')
        has_cur = 0
        cur_d = T.alloc_var(index_dtype)
        cur_d = T.cast(-1, index_dtype)
        cur_start = T.alloc_var('int32')
        cur_start = 0
        for i in T.serial(c_len):
            d_i = dst_ub[ub_off + i]
            if d_i != prev_dst:
                if has_cur == 0:
                    has_cur = 1
                    cur_d = d_i
                    cur_start = i
                elif d_i != cur_d:
                    idx = num_runs[0]
                    run_dst[idx] = cur_d
                    run_start[idx] = ub_off + cur_start
                    run_len[idx] = i - cur_start
                    num_runs[0] = idx + 1
                    cur_d = d_i
                    cur_start = i
        if has_cur != 0:
            idx = num_runs[0]
            run_dst[idx] = cur_d
            run_start[idx] = ub_off + cur_start
            run_len[idx] = c_len - cur_start
            num_runs[0] = idx + 1

    @T.macro
    def probe_ext_len(sorted_dst, s1, num_indices, last_d, ext_out):
        ext_out[0] = 0
        rem_after = num_indices - s1
        for ext in T.serial(rem_after):
            if sorted_dst[s1 + ext] != last_d:
                T.loop_break()
            ext_out[0] = ext_out[0] + 1

    return scan_runs_lowp, probe_ext_len


def _make_lowp_phase_macros(src_dtype: str, block_cols: int, exact_div: bool):
    unpack_to_acc = _make_lowp_unpack_macro(block_cols, exact_div)
    simd_add_lowp = _make_lowp_add_macro(block_cols, exact_div)
    pack_from_acc = _make_lowp_pack_macro(src_dtype, block_cols, exact_div)

    @T.macro
    def accum_lowp_local(source, perm_ub, acc, src_ub, col_meta, start, length):
        col_start = col_meta[0]
        copy_len = col_meta[1]
        v_iters = col_meta[2]
        for k in T.Pipelined(length, num_stages=4):
            p_k = perm_ub[start + k]
            T.copy(source[p_k, slice(col_start, col_start + copy_len)], src_ub[:copy_len])
            simd_add_lowp(acc, src_ub, v_iters)

    @T.macro
    def accum_lowp_ext(source, perm, acc, src_ub, col_meta, s1, ext_len):
        col_start = col_meta[0]
        copy_len = col_meta[1]
        v_iters = col_meta[2]
        for k in T.Pipelined(ext_len, num_stages=4):
            p_ext = perm[s1 + k]
            T.copy(source[p_ext, slice(col_start, col_start + copy_len)], src_ub[:copy_len])
            simd_add_lowp(acc, src_ub, v_iters)

    @T.macro
    def finish_lowp_run(source, perm_ub, out, acc, out_ub, src_ub, run_item, col_meta):
        d_raw, s_val, l_val = run_item
        d_val = T.cast(d_raw, 'int64')
        col_start = col_meta[0]
        copy_len = col_meta[1]
        v_iters = col_meta[2]
        unpack_to_acc(out_ub, acc, v_iters)
        accum_lowp_local(source, perm_ub, acc, src_ub, col_meta, s_val, l_val)
        pack_from_acc(acc, out_ub, v_iters)
        T.copy(out_ub[:copy_len], out[d_val, slice(col_start, col_start + copy_len)])

    return unpack_to_acc, accum_lowp_local, accum_lowp_ext, pack_from_acc, finish_lowp_run


def _make_lowp_inner_macro(finish_lowp_run):
    @T.macro
    def run_lowp_inner(source, perm_ub, out, acc_pair, out_pair, src_ub, run_bufs, inner_runs, col_meta):
        acc0, acc1 = acc_pair
        out0, out1 = out_pair
        run_dst, run_start, run_len = run_bufs
        col_start = col_meta[0]
        copy_len = col_meta[1]
        num_pairs = inner_runs // 2
        for rp in T.serial(num_pairs):
            d_a = T.cast(run_dst[rp * 2], 'int64')
            d_b = T.cast(run_dst[rp * 2 + 1], 'int64')
            T.copy(out[d_a, slice(col_start, col_start + copy_len)], out0[:copy_len])
            T.copy(out[d_b, slice(col_start, col_start + copy_len)], out1[:copy_len])
            finish_lowp_run(
                source, perm_ub, out, acc0, out0, src_ub, (d_a, run_start[rp * 2], run_len[rp * 2]), col_meta
            )
            finish_lowp_run(
                source, perm_ub, out, acc1, out1, src_ub, (d_b, run_start[rp * 2 + 1], run_len[rp * 2 + 1]), col_meta
            )
        if inner_runs - num_pairs * 2 != 0:
            odd_r = inner_runs - 1
            d_o = T.cast(run_dst[odd_r], 'int64')
            T.copy(out[d_o, slice(col_start, col_start + copy_len)], out0[:copy_len])
            finish_lowp_run(source, perm_ub, out, acc0, out0, src_ub, (d_o, run_start[odd_r], run_len[odd_r]), col_meta)

    return run_lowp_inner


def _make_lowp_wave_macro(spec: tuple[int, int, bool, int, int, str, str]):
    cols, block_cols, exact_div, num_col_blocks, chunk_cap, src_dtype, index_dtype = spec
    load_wave_chunk = _make_wave_load_macro(cols, block_cols, exact_div, num_col_blocks)
    scan_runs_lowp, probe_ext_len = _make_lowp_scan_macros(index_dtype)
    unpack_to_acc, accum_lowp_local, accum_lowp_ext, pack_from_acc, finish_lowp_run = _make_lowp_phase_macros(
        src_dtype, block_cols, exact_div
    )
    run_lowp_inner = _make_lowp_inner_macro(finish_lowp_run)

    @T.macro
    def run_lowp_wave(source, sorted_dst, perm, out, acc_pair, out_pair, src_ub, meta_ubs, task_info):
        dst_ub, perm_ub = meta_ubs
        wave_meta = T.alloc_local((7,), 'int32')
        load_wave_chunk(sorted_dst, perm, dst_ub, perm_ub, task_info, wave_meta)
        s0 = wave_meta[3]
        s1 = wave_meta[4]
        num_indices = task_info[2]
        prev_dst = T.if_then_else(s0 > 0, sorted_dst[s0 - 1], T.cast(-1, index_dtype))

        run_dst = T.alloc_shared((chunk_cap,), index_dtype)
        run_start = T.alloc_shared((chunk_cap,), 'int32')
        run_len = T.alloc_shared((chunk_cap,), 'int32')
        num_runs = T.alloc_local((1,), 'int32')
        ext_out = T.alloc_local((1,), 'int32')
        run_bufs = (run_dst, run_start, run_len)

        scan_runs_lowp(dst_ub, wave_meta[6], wave_meta[5], prev_dst, run_bufs, num_runs)
        n_runs = num_runs[0]
        ext_out[0] = 0
        if (n_runs > 0) and (s1 < num_indices):
            probe_ext_len(sorted_dst, s1, num_indices, run_dst[n_runs - 1], ext_out)
        inner_runs = T.if_then_else(n_runs > 0, n_runs - 1, 0)
        run_lowp_inner(source, perm_ub, out, acc_pair, out_pair, src_ub, run_bufs, inner_runs, wave_meta)
        if n_runs > 0:
            last_r = n_runs - 1
            d_last = T.cast(run_dst[last_r], 'int64')
            col_start = wave_meta[0]
            copy_len = wave_meta[1]
            v_iters = wave_meta[2]
            T.copy(out[d_last, slice(col_start, col_start + copy_len)], out_pair[1][:copy_len])
            unpack_to_acc(out_pair[1], acc_pair[1], v_iters)
            accum_lowp_local(source, perm_ub, acc_pair[1], src_ub, wave_meta, run_start[last_r], run_len[last_r])
            accum_lowp_ext(source, perm, acc_pair[1], src_ub, wave_meta, s1, ext_out[0])
            pack_from_acc(acc_pair[1], out_pair[1], v_iters)
            T.copy(out_pair[1][:copy_len], out[d_last, slice(col_start, col_start + copy_len)])

    return run_lowp_wave


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS)
def get_index_add_sorted_zero_atomic_lowp_kernel(cols: int, src_dtype: str, index_dtype: str, cores: int):
    if cols % 64 != 0:
        raise ValueError('sorted lowp kernel requires cols divisible by 64')
    if cols <= 5120:
        block_cols = cols
    elif cols <= 10240 and (cols // 2) % 64 == 0:
        block_cols = cols // 2
    else:
        block_cols = 4096
    num_col_blocks = (cols + block_cols - 1) // block_cols
    exact_div = (cols % block_cols) == 0
    chunk_cap = 64
    ub_meta_cap = chunk_cap + 8
    cores_per_chunk = cores // math.gcd(cores, num_col_blocks)
    init_grid_waves = _make_grid_bounds_macro(chunk_cap, cores_per_chunk, num_col_blocks, cores)
    wave_spec = (cols, block_cols, exact_div, num_col_blocks, chunk_cap, src_dtype, index_dtype)
    run_lowp_wave = _make_lowp_wave_macro(wave_spec)

    num_rows = T.dynamic('num_rows', dtype='int64')
    num_indices = T.dynamic('num_indices', dtype='int64')

    @T.prim_func
    def index_add_sorted_lowp_kernel(
        source: T.Tensor((num_indices, cols), src_dtype),
        sorted_dst: T.Tensor((num_indices,), index_dtype),
        perm: T.Tensor((num_indices,), 'int64'),
        out: T.Tensor((num_rows, cols), src_dtype),
    ):
        with T.Kernel(cores) as core_id:
            acc0 = T.alloc_shared((block_cols,), 'float32')
            acc1 = T.alloc_shared((block_cols,), 'float32')
            out0 = T.alloc_shared((block_cols,), src_dtype)
            out1 = T.alloc_shared((block_cols,), src_dtype)
            src_ub = T.alloc_shared((block_cols,), src_dtype)
            dst_ub = T.alloc_shared((ub_meta_cap,), index_dtype)
            perm_ub = T.alloc_shared((ub_meta_cap,), 'int64')
            T.annotate_buffer_versions({src_ub: 4})
            task_info = T.alloc_local((4,), 'int32')
            init_grid_waves(core_id, num_indices, task_info)
            for wave in T.serial(task_info[3]):
                task_info[0] = wave * cores + core_id
                run_lowp_wave(
                    source, sorted_dst, perm, out, (acc0, acc1), (out0, out1), src_ub, (dst_ub, perm_ub), task_info
                )

    return index_add_sorted_lowp_kernel
