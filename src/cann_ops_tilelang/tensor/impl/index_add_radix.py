# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import tilelang
import tilelang.ascend.language as T

_PASS_CONFIGS = {
    tilelang.PassConfigKey.TIR_DISABLE_VECTORIZE: True,
    tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
    tilelang.PassConfigKey.TL_DISABLE_SAFE_MEMORY_ACCESS: True,
}


def _make_zero_macros(radix: int, n_sub: int):
    vec_r = radix // 64

    @T.macro
    def zero_1d(buf):
        with T.SimdVF():
            m32 = T.simd.pset(32)
            z = T.simd.vdup(T.int32(0), 'int32', m32)
            for v in range(vec_r):
                T.simd.vsts(buf[v * 64], z, m32)
        T.ascend_pipe_barrier('PIPE_V')

    @T.macro
    def zero_sub(sub_hist):
        with T.SimdVF():
            m32 = T.simd.pset(32)
            z = T.simd.vdup(T.int32(0), 'int32', m32)
            for s in range(n_sub):
                for v in range(vec_r):
                    T.simd.vsts(sub_hist[s, v * 64], z, m32)
        T.ascend_pipe_barrier('PIPE_ALL')

    return zero_1d, zero_sub


def _make_sub_reduce_macro(radix: int, n_sub: int):
    vec_r = radix // 64
    sub_groups = n_sub // 8

    @T.macro
    def sum8_sub(sub_hist, r0, v, m32, h):
        for i in T.unroll(8, explicit=True):
            h[i] = T.simd.vld(sub_hist[r0 + i, v * 64])
        for i in T.unroll(4, explicit=True):
            h[i] = T.simd.vadd(h[2 * i], h[2 * i + 1], m32)
        for i in T.unroll(2, explicit=True):
            h[i] = T.simd.vadd(h[2 * i], h[2 * i + 1], m32)
        return T.simd.vadd(h[0], h[1], m32)

    @T.macro
    def reduce_sub_to_local(sub_hist, local_hist):
        for g in T.serial(sub_groups):
            r0 = g * 8
            with T.SimdVF():
                m32 = T.simd.pset(32)
                h = T.simd.alloc_local((8,), 'int32')
                for v in range(vec_r):
                    sm = sum8_sub(sub_hist, r0, v, m32, h)
                    cur = T.simd.vld(local_hist[v * 64])
                    T.simd.vsts(local_hist[v * 64], T.simd.vadd(cur, sm, m32), m32)
            T.ascend_pipe_barrier('PIPE_V')

    return reduce_sub_to_local


def _make_reduce_all_group_macro(radix: int):
    vec_r = radix // 64

    @T.macro
    def reduce_all_group(all_hist, total_ub, before_ub, cid, r0):
        with T.SimdVF():
            m32 = T.simd.pset(32)
            flags = T.simd.alloc_local((8,), 'int32')
            h = T.simd.alloc_local((8,), 'int32')
            b = T.simd.alloc_local((4,), 'int32')
            for i in T.unroll(8, explicit=True):
                flags[i] = T.simd.vdup(T.Select(r0 + i < cid, T.int32(-1), T.int32(0)), 'int32', m32)
            for v in range(vec_r):
                for i in T.unroll(8, explicit=True):
                    h[i] = T.simd.vld(all_hist[r0 + i, v * 64])
                for i in T.unroll(4, explicit=True):
                    b[i] = T.simd.vadd(
                        T.simd.vand(h[2 * i], flags[2 * i], m32),
                        T.simd.vand(h[2 * i + 1], flags[2 * i + 1], m32),
                        m32,
                    )
                    h[i] = T.simd.vadd(h[2 * i], h[2 * i + 1], m32)
                for i in T.unroll(2, explicit=True):
                    h[i] = T.simd.vadd(h[2 * i], h[2 * i + 1], m32)
                    b[i] = T.simd.vadd(b[2 * i], b[2 * i + 1], m32)
                ts = T.simd.vadd(h[0], h[1], m32)
                bs = T.simd.vadd(b[0], b[1], m32)
                T.simd.vsts(total_ub[v * 64], T.simd.vadd(T.simd.vld(total_ub[v * 64]), ts, m32), m32)
                T.simd.vsts(before_ub[v * 64], T.simd.vadd(T.simd.vld(before_ub[v * 64]), bs, m32), m32)
        T.ascend_pipe_barrier('PIPE_V')

    return reduce_all_group


def _make_global_offset_macro(radix: int, cores: int, zero_1d):
    groups = cores // 8
    reduce_all_group = _make_reduce_all_group_macro(radix)

    @T.macro
    def compute_global_offsets(all_hist, total_ub, before_ub, off_ub, cid):
        zero_1d(total_ub)
        zero_1d(before_ub)
        for g in T.serial(groups):
            reduce_all_group(all_hist, total_ub, before_ub, cid, g * 8)
        T.ascend_pipe_barrier('PIPE_ALL')
        running = T.alloc_var('int32')
        running = 0
        for b in T.serial(radix):
            cnt = total_ub[b]
            off_ub[b] = running + before_ub[b]
            running = running + cnt
        T.ascend_pipe_barrier('PIPE_ALL')

    return compute_global_offsets


def _make_sub_scan_macro(radix: int, n_sub: int):
    vec_r = radix // 64
    sub_groups = n_sub // 8

    @T.macro
    def scan_group(sub_hist, off_ub, r0):
        with T.SimdVF():
            m32 = T.simd.pset(32)
            c = T.simd.alloc_local((8,), 'int32')
            o = T.simd.alloc_local((9,), 'int32')
            for v in range(vec_r):
                o[0] = T.simd.vld(off_ub[v * 64])
                for i in T.unroll(8, explicit=True):
                    c[i] = T.simd.vld(sub_hist[r0 + i, v * 64])
                for i in T.unroll(8, explicit=True):
                    o[i + 1] = T.simd.vadd(o[i], c[i], m32)
                for i in T.unroll(8, explicit=True):
                    T.simd.vsts(sub_hist[r0 + i, v * 64], o[i], m32)
                T.simd.vsts(off_ub[v * 64], o[8], m32)
        T.ascend_pipe_barrier('PIPE_V')

    @T.macro
    def scan_all_subs(sub_hist, off_ub):
        for g in T.serial(sub_groups):
            scan_group(sub_hist, off_ub, g * 8)
        T.ascend_pipe_barrier('PIPE_ALL')

    return scan_all_subs


def _make_count_macros(radix: int, shift_bits: int, n_sub: int, chunk_cap: int):
    mask = radix - 1
    zero_1d, zero_sub = _make_zero_macros(radix, n_sub)
    reduce_sub_to_local = _make_sub_reduce_macro(radix, n_sub)

    @T.macro
    def count_sub_chunk(src_keys, sub_hist, s0, cl):
        zero_sub(sub_hist)
        with T.SimtVF(threads=n_sub):
            tid = T.get_thread_binding()
            ss = (tid * cl) // n_sub
            se = ((tid + 1) * cl) // n_sub
            for k in T.serial(se - ss):
                raw = T.cast(src_keys[s0 + ss + k], 'int32')
                bi = (raw >> shift_bits) & mask if shift_bits > 0 else (raw & mask)
                T.atomic_add(sub_hist[tid, bi], 1)
        T.ascend_pipe_barrier('PIPE_ALL')

    @T.macro
    def count_all_chunks(src_keys, sub_hist, local_hist, c_start, c_len, n_chunks):
        zero_1d(local_hist)
        for ch in T.serial(n_chunks):
            ch_off = ch * chunk_cap
            s0 = c_start + ch_off
            cl = T.min(chunk_cap, c_len - ch_off)
            count_sub_chunk(src_keys, sub_hist, s0, cl)
            reduce_sub_to_local(sub_hist, local_hist)
        T.ascend_pipe_barrier('PIPE_ALL')

    return zero_1d, count_sub_chunk, count_all_chunks


def _make_scatter_p1_macro(radix: int, n_sub: int, chunk_cap: int, count_sub_chunk, scan_all_subs):
    mask = radix - 1

    @T.macro
    def scatter_p1_chunk(index, sub_hist, tmp_dst, tmp_perm, s0, cl):
        with T.SimtVF(threads=n_sub):
            tid = T.get_thread_binding()
            ss = (tid * cl) // n_sub
            se = ((tid + 1) * cl) // n_sub
            for k in T.serial(se - ss):
                val = index[s0 + ss + k]
                bi = T.cast(val, 'int32') & mask
                pos = T.atomic_add(sub_hist[tid, bi], 1, return_prev=True)
                tmp_dst[pos] = val
                tmp_perm[pos] = T.cast(s0 + ss + k, 'int64')
        T.ascend_pipe_barrier('PIPE_ALL')

    @T.macro
    def scatter_all_p1(index, sub_hist, off_ub, tmp_dst, tmp_perm, c_start, c_len, n_chunks):
        for ch in T.serial(n_chunks):
            ch_off = ch * chunk_cap
            s0 = c_start + ch_off
            cl = T.min(chunk_cap, c_len - ch_off)
            if n_chunks > 1:
                count_sub_chunk(index, sub_hist, s0, cl)
            scan_all_subs(sub_hist, off_ub)
            scatter_p1_chunk(index, sub_hist, tmp_dst, tmp_perm, s0, cl)

    return scatter_all_p1


def _make_scatter_p2_macro(radix: int, shift_bits: int, n_sub: int, chunk_cap: int, count_sub_chunk, scan_all_subs):
    mask = radix - 1

    @T.macro
    def scatter_p2_chunk(tmp_dst, tmp_perm, sub_hist, sorted_dst, perm, s0, cl):
        with T.SimtVF(threads=n_sub):
            tid = T.get_thread_binding()
            ss = (tid * cl) // n_sub
            se = ((tid + 1) * cl) // n_sub
            for k in T.serial(se - ss):
                val = tmp_dst[s0 + ss + k]
                bi = (T.cast(val, 'int32') >> shift_bits) & mask
                pos = T.atomic_add(sub_hist[tid, bi], 1, return_prev=True)
                sorted_dst[pos] = val
                perm[pos] = tmp_perm[s0 + ss + k]
        T.ascend_pipe_barrier('PIPE_ALL')

    @T.macro
    def scatter_all_p2(tmp_dst, tmp_perm, sub_hist, off_ub, sorted_dst, perm, c_start, c_len, n_chunks):
        for ch in T.serial(n_chunks):
            ch_off = ch * chunk_cap
            s0 = c_start + ch_off
            cl = T.min(chunk_cap, c_len - ch_off)
            if n_chunks > 1:
                count_sub_chunk(tmp_dst, sub_hist, s0, cl)
            scan_all_subs(sub_hist, off_ub)
            scatter_p2_chunk(tmp_dst, tmp_perm, sub_hist, sorted_dst, perm, s0, cl)

    return scatter_all_p2


def _make_radix_sync_macro(radix: int, cores: int, compute_global_offsets):
    @T.macro
    def exchange_hist_and_offsets(local_hist, hist, all_hist, total_ub, before_ub, off_ub, cid, flag_id):
        T.copy(local_hist[:radix], hist[cid, :radix])
        T.ascend_pipe_barrier('PIPE_MTE3')
        T.ascend_sync_inter_arrive('PIPE_MTE3', flag_id)
        T.ascend_sync_inter_wait('PIPE_S', flag_id)
        T.copy(hist[:cores, :radix], all_hist[:cores, :radix])
        T.ascend_pipe_barrier('PIPE_ALL')
        compute_global_offsets(all_hist, total_ub, before_ub, off_ub, cid)

    return exchange_hist_and_offsets


@tilelang.jit(out_idx=None, pass_configs=_PASS_CONFIGS)
def get_index_add_radix_sort_kernel(radix: int, bits: int, idx_dtype: str, cores: int, n_sub: int):
    if radix not in (64, 128, 256) or cores % 8 != 0 or n_sub % 8 != 0:
        raise ValueError('invalid radix sort compile configuration')
    chunk_cap = 1024
    m_dyn = T.dynamic('m_dyn')
    zero_1d, count_sub1, count_p1 = _make_count_macros(radix, 0, n_sub, chunk_cap)
    _, count_sub2, count_p2 = _make_count_macros(radix, bits, n_sub, chunk_cap)
    compute_offsets = _make_global_offset_macro(radix, cores, zero_1d)
    exchange_offsets = _make_radix_sync_macro(radix, cores, compute_offsets)
    scan_all_subs = _make_sub_scan_macro(radix, n_sub)
    scatter_p1 = _make_scatter_p1_macro(radix, n_sub, chunk_cap, count_sub1, scan_all_subs)
    scatter_p2 = _make_scatter_p2_macro(radix, bits, n_sub, chunk_cap, count_sub2, scan_all_subs)

    @T.prim_func
    def index_add_radix_sort_2pass_kernel(
        index: T.Tensor((m_dyn,), idx_dtype),
        hist: T.Tensor((cores, radix), 'int32'),
        tmp_dst: T.Tensor((m_dyn,), idx_dtype),
        tmp_perm: T.Tensor((m_dyn,), 'int64'),
        sorted_dst: T.Tensor((m_dyn,), idx_dtype),
        perm: T.Tensor((m_dyn,), 'int64'),
    ):
        with T.Kernel(cores) as cid:
            sub_hist = T.alloc_shared((n_sub, radix), 'int32')
            local_hist = T.alloc_shared((radix,), 'int32')
            all_hist = T.alloc_shared((cores, radix), 'int32')
            total_ub = T.alloc_shared((radix,), 'int32')
            before_ub = T.alloc_shared((radix,), 'int32')
            off_ub = T.alloc_shared((radix,), 'int32')
            c_start = T.cast((T.cast(cid, 'int64') * T.cast(m_dyn, 'int64')) // T.cast(cores, 'int64'), 'int32')
            c_end = T.cast((T.cast(cid + 1, 'int64') * T.cast(m_dyn, 'int64')) // T.cast(cores, 'int64'), 'int32')
            c_len = c_end - c_start
            n_chunks = T.ceildiv(c_len, chunk_cap)

            count_p1(index, sub_hist, local_hist, c_start, c_len, n_chunks)
            exchange_offsets(local_hist, hist, all_hist, total_ub, before_ub, off_ub, cid, 0)
            scatter_p1(index, sub_hist, off_ub, tmp_dst, tmp_perm, c_start, c_len, n_chunks)
            T.call_extern('void', 'asc_dcci_entire_out')
            T.ascend_pipe_barrier('PIPE_ALL')
            T.ascend_sync_inter_arrive('PIPE_MTE3', 1)
            T.ascend_sync_inter_wait('PIPE_S', 1)

            count_p2(tmp_dst, sub_hist, local_hist, c_start, c_len, n_chunks)
            exchange_offsets(local_hist, hist, all_hist, total_ub, before_ub, off_ub, cid, 2)
            scatter_p2(tmp_dst, tmp_perm, sub_hist, off_ub, sorted_dst, perm, c_start, c_len, n_chunks)
            T.call_extern('void', 'asc_dcci_entire_out')

    return index_add_radix_sort_2pass_kernel
