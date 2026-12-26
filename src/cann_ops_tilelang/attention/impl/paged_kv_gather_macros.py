# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import tilelang.ascend.language as T

from .paged_kv_gather_common import MISC_CHUNK, OOB_CHUNK


def make_zero_span_macro():
    @T.macro
    def zero_span(dst_u8, oob_ub, oob_inited, dst_base_b, seg_bytes):
        nxt_init = T.alloc_var('int32', init=0)
        d_base = T.alloc_var('int64', init=0)
        n_seg = T.alloc_var('int64', init=0)
        nxt_init, d_base, n_seg = oob_inited, dst_base_b, seg_bytes
        if n_seg > 0:
            if nxt_init == 0:
                for z_idx in T.serial(OOB_CHUNK):
                    oob_ub[z_idx] = T.uint8(0)
                T.ascend_set_flag('S_MTE3', 0)
                T.ascend_wait_flag('S_MTE3', 0)
                nxt_init = T.int32(1)
            n_chunks = T.cast((n_seg + OOB_CHUNK - 1) // OOB_CHUNK, 'int32')
            for c_idx in T.serial(n_chunks):
                c_off = T.cast(c_idx, 'int64') * OOB_CHUNK
                c_len = T.min(T.int64(OOB_CHUNK), n_seg - c_off)
                d_off = d_base + c_off
                d_end = d_off + c_len
                T.copy(oob_ub[:c_len], dst_u8[d_off:d_end])
        return nxt_init

    return zero_span


def make_copy_valid_macro(chunk_bytes: int):
    @T.macro
    def copy_valid(src_u8, dst_u8, buf_ub, src_base_b, dst_base_b, seg_bytes):
        s_base = T.alloc_var('int64', init=0)
        d_base = T.alloc_var('int64', init=0)
        n_seg = T.alloc_var('int64', init=0)
        s_base, d_base, n_seg = src_base_b, dst_base_b, seg_bytes
        n_chunks = T.cast((n_seg + chunk_bytes - 1) // chunk_bytes, 'int32')
        for c_idx in T.serial(n_chunks):
            c_off = T.cast(c_idx, 'int64') * chunk_bytes
            c_len = T.min(T.int64(chunk_bytes), n_seg - c_off)
            s_off, d_off = s_base + c_off, d_base + c_off
            s_end, d_end = s_off + c_len, d_off + c_len
            T.copy(src_u8[s_off:s_end], buf_ub[:c_len])
            T.ascend_set_flag('MTE2_MTE3', 0)
            T.ascend_wait_flag('MTE2_MTE3', 0)
            T.copy(buf_ub[:c_len], dst_u8[d_off:d_end])
            T.ascend_set_flag('MTE3_MTE2', 0)
            T.ascend_wait_flag('MTE3_MTE2', 0)

    return copy_valid


def make_copy_or_zero_macro(chunk_bytes: int):
    copy_valid = make_copy_valid_macro(chunk_bytes)
    zero_span = make_zero_span_macro()

    @T.macro
    def copy_or_zero(src_u8, dst_u8, buf_ub, oob_ub, oob_inited, is_valid, src_base_b, dst_base_b, seg_bytes):
        nxt_init = T.alloc_var('int32', init=0)
        nxt_init = oob_inited
        if is_valid == 1:
            copy_valid(src_u8, dst_u8, buf_ub, src_base_b, dst_base_b, seg_bytes)
        else:
            nxt_init = zero_span(dst_u8, oob_ub, nxt_init, dst_base_b, seg_bytes)
        return nxt_init

    return copy_or_zero


def make_zero_range_parallel_macro(num_cores: int):
    zero_span = make_zero_span_macro()

    @T.macro
    def zero_range_parallel(dst_u8, oob_ub, oob_inited, core_id, start_tok, end_tok, token_bytes):
        nxt_init = T.alloc_var('int32', init=0)
        nxt_init = oob_inited
        lo = T.max(T.int64(0), start_tok)
        hi = end_tok
        if lo < hi:
            total = hi - lo
            per = (total + T.int64(num_cores) - T.int64(1)) // T.int64(num_cores)
            my_lo = lo + T.cast(core_id, 'int64') * per
            my_hi = T.min(hi, my_lo + per)
            if my_lo < my_hi:
                my_cnt = my_hi - my_lo
                nxt_init = zero_span(dst_u8, oob_ub, nxt_init, my_lo * token_bytes, my_cnt * token_bytes)
        return nxt_init

    return zero_range_parallel


def make_zero_uncovered_macro(num_cores: int):
    zero_range = make_zero_range_parallel_macro(num_cores)

    @T.macro
    def zero_uncovered(dst_u8, oob_ub, oob_inited, first_cov, last_cov, t_out, core_id, token_bytes):
        nxt_init = T.alloc_var('int32', init=0)
        nxt_init = oob_inited
        if t_out > 0:
            if first_cov >= last_cov:
                nxt_init = zero_range(dst_u8, oob_ub, nxt_init, core_id, T.int64(0), t_out, token_bytes)
            else:
                nxt_init = zero_range(dst_u8, oob_ub, nxt_init, core_id, T.int64(0), first_cov, token_bytes)
                nxt_init = zero_range(dst_u8, oob_ub, nxt_init, core_id, last_cov, t_out, token_bytes)
        return nxt_init

    return zero_uncovered


def make_clamp_cov_macro():
    @T.macro
    def clamp_cov(cur_base, req_len, t_out):
        rem_cov = T.alloc_var('int64', init=0)
        eff_len = T.alloc_var('int64', init=0)
        cov_end = T.alloc_var('int64', init=0)
        rem_cov = t_out - cur_base
        if req_len >= rem_cov:
            eff_len = rem_cov
            cov_end = t_out
        else:
            eff_len = req_len
            cov_end = cur_base + req_len
        return eff_len, cov_end

    return clamp_cov


def make_advance_running_macro():
    clamp_cov = make_clamp_cov_macro()

    @T.macro
    def advance_running(running_in, req_len, t_out):
        nxt_run = T.alloc_var('int64', init=0)
        nxt_run = running_in
        if req_len > 0 and nxt_run < t_out:
            _, nxt_run = clamp_cov(nxt_run, req_len, t_out)
        return nxt_run

    return advance_running


def make_read_req_macro(is_cumsum: bool):
    advance_running = make_advance_running_macro()

    @T.macro
    def read_req(seq_lens, b, running_in, t_out):
        nxt_run = T.alloc_var('int64', init=0)
        cur_base = T.alloc_var('int64', init=0)
        req_len = T.alloc_var('int64', init=0)
        nxt_run = running_in
        if is_cumsum:
            b_start = T.cast(seq_lens[b], 'int64')
            b_end = T.cast(seq_lens[b + 1], 'int64')
            cur_base = b_start
            if b_start >= 0 and b_start < t_out and b_end > b_start:
                req_len = b_end - b_start
        else:
            req_len = T.cast(seq_lens[b], 'int64')
            cur_base = nxt_run
            nxt_run = advance_running(nxt_run, req_len, t_out)
        return nxt_run, cur_base, req_len

    return read_req


def make_block_range_macro(has_offsets: bool):
    @T.macro
    def block_range(seq_offsets, b, eff_len, block_size):
        off = T.alloc_var('int64', init=0)
        first_blk = T.alloc_var('int64', init=-1)
        in_blk0 = T.alloc_var('int64', init=0)
        first_seg = T.alloc_var('int64', init=0)
        num_blks = T.alloc_var('int64', init=1)
        if has_offsets:
            off = T.cast(seq_offsets[b], 'int64')
        if off >= 0:
            first_blk = off // block_size
            in_blk0 = off - first_blk * block_size
        rem0 = block_size - in_blk0
        if eff_len > rem0:
            first_seg = rem0
            num_blks = (eff_len - rem0 - T.int64(1)) // block_size + T.int64(2)
        else:
            first_seg = eff_len
        return off, first_blk, in_blk0, first_seg, num_blks

    return block_range


def make_calc_lockstep_stride_macro(num_cores: int):
    @T.macro
    def calc_stride(global_blk, num_blks, core_id):
        nc64 = T.int64(num_cores)
        rem = T.alloc_var('int64', init=0)
        n_mine = T.alloc_var('int64', init=0)
        rem = (T.cast(core_id, 'int64') - (global_blk % nc64) + nc64) % nc64
        if rem < num_blks:
            n_mine = (num_blks - rem - T.int64(1)) // nc64 + T.int64(1)
        return rem, n_mine

    return calc_stride


def make_lookup_phys_macro():
    @T.macro
    def lookup_phys(block_tables, b, off, first_blk, rel_blk, max_blocks):
        phys_blk = T.alloc_var('int64', init=-1)
        rem_blks = T.alloc_var('int64', init=0)
        tbl_idx = T.alloc_var('int32', init=0)
        if off >= 0:
            max_b64 = T.cast(max_blocks, 'int64')
            if first_blk < max_b64:
                rem_blks = max_b64 - first_blk
                if rel_blk < rem_blks:
                    tbl_idx = T.cast(first_blk + rel_blk, 'int32')
                    phys_blk = T.cast(block_tables[b, tbl_idx], 'int64')
        return phys_blk

    return lookup_phys


def make_blk_geom_macro():
    lookup_phys = make_lookup_phys_macro()

    @T.macro
    def blk_geom(tables, cur_b, cur_base, eff_len, off, rel_blk, block_size, max_blocks):
        first_blk = T.alloc_var('int64', init=-1)
        in0 = T.alloc_var('int64', init=0)
        if off >= 0:
            first_blk = off // block_size
            in0 = off - first_blk * block_size
        seg0 = T.min(eff_len, block_size - in0)
        s_beg = T.alloc_var('int64', init=0)
        r_tok = T.alloc_var('int64', init=0)
        d_tok = T.alloc_var('int64', init=0)
        s_beg = T.Select(rel_blk == 0, in0, T.int64(0))
        copied = T.Select(rel_blk == 0, T.int64(0), seg0 + (rel_blk - T.int64(1)) * block_size)
        r_tok = T.min(block_size - s_beg, eff_len - copied)
        d_tok = cur_base + copied
        pb = lookup_phys(tables, cur_b, off, first_blk, rel_blk, max_blocks)
        return s_beg, r_tok, d_tok, pb

    return blk_geom


def make_wave_batch_prep_macro(is_cumsum: bool, has_offsets: bool):
    read_req = make_read_req_macro(is_cumsum)
    block_range = make_block_range_macro(has_offsets)
    clamp_cov = make_clamp_cov_macro()

    @T.macro
    def prep_batch(seq_lens, seq_offsets, cur_b, running_out, t_out, block_size):
        nxt_run, cur_base, req_len = read_req(seq_lens, cur_b, running_out, t_out)
        eff_len = T.alloc_var('int64', init=0)
        n_valid = T.alloc_var('int64', init=0)
        off = T.alloc_var('int64', init=0)
        if req_len > 0 and cur_base >= 0 and cur_base < t_out:
            eff_len, _ = clamp_cov(cur_base, req_len, t_out)
            off, _, _, _, n_valid = block_range(seq_offsets, cur_b, eff_len, block_size)
        return nxt_run, cur_base, eff_len, n_valid, off

    return prep_batch


def make_enqueue_valid_macro():
    @T.macro
    def enqueue_valid(q_bufs, packed_cnt, cur_dst, misc_cnt, seg):
        q_src, m_src, m_dst, m_len = q_bufs
        src_base_b, dst_base_b, seg_bytes, step_bytes = seg
        p_cnt = T.alloc_var('int32', init=0)
        c_dst = T.alloc_var('int64', init=0)
        m_cnt = T.alloc_var('int32', init=0)
        p_cnt, c_dst, m_cnt = packed_cnt, cur_dst, misc_cnt
        if seg_bytes == step_bytes:
            if p_cnt == 0:
                c_dst = dst_base_b
            q_src[p_cnt] = src_base_b
            p_cnt = p_cnt + 1
        else:
            m_src[m_cnt] = src_base_b
            m_dst[m_cnt] = dst_base_b
            m_len[m_cnt] = T.cast(seg_bytes, 'int32')
            m_cnt = m_cnt + 1
        return p_cnt, c_dst, m_cnt

    return enqueue_valid


def make_enqueue_oob_macro():
    @T.macro
    def enqueue_oob(o_dst, o_len, oob_cnt, dst_base_b, seg_bytes):
        o_cnt = T.alloc_var('int32', init=0)
        o_cnt = oob_cnt
        o_dst[o_cnt] = dst_base_b
        o_len[o_cnt] = T.cast(seg_bytes, 'int32')
        o_cnt = o_cnt + 1
        return o_cnt

    return enqueue_oob


def _make_packed_slot_step_macro(pack_k: int, slot: int):
    @T.macro
    def run_slot(src_u8, dst_u8, buf_ub, q_src, base_d, sc, step_bytes, super_bytes):
        T.ascend_wait_flag('MTE3_MTE2', slot)
        for k in T.serial(pack_k):
            s_off = q_src[sc * pack_k + k]
            u_off = T.cast(k, 'int64') * step_bytes
            s_end, u_end = s_off + step_bytes, u_off + step_bytes
            T.copy(src_u8[s_off:s_end], buf_ub[slot, u_off:u_end])
        T.ascend_set_flag('MTE2_MTE3', slot)
        T.ascend_wait_flag('MTE2_MTE3', slot)
        d_lo = base_d + T.cast(sc, 'int64') * super_bytes
        d_hi = d_lo + super_bytes
        T.copy(buf_ub[slot, :super_bytes], dst_u8[d_lo:d_hi])
        T.ascend_set_flag('MTE3_MTE2', slot)

    return run_slot


def make_drain_packed_pipe_macro(pack_k: int):
    step0 = _make_packed_slot_step_macro(pack_k, 0)
    step1 = _make_packed_slot_step_macro(pack_k, 1)

    @T.macro
    def drain_packed_pipe(src_u8, dst_u8, buf_ub, q_src, cur_dst, packed_cnt, step_bytes):
        n_full = T.alloc_var('int32', init=0)
        rem_n = T.alloc_var('int32', init=0)
        n_full = packed_cnt // pack_k
        rem_n = packed_cnt - n_full * pack_k
        super_bytes = T.int64(pack_k) * step_bytes
        base_d = cur_dst
        if n_full > 0:
            T.ascend_set_flag('MTE3_MTE2', 0)
            T.ascend_set_flag('MTE3_MTE2', 1)
            n_pairs = n_full // 2
            for p_idx in T.serial(n_pairs):
                step0(src_u8, dst_u8, buf_ub, q_src, base_d, p_idx * 2, step_bytes, super_bytes)
                step1(src_u8, dst_u8, buf_ub, q_src, base_d, p_idx * 2 + 1, step_bytes, super_bytes)
            if n_full % 2 == 1:
                step0(src_u8, dst_u8, buf_ub, q_src, base_d, n_pairs * 2, step_bytes, super_bytes)
            T.ascend_wait_flag('MTE3_MTE2', 0)
            T.ascend_wait_flag('MTE3_MTE2', 1)
        if rem_n > 0:
            for k in T.serial(pack_k):
                if k < rem_n:
                    s_off = q_src[n_full * pack_k + k]
                    u_off = T.cast(k, 'int64') * step_bytes
                    s_end, u_end = s_off + step_bytes, u_off + step_bytes
                    T.copy(src_u8[s_off:s_end], buf_ub[0, u_off:u_end])
            rem_bytes = T.cast(rem_n, 'int64') * step_bytes
            tail_d = base_d + T.cast(n_full, 'int64') * super_bytes
            T.ascend_set_flag('MTE2_MTE3', 0)
            T.ascend_wait_flag('MTE2_MTE3', 0)
            tail_end = tail_d + rem_bytes
            T.copy(buf_ub[0, :rem_bytes], dst_u8[tail_d:tail_end])
            T.ascend_set_flag('MTE3_MTE2', 0)
            T.ascend_wait_flag('MTE3_MTE2', 0)

    return drain_packed_pipe


def make_drain_misc_macro():
    @T.macro
    def drain_misc(src_u8, dst_u8, misc_ub, m_src, m_dst, m_len, misc_cnt):
        for j in T.serial(misc_cnt):
            ms = m_src[j]
            md = m_dst[j]
            ml = T.cast(m_len[j], 'int64')
            n_ch = T.cast((ml + MISC_CHUNK - 1) // MISC_CHUNK, 'int32')
            for c_idx in T.serial(n_ch):
                co = T.cast(c_idx, 'int64') * MISC_CHUNK
                cl = T.min(T.int64(MISC_CHUNK), ml - co)
                ms_s, ms_e = ms + co, ms + co + cl
                md_s, md_e = md + co, md + co + cl
                T.copy(src_u8[ms_s:ms_e], misc_ub[:cl])
                T.ascend_set_flag('MTE2_MTE3', 0)
                T.ascend_wait_flag('MTE2_MTE3', 0)
                T.copy(misc_ub[:cl], dst_u8[md_s:md_e])
                T.ascend_set_flag('MTE3_MTE2', 0)
                T.ascend_wait_flag('MTE3_MTE2', 0)

    return drain_misc


def make_drain_oob_macro():
    @T.macro
    def drain_oob(dst_u8, oob_ub, oob_inited, o_dst, o_len, oob_cnt):
        nxt_init = T.alloc_var('int32', init=0)
        nxt_init = oob_inited
        if oob_cnt > 0 and nxt_init == 0:
            for z_idx in T.serial(OOB_CHUNK):
                oob_ub[z_idx] = T.uint8(0)
            T.ascend_set_flag('S_MTE3', 0)
            T.ascend_wait_flag('S_MTE3', 0)
            nxt_init = T.int32(1)
        for j in T.serial(oob_cnt):
            od = o_dst[j]
            ol = T.cast(o_len[j], 'int64')
            n_ch = T.cast((ol + OOB_CHUNK - 1) // OOB_CHUNK, 'int32')
            for c_idx in T.serial(n_ch):
                co = T.cast(c_idx, 'int64') * OOB_CHUNK
                cl = T.min(T.int64(OOB_CHUNK), ol - co)
                d_s, d_e = od + co, od + co + cl
                T.copy(oob_ub[:cl], dst_u8[d_s:d_e])
        return nxt_init

    return drain_oob


def make_partition_core_blks_macro(is_cumsum: bool, has_offsets: bool, num_cores: int):
    read_req = make_read_req_macro(is_cumsum)
    block_range = make_block_range_macro(has_offsets)
    clamp_cov = make_clamp_cov_macro()

    @T.macro
    def partition_core_blks(seq_lens, seq_offsets, batch_size, block_size, t_out, core_id):
        total_blks = T.alloc_var('int64', init=0)
        scan_out = T.alloc_var('int64', init=0)
        first_cov = T.alloc_var('int64', init=0)
        last_cov = T.alloc_var('int64', init=0)
        first_cov = t_out
        for b in T.serial(batch_size):
            scan_out, cur_base, req_len = read_req(seq_lens, b, scan_out, t_out)
            if req_len > 0 and cur_base >= 0 and cur_base < t_out:
                eff_len, cov_end = clamp_cov(cur_base, req_len, t_out)
                first_cov = T.min(first_cov, cur_base)
                last_cov = T.max(last_cov, cov_end)
                _, _, _, _, num_blks = block_range(seq_offsets, b, eff_len, block_size)
                total_blks = total_blks + num_blks
        nc64 = T.int64(num_cores)
        cid64 = T.cast(core_id, 'int64')
        base_b = total_blks // nc64
        extra_b = total_blks % nc64
        my_start = cid64 * base_b + T.min(cid64, extra_b)
        my_end = my_start + base_b + T.Select(cid64 < extra_b, T.int64(1), T.int64(0))
        return first_cov, last_cov, my_start, my_end

    return partition_core_blks
