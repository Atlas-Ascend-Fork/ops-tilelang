# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import tilelang
import tilelang.ascend.language as T

from .paged_kv_gather_common import LARGE_CHUNK_BYTES, MISC_CAP, MISC_CHUNK, OOB_CAP, OOB_CHUNK, Q_CAP
from .paged_kv_gather_macros import (
    make_blk_geom_macro,
    make_drain_misc_macro,
    make_drain_oob_macro,
    make_drain_packed_pipe_macro,
    make_enqueue_oob_macro,
    make_enqueue_valid_macro,
    make_partition_core_blks_macro,
    make_wave_batch_prep_macro,
    make_zero_uncovered_macro,
)


def _pack_wave_cap(pack_k: int) -> int:
    return (Q_CAP // pack_k) * pack_k


def _make_single_needs_flush_macro(pack_k: int):
    pack_cap = _pack_wave_cap(pack_k)

    @T.macro
    def single_needs_flush(pb, cnts, cfg, d_tok, r_tok):
        p_cnt, c_dst, m_cnt, o_cnt = cnts
        num_blocks, block_size, token_bytes, _ = cfg
        step_b = block_size * token_bytes
        seg_b = r_tok * token_bytes
        dst_b = d_tok * token_bytes
        is_valid = pb >= 0 and pb < num_blocks
        bad_dst = p_cnt > 0 and dst_b != c_dst + T.cast(p_cnt, 'int64') * step_b
        discontig = is_valid and seg_b == step_b and bad_dst
        at_cap = p_cnt >= pack_cap or m_cnt >= MISC_CAP or o_cnt >= OOB_CAP
        return T.Select(at_cap or discontig, T.int32(1), T.int32(0))

    return single_needs_flush


def _make_single_push_blk_macro():
    enqueue_valid = make_enqueue_valid_macro()
    enqueue_oob = make_enqueue_oob_macro()

    @T.macro
    def push_single_blk(q_bufs, cnts, phys_blk, cfg, tok_ctx):
        q_src, m_src, m_dst, m_len, o_dst, o_len = q_bufs
        p_in, d_in, m_in, o_in = cnts
        num_blocks, block_size, token_bytes, stride_bytes = cfg
        slot_begin, dst_tok, run_toks = tok_ctx
        p_cnt, m_cnt, o_cnt = T.alloc_var('int32', init=0), T.alloc_var('int32', init=0), T.alloc_var('int32', init=0)
        c_dst = T.alloc_var('int64', init=0)
        p_cnt, c_dst, m_cnt, o_cnt = p_in, d_in, m_in, o_in
        step_b = block_size * token_bytes
        seg_b = run_toks * token_bytes
        dst_b = dst_tok * token_bytes
        if phys_blk >= 0 and phys_blk < num_blocks:
            src_b = phys_blk * stride_bytes + slot_begin * token_bytes
            p_cnt, c_dst, m_cnt = enqueue_valid(
                (q_src, m_src, m_dst, m_len), p_cnt, c_dst, m_cnt, (src_b, dst_b, seg_b, step_b)
            )
        else:
            o_cnt = enqueue_oob(o_dst, o_len, o_cnt, dst_b, seg_b)
        return p_cnt, c_dst, m_cnt, o_cnt

    return push_single_blk


def _make_single_drain_macro(pack_k: int):
    drain_pipe = make_drain_packed_pipe_macro(pack_k)
    drain_misc = make_drain_misc_macro()
    drain_oob = make_drain_oob_macro()

    @T.macro
    def drain_single_wave(src_u8, dst_u8, ub_bufs, q_bufs, cnts, step_bytes, oob_inited):
        buf_ub, misc_ub, oob_ub = ub_bufs
        q_src, m_src, m_dst, m_len, o_dst, o_len = q_bufs
        p_cnt, c_dst, m_cnt, o_cnt = cnts
        drain_pipe(src_u8, dst_u8, buf_ub, q_src, c_dst, p_cnt, step_bytes)
        drain_misc(src_u8, dst_u8, misc_ub, m_src, m_dst, m_len, m_cnt)
        return drain_oob(dst_u8, oob_ub, oob_inited, o_dst, o_len, o_cnt)

    return drain_single_wave


def _make_single_packed_batch_macro(pack_k: int):
    blk_geom = make_blk_geom_macro()
    need_flush = _make_single_needs_flush_macro(pack_k)
    push_blk = _make_single_push_blk_macro()
    drain_wave = _make_single_drain_macro(pack_k)

    @T.macro
    def run_single_batch_blks(io_bufs, ub_bufs, q_bufs, blk_cfg, b_ctx, state):
        src_p, dst_p, bt_p = io_bufs
        _, blk_sz, tok_b, _ = blk_cfg
        b_idx, base, eff_len, off, p_mb, lo_i, hi_i = b_ctx
        p_in, d_in, m_in, o_in, oob_in = state
        p_cnt, m_cnt = T.alloc_var('int32', init=0), T.alloc_var('int32', init=0)
        o_cnt, oob_init = T.alloc_var('int32', init=0), T.alloc_var('int32', init=0)
        c_dst = T.alloc_var('int64', init=0)
        p_cnt, c_dst, m_cnt, o_cnt, oob_init = p_in, d_in, m_in, o_in, oob_in
        step_bytes = blk_sz * tok_b
        for rel_i in T.serial(hi_i - lo_i):
            rel_blk = lo_i + T.cast(rel_i, 'int64')
            s_beg, r_tok, d_tok, pb = blk_geom(bt_p, b_idx, base, eff_len, off, rel_blk, blk_sz, p_mb)
            if need_flush(pb, (p_cnt, c_dst, m_cnt, o_cnt), blk_cfg, d_tok, r_tok) == 1:
                oob_init = drain_wave(src_p, dst_p, ub_bufs, q_bufs, (p_cnt, c_dst, m_cnt, o_cnt), step_bytes, oob_init)
                p_cnt, m_cnt, o_cnt = T.int32(0), T.int32(0), T.int32(0)
            p_cnt, c_dst, m_cnt, o_cnt = push_blk(
                q_bufs, (p_cnt, c_dst, m_cnt, o_cnt), pb, blk_cfg, (s_beg, d_tok, r_tok)
            )
        return p_cnt, c_dst, m_cnt, o_cnt, oob_init

    return run_single_batch_blks


def _make_single_packed_body_macro(flags: tuple[bool, bool, bool], pack_k: int, num_cores: int):
    is_cumsum, has_offsets, zero_tail = flags
    partition = make_partition_core_blks_macro(is_cumsum, has_offsets, num_cores)
    prep_batch = make_wave_batch_prep_macro(is_cumsum, has_offsets)
    run_batch = _make_single_packed_batch_macro(pack_k)
    drain_wave = _make_single_drain_macro(pack_k)
    zero_uncovered = make_zero_uncovered_macro(num_cores)

    @T.macro
    def run_single_packed_body(io_bufs, cfg, core_id):
        src_p, dst_p, bt_p, sl_p, so_p = io_bufs
        n_blks_nb, blk_sz, tok_b, stride_b, tout, p_bsz, p_mb = cfg
        buf_ub = T.alloc_shared((2, LARGE_CHUNK_BYTES), 'uint8')
        misc_ub = T.alloc_shared((MISC_CHUNK,), 'uint8')
        oob_ub = T.alloc_shared((OOB_CHUNK,), 'uint8')
        q_src = T.alloc_shared((Q_CAP,), 'int64')
        m_src, m_dst = T.alloc_shared((MISC_CAP,), 'int64'), T.alloc_shared((MISC_CAP,), 'int64')
        m_len = T.alloc_shared((MISC_CAP,), 'int32')
        o_dst, o_len = T.alloc_shared((OOB_CAP,), 'int64'), T.alloc_shared((OOB_CAP,), 'int32')
        first_cov, last_cov, my_start, my_end = partition(sl_p, so_p, p_bsz, blk_sz, tout, core_id)
        oob_inited = T.alloc_var('int32', init=0)
        if my_start < my_end:
            cur_blk, wave_run = T.alloc_var('int64', init=0), T.alloc_var('int64', init=0)
            p_cnt, m_cnt = T.alloc_var('int32', init=0), T.alloc_var('int32', init=0)
            o_cnt, c_dst = T.alloc_var('int32', init=0), T.alloc_var('int64', init=0)
            ub_bufs = (buf_ub, misc_ub, oob_ub)
            q_bufs = (q_src, m_src, m_dst, m_len, o_dst, o_len)
            blk_cfg = (n_blks_nb, blk_sz, tok_b, stride_b)
            for b_idx in T.serial(p_bsz):
                nxt_run, base, eff_len, n_blks, off = prep_batch(sl_p, so_p, b_idx, wave_run, tout, blk_sz)
                lo_i, hi_i = T.max(T.int64(0), my_start - cur_blk), T.min(n_blks, my_end - cur_blk)
                if hi_i > lo_i:
                    p_cnt, c_dst, m_cnt, o_cnt, oob_inited = run_batch(
                        (src_p, dst_p, bt_p),
                        ub_bufs,
                        q_bufs,
                        blk_cfg,
                        (b_idx, base, eff_len, off, p_mb, lo_i, hi_i),
                        (p_cnt, c_dst, m_cnt, o_cnt, oob_inited),
                    )
                cur_blk, wave_run = cur_blk + n_blks, nxt_run
            if p_cnt > 0 or m_cnt > 0 or o_cnt > 0:
                oob_inited = drain_wave(
                    src_p, dst_p, ub_bufs, q_bufs, (p_cnt, c_dst, m_cnt, o_cnt), blk_sz * tok_b, oob_inited
                )
        if zero_tail:
            oob_inited = zero_uncovered(dst_p, oob_ub, oob_inited, first_cov, last_cov, tout, core_id, tok_b)

    return run_single_packed_body


def _packed_pass_configs() -> dict:
    pass_cfg = {
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    }
    if hasattr(tilelang.PassConfigKey, 'TL_DISABLE_SHARED_MEMORY_REUSE'):
        pass_cfg[tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE] = True
    return pass_cfg


@tilelang.jit(out_idx=None, pass_configs=_packed_pass_configs())
def get_paged_kv_gather_packed_kernel(index_dtype: str, flags: tuple[bool, bool, bool], pack_k: int, num_cores: int):
    ps_b = T.dynamic('ps_b', dtype='int64')
    pd_b = T.dynamic('pd_b', dtype='int64')
    p_bsz = T.dynamic('p_bsz', dtype='int32')
    p_mb = T.dynamic('p_mb', dtype='int32')
    p_sln = T.dynamic('p_sln', dtype='int32')
    p_offn = T.dynamic('p_offn', dtype='int32')
    run_body = _make_single_packed_body_macro(flags, pack_k, num_cores)

    @T.prim_func
    def paged_kv_gather_packed_kernel(
        src_p: T.Tensor((ps_b,), 'uint8'),
        dst_p: T.Tensor((pd_b,), 'uint8'),
        bt_p: T.Tensor((p_bsz, p_mb), index_dtype),
        sl_p: T.Tensor((p_sln,), index_dtype),
        so_p: T.Tensor((p_offn,), index_dtype),
        n_blks: T.int64,
        blk_sz: T.int64,
        tok_b: T.int64,
        stride_b: T.int64,
        tout: T.int64,
    ):
        with T.Kernel(num_cores) as core_id:
            run_body((src_p, dst_p, bt_p, sl_p, so_p), (n_blks, blk_sz, tok_b, stride_b, tout, p_bsz, p_mb), core_id)

    return paged_kv_gather_packed_kernel


def _make_dual_plane_check_macro(block_size: int, token_bytes: int, pack_k: int):
    pack_cap = _pack_wave_cap(pack_k)

    @T.macro
    def plane_needs_flush(phys_blk, num_blocks, cnts, dst_tok, run_toks):
        p_cnt, c_dst, m_cnt, o_cnt = cnts
        step_b = T.int64(block_size) * T.int64(token_bytes)
        seg_b = run_toks * T.int64(token_bytes)
        dst_b = dst_tok * T.int64(token_bytes)
        is_valid = phys_blk >= 0 and phys_blk < num_blocks
        bad_dst = p_cnt > 0 and dst_b != c_dst + T.cast(p_cnt, 'int64') * step_b
        discontig = is_valid and seg_b == step_b and bad_dst
        at_cap = p_cnt >= pack_cap or m_cnt >= MISC_CAP or o_cnt >= OOB_CAP
        return T.Select(at_cap or discontig, T.int32(1), T.int32(0))

    return plane_needs_flush


def _make_dual_plane_push_macro(block_size: int, token_bytes: int, stride_bytes: int):
    enqueue_valid = make_enqueue_valid_macro()
    enqueue_oob = make_enqueue_oob_macro()

    @T.macro
    def push_dual_plane(q_bufs, cnts, phys_blk, num_blocks, slot_begin, dst_tok, run_toks):
        q_src, m_src, m_dst, m_len, o_dst, o_len = q_bufs
        p_in, d_in, m_in, o_in = cnts
        p_cnt, m_cnt, o_cnt = T.alloc_var('int32', init=0), T.alloc_var('int32', init=0), T.alloc_var('int32', init=0)
        c_dst = T.alloc_var('int64', init=0)
        p_cnt, c_dst, m_cnt, o_cnt = p_in, d_in, m_in, o_in
        tb64, sb64 = T.int64(token_bytes), T.int64(stride_bytes)
        step_b, seg_b, dst_b = T.int64(block_size) * tb64, run_toks * tb64, dst_tok * tb64
        if phys_blk >= 0 and phys_blk < num_blocks:
            src_b = phys_blk * sb64 + slot_begin * tb64
            p_cnt, c_dst, m_cnt = enqueue_valid(
                (q_src, m_src, m_dst, m_len), p_cnt, c_dst, m_cnt, (src_b, dst_b, seg_b, step_b)
            )
        else:
            o_cnt = enqueue_oob(o_dst, o_len, o_cnt, dst_b, seg_b)
        return p_cnt, c_dst, m_cnt, o_cnt

    return push_dual_plane


def _make_dual_packed_drain_macro(layout_spec: tuple[int, int, int, int, int], pack_pair: tuple[int, int]):
    block_size, tok_k, tok_v, _, _ = layout_spec
    pack_k_k, pack_k_v = pack_pair
    drain_k = make_drain_packed_pipe_macro(pack_k_k)
    drain_v = make_drain_packed_pipe_macro(pack_k_v)
    drain_misc = make_drain_misc_macro()
    drain_oob = make_drain_oob_macro()

    @T.macro
    def drain_dual_wave(io_bufs, ub_bufs, qk_bufs, qv_bufs, k_cnts, v_cnts, oob_inited):
        src_k, src_v, dst_k, dst_v = io_bufs
        buf_ub, misc_ub, oob_ub = ub_bufs
        qk_src, mk_src, mk_dst, mk_len, ok_dst, ok_len = qk_bufs
        qv_src, mv_src, mv_dst, mv_len, ov_dst, ov_len = qv_bufs
        pk_cnt, pk_dst, mk_cnt, ok_cnt = k_cnts
        pv_cnt, pv_dst, mv_cnt, ov_cnt = v_cnts
        bs64 = T.int64(block_size)
        drain_k(src_k, dst_k, buf_ub, qk_src, pk_dst, pk_cnt, bs64 * T.int64(tok_k))
        drain_v(src_v, dst_v, buf_ub, qv_src, pv_dst, pv_cnt, bs64 * T.int64(tok_v))
        drain_misc(src_k, dst_k, misc_ub, mk_src, mk_dst, mk_len, mk_cnt)
        drain_misc(src_v, dst_v, misc_ub, mv_src, mv_dst, mv_len, mv_cnt)
        nxt_init = drain_oob(dst_k, oob_ub, oob_inited, ok_dst, ok_len, ok_cnt)
        nxt_init = drain_oob(dst_v, oob_ub, nxt_init, ov_dst, ov_len, ov_cnt)
        return nxt_init

    return drain_dual_wave


def _make_dual_needs_flush_macro(block_size: int, tok_k: int, tok_v: int, pack_pair: tuple[int, int]):
    check_k = _make_dual_plane_check_macro(block_size, tok_k, pack_pair[0])
    check_v = _make_dual_plane_check_macro(block_size, tok_v, pack_pair[1])

    @T.macro
    def dual_needs_flush(pb, nb_k, nb_v, k_cnts, v_cnts, d_tok, r_tok):
        fk = check_k(pb, nb_k, k_cnts, d_tok, r_tok)
        fv = check_v(pb, nb_v, v_cnts, d_tok, r_tok)
        return T.Select(fk == 1 or fv == 1, T.int32(1), T.int32(0))

    return dual_needs_flush


def _make_dual_packed_batch_macro(layout_spec: tuple[int, int, int, int, int], pack_pair: tuple[int, int]):
    block_size, tok_k, tok_v, stride_k, stride_v = layout_spec
    blk_geom = make_blk_geom_macro()
    need_flush = _make_dual_needs_flush_macro(block_size, tok_k, tok_v, pack_pair)
    push_k = _make_dual_plane_push_macro(block_size, tok_k, stride_k)
    push_v = _make_dual_plane_push_macro(block_size, tok_v, stride_v)
    drain_wave = _make_dual_packed_drain_macro(layout_spec, pack_pair)

    @T.macro
    def run_dual_batch_blks(io_kv, bt_p, ub_bufs, qk_bufs, qv_bufs, nb_pair, b_ctx, k_in, v_in, oob_in):
        nb_k, nb_v = nb_pair
        b_idx, base, eff_len, off, p_mb, lo_i, hi_i = b_ctx
        pk, mk, ok = T.alloc_var('int32', init=0), T.alloc_var('int32', init=0), T.alloc_var('int32', init=0)
        pv, mv, ov = T.alloc_var('int32', init=0), T.alloc_var('int32', init=0), T.alloc_var('int32', init=0)
        pd, vd, oob_init = T.alloc_var('int64', init=0), T.alloc_var('int64', init=0), T.alloc_var('int32', init=0)
        pk, pd, mk, ok = k_in[0], k_in[1], k_in[2], k_in[3]
        pv, vd, mv, ov = v_in[0], v_in[1], v_in[2], v_in[3]
        oob_init = oob_in
        bs64 = T.int64(block_size)
        for rel_i in T.serial(hi_i - lo_i):
            rel_blk = lo_i + T.cast(rel_i, 'int64')
            s_beg, r_tok, d_tok, pb = blk_geom(bt_p, b_idx, base, eff_len, off, rel_blk, bs64, p_mb)
            if need_flush(pb, nb_k, nb_v, (pk, pd, mk, ok), (pv, vd, mv, ov), d_tok, r_tok) == 1:
                oob_init = drain_wave(io_kv, ub_bufs, qk_bufs, qv_bufs, (pk, pd, mk, ok), (pv, vd, mv, ov), oob_init)
                pk, mk, ok = T.int32(0), T.int32(0), T.int32(0)
                pv, mv, ov = T.int32(0), T.int32(0), T.int32(0)
            pk, pd, mk, ok = push_k(qk_bufs, (pk, pd, mk, ok), pb, nb_k, s_beg, d_tok, r_tok)
            pv, vd, mv, ov = push_v(qv_bufs, (pv, vd, mv, ov), pb, nb_v, s_beg, d_tok, r_tok)
        return (pk, pd, mk, ok), (pv, vd, mv, ov), oob_init

    return run_dual_batch_blks


def _make_dual_packed_loop_macro(
    layout_spec: tuple[int, int, int, int, int],
    flags: tuple[bool, bool],
    pack_pair: tuple[int, int],
):
    is_cumsum, has_offsets = flags
    block_size = layout_spec[0]
    prep_batch = make_wave_batch_prep_macro(is_cumsum, has_offsets)
    run_batch = _make_dual_packed_batch_macro(layout_spec, pack_pair)
    drain_wave = _make_dual_packed_drain_macro(layout_spec, pack_pair)

    @T.macro
    def run_dual_loop(io_bufs, ub_bufs, qk_bufs, qv_bufs, cfg, bounds):
        k_src, v_src, k_dst, v_dst, bt_p, sl_p, so_p = io_bufs
        nb_k, nb_v, tout, p_bsz, p_mb = cfg
        my_start, my_end = bounds
        bs64 = T.int64(block_size)
        cur_blk, wave_run = T.alloc_var('int64', init=0), T.alloc_var('int64', init=0)
        pk, mk, ok = T.alloc_var('int32', init=0), T.alloc_var('int32', init=0), T.alloc_var('int32', init=0)
        pv, mv, ov = T.alloc_var('int32', init=0), T.alloc_var('int32', init=0), T.alloc_var('int32', init=0)
        pd, vd, oob_init = T.alloc_var('int64', init=0), T.alloc_var('int64', init=0), T.alloc_var('int32', init=0)
        io_kv = (k_src, v_src, k_dst, v_dst)
        for b_idx in T.serial(p_bsz):
            nxt_run, base, eff_len, n_blks, off = prep_batch(sl_p, so_p, b_idx, wave_run, tout, bs64)
            lo_i, hi_i = T.max(T.int64(0), my_start - cur_blk), T.min(n_blks, my_end - cur_blk)
            if hi_i > lo_i:
                k_out, v_out, oob_init = run_batch(
                    io_kv,
                    bt_p,
                    ub_bufs,
                    qk_bufs,
                    qv_bufs,
                    (nb_k, nb_v),
                    (b_idx, base, eff_len, off, p_mb, lo_i, hi_i),
                    (pk, pd, mk, ok),
                    (pv, vd, mv, ov),
                    oob_init,
                )
                pk, pd, mk, ok = k_out[0], k_out[1], k_out[2], k_out[3]
                pv, vd, mv, ov = v_out[0], v_out[1], v_out[2], v_out[3]
            cur_blk, wave_run = cur_blk + n_blks, nxt_run
        has_k = pk > 0 or mk > 0 or ok > 0
        has_v = pv > 0 or mv > 0 or ov > 0
        if has_k or has_v:
            oob_init = drain_wave(io_kv, ub_bufs, qk_bufs, qv_bufs, (pk, pd, mk, ok), (pv, vd, mv, ov), oob_init)
        return oob_init

    return run_dual_loop


def _make_dual_packed_body_macro(
    layout_spec: tuple[int, int, int, int, int],
    flags: tuple[bool, bool, bool],
    pack_pair: tuple[int, int],
    num_cores: int,
):
    is_cumsum, has_offsets, zero_tail = flags
    block_size, tok_k, tok_v, _, _ = layout_spec
    partition = make_partition_core_blks_macro(is_cumsum, has_offsets, num_cores)
    run_loop = _make_dual_packed_loop_macro(layout_spec, (is_cumsum, has_offsets), pack_pair)
    zero_uncovered = make_zero_uncovered_macro(num_cores)

    @T.macro
    def run_dual_packed_body(io_bufs, cfg, core_id):
        _, _, k_dst, v_dst, _, sl_p, so_p = io_bufs
        _, _, tout, p_bsz, _ = cfg
        buf_ub = T.alloc_shared((2, LARGE_CHUNK_BYTES), 'uint8')
        misc_ub = T.alloc_shared((MISC_CHUNK,), 'uint8')
        oob_ub = T.alloc_shared((OOB_CHUNK,), 'uint8')
        qk_src, qv_src = T.alloc_shared((Q_CAP,), 'int64'), T.alloc_shared((Q_CAP,), 'int64')
        mk_src, mk_dst = T.alloc_shared((MISC_CAP,), 'int64'), T.alloc_shared((MISC_CAP,), 'int64')
        mv_src, mv_dst = T.alloc_shared((MISC_CAP,), 'int64'), T.alloc_shared((MISC_CAP,), 'int64')
        mk_len, mv_len = T.alloc_shared((MISC_CAP,), 'int32'), T.alloc_shared((MISC_CAP,), 'int32')
        ok_dst, ov_dst = T.alloc_shared((OOB_CAP,), 'int64'), T.alloc_shared((OOB_CAP,), 'int64')
        ok_len, ov_len = T.alloc_shared((OOB_CAP,), 'int32'), T.alloc_shared((OOB_CAP,), 'int32')
        bs64 = T.int64(block_size)
        first_cov, last_cov, my_start, my_end = partition(sl_p, so_p, p_bsz, bs64, tout, core_id)
        oob_inited = T.alloc_var('int32', init=0)
        if my_start < my_end:
            qk_bufs = (qk_src, mk_src, mk_dst, mk_len, ok_dst, ok_len)
            qv_bufs = (qv_src, mv_src, mv_dst, mv_len, ov_dst, ov_len)
            oob_inited = run_loop(io_bufs, (buf_ub, misc_ub, oob_ub), qk_bufs, qv_bufs, cfg, (my_start, my_end))
        if zero_tail:
            oob_inited = zero_uncovered(k_dst, oob_ub, oob_inited, first_cov, last_cov, tout, core_id, T.int64(tok_k))
            oob_inited = zero_uncovered(v_dst, oob_ub, oob_inited, first_cov, last_cov, tout, core_id, T.int64(tok_v))

    return run_dual_packed_body


@tilelang.jit(out_idx=None, pass_configs=_packed_pass_configs())
def get_paged_kv_gather_dual_packed_kernel(
    index_dtype: str,
    flags: tuple[bool, bool, bool],
    layout_spec: tuple[int, int, int, int, int],
    pack_pair: tuple[int, int],
    num_cores: int,
):
    pk_sb, pv_sb = T.dynamic('pk_sb', dtype='int64'), T.dynamic('pv_sb', dtype='int64')
    pk_db, pv_db = T.dynamic('pk_db', dtype='int64'), T.dynamic('pv_db', dtype='int64')
    p_bsz, p_mb = T.dynamic('p_bsz', dtype='int32'), T.dynamic('p_mb', dtype='int32')
    p_sln, p_offn = T.dynamic('p_sln', dtype='int32'), T.dynamic('p_offn', dtype='int32')
    run_body = _make_dual_packed_body_macro(layout_spec, flags, pack_pair, num_cores)

    @T.prim_func
    def paged_kv_gather_dual_packed_kernel(
        k_src: T.Tensor((pk_sb,), 'uint8'),
        v_src: T.Tensor((pv_sb,), 'uint8'),
        k_dst: T.Tensor((pk_db,), 'uint8'),
        v_dst: T.Tensor((pv_db,), 'uint8'),
        bt_p: T.Tensor((p_bsz, p_mb), index_dtype),
        sl_p: T.Tensor((p_sln,), index_dtype),
        so_p: T.Tensor((p_offn,), index_dtype),
        nk: T.int64,
        nv: T.int64,
        tout: T.int64,
    ):
        with T.Kernel(num_cores) as core_id:
            nk_v = T.alloc_var('int64', init=0)
            nv_v = T.alloc_var('int64', init=0)
            tout_v = T.alloc_var('int64', init=0)
            nk_v = nk
            nv_v = nv
            tout_v = tout
            run_body((k_src, v_src, k_dst, v_dst, bt_p, sl_p, so_p), (nk_v, nv_v, tout_v, p_bsz, p_mb), core_id)

    return paged_kv_gather_dual_packed_kernel
