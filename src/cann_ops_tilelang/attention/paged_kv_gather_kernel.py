# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import tilelang
import tilelang.ascend.language as T

from .impl.paged_kv_gather_common import LARGE_CHUNK_BYTES, OOB_CHUNK, SINGLE_TINY_CHUNK_BYTES
from .impl.paged_kv_gather_macros import (
    make_block_range_macro,
    make_calc_lockstep_stride_macro,
    make_clamp_cov_macro,
    make_copy_or_zero_macro,
    make_lookup_phys_macro,
    make_read_req_macro,
    make_zero_span_macro,
    make_zero_uncovered_macro,
)


def _manual_sync_pass_configs() -> dict:
    cfg = {
        tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: False,
        tilelang.PassConfigKey.TL_DISABLE_DATA_RACE_CHECK: True,
    }
    if hasattr(tilelang.PassConfigKey, 'TL_DISABLE_SHARED_MEMORY_REUSE'):
        cfg[tilelang.PassConfigKey.TL_DISABLE_SHARED_MEMORY_REUSE] = True
    return cfg


@tilelang.jit(out_idx=None, pass_configs=_manual_sync_pass_configs())
def get_paged_kv_gather_tiny_kernel(index_dtype: str, zero_tail: bool):
    src_b = T.dynamic('src_b', dtype='int64')
    dst_b = T.dynamic('dst_b', dtype='int64')
    bsz = T.dynamic('bsz', dtype='int32')
    mb = T.dynamic('mb', dtype='int32')
    sl_n = T.dynamic('sl_n', dtype='int32')
    zero_span = make_zero_span_macro()

    @T.prim_func
    def paged_kv_gather_tiny_kernel(
        src_u8: T.Tensor((src_b,), 'uint8'),
        dst_u8: T.Tensor((dst_b,), 'uint8'),
        block_tables: T.Tensor((bsz, mb), index_dtype),
        seq_lens: T.Tensor((sl_n,), index_dtype),
        num_blocks: T.int64,
        token_bytes: T.int64,
        cache_block_stride_bytes: T.int64,
        t_out: T.int64,
    ):
        with T.Kernel(1) as _:
            buf_ub = T.alloc_shared((SINGLE_TINY_CHUNK_BYTES,), 'uint8')
            oob_ub = T.alloc_shared((OOB_CHUNK,), 'uint8')
            oob_inited = T.alloc_var('int32', init=0)
            req_len = T.cast(seq_lens[0], 'int64')
            eff_len = T.min(T.max(T.int64(0), req_len), t_out)
            if eff_len > 0:
                n_bytes = eff_len * token_bytes
                phys_blk = T.alloc_var('int64', init=-1)
                if mb > 0:
                    phys_blk = T.cast(block_tables[0, 0], 'int64')
                if phys_blk >= 0 and phys_blk < num_blocks:
                    s_off = phys_blk * cache_block_stride_bytes
                    s_end = s_off + n_bytes
                    T.copy(src_u8[s_off:s_end], buf_ub[:n_bytes])
                    T.ascend_set_flag('MTE2_MTE3', 0)
                    T.ascend_wait_flag('MTE2_MTE3', 0)
                    T.copy(buf_ub[:n_bytes], dst_u8[:n_bytes])
                    T.ascend_set_flag('MTE3_MTE2', 0)
                    T.ascend_wait_flag('MTE3_MTE2', 0)
                else:
                    oob_inited = zero_span(dst_u8, oob_ub, oob_inited, T.int64(0), n_bytes)
            if zero_tail and eff_len > 0:
                T.ascend_set_flag('MTE3_S', 0)
                T.ascend_wait_flag('MTE3_S', 0)
            if zero_tail and eff_len < t_out:
                oob_inited = zero_span(
                    dst_u8, oob_ub, oob_inited, eff_len * token_bytes, (t_out - eff_len) * token_bytes
                )

    return paged_kv_gather_tiny_kernel


def _make_single_lockstep_batch_macro(has_offsets: bool, num_cores: int):
    block_range = make_block_range_macro(has_offsets)
    calc_stride = make_calc_lockstep_stride_macro(num_cores)
    lookup_phys = make_lookup_phys_macro()
    copy_or_zero = make_copy_or_zero_macro(LARGE_CHUNK_BYTES)

    @T.macro
    def run_single_batch(io_bufs, ub_bufs, meta, b_info, state):
        src_u8, dst_u8, block_tables, seq_offsets = io_bufs
        buf_ub, oob_ub = ub_bufs
        num_blocks, block_size, token_bytes, stride_bytes, max_blocks = meta
        b_idx, cur_base, eff_len, core_id = b_info
        global_blk, oob_inited = state
        nxt_init = T.alloc_var('int32', init=0)
        nxt_init = oob_inited
        off, first_blk, in_blk0, first_seg, num_blks = block_range(seq_offsets, b_idx, eff_len, block_size)
        rem, n_mine = calc_stride(global_blk, num_blks, core_id)
        for m in T.serial(n_mine):
            rel_blk = rem + T.cast(m, 'int64') * T.int64(num_cores)
            slot_begin = T.Select(rel_blk == 0, in_blk0, T.int64(0))
            copied_before = T.Select(rel_blk == 0, T.int64(0), first_seg + (rel_blk - T.int64(1)) * block_size)
            run_tokens = T.min(block_size - slot_begin, eff_len - copied_before)
            dst_base_b = (cur_base + copied_before) * token_bytes
            phys_blk = lookup_phys(block_tables, b_idx, off, first_blk, rel_blk, max_blocks)
            is_valid = T.Select(phys_blk >= 0 and phys_blk < num_blocks, T.int32(1), T.int32(0))
            safe_pb = T.Select(is_valid == 1, phys_blk, T.int64(0))
            src_base_b = T.Select(is_valid == 1, safe_pb * stride_bytes + slot_begin * token_bytes, T.int64(0))
            nxt_init = copy_or_zero(
                src_u8, dst_u8, buf_ub, oob_ub, nxt_init, is_valid, src_base_b, dst_base_b, run_tokens * token_bytes
            )
        return global_blk + num_blks, nxt_init

    return run_single_batch


@tilelang.jit(out_idx=None, pass_configs=_manual_sync_pass_configs())
def get_paged_kv_gather_lockstep_kernel(index_dtype: str, flags: tuple[bool, bool, bool], num_cores: int):
    is_cumsum, has_offsets, zero_tail = flags
    src_b = T.dynamic('src_b', dtype='int64')
    dst_b = T.dynamic('dst_b', dtype='int64')
    bsz = T.dynamic('bsz', dtype='int32')
    mb = T.dynamic('mb', dtype='int32')
    sl_n = T.dynamic('sl_n', dtype='int32')
    off_n = T.dynamic('off_n', dtype='int32')
    read_req = make_read_req_macro(is_cumsum)
    clamp_cov = make_clamp_cov_macro()
    run_batch = _make_single_lockstep_batch_macro(has_offsets, num_cores)
    zero_uncovered = make_zero_uncovered_macro(num_cores)

    @T.prim_func
    def paged_kv_gather_lockstep_kernel(
        src_u8: T.Tensor((src_b,), 'uint8'),
        dst_u8: T.Tensor((dst_b,), 'uint8'),
        block_tables: T.Tensor((bsz, mb), index_dtype),
        seq_lens: T.Tensor((sl_n,), index_dtype),
        seq_offsets: T.Tensor((off_n,), index_dtype),
        num_blocks: T.int64,
        block_size: T.int64,
        token_bytes: T.int64,
        cache_block_stride_bytes: T.int64,
        t_out: T.int64,
    ):
        with T.Kernel(num_cores) as core_id:
            buf_ub = T.alloc_shared((LARGE_CHUNK_BYTES,), 'uint8')
            oob_ub = T.alloc_shared((OOB_CHUNK,), 'uint8')
            running_out = T.alloc_var('int64', init=0)
            global_blk = T.alloc_var('int64', init=0)
            first_cov = T.alloc_var('int64', init=0)
            last_cov = T.alloc_var('int64', init=0)
            oob_inited = T.alloc_var('int32', init=0)
            first_cov = t_out
            io_bufs = (src_u8, dst_u8, block_tables, seq_offsets)
            meta = (num_blocks, block_size, token_bytes, cache_block_stride_bytes, mb)
            for b_idx in T.serial(bsz):
                running_out, cur_base, req_len = read_req(seq_lens, b_idx, running_out, t_out)
                if req_len > 0 and cur_base >= 0 and cur_base < t_out:
                    eff_len, cov_end = clamp_cov(cur_base, req_len, t_out)
                    first_cov = T.min(first_cov, cur_base)
                    last_cov = T.max(last_cov, cov_end)
                    global_blk, oob_inited = run_batch(
                        io_bufs, (buf_ub, oob_ub), meta, (b_idx, cur_base, eff_len, core_id), (global_blk, oob_inited)
                    )
            if zero_tail:
                oob_inited = zero_uncovered(
                    dst_u8, oob_ub, oob_inited, first_cov, last_cov, t_out, core_id, token_bytes
                )

    return paged_kv_gather_lockstep_kernel


def _make_dual_plane_step_macro(token_bytes: int, stride_bytes: int):
    copy_or_zero = make_copy_or_zero_macro(LARGE_CHUNK_BYTES)

    @T.macro
    def run_dual_plane(src_u8, dst_u8, buf_ub, oob_ub, oob_inited, phys_blk, num_blocks, slot_begin, dst_tok, run_toks):
        nxt_init = T.alloc_var('int32', init=0)
        nxt_init = oob_inited
        if token_bytes > 0:
            tb64, sb64 = T.int64(token_bytes), T.int64(stride_bytes)
            is_valid = T.Select(phys_blk >= 0 and phys_blk < num_blocks, T.int32(1), T.int32(0))
            safe_pb = T.Select(is_valid == 1, phys_blk, T.int64(0))
            src_b = T.Select(is_valid == 1, safe_pb * sb64 + slot_begin * tb64, T.int64(0))
            nxt_init = copy_or_zero(
                src_u8, dst_u8, buf_ub, oob_ub, nxt_init, is_valid, src_b, dst_tok * tb64, run_toks * tb64
            )
        return nxt_init

    return run_dual_plane


def _make_dual_lockstep_batch_macro(layout_spec: tuple[int, int, int, int, int], has_offsets: bool, num_cores: int):
    block_size, tok_k, tok_v, stride_k, stride_v = layout_spec
    block_range = make_block_range_macro(has_offsets)
    calc_stride = make_calc_lockstep_stride_macro(num_cores)
    lookup_phys = make_lookup_phys_macro()
    step_k = _make_dual_plane_step_macro(tok_k, stride_k)
    step_v = _make_dual_plane_step_macro(tok_v, stride_v)

    @T.macro
    def run_dual_batch(io_bufs, ub_bufs, meta, b_info, state):
        src_k_u8, src_v_u8, dst_k_u8, dst_v_u8, block_tables, seq_offsets = io_bufs
        buf_ub, oob_ub = ub_bufs
        nb_k, nb_v, max_blocks = meta
        b_idx, cur_base, eff_len, core_id = b_info
        global_blk, oob_inited = state
        nxt_init = T.alloc_var('int32', init=0)
        nxt_init = oob_inited
        bs64 = T.int64(block_size)
        off, first_blk, in0, seg0, num_blks = block_range(seq_offsets, b_idx, eff_len, bs64)
        rem, n_mine = calc_stride(global_blk, num_blks, core_id)
        for m in T.serial(n_mine):
            rel = rem + T.cast(m, 'int64') * T.int64(num_cores)
            s_beg = T.Select(rel == 0, in0, T.int64(0))
            copied = T.Select(rel == 0, T.int64(0), seg0 + (rel - T.int64(1)) * bs64)
            r_tok = T.min(bs64 - s_beg, eff_len - copied)
            d_tok = cur_base + copied
            pb = lookup_phys(block_tables, b_idx, off, first_blk, rel, max_blocks)
            nxt_init = step_k(src_k_u8, dst_k_u8, buf_ub, oob_ub, nxt_init, pb, nb_k, s_beg, d_tok, r_tok)
            nxt_init = step_v(src_v_u8, dst_v_u8, buf_ub, oob_ub, nxt_init, pb, nb_v, s_beg, d_tok, r_tok)
        return global_blk + num_blks, nxt_init

    return run_dual_batch


def _make_dual_lockstep_body_macro(
    layout_spec: tuple[int, int, int, int, int], flags: tuple[bool, bool, bool], num_cores: int
):
    is_cumsum, has_offsets, zero_tail = flags
    _, tok_k, tok_v, _, _ = layout_spec
    read_req = make_read_req_macro(is_cumsum)
    clamp_cov = make_clamp_cov_macro()
    run_batch = _make_dual_lockstep_batch_macro(layout_spec, has_offsets, num_cores)
    zero_uncovered = make_zero_uncovered_macro(num_cores)

    @T.macro
    def run_dual_lockstep_body(io_bufs, dims, core_id):
        src_k_u8, src_v_u8, dst_k_u8, dst_v_u8, block_tables, seq_lens, seq_offsets = io_bufs
        nb_k, nb_v, out_tokens, bsz, mb = dims
        buf_ub = T.alloc_shared((LARGE_CHUNK_BYTES,), 'uint8')
        oob_ub = T.alloc_shared((OOB_CHUNK,), 'uint8')
        running_out = T.alloc_var('int64', init=0)
        global_blk = T.alloc_var('int64', init=0)
        first_cov = T.alloc_var('int64', init=0)
        last_cov = T.alloc_var('int64', init=0)
        oob_inited = T.alloc_var('int32', init=0)
        first_cov = out_tokens
        batch_io = (src_k_u8, src_v_u8, dst_k_u8, dst_v_u8, block_tables, seq_offsets)
        for b_idx in T.serial(bsz):
            running_out, cur_base, req_len = read_req(seq_lens, b_idx, running_out, out_tokens)
            if req_len > 0 and cur_base >= 0 and cur_base < out_tokens:
                eff_len, cov_end = clamp_cov(cur_base, req_len, out_tokens)
                first_cov = T.min(first_cov, cur_base)
                last_cov = T.max(last_cov, cov_end)
                global_blk, oob_inited = run_batch(
                    batch_io,
                    (buf_ub, oob_ub),
                    (nb_k, nb_v, mb),
                    (b_idx, cur_base, eff_len, core_id),
                    (global_blk, oob_inited),
                )
        if zero_tail:
            if tok_k > 0:
                oob_inited = zero_uncovered(
                    dst_k_u8, oob_ub, oob_inited, first_cov, last_cov, out_tokens, core_id, T.int64(tok_k)
                )
            if tok_v > 0:
                oob_inited = zero_uncovered(
                    dst_v_u8, oob_ub, oob_inited, first_cov, last_cov, out_tokens, core_id, T.int64(tok_v)
                )

    return run_dual_lockstep_body


@tilelang.jit(out_idx=None, pass_configs=_manual_sync_pass_configs())
def get_paged_kv_gather_dual_lockstep_kernel(
    index_dtype: str,
    flags: tuple[bool, bool, bool],
    layout_spec: tuple[int, int, int, int, int],
    num_cores: int,
):
    sk_b, sv_b = T.dynamic('sk_b', dtype='int64'), T.dynamic('sv_b', dtype='int64')
    dk_b, dv_b = T.dynamic('dk_b', dtype='int64'), T.dynamic('dv_b', dtype='int64')
    bsz, mb = T.dynamic('bsz', dtype='int32'), T.dynamic('mb', dtype='int32')
    sl_n, off_n = T.dynamic('sl_n', dtype='int32'), T.dynamic('off_n', dtype='int32')
    run_body = _make_dual_lockstep_body_macro(layout_spec, flags, num_cores)

    @T.prim_func
    def paged_kv_gather_dual_lockstep_kernel(
        src_k_u8: T.Tensor((sk_b,), 'uint8'),
        src_v_u8: T.Tensor((sv_b,), 'uint8'),
        dst_k_u8: T.Tensor((dk_b,), 'uint8'),
        dst_v_u8: T.Tensor((dv_b,), 'uint8'),
        block_tables: T.Tensor((bsz, mb), index_dtype),
        seq_lens: T.Tensor((sl_n,), index_dtype),
        seq_offsets: T.Tensor((off_n,), index_dtype),
        num_blocks_k: T.int64,
        num_blocks_v: T.int64,
        out_tokens: T.int64,
    ):
        with T.Kernel(num_cores) as core_id:
            nb_k_v = T.alloc_var('int64', init=0)
            nb_v_v = T.alloc_var('int64', init=0)
            t_out_v = T.alloc_var('int64', init=0)
            nb_k_v = num_blocks_k
            nb_v_v = num_blocks_v
            t_out_v = out_tokens
            run_body(
                (src_k_u8, src_v_u8, dst_k_u8, dst_v_u8, block_tables, seq_lens, seq_offsets),
                (nb_k_v, nb_v_v, t_out_v, bsz, mb),
                core_id,
            )

    return paged_kv_gather_dual_lockstep_kernel
