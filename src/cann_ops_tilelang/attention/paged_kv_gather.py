# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch

from cann_ops_tilelang.config import get_num_vector_cores, require_ascend

if TYPE_CHECKING:
    from .impl.paged_kv_gather_common import CacheMeta, GatherOptions, MetaInfo

_SINGLE_SCHEMA = (
    '(Tensor kv_cache, Tensor block_tables, Tensor seq_lens, SymInt total_tokens, '
    'Tensor? seq_offsets=None, bool is_seq_lens_cumsum=False, str oob_mode="zero") -> Tensor'
)
_SINGLE_OUT_SCHEMA = (
    '(Tensor kv_cache, Tensor block_tables, Tensor seq_lens, Tensor(a!) out, '
    'Tensor? seq_offsets=None, bool is_seq_lens_cumsum=False, str oob_mode="zero") -> ()'
)
_DUAL_SCHEMA = (
    '(Tensor key_cache, Tensor value_cache, Tensor block_tables, Tensor seq_lens, SymInt total_tokens, '
    'Tensor? seq_offsets=None, bool is_seq_lens_cumsum=False, str oob_mode="zero") -> (Tensor, Tensor)'
)
_DUAL_OUT_SCHEMA = (
    '(Tensor key_cache, Tensor value_cache, Tensor block_tables, Tensor seq_lens, '
    'Tensor(a!) key_out, Tensor(b!) value_out, '
    'Tensor? seq_offsets=None, bool is_seq_lens_cumsum=False, str oob_mode="zero") -> ()'
)


@functools.cache
def _common():
    from .impl import paged_kv_gather_common

    return paged_kv_gather_common


@functools.cache
def _kernels():
    from . import paged_kv_gather_kernel

    return paged_kv_gather_kernel


@functools.cache
def _packed():
    from .impl import paged_kv_gather_packed

    return paged_kv_gather_packed


def _select_single_kernel(
    c_meta: CacheMeta, m_info: MetaInfo, opts: GatherOptions, t_out: int, zero_tail: bool, num_cores: int
):
    pgc = _common()
    flags = (opts.is_seq_lens_cumsum, m_info.has_offsets, zero_tail)
    blk_bytes = c_meta.block_size * c_meta.token_bytes
    if m_info.batch_size > 0 and blk_bytes < pgc.SMALL_PACK_THRESH_BYTES:
        per_core_blks = max(1, (t_out // c_meta.block_size) // num_cores)
        pack_k = pgc.select_pack_k(blk_bytes, per_core_blks)
        return _packed().get_paged_kv_gather_packed_kernel(m_info.idx_dtype_str, flags, pack_k, num_cores)
    return _kernels().get_paged_kv_gather_lockstep_kernel(m_info.idx_dtype_str, flags, num_cores)


def _is_tiny_single(c_meta: CacheMeta, m_info: MetaInfo, opts: GatherOptions, t_out: int) -> bool:
    return (
        m_info.batch_size == 1
        and not opts.is_seq_lens_cumsum
        and not m_info.has_offsets
        and t_out <= c_meta.block_size
        and t_out * c_meta.token_bytes <= _common().SINGLE_TINY_CHUNK_BYTES
    )


def _launch_single(
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    out_tensor: torch.Tensor,
    c_meta: CacheMeta,
    m_info: MetaInfo,
    opts: GatherOptions,
    t_out: int,
    zero_tail: bool,
) -> None:
    no_work = t_out == 0 or c_meta.token_bytes == 0
    if no_work or (m_info.batch_size == 0 and not zero_tail):
        return
    pgc = _common()
    num_cores = get_num_vector_cores()
    dst_u8 = pgc.contig_to_u8(out_tensor)
    src_u8 = pgc.cache_to_u8(kv_cache, c_meta, dst_u8[:1])
    if _is_tiny_single(c_meta, m_info, opts, t_out):
        compiled = _kernels().get_paged_kv_gather_tiny_kernel(m_info.idx_dtype_str, zero_tail)
        pgc.log_kernel_source(compiled)
        compiled(
            src_u8,
            dst_u8,
            block_tables,
            seq_lens,
            c_meta.num_blocks,
            c_meta.token_bytes,
            c_meta.block_stride_bytes,
            t_out,
        )
        return
    offsets_arg = opts.seq_offsets if m_info.has_offsets else seq_lens
    compiled = _select_single_kernel(c_meta, m_info, opts, t_out, zero_tail, num_cores)
    pgc.log_kernel_source(compiled)
    compiled(
        src_u8,
        dst_u8,
        block_tables,
        seq_lens,
        offsets_arg,
        c_meta.num_blocks,
        c_meta.block_size,
        c_meta.token_bytes,
        c_meta.block_stride_bytes,
        t_out,
    )


def _prepare_dual_u8_views(
    caches: tuple[torch.Tensor, torch.Tensor],
    outs: tuple[torch.Tensor, torch.Tensor],
    k_meta: CacheMeta,
    v_meta: CacheMeta,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    pgc = _common()
    key_cache, value_cache = caches
    k_tensor, v_tensor = outs
    k_active = k_meta.token_bytes > 0
    v_active = v_meta.token_bytes > 0
    dst_k_raw = pgc.contig_to_u8(k_tensor) if k_active else None
    dst_v_raw = pgc.contig_to_u8(v_tensor) if v_active else None
    fallback_u8 = dst_k_raw[:1] if dst_k_raw is not None else dst_v_raw[:1]
    dst_k_u8 = dst_k_raw if dst_k_raw is not None else fallback_u8
    dst_v_u8 = dst_v_raw if dst_v_raw is not None else fallback_u8
    src_k_u8 = pgc.cache_to_u8(key_cache, k_meta, fallback_u8) if k_active else fallback_u8
    src_v_u8 = pgc.cache_to_u8(value_cache, v_meta, fallback_u8) if v_active else fallback_u8
    return src_k_u8, src_v_u8, dst_k_u8, dst_v_u8


def _select_dual_kernel(
    k_meta: CacheMeta,
    v_meta: CacheMeta,
    m_info: MetaInfo,
    opts: GatherOptions,
    t_out: int,
    zero_tail: bool,
):
    pgc = _common()
    num_cores = get_num_vector_cores()
    blk_k = k_meta.block_size * k_meta.token_bytes
    blk_v = v_meta.block_size * v_meta.token_bytes
    flags = (opts.is_seq_lens_cumsum, m_info.has_offsets, zero_tail)
    layout_spec = (
        k_meta.block_size,
        k_meta.token_bytes,
        v_meta.token_bytes,
        k_meta.block_stride_bytes,
        v_meta.block_stride_bytes,
    )
    use_packed = (
        m_info.batch_size > 0
        and blk_k > 0
        and blk_v > 0
        and min(blk_k, blk_v) < pgc.SMALL_PACK_THRESH_BYTES
        and max(blk_k, blk_v) <= pgc.LARGE_CHUNK_BYTES
    )
    if use_packed:
        per_core_blks = max(1, (t_out // k_meta.block_size) // num_cores)
        pack_pair = (pgc.select_pack_k(blk_k, per_core_blks), pgc.select_pack_k(blk_v, per_core_blks))
        return _packed().get_paged_kv_gather_dual_packed_kernel(
            m_info.idx_dtype_str, flags, layout_spec, pack_pair, num_cores
        )
    return _kernels().get_paged_kv_gather_dual_lockstep_kernel(m_info.idx_dtype_str, flags, layout_spec, num_cores)


def _launch_dual(
    caches: tuple[torch.Tensor, torch.Tensor],
    outs: tuple[torch.Tensor, torch.Tensor],
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    k_meta: CacheMeta,
    v_meta: CacheMeta,
    m_info: MetaInfo,
    opts: GatherOptions,
    t_out: int,
    zero_tail: bool,
) -> None:
    if t_out == 0 or (k_meta.token_bytes == 0 and v_meta.token_bytes == 0):
        return
    if m_info.batch_size == 0 and not zero_tail:
        return
    pgc = _common()
    src_k_u8, src_v_u8, dst_k_u8, dst_v_u8 = _prepare_dual_u8_views(caches, outs, k_meta, v_meta)
    offsets_arg = opts.seq_offsets if m_info.has_offsets else seq_lens
    compiled = _select_dual_kernel(k_meta, v_meta, m_info, opts, t_out, zero_tail)
    pgc.log_kernel_source(compiled)
    compiled(
        src_k_u8,
        src_v_u8,
        dst_k_u8,
        dst_v_u8,
        block_tables,
        seq_lens,
        offsets_arg,
        k_meta.num_blocks,
        v_meta.num_blocks,
        t_out,
    )


def _maybe_check_strict(
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    opts: GatherOptions,
    metas: tuple[CacheMeta, ...],
    t_out: int,
) -> None:
    if opts.oob_mode != 'strict':
        return
    active_nb = tuple(m.num_blocks for m in metas if m.token_bytes > 0)
    _common().check_strict_oob(block_tables, seq_lens, opts, metas[0].block_size, t_out, active_nb)


def _validate_single_out(
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    opts: GatherOptions,
    check_ptr: bool,
) -> tuple[CacheMeta, MetaInfo, int]:
    pgc = _common()
    c_meta = pgc.validate_cache(kv_cache, 'kv_cache', check_ptr)
    m_info = pgc.validate_metadata(block_tables, seq_lens, opts, check_ptr)
    t_out = pgc.validate_out_tensor(out, 'out', kv_cache.dtype, tuple(kv_cache.shape[2:]))
    pgc.check_out_overlaps_inputs(
        out, 'out', ((kv_cache, c_meta),), (block_tables, seq_lens, opts.seq_offsets), check_ptr
    )
    return c_meta, m_info, t_out


def _validate_dual_caches(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    check_ptr: bool,
) -> tuple[CacheMeta, CacheMeta]:
    pgc = _common()
    k_meta = pgc.validate_cache(key_cache, 'key_cache', check_ptr)
    v_meta = pgc.validate_cache(value_cache, 'value_cache', check_ptr)
    if key_cache.shape[1] != value_cache.shape[1]:
        raise ValueError(f'key_cache block_size ({key_cache.shape[1]}) must equal value_cache ({value_cache.shape[1]})')
    return k_meta, v_meta


def _validate_dual_out(
    caches: tuple[torch.Tensor, torch.Tensor],
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    outs: tuple[torch.Tensor, torch.Tensor],
    opts: GatherOptions,
    check_ptr: bool,
) -> tuple[CacheMeta, CacheMeta, MetaInfo, int]:
    pgc = _common()
    key_cache, value_cache = caches
    key_out, value_out = outs
    k_meta, v_meta = _validate_dual_caches(key_cache, value_cache, check_ptr)
    m_info = pgc.validate_metadata(block_tables, seq_lens, opts, check_ptr)
    t_out = pgc.validate_out_tensor(key_out, 'key_out', key_cache.dtype, tuple(key_cache.shape[2:]))
    t_out_v = pgc.validate_out_tensor(value_out, 'value_out', value_cache.dtype, tuple(value_cache.shape[2:]))
    if t_out != t_out_v:
        raise ValueError(f'key_out.shape[0] ({t_out}) must equal value_out.shape[0] ({t_out_v})')
    pgc.check_out_pair_overlap(key_out, value_out, check_ptr)
    cache_pairs = ((key_cache, k_meta), (value_cache, v_meta))
    meta_tensors = (block_tables, seq_lens, opts.seq_offsets)
    pgc.check_out_overlaps_inputs(key_out, 'key_out', cache_pairs, meta_tensors, check_ptr)
    pgc.check_out_overlaps_inputs(value_out, 'value_out', cache_pairs, meta_tensors, check_ptr)
    return k_meta, v_meta, m_info, t_out


def _paged_kv_gather_impl(
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    total_tokens: int,
    opts: GatherOptions,
) -> torch.Tensor:
    pgc = _common()
    c_meta = pgc.validate_cache(kv_cache, 'kv_cache', True)
    m_info = pgc.validate_metadata(block_tables, seq_lens, opts, True)
    t_out = pgc.validate_total_tokens(total_tokens)
    require_ascend()
    _maybe_check_strict(block_tables, seq_lens, opts, (c_meta,), t_out)
    out_tensor = torch.empty((t_out, *kv_cache.shape[2:]), dtype=kv_cache.dtype, device=kv_cache.device)
    _launch_single(kv_cache, block_tables, seq_lens, out_tensor, c_meta, m_info, opts, t_out, True)
    return out_tensor


def _paged_kv_gather_out_impl(
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    opts: GatherOptions,
) -> None:
    c_meta, m_info, t_out = _validate_single_out(kv_cache, block_tables, seq_lens, out, opts, True)
    require_ascend()
    _maybe_check_strict(block_tables, seq_lens, opts, (c_meta,), t_out)
    _launch_single(kv_cache, block_tables, seq_lens, out, c_meta, m_info, opts, t_out, False)


def _paged_kv_gather_kv_impl(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    total_tokens: int,
    opts: GatherOptions,
) -> tuple[torch.Tensor, torch.Tensor]:
    pgc = _common()
    k_meta, v_meta = _validate_dual_caches(key_cache, value_cache, True)
    m_info = pgc.validate_metadata(block_tables, seq_lens, opts, True)
    t_out = pgc.validate_total_tokens(total_tokens)
    require_ascend()
    _maybe_check_strict(block_tables, seq_lens, opts, (k_meta, v_meta), t_out)
    k_tensor = torch.empty((t_out, *key_cache.shape[2:]), dtype=key_cache.dtype, device=key_cache.device)
    v_tensor = torch.empty((t_out, *value_cache.shape[2:]), dtype=value_cache.dtype, device=value_cache.device)
    _launch_dual(
        (key_cache, value_cache),
        (k_tensor, v_tensor),
        block_tables,
        seq_lens,
        k_meta,
        v_meta,
        m_info,
        opts,
        t_out,
        True,
    )
    return k_tensor, v_tensor


def _paged_kv_gather_kv_out_impl(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    key_out: torch.Tensor,
    value_out: torch.Tensor,
    opts: GatherOptions,
) -> None:
    caches = (key_cache, value_cache)
    outs = (key_out, value_out)
    k_meta, v_meta, m_info, t_out = _validate_dual_out(caches, block_tables, seq_lens, outs, opts, True)
    require_ascend()
    _maybe_check_strict(block_tables, seq_lens, opts, (k_meta, v_meta), t_out)
    _launch_dual(caches, outs, block_tables, seq_lens, k_meta, v_meta, m_info, opts, t_out, False)


@torch.library.custom_op('cann_ops_tilelang::paged_kv_gather', mutates_args=(), schema=_SINGLE_SCHEMA)
def paged_kv_gather(
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    total_tokens: int,
    seq_offsets: torch.Tensor | None = None,
    is_seq_lens_cumsum: bool = False,
    oob_mode: str = 'zero',
) -> torch.Tensor:
    opts = _common().GatherOptions(seq_offsets, is_seq_lens_cumsum, oob_mode)
    return _paged_kv_gather_impl(kv_cache, block_tables, seq_lens, total_tokens, opts)


@paged_kv_gather.register_fake
def _paged_kv_gather_fake(
    kv_cache, block_tables, seq_lens, total_tokens, seq_offsets=None, is_seq_lens_cumsum=False, oob_mode='zero'
):
    pgc = _common()
    opts = pgc.GatherOptions(seq_offsets, is_seq_lens_cumsum, oob_mode)
    pgc.validate_cache(kv_cache, 'kv_cache', False)
    pgc.validate_metadata(block_tables, seq_lens, opts, False)
    pgc.validate_total_tokens(total_tokens)
    return torch.empty((total_tokens, *kv_cache.shape[2:]), dtype=kv_cache.dtype, device=kv_cache.device)


@torch.library.custom_op('cann_ops_tilelang::paged_kv_gather_out', mutates_args=('out',), schema=_SINGLE_OUT_SCHEMA)
def paged_kv_gather_out(
    kv_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    out: torch.Tensor,
    seq_offsets: torch.Tensor | None = None,
    is_seq_lens_cumsum: bool = False,
    oob_mode: str = 'zero',
) -> None:
    opts = _common().GatherOptions(seq_offsets, is_seq_lens_cumsum, oob_mode)
    _paged_kv_gather_out_impl(kv_cache, block_tables, seq_lens, out, opts)


@paged_kv_gather_out.register_fake
def _paged_kv_gather_out_fake(
    kv_cache, block_tables, seq_lens, out, seq_offsets=None, is_seq_lens_cumsum=False, oob_mode='zero'
):
    opts = _common().GatherOptions(seq_offsets, is_seq_lens_cumsum, oob_mode)
    _validate_single_out(kv_cache, block_tables, seq_lens, out, opts, False)


@torch.library.custom_op('cann_ops_tilelang::paged_kv_gather_kv', mutates_args=(), schema=_DUAL_SCHEMA)
def paged_kv_gather_kv(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    total_tokens: int,
    seq_offsets: torch.Tensor | None = None,
    is_seq_lens_cumsum: bool = False,
    oob_mode: str = 'zero',
) -> tuple[torch.Tensor, torch.Tensor]:
    opts = _common().GatherOptions(seq_offsets, is_seq_lens_cumsum, oob_mode)
    return _paged_kv_gather_kv_impl(key_cache, value_cache, block_tables, seq_lens, total_tokens, opts)


@paged_kv_gather_kv.register_fake
def _paged_kv_gather_kv_fake(
    key_cache,
    value_cache,
    block_tables,
    seq_lens,
    total_tokens,
    seq_offsets=None,
    is_seq_lens_cumsum=False,
    oob_mode='zero',
):
    pgc = _common()
    opts = pgc.GatherOptions(seq_offsets, is_seq_lens_cumsum, oob_mode)
    _validate_dual_caches(key_cache, value_cache, False)
    pgc.validate_metadata(block_tables, seq_lens, opts, False)
    pgc.validate_total_tokens(total_tokens)
    k_out = torch.empty((total_tokens, *key_cache.shape[2:]), dtype=key_cache.dtype, device=key_cache.device)
    v_out = torch.empty((total_tokens, *value_cache.shape[2:]), dtype=value_cache.dtype, device=value_cache.device)
    return k_out, v_out


@torch.library.custom_op(
    'cann_ops_tilelang::paged_kv_gather_kv_out',
    mutates_args=('key_out', 'value_out'),
    schema=_DUAL_OUT_SCHEMA,
)
def paged_kv_gather_kv_out(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    key_out: torch.Tensor,
    value_out: torch.Tensor,
    seq_offsets: torch.Tensor | None = None,
    is_seq_lens_cumsum: bool = False,
    oob_mode: str = 'zero',
) -> None:
    opts = _common().GatherOptions(seq_offsets, is_seq_lens_cumsum, oob_mode)
    _paged_kv_gather_kv_out_impl(key_cache, value_cache, block_tables, seq_lens, key_out, value_out, opts)


@paged_kv_gather_kv_out.register_fake
def _paged_kv_gather_kv_out_fake(
    key_cache,
    value_cache,
    block_tables,
    seq_lens,
    key_out,
    value_out,
    seq_offsets=None,
    is_seq_lens_cumsum=False,
    oob_mode='zero',
):
    opts = _common().GatherOptions(seq_offsets, is_seq_lens_cumsum, oob_mode)
    _validate_dual_out((key_cache, value_cache), block_tables, seq_lens, (key_out, value_out), opts, False)
