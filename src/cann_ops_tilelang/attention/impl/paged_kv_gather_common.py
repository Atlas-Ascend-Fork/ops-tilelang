# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

from __future__ import annotations

import logging
import math
from typing import NamedTuple

import torch

from cann_ops_tilelang.config import should_print_kernel_source

LARGE_CHUNK_BYTES = 98304
SINGLE_TINY_CHUNK_BYTES = 131072
SMALL_PACK_THRESH_BYTES = 32768
Q_CAP = 64
MISC_CAP = 32
OOB_CAP = 32
MISC_CHUNK = 16384
OOB_CHUNK = 8192

_UINT16 = torch.uint16 if hasattr(torch, 'uint16') else None
_UINT32 = torch.uint32 if hasattr(torch, 'uint32') else None

_KV_DTYPE_ELEM: dict[torch.dtype, int] = {
    torch.bfloat16: 2,
    torch.float16: 2,
    torch.float32: 4,
    torch.uint8: 1,
    torch.int8: 1,
    torch.int16: 2,
    torch.int32: 4,
    torch.float8_e4m3fn: 1,
    torch.float8_e5m2: 1,
}
if _UINT16 is not None:
    _KV_DTYPE_ELEM[_UINT16] = 2
if _UINT32 is not None:
    _KV_DTYPE_ELEM[_UINT32] = 4

_IDX_DTYPE_NAMES: dict[torch.dtype, str] = {
    torch.int32: 'int32',
    torch.int64: 'int64',
}


class CacheMeta(NamedTuple):
    num_blocks: int
    block_size: int
    elem_bytes: int
    token_bytes: int
    block_stride_bytes: int
    span_bytes: int
    is_contig: bool


class MetaInfo(NamedTuple):
    batch_size: int
    idx_dtype_str: str
    has_offsets: bool


class GatherOptions(NamedTuple):
    seq_offsets: torch.Tensor | None = None
    is_seq_lens_cumsum: bool = False
    oob_mode: str = 'zero'


def log_kernel_source(compiled) -> None:
    if should_print_kernel_source():
        logging.getLogger(__name__).info('%s', compiled.get_kernel_source())


def select_pack_k(blk_bytes: int, per_core_blks: int) -> int:
    if blk_bytes <= 0 or blk_bytes > LARGE_CHUNK_BYTES or (blk_bytes & 31) != 0:
        return 1
    if blk_bytes <= 8192:
        target = 53248
    elif blk_bytes <= 16384:
        target = 36864
    else:
        target = LARGE_CHUNK_BYTES
    max_k = min(12, target // blk_bytes)
    if max_k <= 1:
        return 1
    if per_core_blks > 0 and max_k > per_core_blks:
        max_k = per_core_blks
    return max(1, max_k)


def contig_to_u8(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.numel() == 1 and tensor.stride(-1) != 1:
        return tensor.as_strided((1,), (1,)).view(torch.uint8)
    if tensor.dtype is torch.uint8:
        return tensor.view(-1)
    return tensor.view(-1).view(torch.uint8)


def cache_to_u8(cache: torch.Tensor, meta: CacheMeta, fallback_u8: torch.Tensor) -> torch.Tensor:
    if meta.span_bytes == 0:
        return fallback_u8
    if meta.is_contig:
        return contig_to_u8(cache)
    span_elems = meta.span_bytes // meta.elem_bytes
    return cache.as_strided((span_elems,), (1,)).view(torch.uint8)


def _require_strided(tensor: torch.Tensor, name: str) -> None:
    if tensor.layout is not torch.strided:
        raise ValueError(f'{name} must be a strided ND tensor')


def _is_nonempty_noncontig(tensor: torch.Tensor) -> bool:
    numel = tensor.numel()
    return not (isinstance(numel, int) and numel == 0) and not tensor.is_contiguous()


def validate_total_tokens(total_tokens: int) -> int:
    if isinstance(total_tokens, int) and total_tokens < 0:
        raise ValueError(f'total_tokens must be non-negative, got {total_tokens}')
    return total_tokens


def _check_strided_dims(cache: torch.Tensor, name: str) -> None:
    sh = cache.shape
    st = cache.stride()
    expected = 1
    for axis in range(len(sh) - 1, 0, -1):
        dim_sz, dim_st = sh[axis], st[axis]
        concrete = isinstance(dim_sz, int) and isinstance(dim_st, int) and isinstance(expected, int)
        if concrete and dim_sz > 1 and dim_st != expected:
            raise ValueError(f'{name} inner dims [1:] must be contiguous at axis {axis}')
        expected = expected * dim_sz if (isinstance(expected, int) and isinstance(dim_sz, int)) else None
    concrete0 = isinstance(sh[0], int) and isinstance(st[0], int) and isinstance(expected, int)
    if concrete0 and sh[0] > 1 and st[0] < expected:
        raise ValueError(f'{name} dim0 stride {st[0]} is smaller than logical block elements {expected}')


def validate_cache(cache: torch.Tensor, name: str, check_ptr: bool) -> CacheMeta:
    _require_strided(cache, name)
    elem_bytes = _KV_DTYPE_ELEM.get(cache.dtype)
    if elem_bytes is None:
        raise TypeError(f'{name} has unsupported dtype {cache.dtype}')
    sh = cache.shape
    if len(sh) < 3:
        raise ValueError(f'{name} must have at least 3 dims, got {len(sh)}D')
    if isinstance(sh[1], int) and sh[1] <= 0:
        raise ValueError(f'{name} block_size must be positive, got {sh[1]}')
    is_contig = cache.is_contiguous()
    if not is_contig:
        _check_strided_dims(cache, name)
    dim0_stride = cache.stride(0)
    if not check_ptr and (not isinstance(dim0_stride, int) or any(not isinstance(d, int) for d in sh)):
        return CacheMeta(0, 0, elem_bytes, 0, 0, 0, is_contig)
    num_blocks, block_size = int(sh[0]), int(sh[1])
    token_bytes = math.prod(int(d) for d in sh[2:]) * elem_bytes
    if is_contig:
        block_stride_bytes = (block_size * token_bytes) if num_blocks > 0 else 0
        span_bytes = cache.numel() * elem_bytes
    else:
        block_stride_bytes = (int(dim0_stride) * elem_bytes) if num_blocks > 0 else 0
        span_bytes = ((num_blocks - 1) * block_stride_bytes + block_size * token_bytes) if num_blocks > 0 else 0
    return CacheMeta(num_blocks, block_size, elem_bytes, token_bytes, block_stride_bytes, span_bytes, is_contig)


def _validate_seq_offsets(seq_offsets: torch.Tensor, bt_dt: torch.dtype, batch_size) -> None:
    _require_strided(seq_offsets, 'seq_offsets')
    if seq_offsets.dtype is not bt_dt:
        raise TypeError(f'seq_offsets dtype {seq_offsets.dtype} must match block_tables dtype {bt_dt}')
    if seq_offsets.ndim != 1 or seq_offsets.shape[0] != batch_size:
        raise ValueError(f'seq_offsets must have shape ({batch_size},)')
    if _is_nonempty_noncontig(seq_offsets):
        raise ValueError('seq_offsets must be contiguous')


def _validate_meta_tensors(block_tables: torch.Tensor, seq_lens: torch.Tensor) -> str:
    _require_strided(block_tables, 'block_tables')
    _require_strided(seq_lens, 'seq_lens')
    idx_dtype_str = _IDX_DTYPE_NAMES.get(block_tables.dtype)
    if idx_dtype_str is None:
        raise TypeError(f'block_tables dtype must be int32 or int64, got {block_tables.dtype}')
    if seq_lens.dtype is not block_tables.dtype:
        raise TypeError(f'seq_lens dtype {seq_lens.dtype} must match block_tables dtype {block_tables.dtype}')
    if block_tables.ndim != 2 or seq_lens.ndim != 1:
        raise ValueError('block_tables must be 2D and seq_lens must be 1D')
    if _is_nonempty_noncontig(block_tables):
        raise ValueError('block_tables must be contiguous')
    if _is_nonempty_noncontig(seq_lens):
        raise ValueError('seq_lens must be contiguous')
    return idx_dtype_str


def validate_metadata(
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    opts: GatherOptions,
    allow_strict: bool,
) -> MetaInfo:
    if opts.oob_mode not in ('zero', 'strict'):
        raise ValueError(f'Unsupported oob_mode={opts.oob_mode!r}')
    if opts.oob_mode == 'strict' and not allow_strict:
        raise ValueError("oob_mode='strict' is not supported under FakeTensor or graph capture")
    idx_dtype_str = _validate_meta_tensors(block_tables, seq_lens)
    batch_dim = block_tables.shape[0]
    expected_sl = (batch_dim + 1) if opts.is_seq_lens_cumsum else batch_dim
    if seq_lens.shape[0] != expected_sl:
        raise ValueError(f'seq_lens length must be {expected_sl}, got {seq_lens.shape[0]}')
    has_offsets = opts.seq_offsets is not None
    if has_offsets:
        _validate_seq_offsets(opts.seq_offsets, block_tables.dtype, batch_dim)
    batch_size = int(batch_dim) if isinstance(batch_dim, int) else 0
    return MetaInfo(batch_size, idx_dtype_str, has_offsets)


def validate_out_tensor(out: torch.Tensor, name: str, cache_dtype: torch.dtype, entry_shape: tuple) -> int:
    _require_strided(out, name)
    if out.dtype is not cache_dtype:
        raise TypeError(f'{name} dtype {out.dtype} must match cache dtype {cache_dtype}')
    if out.ndim != len(entry_shape) + 1 or tuple(out.shape[1:]) != entry_shape:
        raise ValueError(f'{name} trailing shape {tuple(out.shape[1:])} must match {entry_shape}')
    if _is_nonempty_noncontig(out):
        raise ValueError(f'{name} must be contiguous')
    return out.shape[0]


def strided_cache_overlaps_interval(
    c_lo: int,
    num_blocks: int,
    blk_bytes: int,
    stride_bytes: int,
    o_lo: int,
    o_hi: int,
) -> bool:
    if num_blocks <= 0 or blk_bytes <= 0 or o_hi <= o_lo:
        return False
    c_hi = c_lo + (num_blocks - 1) * stride_bytes + blk_bytes
    if o_lo >= c_hi or o_hi <= c_lo:
        return False
    if stride_bytes <= blk_bytes or num_blocks == 1 or o_lo <= c_lo:
        return True
    k = (o_lo - c_lo) // stride_bytes
    hit_cur = k < num_blocks and o_lo < c_lo + k * stride_bytes + blk_bytes
    hit_nxt = k + 1 < num_blocks and c_lo + (k + 1) * stride_bytes < o_hi
    return hit_cur or hit_nxt


def _byte_span(
    tensor: torch.Tensor,
    check_ptr: bool,
    span_override: int | None = None,
) -> tuple[object | None, int, int] | None:
    if span_override is not None:
        nbytes: object = span_override
    else:
        numel = tensor.numel()
        nbytes = numel * tensor.element_size() if isinstance(numel, int) else None
    if not isinstance(nbytes, int) or nbytes <= 0:
        return None
    if check_ptr:
        lo = tensor.data_ptr()
        return None, lo, lo + nbytes
    offset = tensor.storage_offset()
    if not isinstance(offset, int):
        return None
    lo = offset * tensor.element_size()
    return tensor.untyped_storage(), lo, lo + nbytes


def _spans_overlap(span_a: tuple[object | None, int, int], span_b: tuple[object | None, int, int]) -> bool:
    return span_a[0] is span_b[0] and span_a[1] < span_b[2] and span_b[1] < span_a[2]


def _out_overlaps_cache(
    out_span: tuple[object | None, int, int],
    cache: torch.Tensor,
    meta: CacheMeta,
    check_ptr: bool,
) -> bool:
    c_span = _byte_span(cache, check_ptr, meta.span_bytes)
    if c_span is None or not _spans_overlap(out_span, c_span):
        return False
    if meta.is_contig:
        return True
    blk_bytes = meta.block_size * meta.token_bytes
    return strided_cache_overlaps_interval(
        c_span[1], meta.num_blocks, blk_bytes, meta.block_stride_bytes, out_span[1], out_span[2]
    )


def check_out_overlaps_inputs(
    out: torch.Tensor,
    name: str,
    caches: tuple[tuple[torch.Tensor, CacheMeta], ...],
    metas: tuple[torch.Tensor | None, ...],
    check_ptr: bool,
) -> None:
    out_span = _byte_span(out, check_ptr)
    if out_span is None:
        return
    for cache_t, meta in caches:
        if _out_overlaps_cache(out_span, cache_t, meta, check_ptr):
            raise ValueError(f'{name} must not overlap in memory with cache tensors')
    for other in metas:
        if other is not None:
            o_span = _byte_span(other, check_ptr)
            if o_span is not None and _spans_overlap(out_span, o_span):
                raise ValueError(f'{name} must not overlap in memory with metadata tensors')


def check_out_pair_overlap(key_out: torch.Tensor, value_out: torch.Tensor, check_ptr: bool) -> None:
    k_span = _byte_span(key_out, check_ptr)
    v_span = _byte_span(value_out, check_ptr)
    if k_span is not None and v_span is not None and _spans_overlap(k_span, v_span):
        raise ValueError('key_out and value_out must not overlap in memory')


def _parse_strict_ranges(
    sl_vals: list[int],
    batch_size: int,
    is_cumsum: bool,
) -> tuple[list[int], list[int]]:
    req_lens: list[int] = []
    out_bases: list[int] = []
    if is_cumsum:
        if sl_vals[0] != 0:
            raise ValueError(f'cumsum seq_lens[0] must be 0, got {sl_vals[0]}')
        for b in range(batch_size):
            diff = sl_vals[b + 1] - sl_vals[b]
            if diff < 0:
                raise ValueError(f'cumsum seq_lens must be non-decreasing at batch {b}')
            out_bases.append(sl_vals[b])
            req_lens.append(diff)
        return req_lens, out_bases
    running = 0
    for b, req in enumerate(sl_vals):
        if req < 0:
            raise ValueError(f'seq_lens[{b}] must be non-negative, got {req}')
        out_bases.append(running)
        req_lens.append(req)
        running += req
    return req_lens, out_bases


def _collect_active_block_ranges(
    req_lens: list[int],
    out_bases: list[int],
    so_vals: list[int] | None,
    block_size: int,
    t_out: int,
    max_blocks: int,
) -> list[tuple[int, int, int]]:
    active: list[tuple[int, int, int]] = []
    for b, req in enumerate(req_lens):
        out_base = out_bases[b]
        if req <= 0 or out_base >= t_out:
            continue
        eff = min(req, t_out - out_base)
        off = so_vals[b] if so_vals is not None else 0
        first_blk = off // block_size
        last_blk = (off + eff - 1) // block_size
        if last_blk >= max_blocks:
            raise IndexError(f'Logical block {last_blk} out of bounds for width {max_blocks} at batch {b}')
        active.append((b, first_blk, last_blk))
    return active


def check_strict_oob(
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    opts: GatherOptions,
    block_size: int,
    t_out: int,
    num_blocks_list: tuple[int, ...],
) -> None:
    batch_size = int(block_tables.shape[0])
    max_blocks = int(block_tables.shape[1])
    sl_vals = [int(v) for v in seq_lens.detach().cpu().tolist()]
    req_lens, out_bases = _parse_strict_ranges(sl_vals, batch_size, opts.is_seq_lens_cumsum)
    so_vals = [int(v) for v in opts.seq_offsets.detach().cpu().tolist()] if opts.seq_offsets is not None else None
    if so_vals is not None:
        for b, off in enumerate(so_vals):
            if off < 0:
                raise ValueError(f'seq_offsets[{b}] must be non-negative, got {off}')
    if batch_size == 0 or t_out == 0 or not num_blocks_list:
        return
    active = _collect_active_block_ranges(req_lens, out_bases, so_vals, block_size, t_out, max_blocks)
    if not active:
        return
    bt_cpu = block_tables.detach().cpu()
    min_nb = min(num_blocks_list)
    for b, first_blk, last_blk in active:
        end_blk = last_blk + 1
        seg = bt_cpu[b, first_blk:end_blk]
        if bool((seg < 0).any()) or bool((seg >= min_nb).any()):
            raise IndexError(f'Physical block out of bounds for num_blocks={min_nb} at batch {b}')
