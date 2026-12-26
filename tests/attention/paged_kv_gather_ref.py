# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

from __future__ import annotations

import math
from collections.abc import Sequence

import torch

_UINT16 = torch.uint16 if hasattr(torch, 'uint16') else None
_UINT32 = torch.uint32 if hasattr(torch, 'uint32') else None

SUPPORTED_KV_DTYPES = (
    torch.bfloat16,
    torch.float16,
    torch.float32,
    torch.uint8,
    torch.int8,
    torch.int16,
    torch.int32,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
)
if _UINT16 is not None:
    SUPPORTED_KV_DTYPES = (*SUPPORTED_KV_DTYPES, _UINT16)
if _UINT32 is not None:
    SUPPORTED_KV_DTYPES = (*SUPPORTED_KV_DTYPES, _UINT32)


def _raw_bytes_view(tensor: torch.Tensor) -> tuple[memoryview, int, int, int]:
    elem = tensor.element_size()
    entry_elems = math.prod(int(d) for d in tensor.shape[2:])
    token_bytes = entry_elems * elem
    base_byte = tensor.storage_offset() * elem
    blk_stride_bytes = int(tensor.stride(0)) * elem
    storage_u8 = torch.empty(0, dtype=torch.uint8).set_(tensor.untyped_storage())
    return memoryview(storage_u8.numpy()), base_byte, blk_stride_bytes, token_bytes


def _parse_seq_ranges(
    seq_lens: torch.Tensor,
    batch_size: int,
    is_cumsum: bool,
    oob_mode: str,
) -> tuple[list[int], list[int]]:
    vals = [int(v) for v in seq_lens.detach().cpu().tolist()]
    req_lens: list[int] = []
    out_bases: list[int] = []
    if is_cumsum:
        if oob_mode == 'strict' and vals[0] != 0:
            raise ValueError(f'cumsum seq_lens[0] must be 0, got {vals[0]}')
        for b in range(batch_size):
            diff = vals[b + 1] - vals[b]
            if oob_mode == 'strict' and diff < 0:
                raise ValueError(f'cumsum seq_lens must be non-decreasing at batch {b}')
            out_bases.append(vals[b])
            req_lens.append(diff if (vals[b] >= 0 and diff > 0) else 0)
        return req_lens, out_bases
    acc = 0
    for b, length in enumerate(vals):
        if oob_mode == 'strict' and length < 0:
            raise ValueError(f'seq_lens[{b}] must be non-negative, got {length}')
        out_bases.append(acc)
        eff_req = length if length > 0 else 0
        req_lens.append(eff_req)
        acc += eff_req
    return req_lens, out_bases


def _gather_single_raw(
    cache_cpu: torch.Tensor,
    out_cpu: torch.Tensor,
    bt_rows: Sequence[Sequence[int]],
    req_lens: Sequence[int],
    out_bases: Sequence[int],
    offsets: Sequence[int],
    oob_mode: str,
) -> None:
    num_blocks = int(cache_cpu.shape[0])
    block_size = int(cache_cpu.shape[1])
    max_blocks = len(bt_rows[0]) if len(bt_rows) > 0 else 0
    t_out = int(out_cpu.shape[0])
    if t_out == 0 or len(req_lens) == 0:
        return
    src_raw, src_base, src_blk_stride, token_bytes = _raw_bytes_view(cache_cpu)
    if token_bytes == 0:
        return
    dst_base = out_cpu.storage_offset() * out_cpu.element_size()
    dst_storage_u8 = torch.empty(0, dtype=torch.uint8).set_(out_cpu.untyped_storage())
    dst_raw = memoryview(dst_storage_u8.numpy())
    zero_tok = bytes(token_bytes)
    for b, req_len in enumerate(req_lens):
        out_base = out_bases[b]
        if req_len <= 0 or out_base < 0 or out_base >= t_out:
            continue
        eff_len = min(req_len, t_out - out_base)
        off = offsets[b]
        row = bt_rows[b]
        for t in range(eff_len):
            src_pos = off + t
            lb = src_pos // block_size
            slot = src_pos % block_size
            d_off = dst_base + (out_base + t) * token_bytes
            d_end = d_off + token_bytes
            in_table = off >= 0 and 0 <= lb < max_blocks
            pb = int(row[lb]) if in_table else -1
            if in_table and 0 <= pb < num_blocks:
                s_off = src_base + pb * src_blk_stride + slot * token_bytes
                s_end = s_off + token_bytes
                dst_raw[d_off:d_end] = src_raw[s_off:s_end]
            elif oob_mode == 'strict':
                raise IndexError(f'Out-of-bounds block lookup at batch {b}, logical block {lb}')
            else:
                dst_raw[d_off:d_end] = zero_tok


def _resolve_offsets(seq_offsets: torch.Tensor | None, batch_size: int, oob_mode: str) -> list[int]:
    if seq_offsets is None:
        return [0] * batch_size
    offs = [int(v) for v in seq_offsets.detach().cpu().tolist()]
    if oob_mode == 'strict':
        for b, val in enumerate(offs):
            if val < 0:
                raise ValueError(f'seq_offsets[{b}] must be non-negative, got {val}')
    return offs


def paged_kv_gather_ref(
    cache: torch.Tensor,
    tables: torch.Tensor,
    lens: torch.Tensor,
    total_tokens: int,
    *,
    seq_offsets: torch.Tensor | None = None,
    is_seq_lens_cumsum: bool = False,
    oob_mode: str = 'zero',
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    cache_cpu = cache.detach().cpu()
    bt_cpu = tables.detach().cpu()
    sl_cpu = lens.detach().cpu()
    batch_size = int(bt_cpu.shape[0])
    req_lens, out_bases = _parse_seq_ranges(sl_cpu, batch_size, is_seq_lens_cumsum, oob_mode)
    offsets = _resolve_offsets(seq_offsets, batch_size, oob_mode)
    if out is not None:
        out_cpu = out.detach().cpu().clone(memory_format=torch.contiguous_format)
    else:
        out_cpu = torch.empty((total_tokens, *cache_cpu.shape[2:]), dtype=cache_cpu.dtype)
        if out_cpu.numel() > 0:
            out_cpu.view(torch.uint8).zero_()
    bt_rows = bt_cpu.tolist() if batch_size > 0 else []
    _gather_single_raw(cache_cpu, out_cpu, bt_rows, req_lens, out_bases, offsets, oob_mode)
    return out_cpu


def paged_kv_gather_kv_ref(
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    tables: torch.Tensor,
    lens: torch.Tensor,
    total_tokens: int,
    *,
    seq_offsets: torch.Tensor | None = None,
    is_seq_lens_cumsum: bool = False,
    oob_mode: str = 'zero',
    key_out: torch.Tensor | None = None,
    value_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    k_res = paged_kv_gather_ref(
        k_cache,
        tables,
        lens,
        total_tokens,
        seq_offsets=seq_offsets,
        is_seq_lens_cumsum=is_seq_lens_cumsum,
        oob_mode=oob_mode,
        out=key_out,
    )
    v_res = paged_kv_gather_ref(
        v_cache,
        tables,
        lens,
        total_tokens,
        seq_offsets=seq_offsets,
        is_seq_lens_cumsum=is_seq_lens_cumsum,
        oob_mode=oob_mode,
        out=value_out,
    )
    return k_res, v_res


def assert_bit_exact(actual: torch.Tensor, expected: torch.Tensor, label: str = '') -> None:
    if actual.shape != expected.shape:
        raise AssertionError(f'{label}: shape mismatch {tuple(actual.shape)} vs {tuple(expected.shape)}')
    if actual.dtype != expected.dtype:
        raise AssertionError(f'{label}: dtype mismatch {actual.dtype} vs {expected.dtype}')
    if actual.numel() == 0:
        return
    a_cpu = actual.detach().cpu().clone(memory_format=torch.contiguous_format)
    e_cpu = expected.detach().cpu().clone(memory_format=torch.contiguous_format)
    a_u8 = a_cpu.view(-1).view(torch.uint8)
    e_u8 = e_cpu.view(-1).view(torch.uint8)
    if not bool(torch.equal(a_u8, e_u8)):
        diff_idx = int((a_u8 != e_u8).nonzero(as_tuple=False)[0].item())
        raise AssertionError(
            f'{label}: bit mismatch at byte {diff_idx}: actual=0x{int(a_u8[diff_idx]):02x}, '
            f'expected=0x{int(e_u8[diff_idx]):02x}'
        )
