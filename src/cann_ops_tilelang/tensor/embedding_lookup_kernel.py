# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""TileLang Ascend kernel for vocab-parallel embedding lookup."""

from dataclasses import dataclass

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

_UB_PHYSICAL_BYTES = 248 * 1024
_SIMT_VF_CONTEXT_BYTES = 32 * 1024
_UB_PLAN_BYTES = _UB_PHYSICAL_BYTES - _SIMT_VF_CONTEXT_BYTES
_UB_ALIGN_BYTES = 32

_INT32_MIN = -(2**31)
_INT32_MAX = 2**31 - 1

_ROW_CLASS_MID_BYTES = 4 * 1024
_ROW_CLASS_LARGE_BYTES = 12 * 1024


def _align_ub(value: int) -> int:
    """Round a UB byte count up to the per-buffer alignment."""
    return (value + _UB_ALIGN_BYTES - 1) // _UB_ALIGN_BYTES * _UB_ALIGN_BYTES


def _ub_tile_bytes(tile_rows: int, versions: int, row_bytes: int, ids_element_size: int) -> int:
    """UB footprint of the tile buffers, with each physical buffer aligned.

    ``row_ub`` has ``versions`` independently aligned buffers; ``ids_ub`` is a
    single unversioned buffer.
    """
    return versions * _align_ub(tile_rows * row_bytes) + _align_ub(tile_rows * ids_element_size)


def _fits(tile_rows: int, versions: int, row_bytes: int, ids_element_size: int, extra_bytes: int = 0) -> bool:
    """Whether the aligned tile buffers plus ``extra_bytes`` fit the UB plan."""
    return _ub_tile_bytes(tile_rows, versions, row_bytes, ids_element_size) + extra_bytes <= _UB_PLAN_BYTES


def _initial_tile(row_bytes: int, ids_element_size: int) -> tuple[int, int]:
    """Swept tile shape for the row class; the caller shrinks it to fit."""
    # Swept on Ascend 950: 4 rows / 3 versions at >= 12 KiB, 12/2 for 4-12 KiB,
    # 8/4 below. Unaligned rows fall back to one row at a time.
    if row_bytes % _UB_ALIGN_BYTES != 0:
        return 1, 2
    if row_bytes >= _ROW_CLASS_LARGE_BYTES:
        return 4, 3
    if row_bytes >= _ROW_CLASS_MID_BYTES:
        return (12 if _fits(12, 2, row_bytes, ids_element_size) else 8), 2
    return 8, 4


def _fitting_tile(tile_rows: int, versions: int, row_bytes: int, ids_element_size: int) -> tuple[int, int]:
    """Shrink the tile until the aligned row and id buffers fit, keeping versions if possible."""
    if _fits(tile_rows, versions, row_bytes, ids_element_size):
        return tile_rows, versions
    aligned_row_bytes = _align_ub(row_bytes)
    tile_rows = max(1, _UB_PLAN_BYTES // (2 * aligned_row_bytes))
    for try_versions in (2, 1):
        if _fits(tile_rows, try_versions, row_bytes, ids_element_size):
            return tile_rows, try_versions
    # One aligned row plus one id buffer was already checked to fit.
    return 1, 1


@dataclass(frozen=True)
class _Plan:
    """Every compile-time kernel decision for one shape."""

    # Row fill (used by the row macro).
    shard_rows: int
    hidden_size: int
    dtype: str
    ids_dtype: str
    use_simd_zero: bool
    zero_lanes: int
    # Tile plan and store path.
    tile_rows: int
    versions: int
    num_tiles: int
    full_tiles: int
    tail_rows: int
    num_cores: int
    block_store: bool


def _plan(
    num_tokens: int,
    shard_rows: int,
    hidden_size: int,
    dtype: str,
    ids_dtype: str,
    aiv_count: int,
) -> _Plan:
    """Derive the tile plan and store path for one shape."""
    element_size = 2 if dtype in ('bfloat16', 'float16') else 4
    ids_element_size = 8 if ids_dtype == 'int64' else 4
    row_bytes = hidden_size * element_size
    if not _fits(1, 1, row_bytes, ids_element_size):
        raise ValueError(
            f'hidden_size={hidden_size} ({row_bytes} B/row) exceeds the usable UB '
            f'budget ({_UB_PLAN_BYTES} B after {_UB_ALIGN_BYTES} B buffer alignment, '
            f'including the id tile); row-dimension tiling is not supported'
        )
    tile_rows, versions = _initial_tile(row_bytes, ids_element_size)
    tile_rows, versions = _fitting_tile(tile_rows, versions, row_bytes, ids_element_size)

    num_tiles = (num_tokens + tile_rows - 1) // tile_rows
    full_tiles = num_tokens // tile_rows
    tail_rows = num_tokens - full_tiles * tile_rows
    num_cores = min(aiv_count, num_tiles)
    # Block stores only pay off once the grid is filled; the tail path also
    # needs a spare core per tail row and room for the tail buffer.
    block_store = num_tiles >= aiv_count and full_tiles > 0 and tail_rows <= num_cores
    if block_store and tail_rows:
        tail_bytes = _ub_tile_bytes(1, 1, row_bytes, ids_element_size)
        if not _fits(tile_rows, versions, row_bytes, ids_element_size, tail_bytes):
            versions = 1
        block_store = _fits(tile_rows, versions, row_bytes, ids_element_size, tail_bytes)

    # A vector register holds 256 B: 128 lanes for 16-bit rows, 64 for FP32.
    zero_lanes = 128 if element_size == 2 else 64
    return _Plan(
        shard_rows=shard_rows,
        hidden_size=hidden_size,
        dtype=dtype,
        ids_dtype=ids_dtype,
        use_simd_zero=hidden_size % zero_lanes == 0,
        zero_lanes=zero_lanes,
        tile_rows=tile_rows,
        versions=versions,
        num_tiles=num_tiles,
        full_tiles=full_tiles,
        tail_rows=tail_rows,
        num_cores=num_cores,
        block_store=block_store,
    )


@T.macro
def _fill_row(
    ids_ub: T.Tensor,
    row: int,
    row_ub: T.Tensor,
    weight: T.Tensor,
    vocab_start: T.int32,
    vocab_end: T.int32,
    plan: _Plan,
) -> None:
    """Load a hit row or zero a miss row; the caller owns the store."""
    if plan.ids_dtype == 'int64':
        # The kernel indexes with int32; reject wider ids instead of silently
        # wrapping them into a different row.
        T.device_assert(
            (ids_ub[row] >= T.int64(_INT32_MIN)) and (ids_ub[row] <= T.int64(_INT32_MAX)),
            msg='embedding_lookup: int64 input_ids must fit in int32',
        )
    token_id = T.cast(ids_ub[row], 'int32')
    local_row = token_id - vocab_start
    if (token_id >= vocab_start) and (token_id < vocab_end):
        T.copy(weight[T.min(T.max(local_row, 0), plan.shard_rows - 1), :], row_ub[row, :])
    elif plan.use_simd_zero:
        with T.SimdVF():
            zero = S.vdup(0.0, plan.dtype)
            for vector in range(plan.hidden_size // plan.zero_lanes):
                S.vsts(row_ub[row, vector * plan.zero_lanes], zero)
    else:
        with T.SimtVF(threads=128):
            for column in T.Parallel(plan.hidden_size):
                row_ub[row, column] = T.cast(0, plan.dtype)


@T.macro
def _fill_tile(
    ids_ub: T.Tensor,
    row_ub: T.Tensor,
    weight: T.Tensor,
    vocab_start: T.int32,
    vocab_end: T.int32,
    plan: _Plan,
) -> None:
    """Fill one whole tile of rows from the ids in ``ids_ub``."""
    for row in T.Pipelined(plan.tile_rows, num_stages=plan.versions):
        _fill_row(ids_ub, row, row_ub, weight, vocab_start, vocab_end, plan)


@T.macro
def _store_rows(
    ids_ub: T.Tensor,
    row_ub: T.Tensor,
    weight: T.Tensor,
    output: T.Tensor,
    row_start: T.int32,
    vocab_start: T.int32,
    vocab_end: T.int32,
    num_tokens: int,
    plan: _Plan,
) -> None:
    """Fill and store one row at a time, guarding the last partial tile."""
    for row in T.Pipelined(plan.tile_rows, num_stages=plan.versions):
        token_row = row_start + row
        if token_row < num_tokens:
            _fill_row(ids_ub, row, row_ub, weight, vocab_start, vocab_end, plan)
            T.copy(row_ub[row, :], output[token_row, :])


@T.macro
def _store_tail_row(
    ids: T.Tensor,
    weight: T.Tensor,
    output: T.Tensor,
    tail_ids: T.Tensor,
    tail_ub: T.Tensor,
    tail_row: T.int32,
    vocab_start: T.int32,
    vocab_end: T.int32,
    num_tokens: int,
    plan: _Plan,
) -> None:
    """Store one leftover row at its exact destination."""
    if tail_row < num_tokens:
        tail_end = tail_row + 1
        T.copy(ids[tail_row:tail_end], tail_ids)
        _fill_row(tail_ids, 0, tail_ub, weight, vocab_start, vocab_end, plan)
        T.copy(tail_ub[0, :], output[tail_row, :])


@tilelang.jit(out_idx=None)
def get_embedding_lookup_kernel(
    num_tokens: int,
    shard_rows: int,
    hidden_size: int,
    dtype: str,
    ids_dtype: str,
    aiv_count: int,
):
    plan = _plan(num_tokens, shard_rows, hidden_size, dtype, ids_dtype, aiv_count)

    @T.prim_func
    def embedding_lookup_kernel(
        ids: T.Tensor((num_tokens,), ids_dtype),
        weight: T.Tensor((shard_rows, hidden_size), dtype),
        output: T.Tensor((num_tokens, hidden_size), dtype),
        vocab_start: T.int32,
        vocab_end: T.int32,
    ) -> None:
        with T.Kernel(plan.num_cores) as core_id:
            ids_ub = T.alloc_shared((plan.tile_rows,), ids_dtype)
            row_ub = T.alloc_shared((plan.tile_rows, hidden_size), dtype)
            T.annotate_buffer_versions({row_ub: plan.versions})
            if plan.block_store:
                for tile in T.Persistent(
                    [plan.full_tiles],
                    plan.num_cores,
                    core_id,
                    group_size=1,
                    num_stages=2,
                    annotations={'enable_offset': True},
                ):
                    row_start = tile * plan.tile_rows
                    row_end = row_start + plan.tile_rows
                    # Static full-width id tile: the copy planner needs
                    # provably equal source and destination extents.
                    T.copy(ids[row_start:row_end], ids_ub)
                    _fill_tile(ids_ub, row_ub, weight, vocab_start, vocab_end, plan)
                    T.copy(row_ub, output[row_start:row_end, :])
                if plan.tail_rows > 0:
                    # <= tile_rows-1 leftover rows, one row per core.
                    tail_ub = T.alloc_shared((1, hidden_size), dtype)
                    tail_ids = T.alloc_shared((1,), ids_dtype)
                    _store_tail_row(
                        ids,
                        weight,
                        output,
                        tail_ids,
                        tail_ub,
                        plan.full_tiles * plan.tile_rows + core_id,
                        vocab_start,
                        vocab_end,
                        num_tokens,
                        plan,
                    )
            else:
                # Tiny batch / underfilled grid: per-row store, guard is live.
                for tile in T.Persistent([plan.num_tiles], plan.num_cores, core_id, group_size=1):
                    row_start = tile * plan.tile_rows
                    # The last tile may be partial; never read past the ids.
                    valid_rows = T.min(plan.tile_rows, num_tokens - row_start)
                    row_end = row_start + valid_rows
                    T.copy(ids[row_start:row_end], ids_ub[:valid_rows])
                    _store_rows(ids_ub, row_ub, weight, output, row_start, vocab_start, vocab_end, num_tokens, plan)

    return embedding_lookup_kernel
