# Copyright (c) 2026 ops-tilelang contributors.
# SPDX-License-Identifier: MIT

"""Torch interface for BF16 MLA prefill."""

import logging
from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate, pairwise
from math import isqrt

import torch

from cann_ops_tilelang.config import get_num_ai_cores, get_num_vector_cores, require_ascend, should_print_kernel_source


def _validate_segments(cu, tokens):
    if not isinstance(cu, (list, tuple)) or any(type(v) is not int for v in cu):
        raise TypeError('cu must be a host list or tuple of integer offsets')
    if len(cu) < 2 or (cu[0], cu[-1]) != (0, tokens) or any(a >= b for a, b in pairwise(cu)):
        raise ValueError('cu must describe nonempty segments covering every token')


def _validate_mla_prefill_metadata(q, k, qr, kr, cu, layout):
    """Check input metadata shared by eager execution and FakeTensor tracing."""
    if not all(isinstance(t, torch.Tensor) for t in (q, k, qr, kr)):
        raise TypeError('q, k, qr and kr must be tensors')
    if q.device.type != 'npu':
        raise ValueError('q must be an Ascend NPU tensor')
    if layout != 'TND':
        raise ValueError('mla_prefill supports only TND layout')
    shape = q.shape
    if len(shape) != 3:
        raise ValueError('q must have rank 3')
    bf16 = q.dtype == k.dtype == qr.dtype == kr.dtype == torch.bfloat16
    if any(t.layout != torch.strided for t in (q, k, qr, kr)):
        raise ValueError('all inputs must have strided layout')
    if not bf16 or not (q.is_contiguous() and k.is_contiguous() and qr.is_contiguous() and kr.is_contiguous()):
        raise ValueError('all inputs must be contiguous BF16 tensors')
    tokens, heads, width = shape
    if not 1 <= heads <= 128 or width != 512 or k.shape != (tokens, 512):
        raise ValueError('expected 1 to 128 query heads and a shared D512 key/value per token')
    if qr.shape != (tokens, heads, 64) or kr.shape != (tokens, 64):
        raise ValueError('expected RoPE width 64 for queries and shared keys')
    _validate_segments(cu, tokens)
    if tokens * heads > 2**31 - 1:
        raise ValueError('packed query row count exceeds the int32 index range')


@torch.library.custom_op(
    'cann_ops_tilelang::mla_prefill',
    mutates_args=(),
    schema='(Tensor q, Tensor k, Tensor qr, Tensor kr, Any[] cu, str layout) -> Tensor',
)
def mla_prefill(
    q: torch.Tensor, k: torch.Tensor, qr: torch.Tensor, kr: torch.Tensor, cu: list[int], layout: str
) -> torch.Tensor:
    """Return packed causal attention in a fresh BF16 tensor with the TND shape of q.

    q and qr use TND layout. Shared k and kr are token-major matrices.
    The caller must bind the current NPU and supply all four tensors there in contiguous ND storage.
    The operator allocates a new contiguous ND output.
    cu holds strictly increasing host offsets including zero and the exclusive token count.
    """
    return _mla_prefill_impl(q, k, qr, kr, cu, layout)


def _mla_prefill_impl(q, k, qr, kr, cu, layout):
    _validate_mla_prefill_metadata(q, k, qr, kr, cu, layout)
    require_ascend()
    return _launch_mla_prefill(q, k, qr, kr, tuple(cu))


@mla_prefill.register_fake
def _mla_prefill_fake(q, k, qr, kr, cu, layout):
    _validate_mla_prefill_metadata(q, k, qr, kr, cu, layout)
    return torch.empty(q.shape, dtype=q.dtype, device=q.device)


def get_mla_prefill_kernel(bounds, heads, device, workers, vector_cores):
    """Bind immutable schedule data without retaining caller-supplied tensors."""
    from ._simd import is_pto_target

    # Match FIA's KV split boundaries using the physical Cube count. The
    # configured Cube and Vector budgets limit parallelism without moving cuts.
    cores = get_num_ai_cores(device.index)
    vector_cores = min(vector_cores, 2 * cores)
    workers = min(workers, cores, vector_cores // 2)
    if workers < 1:
        raise ValueError('MLA prefill requires at least two Vector cores per active Cube core')
    lengths = tuple(b - a for a, b in pairwise(bounds))
    # PTO AutoSchedule cannot order the AIV0/AIV1 MTE3 stores in the native
    # checkpoint and tail kernels. Stage full rows and use zero-offset 64x64 copies.
    if is_pto_target():
        return _bind_staged_rows(lengths, heads, device, cores, workers, vector_cores)
    # An M128 query tile can record two ordered M64 partials at a KV cut.
    # Otherwise keep the original M64 partition and use the row-based kernels.
    cuts = _split_fragments(lengths, heads, cores)
    complete = 128 % heads == 0 and all(n * heads % 128 == 0 for n in lengths)
    if cuts and (complete or 64 % heads == 0):
        descriptor = _checkpoint_descriptor(lengths, heads, device, cores, workers, vector_cores, tuple(cuts.items()))
        if descriptor is not None:
            records, bind = descriptor
            return bind(_upload_mla_table(records, device))

    # Prefer M64 for KV tails and when M128 would leave workers idle.
    rows = bounds[-1] * heads
    full_wave = rows >= workers * 128
    use_rows = rows <= cores * _QUERY_TILE or not full_wave or any(n % _KV_TILE for n in lengths)
    if not cuts and 64 % heads == 0 and use_rows:
        return _bind_short_queries(lengths, heads, device, workers)
    if complete and not cuts and full_wave:
        return _bind_complete_queries(bounds, heads, device, workers)
    return _bind_mixed_queries(lengths, heads, device, cores, workers, vector_cores, tuple(cuts.items()))


@lru_cache(maxsize=16)
def _eager_kernel(bounds, heads, device, workers, vector_cores, target_key):
    # Isolate plans by target without resolving the target on every cache hit.
    _ = target_key
    return get_mla_prefill_kernel(bounds, heads, device, workers, vector_cores)


def _launch_mla_prefill(q, k, qr, kr, bounds):
    import tilelang

    out = torch.empty(q.shape, dtype=q.dtype, device=q.device)
    args = (bounds, q.shape[1], q.device, get_num_ai_cores(), get_num_vector_cores())
    capturing = torch.npu.is_current_stream_capturing()
    # Each captured graph owns its schedule. Eager calls share bounded immutable plans.
    if capturing:
        run, kernels = get_mla_prefill_kernel(*args)
    else:
        run, kernels = _eager_kernel(*args, str(tilelang.env.get_default_target()))
    if should_print_kernel_source():
        for kernel in kernels:
            if kernel is not None:
                logging.getLogger(__name__).warning('%s', kernel.get_kernel_source())
    run(q, k, qr, kr, out, capturing)
    return out


# Causal KV partitions. Work is counted in 64 query rows and 128 KV tokens.
_QUERY_TILE = 64
_KV_TILE = 128
_FD_TOLERANCE = 9


def _block_cost(rows, keys):
    return 6 * ((rows + 15) // 16) + 10 * ((keys + 63) // 64)


@dataclass(frozen=True)
class _WorkRun:
    sequence: int
    local: int
    row: int
    work: int
    tile_rows: int
    blocks: int
    full: int
    last: int
    cost: int


@dataclass
class _CausalWork:
    """Cumulative row and work boundaries for the causal KV partition search."""

    runs: list
    row_ends: list
    last_marks: list
    rows: int = 0
    work: int = 0
    blocks: int = 0
    max_cost: int = 0

    @classmethod
    def build(cls, lengths, heads):
        grid = cls(runs=[], row_ends=[], last_marks=[])
        for seq, length in enumerate(lengths):
            for start in range(0, length, _KV_TILE):
                width = min(_KV_TILE, length - start)
                blocks = start // _KV_TILE + 1
                row = start * heads // _QUERY_TILE
                full_tiles, tail_rows = divmod(width * heads, _QUERY_TILE)
                grid.add(seq, row, full_tiles, _QUERY_TILE, blocks, width)
                if tail_rows:
                    grid.add(seq, row + full_tiles, 1, tail_rows, blocks, width)
        return grid

    def add(self, seq, row, count, rows, blocks, width):
        if not count:
            return
        full = _block_cost(rows, _KV_TILE)
        last = _block_cost(rows, width)
        cost = (blocks - 1) * full + last
        self.runs.append(_WorkRun(seq, row, self.rows, self.work, rows, blocks, full, last, cost))
        self.rows += count
        self.work += count * cost
        self.blocks += count * blocks
        self.max_cost = max(self.max_cost, cost)
        self.row_ends.append(self.rows)
        self.last_marks.append(self.work - last // 2)

    def ready(self, limit):
        """Count query tiles with a completion midpoint at or below the budget."""
        from bisect import bisect_right

        index = bisect_right(self.last_marks, limit)
        if index == len(self.runs):
            return self.rows, self.work
        run = self.runs[index]
        tiles = max(0, (limit - run.work + run.last // 2) // run.cost)
        return run.row + tiles, run.work + tiles * run.cost

    def at(self, row):
        from bisect import bisect_right

        return self.runs[bisect_right(self.row_ends, row)]


def _advance_split(grid, row, offset, work, start, limit):
    run = grid.at(row)
    take = max(0, min(run.blocks - 1 - offset, (limit - work + run.full // 2) // run.full))
    offset += take
    work += take * run.full
    if work == start:
        if offset + 1 == run.blocks:
            row, offset, work = row + 1, 0, work + run.last
        else:
            offset, work = offset + 1, work + run.full
    return row, offset, work


def _dense_plan(lengths, heads, cores):
    grid = _CausalWork.build(lengths, heads)
    end = (len(lengths), 0, 0)
    if not grid.rows:
        return [end]

    def allocate(count, split):
        row = offset = work = worst = 0
        bounds, split_rows = [], []
        for i in range(count):
            if row == grid.rows:
                break
            start = work
            budget = (grid.work - start) // (count - i)
            limit = start + (budget if split else max(budget, grid.max_cost))
            stop, after = grid.ready(limit)
            if stop > row:
                row, offset, work = stop, 0, after
            if split and row < grid.rows:
                row, offset, work = _advance_split(grid, row, offset, work, start, limit)
            worst = max(worst, work - start)
            if row == grid.rows:
                bounds.append(end)
                continue
            run = grid.at(row)
            bounds.append((run.sequence, run.local + row - run.row, offset))
            if offset:
                split_rows.append(run.tile_rows)
        if work != grid.work:
            raise RuntimeError('Incomplete D512 core partition')
        return worst, bounds, split_rows

    high = min(cores, grid.blocks)
    low = min((1 + isqrt(4 * grid.blocks + 1)) // 2, high)
    cost, bounds, split_rows = min((allocate(n, True) for n in range(low, high + 1)), key=lambda p: p[0])
    if split_rows:
        whole_cost, whole_bounds, _ = allocate(len(bounds), False)
        if whole_cost - _FD_TOLERANCE * _block_cost(max(split_rows), 128) <= cost:
            return whole_bounds
    return bounds


@lru_cache(maxsize=32)
def _imbalance_factor(cores):
    # 1024 * H_(cores-1), rounded up term by term.
    return sum((1024 + i - 1) // i for i in range(1, cores))


def _cannot_split(lengths, heads, cores):
    if cores <= 0 or heads <= 0 or any(size < 0 for size in lengths):
        raise ValueError('Invalid dense attention dimensions')
    longest = max(lengths, default=0)
    if cores == 1 or longest <= _KV_TILE:
        return True
    factor = _imbalance_factor(cores)
    full_cost = _block_cost(_QUERY_TILE, _KV_TILE)
    # The most expensive complete M row in each full KV stripe costs one full tile per block.
    largest = (longest // _KV_TILE) * full_cost
    half_last = full_cost // 2
    if largest * factor + 1024 * half_last > 1024 * _FD_TOLERANCE * full_cost:
        return False
    minimum_split_cost = full_cost
    for size in lengths:
        stripes, width = divmod(size, _KV_TILE)
        if not width:
            continue
        complete, tail = divmod(width * heads, _QUERY_TILE)
        if complete:
            largest = max(largest, stripes * full_cost + _block_cost(_QUERY_TILE, width))
        if tail:
            full = _block_cost(tail, _KV_TILE)
            largest = max(largest, stripes * full + _block_cost(tail, width))
            if stripes:
                minimum_split_cost = min(minimum_split_cost, full)
    # At each allocation, a whole row must fit or remain for the next core.
    # Its cost bounds the underfill. The next remaining mean rises by at most
    # largest/(remaining_cores-1). The midpoint rule adds at most half a last KV block.
    upper = largest * factor + 1024 * half_last
    return upper <= 1024 * _FD_TOLERANCE * minimum_split_cost


def _split_fragments(lengths, heads, cores):
    if _cannot_split(lengths, heads, cores):
        return {}
    # Preserve the partition order for the merge kernel. Immutable intervals
    # also let the descriptor caches use the same cuts as the dispatch decision.
    cuts = {}
    for seq, row, kv in _dense_plan(lengths, heads, cores):
        if kv:
            cuts.setdefault((seq, row), [0]).append(kv)
    ranges = {}
    for (seq, row), ends in cuts.items():
        last = min((row + 1) * _QUERY_TILE, lengths[seq] * heads) - 1
        ends.append(last // heads // _KV_TILE + 1)
        ranges[seq, row] = tuple(pairwise(ends))
    return ranges


# Packed query and KV tables.


def _prefix_offsets(counts):
    import numpy as np

    return np.concatenate(([0], np.cumsum(counts, dtype=np.int64)))


def _tile_origins(sizes, width):
    import numpy as np

    ptr = _prefix_offsets((sizes + width - 1) // width)
    seq = np.repeat(np.arange(len(sizes), dtype=np.int64), np.diff(ptr))
    local = width * (np.arange(ptr[-1], dtype=np.int64) - ptr[seq])
    return seq, local


def _kv_geometry(lengths):
    import numpy as np

    sizes = np.asarray(lengths, dtype=np.int64)
    if sizes.ndim != 1 or not sizes.size or np.any(sizes <= 0):
        raise ValueError('Expected positive packed lengths')
    starts = _prefix_offsets(sizes)
    keys = _prefix_offsets((sizes + 127) // 128 * 128)
    if keys[-1] > np.iinfo(np.int32).max:
        raise ValueError('D512 packed address exceeds the int32 table')
    return sizes, starts, keys


def _key_copy_table(sizes, starts, keys):
    import numpy as np

    if starts[-1] == keys[-1]:
        return None
    seq, local = _tile_origins(sizes, 16)
    table = np.empty((len(seq), 3), dtype=np.int32)
    table[:, 0] = starts[seq] + local
    table[:, 1] = keys[seq] + local
    table[:, 2] = np.minimum(16, sizes[seq] - local)
    return table


def _paired_query_table(sizes, starts, keys, group=1):
    import numpy as np

    seq, local = _tile_origins(sizes, 2 * group)
    table = np.empty((len(seq), 4), dtype=np.int32)
    table[:, 0] = starts[seq] + local
    table[:, 1] = local
    table[:, 2] = keys[seq]
    table[:, 3] = sizes[seq]
    return table


def _checkpoint_table(lengths, cuts, heads=64):
    import numpy as np

    if not cuts or not lengths:
        return None
    if 128 % heads or any(n * heads % 128 for n in lengths):
        return None
    sizes = np.asarray(lengths, dtype=np.int64)
    half_offsets = _prefix_offsets(sizes * heads // 64)
    used, changes, ends, rows = set(), [], [0], []
    for (seq, row), bounds in sorted(cuts.items()):
        if not 0 <= seq < len(lengths):
            raise ValueError('Invalid split sequence')
        tile = (half_offsets[seq] + row) // 2
        if tile in used or len(bounds) != 2:
            return None
        (lo, cut), (begin, hi) = bounds
        if not (
            0 <= row < lengths[seq] * heads // 64
            and lo == 0
            and cut == begin
            and 0 < cut < hi == ((row + 1) * 64 - 1) // heads // 128 + 1
        ):
            raise ValueError('Invalid paired query split')
        used.add(tile)
        changes.append((tile, ends[-1], cut, row % 2))
        ends.append(ends[-1] + 2)
        rows.append((int(half_offsets[seq]) + row) * 64)
    uniform = all(n == lengths[0] for n in lengths)
    records = np.zeros((half_offsets[-1] // 2, 3 if uniform else 6), dtype=np.int32)
    if not uniform:
        _, _, keys = _kv_geometry(lengths)
        seq, local = _tile_origins(sizes, 128 // heads)
        records[:, 3], records[:, 4], records[:, 5] = keys[seq], local, sizes[seq]
    records[:, 0] = -1
    for tile, slot, cut, half in changes:
        records[tile, :3] = slot, cut, half
    return records, ends + rows + [64] * len(rows), ends[-1]


def _build_fragment_jobs(lengths, starts, table, cuts, group=1):
    import numpy as np

    tile_ptr = _prefix_offsets((np.asarray(lengths, dtype=np.int64) + 2 * group - 1) // (2 * group))
    affected, ends, rows = {}, [0], []
    live = []
    heads = 64 // group
    for (seq, row), bounds in sorted(cuts.items()):
        entry = int(tile_ptr[seq]) + row // 2
        affected.setdefault(entry, {})[row % 2] = [(lo, hi, ends[-1] + i) for i, (lo, hi) in enumerate(bounds)]
        ends.append(ends[-1] + len(bounds))
        # The reducer writes flattened (token, head) rows, including partial tail groups.
        rows.append((int(starts[seq]) + row * group) * heads)
        live.append(min(group, lengths[seq] - row * group) * heads)
    counts = np.ones(len(table), dtype=np.int32)
    replacements = {}
    for entry, halves in affected.items():
        _, local, _, length = map(int, table[entry])
        work = {}
        for half in range(min(2, (length - local + group - 1) // group)):
            bounds = halves.get(half, [(0, (local + half * group) // 128 + 1, -1)])
            for lo, hi, slot in bounds:
                work.setdefault((lo, hi), [-2, -2])[half] = slot
        replacements[entry] = [(*table[entry], lo, hi, *dest) for (lo, hi), dest in work.items()]
        counts[entry] = len(work)
    ptr = _prefix_offsets(counts)
    jobs = np.empty((ptr[-1], 8), dtype=np.int32)
    first = ptr[:-1]
    jobs[first, :4] = table
    jobs[first, 4] = 0
    jobs[first, 5] = table[:, 1] // 128 + 1
    jobs[first, 6] = -1
    jobs[first, 7] = np.where(table[:, 1] + group < table[:, 3], -1, -2)
    for entry, records in replacements.items():
        start, end = ptr[entry], ptr[entry + 1]
        jobs[start:end] = records
    return jobs, ends + rows + live, ends[-1]


# Query tile geometry and load balance


def _row_reciprocal(stride):
    # phase + lane is at most 190; rounding up cannot move a quotient by 1.
    return (65536 + stride - 1) // stride


def _physical_tiles(lengths, heads, cuts):
    origin = 0
    for sequence, size in enumerate(lengths):
        for first in range(0, size * heads, 64):
            query, phase = divmod(first, heads)
            yield (
                origin * heads + first,
                query,
                phase,
                min(64, size * heads - first),
                origin,
                size,
                cuts.get((sequence, first // _QUERY_TILE)),
            )
        origin += size


def _covers_split_interval(spans, stop):
    if len(spans) < 2 or (spans[0][0], spans[-1][1]) != (0, stop):
        return False
    return all(a < b for a, b in spans) and all(left[1] == right[0] for left, right in pairwise(spans))


def _physical_query_plan(lengths, heads, cuts):
    if min(lengths, default=0) < 1 or not 1 <= heads <= 128:
        raise ValueError('Expected nonempty packed sequences, 1..128 query heads')
    if sum(lengths) * heads > 2**31 - 1:
        raise ValueError('Query row offsets exceed int32')
    jobs, targets, counts = [], [], []
    next_part = 0
    for address, query, phase, live, origin, size, spans in _physical_tiles(lengths, heads, cuts):
        last = (query + (phase + live - 1) // heads) // 128 + 1
        common = (address, query, phase, live, origin, size)
        if spans is None:
            jobs.append((*common, 0, last, -1))
            continue
        if not _covers_split_interval(spans, last):
            raise ValueError('KV intervals do not cover the visible query tile in order')
        targets.append((address, live))
        counts.append(len(spans))
        for begin, end in spans:
            jobs.append((*common, begin, end, next_part))
            next_part += 1
    # Match the ordered reduction ABI: CSR offsets, flat output addresses, live rows.
    index = [*accumulate(counts, initial=0), *(x[0] for x in targets), *(x[1] for x in targets)]
    return jobs, index, len(targets), next_part, _row_reciprocal(heads)


def _combine_query_tiles(jobs, stride, cores):
    dense, partials = [], []
    joined = False
    for job in jobs:
        address, query, phase, live = job[:4]
        dst = job[-1]
        if dst >= 0:
            partials.append(job)
            continue
        if dense:
            previous = dense[-1]
            advance, next_phase = divmod(previous[2] + previous[3], stride)
            contiguous = previous[0] + previous[3] == address and previous[3] + live <= 128
            same_queries = previous[1] + advance == query and next_phase == phase
            if contiguous and same_queries and previous[4:8] == job[4:8]:
                dense[-1] = (*previous[:3], previous[3] + live, *previous[4:])
                joined = True
                continue
        dense.append(job)
    if joined and len(dense) >= cores:
        return dense, partials
    return [], jobs


def _group_queries(jobs, heads, cores):
    wide, narrow = _combine_query_tiles(jobs, heads, cores)
    if not wide:
        return wide, narrow
    short = [job for job in wide if job[3] <= 64]
    if not narrow and len(short) < cores:
        return wide, narrow
    return [job for job in wide if job[3] > 64], narrow + short


def _wide_mask_mode(rows, multiplier):
    """A single causal limit may cover an entire tile or each 64-row half."""
    import numpy as np

    if rows.shape[0] == 0:
        return 'row'
    phase, live = rows[:, 2], rows[:, 3]
    if np.all((phase + live - 1) * multiplier < 65536):
        return 'common'
    for start in (0, 64):
        first = (phase + start) * multiplier >> 16
        last = (phase + np.minimum(live, start + 64) - 1) * multiplier >> 16
        if np.any((live > start) & (first != last)):
            return 'row'
    return 'half'


def _pack_checkpoint_tables(arrays):
    """Pack the integer tables into one H2D transfer, each starting at a 128-element boundary."""
    import numpy as np

    offsets = []
    total = 0
    for array in arrays:
        offset = (total + 127) // 128 * 128
        offsets.append(offset)
        total = offset + array.size
    flat = np.zeros(total, dtype=np.int32)
    for offset, array in zip(offsets, arrays, strict=True):
        end = offset + array.size
        flat[offset:end] = array.reshape(-1)
    return flat, offsets


def _aligned_row_spans(sources, alignment):
    """Assign each nonempty source interval a full-tile destination; preserve unit row stride."""
    spans = []
    offset = 0
    for start, count in sources:
        spans.append((start, offset, count))
        offset += (count + alignment - 1) // alignment * alignment
    if offset > 2**31 - 1:
        raise ValueError('Aligned MLA row offsets exceed int32')
    return spans, offset


@lru_cache(maxsize=16)
def _query_descriptor(lengths, heads, cores, cuts):
    """Build one table for the wide and narrow kernels, followed by merge indices."""
    import numpy as np

    jobs, index, merges, parts, multiplier = _physical_query_plan(lengths, heads, dict(cuts))
    wide, narrow = _group_queries(jobs, heads, cores) if sum(lengths) * heads > _QUERY_TILE * cores else ([], jobs)
    tables = [np.asarray(rows, dtype=np.int32).reshape(-1) for rows in (wide, narrow) if rows]
    if merges:
        tables.append(np.asarray(index, dtype=np.int32))
    data = np.concatenate(tables) if len(tables) > 1 else tables[0]
    return len(wide), len(narrow), parts, multiplier, data


# Device table construction


def _upload_mla_table(data, device):
    """Re-create constants in the graph pool on replay, independently of eager LRU eviction."""
    import numpy as np

    array = np.ascontiguousarray(data, dtype=np.int32)
    if not torch.npu.is_current_stream_capturing():
        return torch.from_numpy(array).to(device)
    # Host-to-device copies here would capture an address owned by a temporary
    # host array. Scalar fill and range operations carry their values in the graph.
    flat = array.ravel()
    if not flat.size:
        return torch.empty(array.shape, device=device, dtype=torch.int32)

    # A flat descriptor may contain several tables. Choose the record width
    # that gives the longest constant or arithmetic runs in individual fields.
    def slope_changes(width):
        return width + sum(np.count_nonzero(np.diff(flat[i::width], n=2)) for i in range(width))

    width = min((1, 3, 4, 5, 6, 8, 9), key=slope_changes)
    rows = (flat.size + width - 1) // width
    columns = torch.zeros((width, rows), device=device, dtype=torch.int32)
    for i in range(min(flat.size, width)):
        values = flat[i::width].astype(np.int64)
        start = 0
        while start < len(values):
            end = start + 1
            step = int(values[end] - values[start]) if end < len(values) else 0
            while end < len(values) and values[end] - values[end - 1] == step:
                end += 1
            value = int(values[start])
            dest = columns[i, start:end]
            if step:
                local = torch.arange(end - start, device=device, dtype=torch.int32)
                dest.copy_(local.mul_(step).add_(value))
            elif value:
                dest.fill_(value)
            start = end
    return columns.T.contiguous().view(-1)[: flat.size].view(array.shape)


# Checkpoint plans and per-call partial results


def _bind_table_stream(*tensors):
    """Keep immutable plan tables alive until all consuming streams finish."""
    tables = tuple(t for t in tensors if t is not None)
    device = tables[0].device
    owner = torch.npu.current_stream(device)
    # Captured plans build their tables on the capture stream.
    ready = None if torch.npu.is_current_stream_capturing() else owner.record_event()

    def acquire(capturing):
        stream = torch.npu.current_stream(device)
        if not capturing and ready is not None and stream != owner:
            stream.wait_event(ready)
            for table in tables:
                table.record_stream(stream)

    return acquire


def _fragment_buffers(count, device):
    parts = torch.empty((count, 64, 512), dtype=torch.float32, device=device)
    peaks = torch.empty((count, 64), dtype=torch.float32, device=device)
    return parts, peaks, torch.empty_like(peaks)


def _bind_short_queries(lengths, heads, device, workers):
    """Keep one M64 job per query tile without pairing across short segments."""
    from .mla_prefill_kernel import get_mla_prefill_query_m64_kernel

    records, _, _, _, multiplier = _physical_query_plan(lengths, heads, {})
    table = _upload_mla_table(records, device)
    acquire = _bind_table_stream(table)
    kernel = get_mla_prefill_query_m64_kernel(workers, False, native_tnd=True)

    def run(q, k, qr, kr, out, capturing):
        acquire(capturing)
        kernel(q, k, qr, kr, table, out, multiplier)

    return run, (kernel,)


@lru_cache(maxsize=16)
def _checkpoint_descriptor(lengths, heads, device, cores, workers, vector_cores, cuts):
    import numpy as np

    from .mla_prefill_kernel import (
        get_mla_prefill_merge_kernel,
        get_mla_prefill_pack_kv_kernel,
        get_mla_prefill_row_checkpoint_kernel,
        get_mla_prefill_tile_checkpoint_kernel,
    )

    cuts = dict(cuts)
    plan = _checkpoint_table(lengths, cuts, heads)
    if plan is None and 64 % heads:
        return None
    sizes, starts, keys = _kv_geometry(lengths)
    padded = int(keys[-1])
    copies = _key_copy_table(sizes, starts, keys)
    direct = plan is not None
    if direct:
        jobs, index, count = plan
        if jobs.shape[1] == 3:
            kernel = get_mla_prefill_tile_checkpoint_kernel(lengths[0], len(lengths), count, workers, heads)
        else:
            kernel = get_mla_prefill_tile_checkpoint_kernel(sum(lengths), 1, count, workers, heads, padded)
    else:
        group = 64 // heads
        pairs = _paired_query_table(sizes, starts, keys, group)
        jobs, index, count = _build_fragment_jobs(lengths, starts, pairs, cuts, group)
        kernel = get_mla_prefill_row_checkpoint_kernel(sum(lengths), padded, len(jobs), count, workers, heads)
    finish = get_mla_prefill_merge_kernel(vector_cores)

    arrays = [jobs, np.asarray(index, dtype=np.int32)]
    pack = None
    if copies is not None:
        arrays.append(copies)
        pack = get_mla_prefill_pack_kv_kernel(vector_cores)
    flat, offsets = _pack_checkpoint_tables(arrays)

    def bind_plan(storage):
        if not _is_valid_task_table(storage, device, flat.size):
            raise ValueError('Expected the packed split table for this geometry')
        acquire = _bind_table_stream(storage)
        views = [
            storage.narrow(0, offset, array.size).view(array.shape)
            for offset, array in zip(offsets, arrays, strict=True)
        ]
        table, ends = views[:2]
        if pack is not None:
            copy_table = views[-1]
        row_shape = (-1, 128) if direct else (-1,)

        def execute(q, k, qr, kr, out, capturing):
            acquire(capturing)
            if pack is not None:
                keys = k.new_zeros((padded, 512))
                rope = kr.new_zeros((padded, 64))
                pack(k, kr, copy_table, keys, rope)
            else:
                keys, rope = k, kr
            parts, peaks, sums = _fragment_buffers(count, k.device)
            query = q.view(*row_shape, 512)
            rotary = qr.view(*row_shape, 64)
            dest = out.view(*row_shape, 512)
            kernel(query, keys, rotary, rope, table, dest, parts, peaks, sums)
            finish(parts, peaks, sums, ends, out.view(-1, 512))
            return out

        return execute, (pack, kernel, finish)

    return flat, bind_plan


# Bind the query and KV schedules to their kernels


def _upload_copy_spans(spans, device):
    # Distribute a long segment over independent DMA tiles, including its last valid row.
    tiles = [
        (src + offset, dst + offset, min(16, size - offset))
        for src, dst, size in spans
        for offset in range(0, size, 16)
    ]
    return _upload_mla_table(tiles, device)


def _stage_query_rows(table, jobs, index, merges, device):
    tiles = dict.fromkeys((row[0], row[3]) for row in jobs)
    spans, rows = _aligned_row_spans(tiles, 64)
    addresses = {src: dst for src, dst, _ in spans}
    table[:, 0] = [addresses[row[0]] for row in jobs]
    if merges:
        start = merges + 1
        end = start + merges
        dests = index[start:end]
        dests[:] = [addresses[int(src)] for src in dests]
    q_spans = _upload_copy_spans(spans, device)
    out_spans = _upload_copy_spans(((dst, src, size) for src, dst, size in spans), device)
    return q_spans, out_spans, rows


def _bind_staged_rows(lengths, heads, device, cores, workers, vector_cores):
    """Use the D512 split plan for TND inputs; only stage operands with incomplete tiles."""
    import numpy as np

    from .mla_prefill_kernel import (
        get_mla_prefill_copy_kernel,
        get_mla_prefill_merge_kernel,
        get_mla_prefill_query_m64_kernel,
    )

    cuts = _split_fragments(lengths, heads, cores)
    jobs, index, merges, parts, multiplier = _physical_query_plan(lengths, heads, cuts)
    table = np.asarray(jobs, dtype=np.int32)
    index = np.asarray(index, dtype=np.int32)
    rows = sum(lengths) * heads
    tokens = sum(lengths)
    q_spans = k_spans = out_spans = None
    if np.any(table[:, 3] != 64):
        q_spans, out_spans, rows = _stage_query_rows(table, jobs, index, merges, device)
    if any(size % 128 for size in lengths):
        starts = np.cumsum([0, *lengths[:-1]]).tolist()
        spans, tokens = _aligned_row_spans(zip(starts, lengths, strict=True), 128)
        origins = {src: dst for src, dst, _ in spans}
        table[:, 4] = [origins[row[4]] for row in jobs]
        k_spans = _upload_copy_spans(spans, device)
    direct = table[:, 8] < 0
    dense = _upload_mla_table(table[direct], device) if direct.any() else None
    partial = _upload_mla_table(table[~direct], device) if merges else None
    ends = _upload_mla_table(index, device) if merges else None
    acquire = _bind_table_stream(dense, partial, ends, q_spans, k_spans, out_spans)
    core = get_mla_prefill_query_m64_kernel(workers, False, staged_rows=True) if dense is not None else None
    fragment = get_mla_prefill_query_m64_kernel(workers, True, staged_rows=True) if merges else None
    combine = get_mla_prefill_merge_kernel(vector_cores) if merges else None
    packing = q_spans is not None or k_spans is not None
    copy_data = get_mla_prefill_copy_kernel(512, vector_cores) if packing else None
    copy_rope = get_mla_prefill_copy_kernel(64, vector_cores) if packing else None

    def stage(x, spans, size, copy):
        if spans is None:
            return x
        padded = torch.zeros((size, x.shape[-1]), dtype=x.dtype, device=x.device)
        copy(x, spans, padded)
        return padded

    def run(q, k, qr, kr, out, capturing):
        acquire(capturing)
        x = stage(q.view(-1, 512), q_spans, rows, copy_data)
        rope = stage(qr.view(-1, 64), q_spans, rows, copy_rope)
        keys = stage(k, k_spans, tokens, copy_data)
        key_rope = stage(kr, k_spans, tokens, copy_rope)
        dest = out.view(-1, 512) if q_spans is None else torch.empty((rows, 512), dtype=out.dtype, device=out.device)
        if core is not None:
            core(x, keys, rope, key_rope, dense, dest, multiplier)
        if fragment is not None:
            values, peaks, sums = _fragment_buffers(parts, k.device)
            fragment(x, keys, rope, key_rope, partial, dest, multiplier, values, peaks, sums)
            combine(values, peaks, sums, ends, dest)
        if out_spans is not None:
            copy_data(dest, out_spans, out.view(-1, 512))

    return run, (copy_data, copy_rope, core, fragment, combine)


def _bind_complete_queries(bounds, heads, device, workers):
    import numpy as np

    from .mla_prefill_kernel import get_mla_prefill_query_m128_kernel

    segments = len(bounds) - 1
    if segments == 1:
        # Single-segment geometry is fully determined by the input shape.
        # The shared kernel ABI accepts this unused descriptor.
        meta = torch.empty(2, dtype=torch.int32, device=device)
    else:
        meta = _upload_mla_table(np.asarray(bounds, dtype=np.int32), device)
    acquire = _bind_table_stream(meta)
    # Each 64-row half has one causal boundary when a whole token has 64 heads.
    mode = {128: 'common', 64: 'half'}.get(heads, 'row')
    big = get_mla_prefill_query_m128_kernel(
        workers, mode, native_tnd=True, segments=segments, queries_per_tile=128 // heads
    )
    multiplier = _row_reciprocal(heads)

    def execute(q, k, qr, kr, out, capturing):
        acquire(capturing)
        big(q, k, qr, kr, meta, out, multiplier)
        return out

    return execute, (big,)


def _is_valid_task_table(table, device, size):
    return (table.device, table.dtype, table.shape) == (device, torch.int32, (size,)) and table.is_contiguous()


def _bind_mixed_queries(lengths, heads, device, cores, workers, vector_cores, cuts):
    """Launch wide tiles when possible and keep split or irregular rows on M64."""
    from .mla_prefill_kernel import (
        get_mla_prefill_merge_kernel,
        get_mla_prefill_query_m64_kernel,
        get_mla_prefill_query_m128_kernel,
    )

    wide, narrow, parts, multiplier, data = _query_descriptor(lengths, heads, cores, cuts)
    merges = parts > 0
    plan = _upload_mla_table(data, device)
    if not _is_valid_task_table(plan, device, data.size):
        raise ValueError('Invalid packed int32 task table')
    acquire = _bind_table_stream(plan)
    split = 9 * wide
    stop = split + 9 * narrow
    mask_mode = _wide_mask_mode(data[:split].reshape(-1, 9), multiplier)
    big = get_mla_prefill_query_m128_kernel(workers, mask_mode, native_tnd=True) if wide else None
    small = get_mla_prefill_query_m64_kernel(workers, merges) if narrow else None
    combine = get_mla_prefill_merge_kernel(vector_cores) if merges else None
    wide_table = plan[:split].view(-1, 9)
    narrow_table = plan[split:stop].view(-1, 9)
    indices = plan[stop:]

    def execute(q, k, qr, kr, out, capturing):
        acquire(capturing)
        if big is not None:
            big(q, k, qr, kr, wide_table, out, multiplier)
        if small is not None:
            query, rope, dest = q.view(-1, 512), qr.view(-1, 64), out.view(-1, 512)
            if combine is None:
                small(query, k, rope, kr, narrow_table, dest, multiplier)
            else:
                partial, peak, sums = _fragment_buffers(parts, k.device)
                small(query, k, rope, kr, narrow_table, dest, multiplier, partial, peak, sums)
                combine(partial, peak, sums, indices, dest)
        return out

    kernels = (big, small, combine) if wide else (small, combine)
    return execute, kernels
