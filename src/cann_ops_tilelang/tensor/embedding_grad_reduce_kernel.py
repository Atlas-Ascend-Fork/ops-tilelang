# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

from dataclasses import dataclass

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.language import simd as S

_ACC_DTYPE = 'float32'
_IN_DTYPES = ('bfloat16', 'float16', 'float32')
_INT32_MAX = 2**31 - 1
_DTYPE_BYTES = {'bfloat16': 2, 'float16': 2, 'float32': 4, 'int32': 4, 'uint32': 4, 'int64': 8}

_UB_TOTAL_BYTES = 248 * 1024
_SIMT_RESERVE_BYTES = 32 * 1024
_UB_PLAN_BYTES = _UB_TOTAL_BYTES - _SIMT_RESERVE_BYTES
_UB_ALIGN_BYTES = 32
_ID_CHUNK = {'int32': (2048, 1536, 1024, 512), 'int64': (1024, 512)}
_VERSION_PREFERENCE = ((4, 2), (3, 2), (2, 2), (4, 1), (3, 1), (2, 1))
_DRAIN_CAP = 1024
_LANES = 64
_NATIVE_ADD_LANES = 128
_SRC2_VERSIONS = 1
# ptoas folds body-identical SIMT regions into one and then fails on the folded symbol, so every second
# cast site takes a different SIMT thread count (buffers and statement order stay the same).
_OTHER_SIMT_THREADS = {512: 128, 128: 512}
_REPEAT_CAST_THREADS = 256
_SCAN_CAST_THREADS = {512: (128, 256), 128: (512, 256)}
_PIPELINE_LEVEL = 2
_POS_BASE = 0
_POS_SINGLE = 1
_POS_REPEAT = 2
_POS_ATOM = 3
_POS_ZERO = 4
_POS_CASTN = 5
_POS_CASTOVF = 6
_POS_PAIR = 7
_POS_MULTI = 8
_ZERO_EARLY_ROWS = 32
_ZERO_EARLY_ROWS_SMALL = 16
_SMALL_PARTITION_ROWS = 512


def _round_up(value, quantum):
    return (value + quantum - 1) // quantum * quantum


def _idx_cap(rows_per_core):
    """Rows per core rounded up to the SIMD compaction block."""
    return _round_up(_round_up(rows_per_core, 32), _LANES)


def _list_cap(id_chunk):
    """Compacted hits one id chunk plus one drain backlog can contribute."""
    return id_chunk + _DRAIN_CAP


def _scratch_buffers(rows_per_core, id_dtype, id_chunk):
    """Scratch buffers as ``name -> (elements, dtype)``; ``_alloc_state`` and the UB budget both read this table."""
    list_cap = _list_cap(id_chunk)
    idx_cap = _idx_cap(rows_per_core)
    return {
        'id_src': (id_chunk, id_dtype),
        'id_blk': (id_chunk, 'int32'),
        'tok_list': (list_cap, 'uint32'),
        'row_list': (list_cap, 'uint32'),
        'first_idx': (idx_cap, 'int32'),
        'fold_row': (idx_cap, 'int32'),
        'hit_cnt': (idx_cap, 'int32'),
        'cnt': (_LANES, 'int32'),
        'pos': (_LANES, 'int32'),
        'plain_tok': (_DRAIN_CAP, 'int32'),
        'plain_row': (_DRAIN_CAP, 'int32'),
        'atom_tok': (_DRAIN_CAP, 'int32'),
        'atom_row': (_DRAIN_CAP, 'int32'),
    }


def _buffer_bytes(count, dtype):
    """UB bytes one physical buffer of ``count`` elements occupies, alignment included."""
    return _round_up(count * _DTYPE_BYTES[dtype], _UB_ALIGN_BYTES)


def _scratch_bytes(rows_per_core, id_dtype, id_chunk):
    return sum(
        _buffer_bytes(count, dtype) for count, dtype in _scratch_buffers(rows_per_core, id_dtype, id_chunk).values()
    )


def _row_stack_bytes(hidden, in_dtype, src_versions, acc_versions):
    """One table-dtype row per source/fold/zero version plus the fp32 accumulator."""
    row = _buffer_bytes(hidden, in_dtype)
    acc = _buffer_bytes(hidden, _ACC_DTYPE)
    return (src_versions + _SRC2_VERSIONS + 1) * row + acc_versions * acc


def _fit(hidden, in_dtype, id_dtype, rows_per_core):
    """Pick ``(id_chunk, src_versions, acc_versions)``: largest id chunk first, then the deeper source pipeline.
    A tight plan drops the double-buffered accumulator first, since only the rare repeat/atom rows touch it.
    """
    for id_chunk in _ID_CHUNK[id_dtype]:
        scratch = _scratch_bytes(rows_per_core, id_dtype, id_chunk)
        for src_versions, acc_versions in _VERSION_PREFERENCE:
            if scratch + _row_stack_bytes(hidden, in_dtype, src_versions, acc_versions) <= _UB_PLAN_BYTES:
                return id_chunk, src_versions, acc_versions
    return None


@dataclass(frozen=True)
class _Plan:
    num_rows: int
    hidden: int
    in_dtype: str
    id_dtype: str
    n_aiv: int
    rows_per_core: int
    id_chunk: int
    src_versions: int
    acc_versions: int

    @property
    def idx_cap(self):
        """Rows per core, rounded up to the SIMD compaction block."""
        return _idx_cap(self.rows_per_core)

    @property
    def list_cap(self):
        """Compacted hits one id chunk plus one drain backlog can contribute."""
        return _list_cap(self.id_chunk)

    @property
    def slices(self):
        """Drain slices per drain (backlog can exceed one `_DRAIN_CAP`)."""
        return (self.list_cap + _DRAIN_CAP - 1) // _DRAIN_CAP

    @property
    def active_blocks(self):
        """Blocks that own at least one row; the rest return without scanning the id stream."""
        return (self.num_rows + self.rows_per_core - 1) // self.rows_per_core

    @property
    def zero_early_rows(self):
        """Early zero-write span: shorter for small partitions."""
        return _ZERO_EARLY_ROWS_SMALL if self.rows_per_core <= _SMALL_PARTITION_ROWS else _ZERO_EARLY_ROWS

    @property
    def vf_threads(self):
        return 512 if self.hidden >= 512 else 128

    @property
    def cast_ids(self):
        return self.id_dtype != 'int32'

    @property
    def native_pair(self):
        """Two-hit rows take the vector unit's 16-bit add, bit-identical to the fp32 round trip."""
        return self.in_dtype in ('bfloat16', 'float16')

    @property
    def finish_cast(self):
        """A 16-bit table needs the one cast per workspace row; fp32 was accumulated in place."""
        return self.in_dtype != _ACC_DTYPE

    @property
    def split_repeat(self):
        """The repeat list is cut into pairs and workspace rows only when something reads the two."""
        return self.native_pair or self.finish_cast

    @property
    def ub_bytes(self):
        return _scratch_bytes(self.rows_per_core, self.id_dtype, self.id_chunk) + _row_stack_bytes(
            self.hidden, self.in_dtype, self.src_versions, self.acc_versions
        )


@dataclass(frozen=True)
class _State:
    id_src: object
    id_blk: object
    tok_list: object
    row_list: object
    first_idx: object
    fold_row: object
    hit_cnt: object
    cnt: object
    pos: object
    plain_tok: object
    plain_row: object
    atom_tok: object
    atom_row: object
    src: object
    src2: object
    zero_row: object
    acc: object


@dataclass(frozen=True)
class _Args:
    ids: object
    grad_out: object
    # ``workspace`` aliases ``output`` for fp32 tables, where the output is the accumulation table.
    workspace: object
    output: object
    vocab_start: object
    vocab_end: object
    padding_idx: object
    n: object


def _plan(num_rows, hidden, in_dtype, id_dtype, n_aiv) -> _Plan:
    if num_rows <= 0 or hidden <= 0 or n_aiv <= 0:
        raise ValueError(f'num_rows={num_rows}, hidden={hidden} and n_aiv={n_aiv} must all be positive.')
    if in_dtype not in _IN_DTYPES:
        raise ValueError(f'in_dtype must be one of {_IN_DTYPES}, got {in_dtype!r}.')
    if id_dtype not in _ID_CHUNK:
        raise ValueError(f'id_dtype must be one of {tuple(_ID_CHUNK)}, got {id_dtype!r}.')
    rows_per_core = (num_rows + n_aiv - 1) // n_aiv
    fit = _fit(hidden, in_dtype, id_dtype, rows_per_core)
    if fit is None:
        raise ValueError(
            f'hidden={hidden} needs {_buffer_bytes(hidden, in_dtype)} B per source version and '
            f'{_buffer_bytes(hidden, _ACC_DTYPE)} B per accumulator version plus the compacted lists; '
            f'two source versions, the fold source, the zero row, one accumulator version and the '
            f'lists do not fit the {_UB_PLAN_BYTES // 1024} KiB UB plan'
        )
    id_chunk, src_versions, acc_versions = fit
    return _Plan(
        num_rows=num_rows,
        hidden=hidden,
        in_dtype=in_dtype,
        id_dtype=id_dtype,
        n_aiv=n_aiv,
        rows_per_core=rows_per_core,
        id_chunk=id_chunk,
        src_versions=src_versions,
        acc_versions=acc_versions,
    )


def _alloc_state(plan: _Plan) -> _State:
    scratch = {
        name: T.alloc_shared((count,), dtype)
        for name, (count, dtype) in _scratch_buffers(plan.rows_per_core, plan.id_dtype, plan.id_chunk).items()
    }
    return _State(
        **scratch,
        src=T.alloc_shared((plan.hidden,), plan.in_dtype),
        src2=T.alloc_shared((plan.hidden,), plan.in_dtype),
        zero_row=T.alloc_shared((plan.hidden,), plan.in_dtype),
        acc=T.alloc_shared((plan.hidden,), _ACC_DTYPE),
    )


@T.macro
def _clear_counter(ub):
    """Zero the running compaction count after a drain or a count block."""
    with T.SimdVF():
        full = S.pset(32, 'PAT_ALL')
        S.vsts(ub.cnt[0], S.vdup(0, T.int32, full), full)
    T.ascend_pipe_barrier('PIPE_V')


@T.macro
def _init_state(ub, plan):
    """Clear the counter and the row tables, then fill the zero row."""
    with T.SimdVF():
        full = S.pset(32, 'PAT_ALL')
        S.vsts(ub.cnt[0], S.vdup(0, T.int32, full), full)
        neg = S.vdup(-1, T.int32, full)
        zero = S.vdup(0, T.int32, full)
        for c in range(plan.idx_cap // _LANES):
            S.vsts(ub.first_idx[c * _LANES], neg, full)
            S.vsts(ub.fold_row[c * _LANES], neg, full)
            S.vsts(ub.hit_cnt[c * _LANES], zero, full)
    T.ascend_pipe_barrier('PIPE_V')
    with T.SimtVF(threads=plan.vf_threads):
        for j in T.Parallel(plan.hidden):
            ub.zero_row[j] = T.cast(0.0, plan.in_dtype)


@T.macro
def _load_ids(args, dst, blk, plan, cast_to=None, threads=None):
    """Copy id block ``blk`` into ``dst``, casting it to int32 in ``cast_to`` when one is given.
    The copy stays asynchronous; the framework places the MTE2 -> V sync in front of the first read.
    """
    span_lo = blk * plan.id_chunk
    span_hi = span_lo + plan.id_chunk
    chunk = plan.id_chunk
    if cast_to is not None:
        T.copy(args.ids[span_lo:span_hi], dst[0:chunk])
        with T.SimtVF(threads=threads):
            for j in T.Parallel(chunk):
                # A 64-bit id outside int32 wraps into a valid row under the cast, so pin it to -1.
                cast_to[j] = T.if_then_else(
                    dst[j] < T.int64(0),
                    T.int32(-1),
                    T.if_then_else(dst[j] > T.int64(_INT32_MAX), T.int32(-1), T.cast(dst[j], 'int32')),
                )
    else:
        T.copy(args.ids[span_lo:span_hi], dst[0:chunk])


@T.macro
def _compact_block(ub, args, lo, hi, blk, plan, count_only=False, second=False):
    """Compact the hits of id block ``blk`` into ``tok_list`` / ``row_list``; ``count_only`` skips the token
    scatter (count pass) and ``second`` reads the block from ``id_src`` instead of ``id_blk``.
    """
    id_blk = ub.id_src if second else ub.id_blk
    with T.SimdVF():
        full = S.pset(32, 'PAT_ALL')
        zero = S.vdup(0, T.int32, full)
        one = S.vdup(1, T.int32, full)
        lane_last = S.vdup(_LANES - 1, T.int32, full)
        pad = S.vdup(args.padding_idx, T.int32, full)
        neg_start = S.vdup(-args.vocab_start, T.int32, full)
        base = S.alloc_var(T.int32)
        base = S.vld(ub.cnt[0])
        for c in range(plan.id_chunk // _LANES):
            ids = S.vld(id_blk[c * _LANES])
            # A partial final chunk of 1536 can extend past INT32_MAX. Mask padding by local offset.
            offset = S.vci(T.int32(c * _LANES), 'int32')
            tok = S.vadd(offset, S.vdup(blk * plan.id_chunk, T.int32, full), full)
            mask = S.pand(S.vcmps(ids, lo, full, 'ge'), S.vcmps(ids, hi, full, 'lt'), full)
            mask = S.pand(mask, S.vcmp(ids, pad, full, 'ne'), full)
            mask = S.pand(mask, S.vcmps(offset, args.n - blk * plan.id_chunk, full, 'lt'), full)
            keep = S.vsel(one, zero, mask)
            prefix = S.vusqz(mask, 'int32')
            slot = S.vsel(S.vadd(prefix, base, full), zero, mask)
            if not count_only:
                S.vscatter(T.reinterpret(tok, 'uint32x64'), ub.tok_list[0], T.reinterpret(slot, 'uint32x64'), mask)
            S.vscatter(
                T.reinterpret(S.vadd(ids, neg_start, full), 'uint32x64'),
                ub.row_list[0],
                T.reinterpret(slot, 'uint32x64'),
                mask,
            )
            base = S.vadd(base, S.vselr(S.vadd(prefix, keep, full), lane_last), full)
        S.vsts(ub.cnt[0], base, full)
    T.ascend_pipe_barrier('PIPE_V')


@T.macro
def _compact_chunk(ub, args, lo, hi, blk, plan, count_only=False):
    """Load id block ``blk`` and compact it; the count pass takes the other SIMT thread count (PTO twin guard)."""
    threads = _OTHER_SIMT_THREADS[plan.vf_threads] if count_only else plan.vf_threads
    if plan.cast_ids:
        _load_ids(args, ub.id_src, blk, plan, ub.id_blk, threads)
    else:
        _load_ids(args, ub.id_blk, blk, plan)
    _compact_block(ub, args, lo, hi, blk, plan, count_only)


@T.macro
def _count_block(ub, core, plan):
    """Count-pass step: bump ``hit_cnt`` for every hit of the block just compacted."""
    hits = T.cast(ub.cnt[0], 'int32')
    for i in T.serial(hits):
        row = T.cast(ub.row_list[i], 'int32') - core * plan.rows_per_core
        ub.hit_cnt[row] = ub.hit_cnt[row] + 1
    _clear_counter(ub)


@T.macro
def _classify_slice(ub, core, beg, end, plan):
    """Split hits [beg, end) of the compacted list into single, repeat and atom candidates."""
    base = T.alloc_var('int32', init=0)
    base = ub.pos[_POS_BASE]
    single = T.alloc_var('int32', init=0)
    repeat = T.alloc_var('int32', init=0)
    atom = T.alloc_var('int32', init=0)
    # Branch-free: every lookup issues together and every candidate slot is written, so the scalar pipe
    # never waits on a control dependency. Single rows fill `plain_*` from the bottom, repeat rows from the top.
    for i in T.serial(beg, end):
        grow = T.cast(ub.row_list[i], 'int32')
        tok = T.cast(ub.tok_list[i], 'int32')
        row = grow - core * plan.rows_per_core
        first = T.cast(ub.first_idx[row], 'int32')
        fold = T.cast(ub.fold_row[row], 'int32')
        is_new = T.if_then_else(first < 0, 1, 0)
        is_single = T.if_then_else(first < 0, T.if_then_else(ub.hit_cnt[row] == 1, 1, 0), 0)
        is_repeat = is_new - is_single
        is_fold = T.if_then_else(first >= base, T.if_then_else(fold < 0, 1, 0), 0)
        ub.plain_tok[single] = tok
        ub.plain_row[single] = grow
        ub.plain_tok[_DRAIN_CAP - 1 - repeat] = tok
        ub.plain_row[_DRAIN_CAP - 1 - repeat] = grow
        ub.atom_tok[atom] = tok
        ub.atom_row[atom] = grow
        ub.fold_row[row] = T.if_then_else(is_fold != 0, tok, T.if_then_else(is_new != 0, -1, fold))
        ub.first_idx[row] = T.if_then_else(is_new != 0, base + single + repeat, first)
        single += is_single
        repeat += is_repeat
        atom += T.if_then_else(is_new + is_fold == 0, 1, 0)
    ub.pos[_POS_SINGLE] = single
    ub.pos[_POS_REPEAT] = repeat
    ub.pos[_POS_ATOM] = atom


@T.macro
def _split_repeat(ub, core, plan):
    """Cut the repeat list into pairs (pushed onto the atom list) and workspace rows (kept on the cast list)."""
    repeat = ub.pos[_POS_REPEAT]
    pair = T.alloc_var('int32', init=0)
    multi = T.alloc_var('int32', init=0)
    castn = T.alloc_var('int32', init=0)
    castn = ub.pos[_POS_CASTN]
    can_list = T.if_then_else(ub.cnt[0] <= plan.list_cap - _DRAIN_CAP, 1, 0)
    if T.if_then_else(castn + repeat <= _DRAIN_CAP, can_list, 0) == 0:
        ub.pos[_POS_CASTOVF] = 1
    list_ok = T.if_then_else(ub.pos[_POS_CASTOVF] == 0, 1, 0)
    for i in T.serial(repeat):
        j = _DRAIN_CAP - 1 - i
        tok = ub.plain_tok[j]
        row = ub.plain_row[j]
        if plan.native_pair:
            local = row - core * plan.rows_per_core
            is_pair = T.if_then_else(ub.fold_row[local] >= 0, T.if_then_else(ub.hit_cnt[local] == 2, 1, 0), 0)
        else:
            is_pair = 0
        if is_pair != 0:
            ub.atom_tok[_DRAIN_CAP - 1 - pair] = tok
            ub.atom_row[_DRAIN_CAP - 1 - pair] = row
            pair += 1
        else:
            ub.plain_tok[_DRAIN_CAP - 1 - multi] = tok
            ub.plain_row[_DRAIN_CAP - 1 - multi] = row
            multi += 1
            if plan.finish_cast and list_ok != 0:
                ub.tok_list[plan.list_cap - 1 - T.min(castn, _DRAIN_CAP - 1)] = T.cast(
                    row - core * plan.rows_per_core, 'uint32'
                )
                castn += 1
    ub.pos[_POS_PAIR] = pair
    ub.pos[_POS_MULTI] = multi
    if plan.finish_cast:
        ub.pos[_POS_CASTN] = castn


@T.macro
def _load_acc(src, acc, plan, threads=None, add=False):
    """Cast ``src`` to fp32 into ``acc``; with ``add`` the row adds to ``acc`` instead of replacing it."""
    if add:
        with T.SimtVF(threads=plan.vf_threads):
            for j in T.Parallel(plan.hidden):
                acc[j] = acc[j] + T.cast(src[j], _ACC_DTYPE)
    else:
        with T.SimtVF(threads=plan.vf_threads if threads is None else threads):
            for j in T.Parallel(plan.hidden):
                acc[j] = T.cast(src[j], _ACC_DTYPE)


@T.macro
def _store_output_rows(ub, args, core, plan, pair=False):
    """Rows written straight to the output: a single hit is copied through one UB buffer (16-bit -> fp32 -> 16-bit
    is the identity); a pair reads its two grad rows and adds them with the vector unit's 16-bit add.
    """
    if pair:
        for i in T.Pipelined(ub.pos[_POS_PAIR], num_stages=plan.src_versions):
            T.assume_no_conflict(args.output)
            tok = ub.atom_tok[_DRAIN_CAP - 1 - i]
            row = ub.atom_row[_DRAIN_CAP - 1 - i]
            fold = ub.fold_row[row - core * plan.rows_per_core]
            T.assume(tok >= 0 and tok < args.n)
            T.assume(row >= 0 and row < plan.num_rows)
            T.assume(fold >= 0 and fold < args.n)
            T.copy(args.grad_out[tok, :], ub.src)
            T.copy(args.grad_out[fold, :], ub.src2)
            _native_add(ub.src, ub.src2, plan)
            T.copy(ub.src, args.output[row, :])
    else:
        for i in T.Pipelined(ub.pos[_POS_SINGLE], num_stages=plan.src_versions):
            T.assume_no_conflict(args.output)
            T.assume(ub.plain_tok[i] >= 0 and ub.plain_tok[i] < args.n)
            T.assume(ub.plain_row[i] >= 0 and ub.plain_row[i] < plan.num_rows)
            T.copy(args.grad_out[ub.plain_tok[i], :], ub.src)
            T.copy(ub.src, args.output[ub.plain_row[i], :])


@T.macro
def _native_add(dst, src, plan):
    """``dst += src`` with the vector unit's 16-bit add; the tail is too short for a full register and takes the
    SIMT add, which gives the same bits.
    """
    full_regs = plan.hidden // _NATIVE_ADD_LANES
    tail = plan.hidden % _NATIVE_ADD_LANES
    if full_regs:
        with T.SimdVF():
            full = S.pset(16, 'PAT_ALL')
            for c in range(full_regs):
                o = c * _NATIVE_ADD_LANES
                S.vsts(dst[o], S.vadd(S.vld(dst[o]), S.vld(src[o]), full), full)
    if tail:
        base = plan.hidden - tail
        with T.SimtVF(threads=plan.vf_threads):
            for j in T.Parallel(tail):
                dst[base + j] = dst[base + j] + src[base + j]


@T.macro
def _store_workspace_rows(ub, args, core, plan, atom=False):
    """Rows accumulated in the fp32 workspace: repeat rows (several hits folded in one slice) and atom rows.
    The repeat cast takes the other thread count so ptoas keeps the two SIMT regions apart.
    """
    if atom:
        for i in T.Pipelined(ub.pos[_POS_ATOM], num_stages=plan.src_versions):
            # A row hit 4+ times in one slice takes several atomic adds here; their order only moves fp32 rounding.
            T.assume_no_conflict(args.workspace, level=_PIPELINE_LEVEL)
            T.assume(ub.atom_tok[i] >= 0 and ub.atom_tok[i] < args.n)
            T.assume(ub.atom_row[i] >= 0 and ub.atom_row[i] < plan.num_rows)
            T.copy(args.grad_out[ub.atom_tok[i], :], ub.src)
            _load_acc(ub.src, ub.acc, plan)
            T.copy(ub.acc, args.workspace[ub.atom_row[i], :])
    else:
        count = ub.pos[_POS_MULTI] if plan.split_repeat else ub.pos[_POS_REPEAT]
        for i in T.Pipelined(count, num_stages=plan.src_versions):
            T.assume_no_conflict(args.workspace, level=_PIPELINE_LEVEL)
            j = _DRAIN_CAP - 1 - i
            fold = ub.fold_row[ub.plain_row[j] - core * plan.rows_per_core]
            T.assume(ub.plain_tok[j] >= 0 and ub.plain_tok[j] < args.n)
            T.assume(ub.plain_row[j] >= 0 and ub.plain_row[j] < plan.num_rows)
            T.assume(fold < args.n)
            T.copy(args.grad_out[ub.plain_tok[j], :], ub.src)
            _load_acc(ub.src, ub.acc, plan, _REPEAT_CAST_THREADS)
            if fold >= 0:
                T.copy(args.grad_out[fold, :], ub.src2)
                _load_acc(ub.src2, ub.acc, plan, add=True)
            T.copy(ub.acc, args.workspace[ub.plain_row[j], :])


@T.macro
def _drain(ub, args, core, plan):
    """Consume the compacted hits in ``_DRAIN_CAP`` slices: classify, then store single, pair, repeat and atom rows."""
    hits = T.min(ub.cnt[0], plan.list_cap)
    for sl in T.serial(plan.slices):
        beg = sl * _DRAIN_CAP
        end = T.min(beg + _DRAIN_CAP, hits)
        _classify_slice(ub, core, beg, end, plan)
        if plan.split_repeat:
            _split_repeat(ub, core, plan)
        _store_output_rows(ub, args, core, plan)
        if plan.native_pair:
            _store_output_rows(ub, args, core, plan, pair=True)
        _store_workspace_rows(ub, args, core, plan)
        T.set_atomic('add', _ACC_DTYPE)
        _store_workspace_rows(ub, args, core, plan, atom=True)
        T.set_atomic_none()
        ub.pos[_POS_BASE] = ub.pos[_POS_BASE] + ub.pos[_POS_SINGLE] + ub.pos[_POS_REPEAT]
    _clear_counter(ub)


@T.macro
def _zero_rows(ub, args, row_lo, rows, plan, scan):
    """Write the zero row over rows without a hit: ``scan`` covers the next early span during the scan pass (hit
    count already final), otherwise the untouched tail after the span cursor in ``pos[_POS_ZERO]``.
    """
    if scan:
        beg = T.cast(ub.pos[_POS_ZERO], 'int32')
        end = T.min(beg + plan.zero_early_rows, rows)
        for local in T.serial(beg, end):
            T.assume_no_conflict(args.output)
            if ub.hit_cnt[local] == 0:
                T.copy(ub.zero_row, args.output[row_lo + local, :])
        ub.pos[_POS_ZERO] = end
    else:
        local_beg = T.cast(ub.pos[_POS_ZERO], 'int32')
        for local in T.serial(local_beg, rows):
            T.assume_no_conflict(args.output)
            if ub.first_idx[local] < 0:
                T.copy(ub.zero_row, args.output[row_lo + local, :])


@T.macro
def _cast_workspace_row(ub, args, row, plan, threads=None):
    """Cast one fp32 workspace row once into the 16-bit output.
    ``threads`` is the finish scans' PTO twin guard; the compact-list loop leaves it at ``plan.vf_threads``.
    """
    T.copy(args.workspace[row, :], ub.acc)
    with T.SimtVF(threads=plan.vf_threads if threads is None else threads):
        for j in T.Parallel(plan.hidden):
            ub.src[j] = T.cast(ub.acc[j], plan.in_dtype)
    T.copy(ub.src, args.output[row, :])


@T.macro
def _cast_pending_row(ub, args, row, local, plan, threads=None):
    """The row went through the workspace when it has more hits than a pair or its second hit landed in another
    drain slice; a completed pair already sits in the output.
    """
    if ub.hit_cnt[local] > 1:
        pending = T.if_then_else(ub.hit_cnt[local] > 2, 1, T.if_then_else(ub.fold_row[local] < 0, 1, 0))
        if pending != 0:
            _cast_workspace_row(ub, args, row, plan, threads)


@T.macro
def _cast_scan_rows(ub, args, row_lo, rows, core, plan, threads=None):
    """Fallback for a cast list that overflowed: test every owned row for one that went through the workspace
    (more than two hits, or two hits split over drain slices); a completed pair already sits in the output.
    """
    for i in T.Pipelined(rows, num_stages=plan.acc_versions):
        T.assume_no_conflict(args.output)
        row = row_lo + i
        local = row - core * plan.rows_per_core
        if ub.first_idx[local] >= 0:
            _cast_pending_row(ub, args, row, local, plan, threads)


@T.macro
def _cast_repeated_rows(ub, args, row_lo, rows, core, plan):
    """Cast every workspace row once: through the compact row list when it did not overflow, else through a scan."""
    n = ub.pos[_POS_CASTN]
    if ub.pos[_POS_CASTOVF] == 0:
        if n <= _DRAIN_CAP:
            for i in T.Pipelined(n, num_stages=plan.acc_versions):
                T.assume_no_conflict(args.output)
                _cast_workspace_row(
                    ub,
                    args,
                    row_lo + T.cast(ub.tok_list[plan.list_cap - 1 - i], 'int32'),
                    plan,
                )
        else:
            # Guard only: the sticky overflow flag keeps ``n`` within ``_DRAIN_CAP``, so this scan never runs.
            _cast_scan_rows(
                ub,
                args,
                row_lo,
                rows,
                core,
                plan,
                _SCAN_CAST_THREADS[plan.vf_threads][0],
            )
    else:
        _cast_scan_rows(ub, args, row_lo, rows, core, plan, _SCAN_CAST_THREADS[plan.vf_threads][1])


@T.macro
def _stream_count_pass(ub, args, core, lo, hi, nblk, plan):
    """Count pass of the 32-bit route: id blocks alternate between ``id_blk`` and ``id_src`` so the next copy is
    issued before the current block is compacted.
    """
    _load_ids(args, ub.id_blk, 0, plan)
    for it in T.serial(T.ceildiv(nblk, 2)):
        blk = 2 * it
        if blk + 1 < nblk:
            _load_ids(args, ub.id_src, blk + 1, plan)
        _compact_block(ub, args, lo, hi, blk, plan, True)
        if blk + 2 < nblk:
            _load_ids(args, ub.id_blk, blk + 2, plan)
        _count_block(ub, core, plan)
        if blk + 1 < nblk:
            _compact_block(ub, args, lo, hi, blk + 1, plan, True, True)
            _count_block(ub, core, plan)


@T.macro
def _run_partition(ub, args, core, plan):
    """Run the two passes over the id stream for the row range this core owns."""
    row_lo = T.min(core * plan.rows_per_core, plan.num_rows)
    row_hi = T.min((core + 1) * plan.rows_per_core, plan.num_rows)
    rows = row_hi - row_lo
    lo = args.vocab_start + row_lo
    # Clamp the row bound before adding the shard start: vocab_start may sit near INT32_MAX.
    hi = T.min(args.vocab_start + row_hi, args.vocab_end)
    ub.pos[_POS_BASE] = 0
    ub.pos[_POS_ZERO] = 0
    if plan.finish_cast:
        ub.pos[_POS_CASTN] = 0
        ub.pos[_POS_CASTOVF] = 0
    _init_state(ub, plan)
    if args.n > 0:
        # Widen before rounding up, including the two-block count pass. The block count fits int32.
        nblk = T.cast(T.ceildiv(T.cast(args.n, 'int64'), plan.id_chunk), 'int32')
        if plan.cast_ids:
            for blk in T.serial(nblk):
                _compact_chunk(ub, args, lo, hi, blk, plan, count_only=True)
                _count_block(ub, core, plan)
        else:
            _stream_count_pass(ub, args, core, lo, hi, nblk, plan)
        # One extra block past the end so the tail drain always runs; it loads and compacts nothing.
        # Every block also zeroes one early span, so those stores overlap the scan's MTE2 phase.
        for blk in T.serial(nblk + 1):
            if blk < nblk:
                _compact_chunk(ub, args, lo, hi, blk, plan)
            need = T.if_then_else(ub.cnt[0] >= _DRAIN_CAP, 1, T.if_then_else(blk == nblk, 1, 0))
            if need != 0:
                _drain(ub, args, core, plan)
            _zero_rows(ub, args, row_lo, rows, plan, scan=True)
    _zero_rows(ub, args, row_lo, rows, plan, scan=False)
    # An fp32 table was accumulated straight into the output; only 16-bit tables need the per-row cast.
    if plan.in_dtype != _ACC_DTYPE:
        _cast_repeated_rows(ub, args, row_lo, rows, core, plan)


@tilelang.jit(out_idx=None)
def get_embedding_grad_reduce_kernel(num_rows, hidden, in_dtype, id_dtype, n_aiv):
    """Compile the kernel for one table shape; ``n_aiv`` is the queried vector core count and part of the cache key."""
    plan = _plan(num_rows, hidden, in_dtype, id_dtype, n_aiv)
    n = T.dynamic('n')

    @T.prim_func
    def fused(
        ids: T.Tensor((n,), id_dtype),
        grad_out: T.Tensor((n, hidden), in_dtype),
        workspace: T.Tensor((num_rows, hidden), _ACC_DTYPE),
        output: T.Tensor((num_rows, hidden), in_dtype),
        vocab_start: T.int32,
        vocab_end: T.int32,
        padding_idx: T.int32,
    ):
        with T.Kernel(plan.n_aiv) as core:
            args = _Args(ids, grad_out, workspace, output, vocab_start, vocab_end, padding_idx, n)
            ub = _alloc_state(plan)
            T.annotate_buffer_versions(
                {
                    ub.src: plan.src_versions,
                    ub.acc: plan.acc_versions,
                    ub.src2: _SRC2_VERSIONS,
                }
            )
            # Blocks past the last owned row (more blocks than rows) return without touching the id stream.
            if core < plan.active_blocks:
                _run_partition(ub, args, core, plan)

    return fused
