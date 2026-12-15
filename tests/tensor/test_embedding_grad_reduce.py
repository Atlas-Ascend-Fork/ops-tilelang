# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Correctness sweeps, kernel routes, torch.compile integration and the benchmark of the vocab-parallel embedding
gradient reduce, against the fp32 reference in ``embedding_grad_reduce_ref``.
"""

import re
from importlib import import_module

import pytest
import torch
import torch_npu
from torch._subclasses.fake_tensor import FakeTensorMode

import cann_ops_tilelang
from cann_ops_tilelang.config import (
    clear_runtime_caches,
    get_device,
    get_num_vector_cores,
    reset_runtime_config,
    set_num_ai_cores,
)
from cann_ops_tilelang.tensor.embedding_grad_reduce_kernel import (
    _DRAIN_CAP,
    _ID_CHUNK,
    _LANES,
    _UB_PLAN_BYTES,
    _plan,
    _row_stack_bytes,
    _scratch_bytes,
    get_embedding_grad_reduce_kernel,
)
from tests.tensor.embedding_grad_reduce_ref import embedding_grad_reduce_ref
from tests.testing.bench import make_param_id
from tests.testing.generator import generate_samples, get_test_level
from tests.testing.numeric import count_bytes

pytestmark = pytest.mark.npu

DTYPES = {
    'bfloat16': torch.bfloat16,
    'float16': torch.float16,
    'float32': torch.float32,
}
IDS_DTYPES = {
    'int32': torch.int32,
    'int64': torch.int64,
}

# Comparison thresholds for the sampled inputs. Near cancellation, accumulation order can dominate rounding.
RTOL = 1e-5
TABLE_TOL = {torch.bfloat16: 2**-8, torch.float16: 2**-11}


def tolerance(params, base):
    """Apply a dtype-specific floor to the sampled absolute and relative tolerances."""
    eps = TABLE_TOL.get(DTYPES[params['dtype']])
    if eps is None:
        return base
    return max(base, eps)


def assert_rows(got, expected, params, tol):
    """Compare with the golden under ``tolerance``."""
    tol = tolerance(params, tol)
    torch.testing.assert_close(got, expected, rtol=tol, atol=tol)


def make_params(**overrides):
    params = {
        'num_tokens': 64,
        'vocab_size': 64,
        'vocab_start': 8,
        'shard_rows': 48,
        'hidden': 256,
        'dtype': 'bfloat16',
        'ids_dtype': 'int32',
        'padding_idx': -1,
    }
    params.update(overrides)
    return params


def make_inputs(params, seed=0):
    device = get_device()
    torch.manual_seed(seed)
    ids = torch.randint(
        0,
        params['vocab_size'],
        (params['num_tokens'],),
        dtype=IDS_DTYPES[params['ids_dtype']],
        device=device,
    )
    grad = torch.randn(params['num_tokens'], params['hidden'], dtype=torch.float32, device=device).to(
        DTYPES[params['dtype']]
    )
    return ids, grad


def vocab_end(params):
    return params['vocab_start'] + params['shard_rows']


def call_op(ids, grad, params):
    return cann_ops_tilelang.embedding_grad_reduce(
        grad,
        ids,
        params['shard_rows'],
        params['padding_idx'],
        params['vocab_start'],
        vocab_end(params),
    )


def reference(ids, grad, params):
    return embedding_grad_reduce_ref(
        grad,
        ids,
        params['shard_rows'],
        params['padding_idx'],
        params['vocab_start'],
        vocab_end(params),
    )


def generate_test_params(level):
    params = [
        make_params(),
        # Production TP=8 shard: 12.5% of ids hit the local table.
        make_params(num_tokens=1024, vocab_size=129280, vocab_start=0, shard_rows=16160, hidden=4096),
        # Full table with repeats (row partition).
        make_params(num_tokens=4096, vocab_size=8192, vocab_start=0, shard_rows=8192, hidden=512),
        make_params(num_tokens=447, hidden=64, ids_dtype='int64'),
        make_params(num_tokens=333, vocab_size=32, vocab_start=8, shard_rows=16, padding_idx=10),
    ]
    if level >= 1:
        params += [
            make_params(num_tokens=1),
            make_params(num_tokens=66, hidden=4080),
            make_params(num_tokens=257, hidden=4095, dtype='float32'),
            make_params(hidden=7168, dtype='float16'),
            make_params(hidden=2048, dtype='float32', ids_dtype='int64'),
        ]
        for sample in generate_samples(
            level,
            dtype=('bfloat16', 'float16', 'float32'),
            hidden=(64, 1024, 4096),
            num_tokens=(1, 8, 1024),
            ids_dtype=('int32', 'int64'),
        ):
            params.append(make_params(**sample))
    if level >= 2:
        for sample in generate_samples(
            level,
            dtype=('bfloat16', 'float32'),
            hidden=(256, 7168),
            num_tokens=(7, 449, 4096),
        ):
            params.append(make_params(**sample))
    return params


def generate_benchmark_params(level):
    params = [
        # Full table, production shape: the row-partitioned path.
        make_params(num_tokens=32768, vocab_size=129280, vocab_start=0, shard_rows=129280, hidden=7168),
        # TP=8 rank of a vocab-parallel job: 12.5% of the ids hit the local table.
        make_params(num_tokens=32768, vocab_size=129280, vocab_start=0, shard_rows=16160, hidden=7168),
    ]
    if level >= 1:
        params.append(make_params(num_tokens=8192, vocab_size=129280, vocab_start=0, shard_rows=16160, hidden=4096))
    return params


def sweep(level, full, reduced):
    """Full sweep on the level-2 run, a representative subset below it."""
    return full if level >= 2 else reduced


def core_boundaries():
    """Token counts near multiples of the core count, plus a few odd sizes."""
    try:
        n_aiv = get_num_vector_cores()
    except (RuntimeError, ValueError):  # no torch_npu or no device: keep collection working
        n_aiv = 56
    return sorted(
        {1, 2, 3, 7, 8, 9, 15, 16, 17, n_aiv - 2, n_aiv - 1, n_aiv, n_aiv + 1, 2 * n_aiv - 1, 2 * n_aiv + 1, 999}
    )


LEVEL = get_test_level()

# Both sides of the 512-thread VF boundary (H < 512 switches to 128 threads),
# the 512-element cast stride, and rows whose byte count is not 32 B aligned.
HIDDEN_SWEEP = sweep(
    LEVEL,
    (
        1,
        2,
        3,
        7,
        8,
        15,
        16,
        17,
        31,
        32,
        33,
        63,
        64,
        65,
        127,
        128,
        129,
        255,
        256,
        257,
        511,
        512,
        513,
        1023,
        1024,
        2047,
        2048,
        4095,
        4096,
        7168,
        8192,
    ),
    (1, 64, 511, 512, 513, 4095),
)
DTYPE_HIDDEN_SWEEP = sweep(
    LEVEL,
    [(dtype, hidden) for dtype in ('bfloat16', 'float16', 'float32') for hidden in (16, 128, 1024, 4096)],
    [('bfloat16', 128), ('float32', 1024)],
)
SHAPE_SWEEP = sweep(
    LEVEL,
    [(ids_dtype, shape) for ids_dtype in ('int32', 'int64') for shape in ((1,), (2, 3), (2, 2, 3))],
    [('int32', (2, 3))],
)
TOKEN_SWEEP = sweep(LEVEL, core_boundaries(), (1, 57, 999))
ID_PATTERNS = sweep(
    LEVEL,
    ('all_hit', 'all_miss', 'alternating', 'heavy_duplicates', 'out_of_range'),
    ('all_hit', 'heavy_duplicates'),
)


@pytest.mark.parametrize('params', generate_test_params(get_test_level()), ids=make_param_id)
def test_embedding_grad_reduce(params):
    ids, grad = make_inputs(params)
    expected = reference(ids, grad, params)

    out = call_op(ids, grad, params)

    assert out.shape == (params['shard_rows'], params['hidden'])
    assert out.dtype == DTYPES[params['dtype']]
    assert_rows(out, expected, params, tol=RTOL)


def test_embedding_grad_reduce_unique_ids_are_bit_exact():
    """No repeats: every row is one plain store, so the result is bit-exact."""
    params = make_params(num_tokens=64, vocab_size=48, vocab_start=0, shard_rows=48, hidden=256)
    ids = torch.arange(48, dtype=torch.int32, device=get_device())
    _, grad = make_inputs(params)

    out = call_op(ids, grad[:48], params)

    assert torch.equal(out, reference(ids, grad[:48], params))


def test_embedding_grad_reduce_boundary_and_padding():
    """Ids outside the shard and the padding row are dropped in the kernel."""
    params = make_params(num_tokens=12, vocab_size=32, vocab_start=8, shard_rows=16, hidden=256, padding_idx=10)
    ids = torch.tensor([0, 7, 8, 23, 24, 31, -1, -100, 32, 1000, 10, 8], dtype=torch.int32, device=get_device())
    _, grad = make_inputs(params, seed=1)

    out = call_op(ids, grad, params)

    assert_rows(out, reference(ids, grad, params), params, tol=RTOL)
    # Only rows 0 (id 8), 2 (id 10 -> padding, dropped) and 15 (id 23) are named.
    zeros = torch.zeros(params['hidden'], dtype=out.dtype, device=out.device)
    for row in (2, 3, 14):
        assert torch.equal(out[row], zeros)


def test_embedding_grad_reduce_wide_ids_do_not_wrap_into_the_shard():
    """A 64-bit id outside int32 must not land in the shard when the narrowing cast keeps its low bits."""
    params = make_params(num_tokens=8, vocab_size=32, vocab_start=8, shard_rows=16, hidden=64, ids_dtype='int64')
    _, grad = make_inputs(params, seed=8)
    wrap = 2**32
    ids = torch.tensor([wrap + 9, wrap + 12, wrap + 8, 10 - wrap, 9, 12, 8, 10], dtype=torch.int64, device=get_device())

    out = call_op(ids, grad, params)

    # Only the four in-range ids contribute, one hit each: every row is its grad row bit for bit.
    assert torch.equal(out, reference(ids, grad, params))


def test_embedding_grad_reduce_empty_input():
    params = make_params(num_tokens=0)
    _, grad = make_inputs(params)
    ids = torch.empty(2, 0, dtype=torch.int32, device=get_device())

    out = call_op(ids, grad, params)

    assert out.shape == (params['shard_rows'], params['hidden'])
    assert torch.equal(out, torch.zeros_like(out))


@pytest.mark.parametrize('tp', [2, 4, 8])
def test_embedding_grad_reduce_shard_sum(tp):
    """Each rank owns a row range; the shard gradients add up to the full table."""
    vocab, hidden, num_tokens = 1024, 64, 512
    shard_rows = vocab // tp
    device = get_device()
    torch.manual_seed(2)
    ids = torch.randint(0, vocab, (num_tokens,), dtype=torch.int32, device=device)
    grad = torch.randn(num_tokens, hidden, dtype=torch.float32, device=device).to(torch.bfloat16)

    total = torch.zeros(vocab, hidden, dtype=torch.float32, device=device)
    for rank in range(tp):
        start = rank * shard_rows
        stop = start + shard_rows
        total[start:stop] += cann_ops_tilelang.embedding_grad_reduce(grad, ids, shard_rows, vocab_start_index=start)

    expected = torch.zeros(vocab, hidden, dtype=torch.float32, device=device)
    expected.index_add_(0, ids.long(), grad.float())
    # The shards hold table-dtype rows; compare the summed table at that precision.
    assert_rows(total, expected, {'dtype': 'bfloat16', 'vocab_start': 0, 'shard_rows': vocab}, tol=RTOL)


def test_embedding_grad_reduce_input_forms():
    params = make_params(num_tokens=24, vocab_size=32, vocab_start=8, shard_rows=16, hidden=128)
    ids, grad = make_inputs(params, seed=3)

    ids_2d, grad_2d = ids.reshape(2, 12), grad.reshape(2, 12, params['hidden'])
    out = call_op(ids_2d, grad_2d, params)
    assert_rows(out, reference(ids_2d, grad_2d, params), params, tol=RTOL)


def test_embedding_grad_reduce_custom_ops():
    """The registered operator is callable directly and matches the reference."""
    params = make_params(num_tokens=64, vocab_size=64, vocab_start=8, shard_rows=48, hidden=256)
    ids, grad = make_inputs(params, seed=6)
    start, end = params['vocab_start'], vocab_end(params)
    expected = reference(ids, grad, params)

    out = torch.ops.cann_ops_tilelang.embedding_grad_reduce(
        grad, ids, params['shard_rows'], params['padding_idx'], start, end
    )
    assert_rows(out, expected, params, tol=RTOL)


def test_embedding_grad_reduce_opcheck():
    """Schema and fake implementation of the registered operator hold."""
    params = make_params(num_tokens=16, vocab_size=64, vocab_start=8, shard_rows=48, hidden=64)
    ids, grad = make_inputs(params, seed=7)
    start, end = params['vocab_start'], vocab_end(params)

    torch.library.opcheck(
        torch.ops.cann_ops_tilelang.embedding_grad_reduce,
        (grad, ids, params['shard_rows'], params['padding_idx'], start, end),
        test_utils=('test_schema', 'test_faketensor'),
    )


def test_embedding_grad_reduce_rejects_invalid_inputs():
    params = make_params(num_tokens=8, vocab_size=32, vocab_start=8, shard_rows=16, hidden=64)
    ids, grad = make_inputs(params, seed=5)

    # Non-tensor arguments are rejected by the dispatcher before the impl runs.
    with pytest.raises((TypeError, RuntimeError)):
        cann_ops_tilelang.embedding_grad_reduce(grad.tolist(), ids, 16)
    with pytest.raises((TypeError, RuntimeError)):
        cann_ops_tilelang.embedding_grad_reduce(grad, ids.tolist(), 16)
    with pytest.raises(ValueError):
        cann_ops_tilelang.embedding_grad_reduce(grad, ids.cpu(), 16)
    with pytest.raises(ValueError):
        cann_ops_tilelang.embedding_grad_reduce(grad.cpu(), ids, 16)
    with pytest.raises(TypeError):
        cann_ops_tilelang.embedding_grad_reduce(grad, ids.to(torch.float32), 16)
    with pytest.raises(TypeError):
        cann_ops_tilelang.embedding_grad_reduce(grad.to(torch.int32), ids, 16)
    with pytest.raises(ValueError):
        cann_ops_tilelang.embedding_grad_reduce(grad[:, ::2], ids, 16)
    with pytest.raises(ValueError):
        cann_ops_tilelang.embedding_grad_reduce(grad, ids.reshape(2, 4).t(), 16)
    with pytest.raises(ValueError):
        cann_ops_tilelang.embedding_grad_reduce(grad, ids[:4], 16)
    with pytest.raises(ValueError):
        cann_ops_tilelang.embedding_grad_reduce(grad, ids, 16, vocab_start_index=0, vocab_end_index=8)


def test_embedding_grad_reduce_token_count_limit():
    """Exercise the public schema without allocating multi-GiB inputs."""
    with FakeTensorMode():
        n = 2**31
        ids = torch.empty(n, device='npu', dtype=torch.int32)
        grad = torch.empty((n, 1), device='npu', dtype=torch.float16)
        assert cann_ops_tilelang.embedding_grad_reduce(grad[:-1], ids[:-1], 1).shape == (1, 1)
        with pytest.raises(ValueError, match='token count'):
            cann_ops_tilelang.embedding_grad_reduce(grad, ids, 1)


def test_embedding_grad_reduce_on_non_current_device():
    if torch.npu.device_count() < 2:
        pytest.skip('requires two NPUs')
    current = torch.npu.current_device()
    other = torch.device('npu', (current + 1) % torch.npu.device_count())
    with torch.npu.device(other):
        grad = torch.ones((4, 64), dtype=torch.float16, device=other)
        ids = torch.tensor([0, 1, 1, -1], dtype=torch.int32, device=other)
        expected = embedding_grad_reduce_ref(grad, ids, 3)
        torch.testing.assert_close(cann_ops_tilelang.embedding_grad_reduce(grad, ids, 3), expected)
    actual = cann_ops_tilelang.embedding_grad_reduce(grad, ids, 3)
    assert torch.npu.current_device() == current
    torch.testing.assert_close(actual, expected)


def test_embedding_grad_reduce_rejects_non_nd_grad_output():
    """A FRACTAL_NZ grad_output reports contiguous, yet its rows are not row-major: it must be rejected."""
    params = make_params(num_tokens=8, vocab_size=32, vocab_start=8, shard_rows=16, hidden=64)
    ids, grad = make_inputs(params, seed=5)
    nz = torch_npu.npu_format_cast(grad, 29)
    assert torch_npu.get_npu_format(nz) == torch_npu.Format.FRACTAL_NZ and nz.is_contiguous()
    with pytest.raises(ValueError, match='ND format'):
        call_op(ids, nz, params)


def test_embedding_grad_reduce_resolves_rows_from_vocab_end():
    """num_weights may be omitted when vocab_end_index is given; neither one is an error."""
    params = make_params(num_tokens=32, vocab_size=64, vocab_start=8, shard_rows=48, hidden=64)
    ids, grad = make_inputs(params, seed=9)
    out = cann_ops_tilelang.embedding_grad_reduce(grad, ids, None, -1, params['vocab_start'], vocab_end(params))
    assert_rows(out, reference(ids, grad, params), params, tol=RTOL)

    with pytest.raises(ValueError, match='pass num_weights'):
        cann_ops_tilelang.embedding_grad_reduce(grad, ids)


@pytest.mark.parametrize(
    'kwargs, match',
    [
        ({'num_weights': 16, 'vocab_start_index': -1}, 'non-negative'),
        ({'num_weights': 16, 'vocab_start_index': 2**31}, 'fit in int32'),
        ({'num_weights': 16, 'vocab_start_index': 8, 'vocab_end_index': 8}, 'greater than'),
        ({'num_weights': 2**31, 'vocab_end_index': 2**31}, 'fit in int32'),
        ({'num_weights': 16, 'padding_idx': -2}, 'must be -1'),
        ({'num_weights': 16, 'padding_idx': 2**31}, 'must be -1'),
    ],
)
def test_embedding_grad_reduce_rejects_out_of_range_scalars(kwargs, match):
    """Every scalar bound in the host contract has a case, including the int32 edges."""
    params = make_params(num_tokens=8, vocab_size=32, vocab_start=8, shard_rows=16, hidden=64)
    ids, grad = make_inputs(params, seed=5)
    with pytest.raises(ValueError, match=match):
        cann_ops_tilelang.embedding_grad_reduce(grad, ids, **kwargs)


def test_embedding_grad_reduce_rejects_rank_and_hidden_metadata():
    """A 0-D grad and an empty hidden dimension are rejected before any kernel planning."""
    params = make_params(num_tokens=1)
    ids, _ = make_inputs(params, seed=5)
    device = ids.device
    with pytest.raises(ValueError, match='at least one dimension'):
        cann_ops_tilelang.embedding_grad_reduce(torch.ones((), dtype=torch.bfloat16, device=device), ids, 16)
    with pytest.raises(ValueError, match='non-empty hidden'):
        cann_ops_tilelang.embedding_grad_reduce(torch.empty(1, 0, dtype=torch.bfloat16, device=device), ids, 16)


def test_embedding_grad_reduce_bool_scalars_are_coerced_by_the_schema():
    """The torch schema types these arguments as int, so bools arrive as 0/1: ``num_weights=True`` is one row
    and ``padding_idx=True`` is row 1; the implementation's bool guards never see them.
    """
    params = make_params(num_tokens=8, vocab_size=32, vocab_start=8, shard_rows=16, hidden=64)
    _, grad = make_inputs(params, seed=5)
    device = grad.device

    ids = torch.zeros(8, dtype=torch.int32, device=device)
    out = cann_ops_tilelang.embedding_grad_reduce(grad, ids, True)
    assert out.shape == (1, params['hidden'])

    padded = torch.ones(8, dtype=torch.int32, device=device)
    out = cann_ops_tilelang.embedding_grad_reduce(grad, padded, 16, True)
    assert out.shape == (16, params['hidden'])
    assert torch.count_nonzero(out) == 0


# Generalization sweeps ported from the tilelang development branch (hidden, tokens, dtype x shape,
# vocabulary size, id patterns, shard matrix); lower levels keep a representative subset.


@pytest.mark.parametrize('hidden', HIDDEN_SWEEP)
def test_embedding_grad_reduce_hidden_sweep(hidden):
    """Every hidden size, not just the production ones."""
    params = make_params(num_tokens=100, vocab_size=64, vocab_start=0, shard_rows=64, hidden=hidden)
    ids, grad = make_inputs(params, seed=40)
    out = call_op(ids, grad, params)
    assert out.shape == (64, hidden) and out.dtype == grad.dtype
    assert_rows(out, reference(ids, grad, params), params, tol=1e-6)


@pytest.mark.parametrize('num_tokens', TOKEN_SWEEP)
def test_embedding_grad_reduce_token_sweep(num_tokens):
    """Token counts around this device's slice boundary and far beyond it."""
    params = make_params(num_tokens=num_tokens, vocab_size=1024, vocab_start=0, shard_rows=1024, hidden=64)
    ids, grad = make_inputs(params, seed=42)
    assert_rows(call_op(ids, grad, params), reference(ids, grad, params), params, tol=1e-6)


@pytest.mark.parametrize('dtype,hidden', DTYPE_HIDDEN_SWEEP)
def test_embedding_grad_reduce_dtype_hidden_sweep(dtype, hidden):
    """Every input dtype across narrow, wide and production rows."""
    params = make_params(num_tokens=200, vocab_size=32, vocab_start=0, shard_rows=32, hidden=hidden, dtype=dtype)
    ids, grad = make_inputs(params, seed=44)
    out = call_op(ids, grad, params)
    assert out.dtype == grad.dtype
    assert_rows(out, reference(ids, grad, params), params, tol=1e-5)


@pytest.mark.parametrize('ids_dtype,shape', SHAPE_SWEEP)
def test_embedding_grad_reduce_id_and_grad_shapes(ids_dtype, shape):
    """Leading id/grad dims are flattened; int64 ids are converted."""
    params = make_params(
        num_tokens=torch.Size(shape).numel(),
        vocab_size=16,
        vocab_start=0,
        shard_rows=16,
        hidden=64,
        ids_dtype=ids_dtype,
    )
    ids, grad = make_inputs(params, seed=46)
    ids = ids.reshape(shape)
    grad = grad.reshape(*shape, params['hidden'])
    out = call_op(ids, grad, params)
    assert out.shape == (16, params['hidden'])
    assert_rows(out, reference(ids, grad, params), params, tol=1e-6)


def test_embedding_grad_reduce_scalar_id_and_row_grad():
    """A 0-D id with a 1-D grad row is flattened like any other input form."""
    params = make_params(num_tokens=1, vocab_size=16, vocab_start=0, shard_rows=16, hidden=64)
    _, grad = make_inputs(params, seed=48)
    ids = torch.tensor(3, dtype=torch.int32, device=get_device())
    row = grad[0]
    assert_rows(call_op(ids, row, params), reference(ids, row, params), params, tol=1e-6)


def test_embedding_grad_reduce_single_row_and_missed_shard():
    """A one-row shard, and a shard that misses every id (zero fill, no write)."""
    full = make_params(num_tokens=512, vocab_size=64, vocab_start=0, shard_rows=64, hidden=64)
    ids, grad = make_inputs(full, seed=55)
    one_row = make_params(num_tokens=512, vocab_size=64, vocab_start=63, shard_rows=1, hidden=64)
    out = call_op(ids, grad, one_row)
    assert out.shape == (1, 64)
    assert_rows(out, reference(ids, grad, full)[63:], one_row, tol=1e-5)

    missed = make_params(num_tokens=512, vocab_size=8, vocab_start=32, shard_rows=32, hidden=64)
    miss_ids, miss_grad = make_inputs(missed, seed=56)
    assert torch.count_nonzero(call_op(miss_ids, miss_grad, missed)) == 0


@pytest.mark.parametrize('pattern', ID_PATTERNS)
def test_embedding_grad_reduce_id_patterns(pattern):
    """Hit distribution: dense, empty, mixed, highly duplicated, out of range."""
    vocab, hidden, num_tokens, start, end = 64, 64, 256, 16, 48
    device = get_device()
    torch.manual_seed(57)
    if pattern == 'all_hit':
        ids = torch.arange(num_tokens, dtype=torch.int32, device=device) % (end - start) + start
    elif pattern == 'all_miss':
        ids = torch.randint(0, start, (num_tokens,), dtype=torch.int32, device=device)
    elif pattern == 'alternating':
        base = torch.arange(num_tokens, dtype=torch.int32, device=device)
        ids = torch.where(base % 2 == 0, base % (end - start) + start, base % start)
    elif pattern == 'heavy_duplicates':
        ids = torch.randint(start, start + 3, (num_tokens,), dtype=torch.int32, device=device)
    else:
        noise = torch.tensor([-1, -7, vocab, vocab + 5, start - 1, end], dtype=torch.int32, device=device)
        rest = torch.randint(0, vocab, (num_tokens - noise.numel(),), dtype=torch.int32, device=device)
        ids = torch.cat([noise, rest])
    params = make_params(
        num_tokens=ids.numel(), vocab_size=vocab, vocab_start=start, shard_rows=end - start, hidden=hidden
    )
    _, grad = make_inputs(params, seed=58)
    out = call_op(ids, grad, params)
    if pattern == 'all_miss':
        assert torch.count_nonzero(out) == 0
    # ~85 contributions per row: the fp32 sum order alone accounts for ~1e-5.
    tol = 1e-4 if pattern == 'heavy_duplicates' else 1e-6
    assert_rows(out, reference(ids, grad, params), params, tol=tol)


@pytest.mark.parametrize('vocab', sweep(LEVEL, (1, 2, 3, 17, 257, 4096), (1, 4096)))
def test_embedding_grad_reduce_vocab_sweep(vocab):
    """Vocabulary sizes from a single row (worst-case contention) to mid-size."""
    params = make_params(num_tokens=128, vocab_size=vocab, vocab_start=0, shard_rows=vocab, hidden=64)
    ids, grad = make_inputs(params, seed=59)
    out = call_op(ids, grad, params)
    assert out.shape == (vocab, 64)
    tol = 1e-4 if vocab <= 3 else 1e-5
    assert_rows(out, reference(ids, grad, params), params, tol=tol)


@pytest.mark.parametrize('padding_idx', [-1, 0])
def test_embedding_grad_reduce_shard_padding(padding_idx):
    """TP=4 sharding composed with padding_idx."""
    vocab, shard, hidden, num_tokens, tp = 64, 16, 128, 512, 4
    device = get_device()
    torch.manual_seed(60)
    ids = torch.randint(0, vocab, (num_tokens,), dtype=torch.int32, device=device)
    if padding_idx >= 0:
        ids[:64] = padding_idx
    grad = torch.randn(num_tokens, hidden, dtype=torch.float32, device=device).to(torch.bfloat16)
    parts = []
    for rank in range(tp):
        params = make_params(
            num_tokens=num_tokens,
            vocab_size=vocab,
            vocab_start=rank * shard,
            shard_rows=shard,
            hidden=hidden,
            padding_idx=padding_idx,
        )
        parts.append(call_op(ids, grad, params))
    got = torch.cat(parts, dim=0)
    full = make_params(
        num_tokens=num_tokens,
        vocab_size=vocab,
        vocab_start=0,
        shard_rows=vocab,
        hidden=hidden,
        padding_idx=padding_idx,
    )
    if padding_idx >= 0:
        assert torch.count_nonzero(got[padding_idx]) == 0
    assert_rows(got, reference(ids, grad, full), full, tol=1e-5)


@pytest.mark.parametrize('hidden', sweep(LEVEL, (7168, 8192), (7168,)))
def test_embedding_grad_reduce_fp32_large_hidden(hidden):
    """fp32 input at production width: the row pipeline degrades its depth, not fails."""
    params = make_params(num_tokens=32, vocab_size=16, vocab_start=0, shard_rows=16, hidden=hidden, dtype='float32')
    ids, grad = make_inputs(params, seed=62)
    assert_rows(call_op(ids, grad, params), reference(ids, grad, params), params, tol=1e-6)


def test_embedding_grad_reduce_aten_autograd_equivalence():
    """The operator matches the gradient produced by the forward gather."""
    vocab, hidden, num_tokens = 64, 32, 128
    device = get_device()
    weight = torch.randn(vocab, hidden, dtype=torch.float32, device=device, requires_grad=True)
    params = make_params(
        num_tokens=num_tokens,
        vocab_size=vocab,
        vocab_start=0,
        shard_rows=vocab,
        hidden=hidden,
        dtype='float32',
    )
    ids, grad = make_inputs(params, seed=30)
    torch.nn.functional.embedding(ids.long(), weight).backward(grad)
    assert_rows(call_op(ids, grad, params), weight.grad, params, tol=1e-5)


# Kernel routes: native row pairs, repeats across drain slices, id chunk tails, narrow grids, the list-tail
# backlog and the UB plan every compiled kernel must fit.


def test_embedding_grad_reduce_kernel_cache_reuse():
    aiv_count = get_num_vector_cores()
    first = get_embedding_grad_reduce_kernel(128, 256, 'bfloat16', 'int32', aiv_count)
    second = get_embedding_grad_reduce_kernel(128, 256, 'bfloat16', 'int32', aiv_count)
    assert first is second


def test_embedding_grad_reduce_zero_token_kernel_zeroes_the_table():
    """A direct kernel launch with no ids still zeroes every owned row; the public path short-circuits earlier."""
    rows, hidden = 40, 64
    device = get_device()
    ids = torch.empty(0, dtype=torch.int32, device=device)
    grad = torch.empty(0, hidden, dtype=torch.bfloat16, device=device)
    out = torch.full((rows, hidden), 7.0, dtype=torch.bfloat16, device=device)
    workspace = torch.empty(rows, hidden, dtype=torch.float32, device=device)
    kernel = get_embedding_grad_reduce_kernel(rows, hidden, 'bfloat16', 'int32', get_num_vector_cores())
    kernel(ids, grad, workspace, out, 0, rows, -1)
    assert torch.count_nonzero(out) == 0


def _check_plan_fits_ub(hidden, element_size, num_rows, n_aiv):
    """One (hidden, element size, row count) plan must stay inside the UB envelope."""
    in_dtype = 'float32' if element_size == 4 else 'bfloat16'
    for id_dtype in ('int32', 'int64'):
        try:
            plan = _plan(num_rows, hidden, in_dtype, id_dtype, n_aiv)
        except ValueError:
            # Only a shape whose minimal plan (smallest id chunk, two source versions, one accumulator
            # version) overflows may be rejected.
            minimal = _scratch_bytes(-(-num_rows // n_aiv), id_dtype, _ID_CHUNK[id_dtype][-1])
            assert minimal + _row_stack_bytes(hidden, in_dtype, 2, 1) > _UB_PLAN_BYTES
            continue
        assert plan.ub_bytes <= _UB_PLAN_BYTES, (hidden, element_size, num_rows, id_dtype, plan.ub_bytes)
        assert plan.src_versions >= 2 and plan.acc_versions in (1, 2)
        assert _LANES <= plan.id_chunk <= 2048


def test_embedding_grad_reduce_plan_fits_ub():
    """Every compiled plan stays inside the UB envelope, for many row widths."""
    n_aiv = get_num_vector_cores()
    for hidden in (64, 256, 1024, 2048, 4096, 7168, 8192):
        for element_size in (2, 4):
            for num_rows in (64, 2309, 129280):
                _check_plan_fits_ub(hidden, element_size, num_rows, n_aiv)
    assert _DRAIN_CAP >= _LANES
    # A row wider than the envelope is rejected at plan time, not silently planned.
    with pytest.raises(ValueError):
        _plan(64, 16384, 'float32', 'int32', n_aiv)


def test_embedding_grad_reduce_plan_accounts_for_ub_alignment():
    """UB buffers are charged at their 32 B alignment: the minimal bf16 plan takes 12 B per element, so hidden=15590
    fits in raw bytes (221128 B) but its five row buffers round up to 221216 B and are rejected at plan time.
    """
    scratch = _scratch_bytes(1, 'int32', 512)
    assert scratch + 12 * 15590 <= _UB_PLAN_BYTES
    with pytest.raises(ValueError, match='do not fit'):
        _plan(1, 15590, 'bfloat16', 'int32', 1)

    # The widest hidden whose aligned rows still fit is accepted.
    plan = _plan(1, 15584, 'bfloat16', 'int32', 1)
    assert (plan.id_chunk, plan.src_versions, plan.acc_versions) == (512, 2, 1)
    assert plan.ub_bytes == 221184 - 128


def test_embedding_grad_reduce_aiv_count_is_queried():
    """The block count comes from the driver, not from a model constant."""
    properties = torch.npu.get_device_properties(torch.npu.current_device())
    assert get_num_vector_cores() == int(properties.vector_core_num)
    assert int(properties.vector_core_num) > 0


@pytest.mark.parametrize('n_aiv', [1, 4, 8])
def test_embedding_grad_reduce_narrow_grid(n_aiv):
    """Few blocks mean a wide row range, so a drain holds more hits than one ``_DRAIN_CAP`` list and the backlog of
    mostly distinct rows has to be sliced.
    """
    vocab, hidden, num_tokens = 4096, 256, 8192
    device = get_device()
    torch.manual_seed(6)
    ids = torch.randint(0, vocab, (num_tokens,), dtype=torch.int32, device=device)
    grad = torch.randn(num_tokens, hidden, dtype=torch.float32, device=device).to(torch.bfloat16)
    out = torch.empty(vocab, hidden, dtype=grad.dtype, device=device)
    workspace = torch.empty(vocab, hidden, dtype=torch.float32, device=device)

    kernel = get_embedding_grad_reduce_kernel(vocab, hidden, 'bfloat16', 'int32', n_aiv)
    kernel(ids, grad, workspace, out, 0, vocab, -1)

    expected = embedding_grad_reduce_ref(grad, ids, vocab)
    assert_rows(out, expected, make_params(vocab_start=0, shard_rows=vocab), tol=RTOL)


@pytest.mark.parametrize('n_aiv', [1, 4])
def test_embedding_grad_reduce_drain_backlog(n_aiv):
    """A drain can hold more hits than ``_DRAIN_CAP`` and is processed in slices: a wide row range fills one drain
    from one id chunk with mostly distinct rows, which would overflow the plain list alone.
    """
    vocab, hidden, num_tokens = 4096, 256, 8192
    params = make_params(
        num_tokens=num_tokens,
        vocab_size=vocab,
        vocab_start=0,
        shard_rows=vocab,
        hidden=hidden,
    )
    ids, grad = make_inputs(params, seed=69)
    out = torch.empty(vocab, hidden, dtype=grad.dtype, device=get_device())
    workspace = torch.empty(vocab, hidden, dtype=torch.float32, device=get_device())
    kernel = get_embedding_grad_reduce_kernel(vocab, hidden, 'bfloat16', 'int32', n_aiv)
    kernel(ids.reshape(-1), grad, workspace, out, 0, vocab, -1)
    assert_rows(out, reference(ids, grad, params), params, tol=1e-5)


def test_embedding_grad_reduce_backlog_reaches_the_list_tail():
    """Two id chunks pile up before one drain, so the live hit list runs into its tail where ``list_cap - _DRAIN_CAP``
    would call "free": the drain must not park on it and the compact cast list gives up for the full-row scan.
    """
    chunk = _ID_CHUNK['int32'][0]
    rows, hidden = 4096, 128
    device = get_device()
    params = make_params(num_tokens=2 * chunk, vocab_size=rows, vocab_start=0, shard_rows=rows, hidden=hidden)
    pairs = chunk // 4 - 2  # 510 rows hit twice: 1020 hits open chunk 0
    singles, triples = 1020, 4  # chunk 1 pushes the live list 4 past one id chunk
    misses = torch.arange(rows, rows + chunk, device=device)  # outside the shard: dropped
    first_fill = chunk - 2 * pairs  # chunk 0 ends below _DRAIN_CAP: no drain
    last_fill = chunk - singles - 3 * triples
    ids = torch.cat(
        [
            torch.arange(pairs, device=device).repeat_interleave(2),
            misses[:first_fill],
            torch.arange(1000, 1000 + singles, device=device),
            torch.arange(3000, 3000 + triples, device=device).repeat_interleave(3),
            misses[:last_fill],
        ]
    ).to(torch.int32)
    assert ids.numel() == params['num_tokens']  # two full id chunks
    grad = torch.randn(ids.numel(), hidden, dtype=torch.float32, device=device).to(torch.bfloat16)
    out = torch.empty(rows, hidden, dtype=grad.dtype, device=device)
    workspace = torch.empty(rows, hidden, dtype=torch.float32, device=device)

    # One core: the whole table is one partition, so chunk and drain line up
    kernel = get_embedding_grad_reduce_kernel(rows, hidden, 'bfloat16', 'int32', 1)
    kernel(ids, grad, workspace, out, 0, rows, -1)

    expected = reference(ids, grad, params)
    assert torch.equal(out[:pairs], expected[:pairs])
    assert_rows(out, expected, params, tol=RTOL)


@pytest.mark.parametrize('dtype', ['bfloat16', 'float16'])
@pytest.mark.parametrize('hidden', [256, 300])
def test_embedding_grad_reduce_pairs_are_bit_exact(dtype, hidden):
    """A row hit exactly twice in one slice takes the vector unit's native 16-bit add, which with two operands is
    bit-identical to the fp32 round trip; ``hidden % 128`` leaves the vector tail to the SIMT add.
    """
    params = make_params(vocab_size=64, vocab_start=8, shard_rows=48, hidden=hidden, dtype=dtype)
    device = get_device()
    # Local rows 0..35 are pairs, 36..39 take three hits, 40..47 one
    counts = torch.tensor([2] * 36 + [3] * 4 + [1] * 8, dtype=torch.int64, device=device)
    ids = (torch.repeat_interleave(torch.arange(48, device=device), counts) + params['vocab_start']).to(torch.int32)
    params['num_tokens'] = ids.numel()
    _, grad = make_inputs(params)

    out = call_op(ids, grad, params)

    expected = reference(ids, grad, params)
    pairs = counts == 2
    assert torch.equal(out[pairs], expected[pairs])
    assert_rows(out, expected, params, tol=RTOL)


_CHUNK = _ID_CHUNK['int32'][0]
_CHUNK64 = _ID_CHUNK['int64'][0]


@pytest.mark.parametrize('n', sweep(LEVEL, (2 * _CHUNK + 1, 2**31 - 1), (2 * _CHUNK + 1,)))
def test_embedding_grad_reduce_last_token_only(n):
    """Both passes must visit the last block. The level-2 case uses about 12 GiB without a full reference."""
    device = get_device()
    ids = torch.full((n,), -1, device=device, dtype=torch.int32)
    ids[-1] = 0
    grad = torch.ones((n, 1), device=device, dtype=torch.float16)
    out = cann_ops_tilelang.embedding_grad_reduce(grad, ids, 1)
    assert out.shape == (1, 1)
    assert out.item() == 1.0


@pytest.mark.parametrize('num_tokens', [_CHUNK64 - 1, _CHUNK64, _CHUNK64 + 1])
def test_embedding_grad_reduce_int64_chunk_tails(num_tokens):
    """The int64 cast route uses a narrower id chunk; its single-chunk and tail cases must stay exact."""
    params = make_params(
        num_tokens=num_tokens, vocab_size=1024, vocab_start=0, shard_rows=1024, hidden=64, ids_dtype='int64'
    )
    ids, grad = make_inputs(params, seed=18)
    assert_rows(call_op(ids, grad, params), reference(ids, grad, params), params, tol=1e-6)


@pytest.mark.parametrize(
    'num_tokens',
    sweep(LEVEL, (1, 7, 8, 9, 55, 56, 57, 1000, _CHUNK, _CHUNK + 1), (1, 57, 1000, _CHUNK, _CHUNK + 1)),
)
def test_embedding_grad_reduce_chunk_tails(num_tokens):
    """One partial chunk, exactly one chunk, and one full chunk plus a tail: a clamped tail that re-added the last
    token would show up as an O(1) row error, far above the duplicate tolerance.
    """
    params = make_params(num_tokens=num_tokens, vocab_size=1024, vocab_start=0, shard_rows=1024, hidden=64)
    ids, grad = make_inputs(params, seed=18)
    assert_rows(call_op(ids, grad, params), reference(ids, grad, params), params, tol=1e-6)


@pytest.mark.parametrize('ids_dtype', ['int32', 'int64'])
def test_embedding_grad_reduce_shard_ends_at_int32_max(ids_dtype):
    """A shard ending at INT32_MAX: each core's upper bound is rounded up to a whole row range, and the last core's
    must not wrap past int32 (which would drop its hits and zero its rows).
    """
    rows, hidden = 1000, 64
    start = 2**31 - 1 - rows
    params = make_params(vocab_size=rows, vocab_start=start, shard_rows=rows, hidden=hidden, ids_dtype=ids_dtype)
    device = get_device()
    torch.manual_seed(71)
    ids = (torch.randperm(rows, device=device) + start).to(torch.int32 if ids_dtype == 'int32' else torch.int64)
    params['num_tokens'] = ids.numel()
    grad = torch.randn(ids.numel(), hidden, dtype=torch.float32, device=device).to(torch.bfloat16)

    out = call_op(ids, grad, params)

    assert torch.equal(out, reference(ids, grad, params))


def test_embedding_grad_reduce_fold_across_drains():
    """More hits per core than a drain holds, so repeats cross drain boundaries."""
    vocab, hidden = 131072, 64
    drains = 3 if LEVEL >= 2 else 2
    num_tokens = drains * get_num_vector_cores() * 1024
    params = make_params(num_tokens=num_tokens, vocab_size=vocab, vocab_start=0, shard_rows=vocab, hidden=hidden)
    ids, grad = make_inputs(params, seed=64)
    assert_rows(call_op(ids, grad, params), reference(ids, grad, params), params, tol=1e-5)


# Torch graph integration: graph replay over refreshed inputs, the empty case, fake-tensor metadata, schema
# rejection and recompiles after resets.

_TOL = {
    torch.bfloat16: 1.6e-2,
    torch.float16: 1e-2,
    torch.float32: 1e-5,
}


def _params(**overrides):
    params = {
        'n': 64,
        'vocab': 64,
        'start': 8,
        'rows': 48,
        'hidden': 256,
        'dtype': torch.bfloat16,
        'ids_dtype': torch.int32,
        'padding': -1,
    }
    params.update(overrides)
    return params


def _inputs(params, seed):
    device = torch.device('npu', torch.npu.current_device())
    torch.manual_seed(seed)
    ids = torch.randint(0, params['vocab'], (params['n'],), dtype=params['ids_dtype'], device=device)
    grad = torch.randn(params['n'], params['hidden'], dtype=torch.float32, device=device).to(params['dtype'])
    return grad, ids


def _call(fn, grad, ids, params):
    return fn(grad, ids, params['rows'], params['padding'], params['start'], params['start'] + params['rows'])


def _expected(grad, ids, params):
    return embedding_grad_reduce_ref(
        grad, ids, params['rows'], params['padding'], params['start'], params['start'] + params['rows']
    )


def _check(out, grad, ids, params):
    expected = _expected(grad, ids, params)
    assert out.shape == (params['rows'], params['hidden'])
    assert out.dtype == params['dtype']
    assert out.device == grad.device
    assert out.untyped_storage() is not grad.untyped_storage()
    assert out.untyped_storage() is not ids.untyped_storage()
    tol = _TOL[params['dtype']]
    torch.testing.assert_close(out.float().cpu(), expected.float().cpu(), rtol=tol, atol=tol)


def _compile(backend='npugraph_ex'):
    return torch.compile(cann_ops_tilelang.embedding_grad_reduce, backend=backend, fullgraph=True, dynamic=False)


def _block_extent(script):
    """Number of blocks the lowered kernel launches (its ``T.Kernel`` binding)."""
    match = re.search(r'T\.thread_binding\((\d+), thread="blockIdx\.x"\)', script)
    assert match, 'no block binding in the kernel source'
    return int(match.group(1))


@pytest.fixture
def isolated_graph_rng():
    """Snapshot the NPU generator so graph replays keep deterministic inputs."""
    device = torch.npu.current_device()
    if not torch.npu.default_generators:
        # Cold process: the generator tuple is filled by the first device query.
        torch.npu.set_device(device if device >= 0 else 0)
        device = torch.npu.current_device()
    if not torch.npu.default_generators:
        yield
        return
    generator = torch.npu.default_generators[device]
    original = generator.graphsafe_get_state()
    generator.graphsafe_set_state(generator.clone_state())
    try:
        yield
    finally:
        generator.graphsafe_set_state(original)


@pytest.fixture
def reset_compile_cache():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
@torch.inference_mode()
@pytest.mark.parametrize('dtype', (torch.bfloat16, torch.float32))
def test_embedding_grad_reduce_compile_replay(dtype):
    params = _params(dtype=dtype)
    grad, ids = _inputs(params, seed=21)
    _check(_call(cann_ops_tilelang.embedding_grad_reduce, grad, ids, params), grad, ids, params)

    compiled = _compile()
    original_grad, original_ids = grad, ids
    for step in range(3):
        if step == 1:
            # Refresh the values while keeping the captured storage.
            ids.copy_(torch.randint(0, params['vocab'], ids.shape, dtype=ids.dtype, device=ids.device))
            grad.add_(0.5)
            assert grad is original_grad
            assert ids is original_ids
        elif step == 2:
            grad, ids = _inputs(params, seed=22)
            assert grad is not original_grad
            assert ids is not original_ids
            assert grad.untyped_storage() is not original_grad.untyped_storage()
            assert ids.untyped_storage() is not original_ids.untyped_storage()
        assert ids.shape == (params['n'],)
        assert ids.stride() == (1,)
        out = _call(compiled, grad, ids, params)
        _check(out, grad, ids, params)
        # npugraph_ex may reuse the output storage on the next call.
        del out


@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
@pytest.mark.parametrize('dtype', (torch.bfloat16, torch.float32))
def test_embedding_grad_reduce_compile_empty_input(dtype):
    params = _params(n=0, dtype=dtype)
    grad, ids = _inputs(params, seed=23)
    eager = _call(cann_ops_tilelang.embedding_grad_reduce, grad, ids, params)
    assert torch.count_nonzero(eager) == 0

    # The empty input returns the zero table straight from the host path, so it captures like any other graph.
    compiled = _compile()
    out = _call(compiled, grad, ids, params)
    assert out.shape == (params['rows'], params['hidden'])
    assert torch.count_nonzero(out) == 0


def test_embedding_grad_reduce_empty_input_skips_the_kernel(monkeypatch):
    """Zero ids need no workspace, no device query and no kernel; the zero table comes straight from the host path."""
    host = import_module('cann_ops_tilelang.tensor.embedding_grad_reduce')

    def fail(*args, **kwargs):
        raise AssertionError('an empty input must not compile or launch a kernel')

    monkeypatch.setattr(host, 'get_embedding_grad_reduce_kernel', fail)
    monkeypatch.setattr(host, 'get_num_vector_cores', fail)
    params = _params(n=0)
    grad, ids = _inputs(params, seed=27)

    out = _call(cann_ops_tilelang.embedding_grad_reduce, grad, ids, params)

    assert out.shape == (params['rows'], params['hidden'])
    assert torch.count_nonzero(out) == 0


@pytest.mark.parametrize('n', (0, 32))
def test_embedding_grad_reduce_custom_op_fake_metadata(monkeypatch, n):
    host = import_module('cann_ops_tilelang.tensor.embedding_grad_reduce')

    def fail(*args, **kwargs):
        raise AssertionError('fake execution must not enter the implementation, the compiler or a device query')

    monkeypatch.setattr(host, '_embedding_grad_reduce_impl', fail)
    monkeypatch.setattr(host, 'get_embedding_grad_reduce_kernel', fail)
    monkeypatch.setattr(host, 'get_num_vector_cores', fail)
    with FakeTensorMode():
        grad = torch.empty((n, 256), device='npu', dtype=torch.bfloat16)
        ids = torch.empty((n,), device='npu', dtype=torch.int32)
        out = cann_ops_tilelang.embedding_grad_reduce(grad, ids, 48, -1, 8, 56)
        second = torch.ops.cann_ops_tilelang.embedding_grad_reduce.default(grad, ids, 48, -1, 8, 56)
        assert out.shape == (48, 256)
        assert out.dtype == torch.bfloat16
        assert out.device == grad.device
        assert out.untyped_storage() is not grad.untyped_storage()
        assert out.untyped_storage() is not ids.untyped_storage()
        assert out is not second
        with pytest.raises(ValueError, match='must be positive'):
            cann_ops_tilelang.embedding_grad_reduce(grad, ids, 0, -1, 8, 56)


@pytest.mark.usefixtures('reset_compile_cache')
def test_embedding_grad_reduce_compile_rejects_invalid_num_weights():
    params = _params()
    grad, ids = _inputs(params, seed=24)

    # The torch schema coerces a Python bool to int, so the bool guard lives in
    # the implementation; the schema-visible rejection is a non-positive count.
    with pytest.raises(ValueError, match='must be positive'):
        cann_ops_tilelang.embedding_grad_reduce(grad, ids, 0)

    compiled = _compile(backend='eager')
    with pytest.raises((ValueError, RuntimeError)):
        compiled(grad, ids, 0)


@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
@torch.inference_mode()
def test_embedding_grad_reduce_compile_after_reset():
    params = _params()
    grad, ids = _inputs(params, seed=25)
    compiled = _compile()
    _check(_call(compiled, grad, ids, params), grad, ids, params)

    torch.npu.synchronize()
    del compiled
    torch.compiler.reset()
    compiled = _compile()
    _check(_call(compiled, grad, ids, params), grad, ids, params)


@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
@torch.inference_mode()
def test_embedding_grad_reduce_compile_recaptures_core_config(monkeypatch):
    """The kernel block count follows the core-count override, also under torch.compile: the factory sees the
    overridden count, and an invalid ``OPS_TILELANG_NUM_VECTOR_CORES`` is rejected by the public query.
    """
    host = import_module('cann_ops_tilelang.tensor.embedding_grad_reduce')
    factory = host.get_embedding_grad_reduce_kernel
    launched_cores = []

    def record_factory(*args):
        launched_cores.append(args[-1])
        return factory(*args)

    with monkeypatch.context() as patch:
        patch.setattr(host, 'get_embedding_grad_reduce_kernel', record_factory)
        patch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        clear_runtime_caches()
        try:
            available = get_num_vector_cores()
            params = _params()
            grad, ids = _inputs(params, seed=26)

            compiled = _compile()
            _check(_call(compiled, grad, ids, params), grad, ids, params)
            assert launched_cores and set(launched_cores) == {available}

            # Reuse the captured callable so only the setter can invalidate its graph.
            set_num_ai_cores(1)
            assert get_num_vector_cores() == 2
            launched_cores.clear()
            _check(_call(compiled, grad, ids, params), grad, ids, params)
            assert launched_cores and set(launched_cores) == {2}
            # The kernel is specialised on the count: its block extent is the override.
            script = factory.get_tir(params['rows'], params['hidden'], 'bfloat16', 'int32', 2).script()
            assert _block_extent(script) == 2
            reset_runtime_config()
            launched_cores.clear()
            _check(_call(compiled, grad, ids, params), grad, ids, params)
            assert launched_cores and set(launched_cores) == {available}
            del compiled

            patch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '0')
            clear_runtime_caches()
            with pytest.raises(ValueError, match='OPS_TILELANG_NUM_VECTOR_CORES'):
                get_num_vector_cores()
        finally:
            # Restore the process-wide override and the env, then drop the caches the override warmed.
            reset_runtime_config()
            patch.undo()
            clear_runtime_caches()


def _traffic_bytes(ids, params, grad):
    """Real traffic of one call: direct singles and pairs, fp32 workspace for the rest; padding ids are dropped."""
    start, rows = params['vocab_start'], params['shard_rows']
    flat = ids.reshape(-1)
    if params['padding_idx'] >= 0:
        flat = flat[flat != params['padding_idx']]
    local = (flat - start).to(torch.long)
    local = local[(local >= 0) & (local < rows)]
    hits = int(local.numel())
    counts = torch.bincount(local.cpu(), minlength=rows)
    distinct = int((counts > 0).sum())
    single = int((counts == 1).sum())
    # A two-hit row whose hits share one drain slice is added natively straight to the output; the
    # benchmark inputs leave every core far below one slice, so every two-hit row is such a pair.
    pair = int((counts == 2).sum())
    repeat = distinct - single - pair
    atom = int((counts - 2).clamp(min=0).sum())
    src, dst, hidden = grad.element_size(), grad.element_size(), params['hidden']
    # One grad row read per hit; single rows and pairs are written straight to the output in the table dtype,
    # the other repeated rows go to the fp32 workspace (an atomic add pays an extra fp32 read, ``2 * atom``).
    scatter = hidden * (src * hits + 4 * (repeat + 2 * atom))
    cast = hidden * (4 * repeat + dst * rows)
    return scatter + cast + count_bytes(ids)


@pytest.mark.benchmark
@pytest.mark.parametrize('params', generate_benchmark_params(get_test_level()), ids=make_param_id)
def test_embedding_grad_reduce_benchmark(benchmark_timer, benchmark_record, params):
    ids, grad = make_inputs(params)
    start, end = params['vocab_start'], vocab_end(params)

    time_us = benchmark_timer(
        lambda: cann_ops_tilelang.embedding_grad_reduce(
            grad, ids, params['shard_rows'], vocab_start_index=start, vocab_end_index=end
        )
    )

    num_bytes = _traffic_bytes(ids, params, grad)
    benchmark_record(
        kernel='embedding_grad_reduce',
        operation='bwd',
        params=params,
        time_us=time_us,
        bandwidth_gbs=num_bytes / time_us / 1e3,
    )
