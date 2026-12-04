# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Correctness and benchmark tests for vocab-parallel embedding lookup."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
import torch

import cann_ops_tilelang
from cann_ops_tilelang.config import (
    get_device,
    get_num_vector_cores,
    reset_runtime_config,
    set_num_ai_cores,
)
from cann_ops_tilelang.tensor.embedding_lookup_kernel import (
    _UB_PLAN_BYTES,
    _plan,
    get_embedding_lookup_kernel,
)
from tests.tensor.embedding_lookup_ref import embedding_lookup_ref
from tests.tensor.gather_graph_utils import profile_npu_call
from tests.tensor.gather_graph_utils import reset_compile_cache as reset_compile_cache
from tests.testing.bench import make_param_id
from tests.testing.generator import generate_samples, get_test_level
from tests.testing.numeric import assert_equal, count_bytes

_DTYPES = {
    'bfloat16': torch.bfloat16,
    'float16': torch.float16,
    'float32': torch.float32,
}
_IDS_DTYPES = {
    'int32': torch.int32,
    'int64': torch.int64,
}


def _params(**overrides):
    params = {
        'num_tokens': 64,
        'vocab_size': 64,
        'vocab_start': 8,
        'shard_rows': 48,
        'hidden': 256,
        'dtype': 'bfloat16',
        'ids_dtype': 'int32',
    }
    params.update(overrides)
    return params


def _make_inputs(params, seed=0):
    device = get_device()
    torch.manual_seed(seed)
    ids = torch.randint(
        0,
        params['vocab_size'],
        (params['num_tokens'],),
        dtype=_IDS_DTYPES[params['ids_dtype']],
        device=device,
    )
    weight = torch.randn(params['shard_rows'], params['hidden'], dtype=torch.float32, device=device).to(
        _DTYPES[params['dtype']]
    )
    return ids, weight


def _vocab_end(params):
    return params['vocab_start'] + params['shard_rows']


def generate_test_params(level):
    params = [
        _params(),
        # Production TP=8 shard: 12.5% of ids hit the local table.
        _params(num_tokens=1024, vocab_size=129280, vocab_start=0, shard_rows=16160, hidden=4096),
        _params(num_tokens=447, hidden=64, ids_dtype='int64'),
    ]
    if level >= 1:
        params += [
            _params(num_tokens=1),
            _params(num_tokens=66),
            _params(num_tokens=448, hidden=4080),
            _params(num_tokens=257, hidden=4095, dtype='float32'),
            _params(hidden=7168, dtype='float16'),
            _params(hidden=2048, dtype='float32', ids_dtype='int64'),
        ]
        for sample in generate_samples(
            level,
            dtype=('bfloat16', 'float16', 'float32'),
            hidden=(64, 2048, 4096, 7168),
            num_tokens=(1, 8, 66, 1024),
            ids_dtype=('int32', 'int64'),
        ):
            params.append(_params(**sample))
    if level >= 2:
        for sample in generate_samples(
            level,
            dtype=('bfloat16', 'float16', 'float32'),
            hidden=(64, 256, 4096),
            num_tokens=(1, 8, 449),
            ids_dtype=('int32', 'int64'),
        ):
            params.append(_params(**sample))
    return params


def generate_benchmark_params(level):
    params = [
        _params(num_tokens=32768, vocab_size=129280, vocab_start=0, shard_rows=129280, hidden=7168),
        _params(num_tokens=8192, vocab_size=129280, vocab_start=0, shard_rows=16160, hidden=4096),
    ]
    if level >= 1:
        params.append(_params(num_tokens=2048, vocab_size=129280, vocab_start=0, shard_rows=16160, hidden=7168))
    if level >= 2:
        params.append(
            _params(
                num_tokens=8192,
                vocab_size=129280,
                vocab_start=0,
                shard_rows=16160,
                hidden=7168,
                dtype='float16',
            )
        )
    return params


@pytest.mark.npu
@pytest.mark.parametrize('params', generate_test_params(get_test_level()), ids=make_param_id)
def test_embedding_lookup(params):
    ids, weight = _make_inputs(params)
    expected = embedding_lookup_ref(ids, weight, params['vocab_start'], _vocab_end(params))

    out = cann_ops_tilelang.embedding_lookup(ids, weight, params['vocab_start'], _vocab_end(params))

    assert out.shape == tuple(ids.shape) + (params['hidden'],)
    assert out.dtype == weight.dtype
    assert_equal(out, expected)


@pytest.mark.npu
def test_embedding_lookup_boundary_ids():
    params = _params(vocab_size=32, vocab_start=8, shard_rows=16, hidden=256)
    ids = torch.tensor(
        [0, 7, 8, 23, 24, 31, -1, -100, 32, 1000, 8, 23],
        dtype=torch.int32,
        device=get_device(),
    )
    _, weight = _make_inputs(params)

    out = cann_ops_tilelang.embedding_lookup(ids, weight, params['vocab_start'], _vocab_end(params))

    assert_equal(out, embedding_lookup_ref(ids, weight, params['vocab_start'], _vocab_end(params)))
    assert torch.equal(out[0], torch.zeros(params['hidden'], dtype=weight.dtype, device=weight.device))
    assert torch.equal(out[6], torch.zeros(params['hidden'], dtype=weight.dtype, device=weight.device))


@pytest.mark.npu
def test_embedding_lookup_empty_input():
    params = _params(num_tokens=0)
    _, weight = _make_inputs(params)
    ids = torch.empty(2, 0, dtype=torch.int32, device=get_device())

    out = cann_ops_tilelang.embedding_lookup(ids, weight, params['vocab_start'], _vocab_end(params))
    assert out.shape == (2, 0, params['hidden'])
    assert out.dtype == weight.dtype


@pytest.mark.npu
def test_embedding_lookup_input_forms():
    params = _params(num_tokens=24, vocab_size=32, vocab_start=8, shard_rows=16, hidden=128)
    flat_ids, weight = _make_inputs(params, seed=1)
    start, end = params['vocab_start'], _vocab_end(params)

    ids_2d = flat_ids.reshape(2, 12)
    out_2d = cann_ops_tilelang.embedding_lookup(ids_2d, weight, start, end)
    assert out_2d.shape == (2, 12, params['hidden'])
    assert_equal(out_2d, embedding_lookup_ref(ids_2d, weight, start, end))

    ids_3d = flat_ids.reshape(2, 3, 4)
    out_3d = cann_ops_tilelang.embedding_lookup(ids_3d, weight, start, end)
    assert out_3d.shape == (2, 3, 4, params['hidden'])
    assert_equal(out_3d, embedding_lookup_ref(ids_3d, weight, start, end))

    id_0d = torch.tensor(10, dtype=torch.int32, device=get_device())
    out_0d = cann_ops_tilelang.embedding_lookup(id_0d, weight, start, end)
    assert out_0d.shape == (params['hidden'],)
    assert_equal(out_0d, embedding_lookup_ref(id_0d, weight, start, end))


@pytest.mark.npu
@pytest.mark.parametrize('tp', [2, 4, 8])
def test_embedding_lookup_shard_sum(tp):
    vocab, hidden, num_tokens = 1024, 64, 256
    shard_rows = vocab // tp
    torch.manual_seed(2)
    device = get_device()
    full_weight = torch.randn(vocab, hidden, dtype=torch.float32, device=device).to(torch.bfloat16)
    ids = torch.randint(0, vocab, (num_tokens,), dtype=torch.int32, device=device)

    total = torch.zeros(num_tokens, hidden, dtype=torch.bfloat16, device=device)
    for rank in range(tp):
        start = rank * shard_rows
        end = start + shard_rows
        total += cann_ops_tilelang.embedding_lookup(ids, full_weight[start:end], start, end)

    torch.testing.assert_close(total, torch.nn.functional.embedding(ids, full_weight), rtol=1e-5, atol=1e-5)


@pytest.mark.npu
def test_embedding_lookup_unaligned_hidden():
    for hidden in (4080, 4095):
        params = _params(num_tokens=64, hidden=hidden)
        ids, weight = _make_inputs(params)
        out = cann_ops_tilelang.embedding_lookup(ids, weight, params['vocab_start'], _vocab_end(params))
        assert_equal(out, embedding_lookup_ref(ids, weight, params['vocab_start'], _vocab_end(params)))


@pytest.mark.npu
@pytest.mark.parametrize('hidden,num_tokens', [(1024, 1000), (4096, 1000), (7168, 1000), (4096, 1031)])
def test_embedding_lookup_exact_output_storage(hidden, num_tokens):
    params = _params(num_tokens=num_tokens, vocab_size=64, vocab_start=8, shard_rows=56, hidden=hidden)
    ids, weight = _make_inputs(params, seed=3)

    out = cann_ops_tilelang.embedding_lookup(ids, weight, params['vocab_start'], _vocab_end(params))

    assert out.shape == (num_tokens, hidden)
    assert out.is_contiguous()
    # No padded rows: storage is exactly the returned output.
    assert out.untyped_storage().nbytes() == num_tokens * hidden * out.element_size()
    assert_equal(out, embedding_lookup_ref(ids, weight, params['vocab_start'], _vocab_end(params)))


@pytest.mark.npu
def test_embedding_lookup_registered_op():
    """The registered operator is callable directly and matches the reference."""
    params = _params(num_tokens=64, vocab_size=64, vocab_start=8, shard_rows=48, hidden=256)
    ids, weight = _make_inputs(params, seed=6)
    start, end = params['vocab_start'], _vocab_end(params)
    expected = embedding_lookup_ref(ids, weight, start, end)

    out = torch.ops.cann_ops_tilelang.embedding_lookup(ids, weight, start, end)
    assert_equal(out, expected)
    # Defaults: the shard range is derived from weight.shape[0].
    full = torch.ops.cann_ops_tilelang.embedding_lookup(ids, weight)
    assert_equal(full, embedding_lookup_ref(ids, weight, 0, params['shard_rows']))


@pytest.mark.npu
def test_embedding_lookup_opcheck():
    """Schema and fake implementation of the registered operator hold."""
    params = _params(num_tokens=16, vocab_size=64, vocab_start=8, shard_rows=48, hidden=64)
    ids, weight = _make_inputs(params, seed=7)
    start, end = params['vocab_start'], _vocab_end(params)

    torch.library.opcheck(
        torch.ops.cann_ops_tilelang.embedding_lookup,
        (ids, weight, start, end),
        test_utils=('test_schema', 'test_faketensor'),
    )


@pytest.mark.npu
@torch.inference_mode()
def test_embedding_lookup_compile():
    params = _params(num_tokens=64, vocab_size=64, vocab_start=8, shard_rows=48, hidden=256)
    ids, weight = _make_inputs(params, seed=8)
    start, end = params['vocab_start'], _vocab_end(params)
    compiled = torch.compile(
        cann_ops_tilelang.embedding_lookup,
        backend='npugraph_ex',
        fullgraph=True,
        dynamic=False,
    )
    for step in range(3):
        if step == 1:
            # Refresh values while keeping the storage unchanged.
            ids.copy_(torch.randint(0, params['vocab_size'], ids.shape, dtype=ids.dtype, device=ids.device))
            weight.add_(0.5)
        elif step == 2:
            ids, weight = _make_inputs(params, seed=9)
        expected = embedding_lookup_ref(ids, weight, start, end)
        out = compiled(ids, weight, start, end)
        assert_equal(out, expected)
        # Graph execution may reuse output storage on the next call.
        del out


@pytest.mark.npu
@pytest.mark.usefixtures('reset_compile_cache')
@torch.inference_mode()
def test_embedding_lookup_compile_core_config(monkeypatch):
    """A core-config change must recapture the compiled graph with new cores."""
    module = sys.modules.get('cann_ops_tilelang.tensor.embedding_lookup')
    assert module is not None
    original = module.get_embedding_lookup_kernel
    launched = []

    def record_kernel(num_tokens, shard_rows, hidden_size, dtype, ids_dtype, aiv_count):
        launched.append(aiv_count)
        return original(num_tokens, shard_rows, hidden_size, dtype, ids_dtype, aiv_count)

    monkeypatch.setattr(module, 'get_embedding_lookup_kernel', record_kernel)
    monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
    try:
        reset_runtime_config()
        available = get_num_vector_cores()
        params = _params(num_tokens=64, vocab_size=64, vocab_start=8, shard_rows=48, hidden=256)
        ids, weight = _make_inputs(params, seed=10)
        start, end = params['vocab_start'], _vocab_end(params)
        compiled = torch.compile(
            cann_ops_tilelang.embedding_lookup,
            backend='npugraph_ex',
            fullgraph=True,
            dynamic=False,
        )

        out, events = profile_npu_call(compiled, ids, weight, start, end)
        assert_equal(out, embedding_lookup_ref(ids, weight, start, end))
        assert events['acl_graph_capture'] and not events['fx_run_eagerly'], events
        assert set(launched) == {available}, launched
        del out

        launched.clear()
        set_num_ai_cores(1)
        out, events = profile_npu_call(compiled, ids, weight, start, end)
        assert_equal(out, embedding_lookup_ref(ids, weight, start, end))
        assert events['acl_graph_capture'] and not events['fx_run_eagerly'], events
        assert set(launched) == {2}, launched
        del out
    finally:
        monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        reset_runtime_config()


@pytest.mark.npu
def test_embedding_lookup_kernel_cache_reuse():
    aiv_count = get_num_vector_cores()
    first = get_embedding_lookup_kernel(32, 16, 128, 'bfloat16', 'int32', aiv_count)
    second = get_embedding_lookup_kernel(32, 16, 128, 'bfloat16', 'int32', aiv_count)
    assert first is second


def _plan_for(hidden_size, element_size, *, num_tokens=64, shard_rows=8):
    dtype = 'float32' if element_size == 4 else 'bfloat16'
    return _plan(num_tokens, shard_rows, hidden_size, dtype, 'int32', 56)


def _ub_footprint(tile_rows, versions, row_bytes, ids_bytes=4):
    def align(value):
        return (value + 31) // 32 * 32

    return versions * align(tile_rows * row_bytes) + align(tile_rows * ids_bytes)


def test_tile_config_table():
    """The tile plan is correctness-critical (UB capacity) and host-only."""
    assert _UB_PLAN_BYTES == 216 * 1024

    def config(hidden_size, element_size):
        plan = _plan_for(hidden_size, element_size)
        return plan.tile_rows, plan.versions

    assert config(7168, 2) == (4, 3)
    assert config(4096, 2) == (12, 2)
    assert config(4080, 2) == (12, 2)
    assert config(256, 2) == (8, 4)
    assert config(64, 2) == (8, 4)
    assert config(4095, 2) == (1, 2)
    assert config(7168, 4) == (3, 2)
    assert config(4096, 4) == (4, 3)
    assert config(65536, 2) == (1, 1)
    with pytest.raises(ValueError):
        config(110592, 2)

    for hidden_size in (1, 15, 16, 17, 64, 256, 1024, 2047, 2048, 4095, 4096, 6144, 7168, 8192, 16384, 32768):
        for element_size in (2, 4):
            tile_rows, versions = config(hidden_size, element_size)
            row_bytes = hidden_size * element_size
            assert versions >= 1
            assert _ub_footprint(tile_rows, versions, row_bytes) <= _UB_PLAN_BYTES
            if row_bytes % 32 != 0:
                assert tile_rows == 1


def test_tile_plan_accounts_for_ub_alignment():
    """Aligned buffer sizes, not raw bytes, decide whether a shape fits."""
    # 55295 * 4 + 4 == 216 KiB exactly, but the 32 B-aligned row and id
    # buffers need 221216 B, so the plan must reject the shape.
    with pytest.raises(ValueError, match='UB budget'):
        _plan(2, 1, 55295, 'float32', 'int32', 56)

    # One 32 B step smaller fits exactly and must stay runnable.
    plan = _plan(2, 1, 55288, 'float32', 'int32', 56)
    assert plan.tile_rows == 1
    assert plan.versions == 1


@pytest.mark.npu
def test_embedding_lookup_ub_alignment_boundary():
    """Shapes that overflow only after 32 B alignment raise before launch."""
    device = get_device()
    ids = torch.tensor([0, -1], dtype=torch.int32, device=device)

    # Raw footprint is exactly 216 KiB; aligned buffers need 221216 B.
    weight = torch.full((1, 55295), 1.0, dtype=torch.float32, device=device)
    with pytest.raises(ValueError, match='UB budget'):
        cann_ops_tilelang.embedding_lookup(ids, weight, 0, 1)

    # The largest row that still fits after alignment must run. Use an
    # initialized, NaN-free row so the bitwise comparison cannot flake.
    weight = torch.arange(55288, dtype=torch.float32, device=device).unsqueeze(0)
    out = cann_ops_tilelang.embedding_lookup(ids, weight, 0, 1)
    assert out.shape == (2, 55288)
    assert_equal(out[0], weight[0])
    assert_equal(out[1], torch.zeros(55288, dtype=torch.float32, device=device))


@pytest.mark.npu
def test_embedding_lookup_rejects_invalid_inputs():
    params = _params(num_tokens=8, vocab_size=32, vocab_start=8, shard_rows=16, hidden=64)
    ids, weight = _make_inputs(params, seed=5)
    device = get_device()

    with pytest.raises((TypeError, RuntimeError)):
        cann_ops_tilelang.embedding_lookup(ids.tolist(), weight)
    with pytest.raises((TypeError, RuntimeError)):
        cann_ops_tilelang.embedding_lookup(ids, weight.tolist())
    with pytest.raises(ValueError):
        cann_ops_tilelang.embedding_lookup(ids.cpu(), weight)
    with pytest.raises(ValueError):
        cann_ops_tilelang.embedding_lookup(ids, weight.cpu())
    with pytest.raises(ValueError):
        cann_ops_tilelang.embedding_lookup(ids, weight[0])
    with pytest.raises(ValueError):
        cann_ops_tilelang.embedding_lookup(ids, torch.empty(0, 64, dtype=weight.dtype, device=device))
    with pytest.raises(ValueError):
        cann_ops_tilelang.embedding_lookup(ids, torch.empty(16, 0, dtype=weight.dtype, device=device))
    with pytest.raises(TypeError):
        cann_ops_tilelang.embedding_lookup(ids, weight.to(torch.int32))
    with pytest.raises(TypeError):
        cann_ops_tilelang.embedding_lookup(ids.to(torch.float32), weight)
    with pytest.raises(ValueError):
        cann_ops_tilelang.embedding_lookup(ids.reshape(2, 4).t(), weight)
    with pytest.raises(ValueError):
        cann_ops_tilelang.embedding_lookup(ids, weight[:, ::2])


@pytest.mark.npu
def test_embedding_lookup_rejects_invalid_vocab_range():
    params = _params(num_tokens=8, vocab_size=32, vocab_start=8, shard_rows=16, hidden=64)
    ids, weight = _make_inputs(params, seed=5)
    start, end = params['vocab_start'], _vocab_end(params)

    with pytest.raises(ValueError):
        cann_ops_tilelang.embedding_lookup(ids, weight, start, end + 1)
    with pytest.raises(ValueError):
        cann_ops_tilelang.embedding_lookup(ids, weight, -1, end)
    with pytest.raises(ValueError):
        cann_ops_tilelang.embedding_lookup(ids, weight, end, start)
    with pytest.raises(ValueError):
        cann_ops_tilelang.embedding_lookup(ids, weight, 0, 2**31)


@pytest.mark.npu
def test_embedding_lookup_rejects_fractal_nz_weight():
    """A FRACTAL_NZ weight keeps the logical shape, stride and ``is_contiguous``, so the layout has to be
    checked explicitly; without it the kernel reads the blocked storage as rows and returns mixed values.
    """
    import torch_npu

    params = _params(num_tokens=8, vocab_start=0, shard_rows=64, hidden=256)
    ids, weight = _make_inputs(params, seed=11)
    nz = torch_npu.npu_format_cast(weight, torch_npu.Format.FRACTAL_NZ)
    # The premise: metadata alone cannot tell the two layouts apart.
    assert nz.shape == weight.shape
    assert nz.stride() == weight.stride()
    assert nz.is_contiguous()
    assert torch_npu.get_npu_format(nz) == torch_npu.Format.FRACTAL_NZ

    with pytest.raises(ValueError, match='ND'):
        cann_ops_tilelang.embedding_lookup(ids, nz, 0, 64)
    # The check runs before the empty-input early return, so an NZ weight is rejected there too.
    with pytest.raises(ValueError, match='ND'):
        cann_ops_tilelang.embedding_lookup(ids[:0], nz, 0, 64)


@pytest.mark.npu
def test_embedding_lookup_rejects_int64_ids_outside_int32():
    """An int64 id above int32 must trap instead of wrapping to another row.

    The guard only prints its message under the Ascend C backend; the PTO
    backend lowers ``T.device_assert`` to ``pto.trap()`` without a message
    (``codegen_pto.cc``), so the message is asserted only off-PTO. The
    in-range call first proves the kernel compiled, otherwise a compiler
    failure would look like a trap.
    """
    repo_root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env['PYTHONPATH'] = os.pathsep.join(filter(None, [str(repo_root / 'src'), env.get('PYTHONPATH')]))
    script = textwrap.dedent(
        """
        import torch
        import torch_npu
        import cann_ops_tilelang

        weight = torch.zeros(16, 64, dtype=torch.bfloat16, device='npu')
        valid_ids = torch.tensor([3], dtype=torch.int64, device='npu')
        cann_ops_tilelang.embedding_lookup(valid_ids, weight, 0, 16)
        torch.npu.synchronize()
        print('in-range-ok')

        ids = torch.tensor([2**32 + 5], dtype=torch.int64, device='npu')
        cann_ops_tilelang.embedding_lookup(ids, weight, 0, 16)
        torch.npu.synchronize()
        print('out-of-range-returned')
        """
    )
    result = subprocess.run(
        [sys.executable, '-c', script],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
    )
    output = result.stdout + result.stderr
    assert 'in-range-ok' in output, output
    assert result.returncode != 0, output
    assert 'out-of-range-returned' not in output, output
    if os.environ.get('TILELANG_DEFAULT_TARGET', 'auto').lower() != 'pto':
        assert 'embedding_lookup: int64 input_ids must fit in int32' in output, output


@pytest.mark.npu
@pytest.mark.benchmark
@pytest.mark.parametrize('params', generate_benchmark_params(get_test_level()), ids=make_param_id)
def test_embedding_lookup_benchmark(benchmark_timer, benchmark_record, params):
    ids, weight = _make_inputs(params)
    out = cann_ops_tilelang.embedding_lookup(ids, weight, params['vocab_start'], _vocab_end(params))

    time_us = benchmark_timer(
        lambda: cann_ops_tilelang.embedding_lookup(ids, weight, params['vocab_start'], _vocab_end(params))
    )

    hit_ratio = params['shard_rows'] / params['vocab_size']
    read_bytes = hit_ratio * params['num_tokens'] * params['hidden'] * out.element_size()
    num_bytes = count_bytes(ids, out) + read_bytes
    benchmark_record(
        kernel='embedding_lookup',
        operation='fwd',
        params=params,
        time_us=time_us,
        bandwidth_gbs=num_bytes / time_us / 1e3,
    )
