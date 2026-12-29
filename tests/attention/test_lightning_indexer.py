# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Correctness and benchmark tests for the FP8 lightning indexer.

The suite covers the fused FP8 GEMM + ReLU + head-weighted reduction, the exact
``-inf`` mask contract, tile tails and non-aligned shapes, decode KV
splitting, output layout, and the real DeepSeek-V3.2 inference shapes
(``index_n_heads=64``, ``index_head_dim=128``, ``max_seq_len=16384``).
"""

from typing import NamedTuple

import pytest
import torch

import cann_ops_tilelang
from cann_ops_tilelang.attention.lightning_indexer import (
    _build_config,
    _choose_block_q,
    _compiled_kernels,
)
from cann_ops_tilelang.attention.lightning_indexer_kernel import DEFAULT_BLOCK_N, _manual_l0_fits
from cann_ops_tilelang.config import get_device
from tests.attention.lightning_indexer_ref import lightning_indexer_ref, quantize_k_per_token
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level
from tests.testing.numeric import count_bytes

pytestmark = pytest.mark.npu


@pytest.fixture(autouse=True)
def _isolate_compile_cache(request):
    """Keep each torch.compile case in its own Dynamo cache."""
    if 'compile' in request.node.name:
        torch.compiler.reset()
    yield
    if 'compile' in request.node.name:
        torch.compiler.reset()


DSV32_H = 64
DSV32_D = 128
DSV32_MAX_SEQ_LEN = 16384


class CaseInputs(NamedTuple):
    """Tensors and windows feeding one lightning-indexer test case."""

    q: torch.Tensor
    k: torch.Tensor
    k_scale: torch.Tensor
    weights: torch.Tensor
    cu_ks: torch.Tensor | None
    cu_ke: torch.Tensor | None


def _params(
    seq_len: int = 64,
    kv_len: int = 512,
    num_heads: int = 64,
    head_dim: int = 128,
    window: str = 'random',
) -> dict:
    return {'S': seq_len, 'SKV': kv_len, 'H': num_heads, 'D': head_dim, 'window': window}


def _make_inputs(params: dict, seed: int = 0):
    device = get_device()
    gen = torch.Generator().manual_seed(seed)
    seq_len, kv_len, num_heads, head_dim = params['S'], params['SKV'], params['H'], params['D']

    q = (torch.randn(seq_len, num_heads, head_dim, generator=gen) * 0.5).to(torch.float8_e4m3fn).to(device)
    k_bf16 = torch.randn(kv_len, head_dim, generator=gen) * 0.5
    k_fp8, k_scale = quantize_k_per_token(k_bf16)
    k = k_fp8.to(device)
    k_scale = k_scale.to(device)
    weights = torch.randn(seq_len, num_heads, generator=gen).to(device)

    window = params['window']
    if window == 'full':
        cu_ks = cu_ke = None
    elif window == 'explicit_full':
        cu_ks = torch.zeros(seq_len, dtype=torch.int32, device=device)
        cu_ke = torch.full((seq_len,), kv_len, dtype=torch.int32, device=device)
    elif window == 'random':
        start = torch.randint(0, kv_len, (seq_len,), generator=gen, dtype=torch.int32)
        length = torch.randint(0, kv_len + 1, (seq_len,), generator=gen, dtype=torch.int32)
        cu_ks = start.to(device)
        cu_ke = torch.minimum(start + length, torch.tensor(kv_len, dtype=torch.int32)).to(device)
    elif window == 'causal':
        prefix = kv_len - seq_len
        qpos = torch.arange(seq_len, dtype=torch.int32)
        cu_ks = torch.zeros(seq_len, dtype=torch.int32).to(device)
        cu_ke = torch.minimum(qpos + 1 + prefix, torch.tensor(kv_len, dtype=torch.int32)).to(device)
    else:
        raise ValueError(f'unknown window kind {window}')
    return CaseInputs(q, k, k_scale, weights, cu_ks, cu_ke)


def _assert_matches_reference(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    atol: float = 5e-3,
    rtol: float = 5e-3,
) -> None:
    assert actual.shape == expected.shape, f'shape {tuple(actual.shape)} != {tuple(expected.shape)}'
    assert actual.dtype == torch.float32
    torch.npu.synchronize()
    finite = torch.isfinite(expected)
    assert torch.equal(torch.isneginf(actual), torch.isneginf(expected)), 'negative infinity mask mismatch'
    actual_finite = torch.isfinite(actual)
    assert torch.equal(actual_finite, finite), (
        f'finite/-inf mask mismatch: {(actual_finite != finite).sum().item()} positions differ'
    )
    rows = actual.shape[0]
    for start in range(0, rows, 256):
        end = min(start + 256, rows)
        mask = finite[start:end]
        a = actual[start:end][mask].float().cpu()
        e = expected[start:end][mask].float().cpu()
        diff = (a - e).abs()
        tol = atol + rtol * e.abs()
        if (diff > tol).any():
            worst = diff.argmax()
            raise AssertionError(
                f'max abs diff {diff.max().item():.3e} at row chunk {start}:{end} '
                f'(actual={a[worst].item():.6f}, expected={e[worst].item():.6f})'
            )


def _check_case(params: dict, seed: int = 0) -> torch.Tensor:
    q, k, k_scale, weights, cu_ks, cu_ke = _make_inputs(params, seed)
    actual = cann_ops_tilelang.lightning_indexer(q, k, k_scale, weights, cu_ks, cu_ke)
    expected = lightning_indexer_ref(q, k, k_scale, weights, cu_ks, cu_ke)
    _assert_matches_reference(actual, expected)
    return actual


def generate_test_params(level: int) -> list[dict]:
    params = [
        _params(),
        _params(seq_len=128, kv_len=1024, window='full'),
        _params(seq_len=5, kv_len=1000),  # odd S and non-block_N SKV
        _params(seq_len=64, kv_len=512, num_heads=32, head_dim=64),
        _params(seq_len=512, kv_len=1024, num_heads=32, head_dim=64),  # block_Q=8 path
        _params(seq_len=128, kv_len=128, num_heads=4, head_dim=32, window='full'),  # 16 B weight rows
    ]
    if level >= 1:
        params += [
            _params(seq_len=1, kv_len=512, window='full'),
            _params(seq_len=8, kv_len=DSV32_MAX_SEQ_LEN, window='full'),
            _params(seq_len=64, kv_len=512, head_dim=64),
            _params(seq_len=64, kv_len=512, head_dim=32),
            _params(seq_len=127, kv_len=384),
            _params(seq_len=128, kv_len=1024, window='explicit_full'),
            _params(seq_len=512, kv_len=128, num_heads=64, head_dim=512, window='full'),
            _params(seq_len=512, kv_len=128, num_heads=64, head_dim=1024, window='full'),
            _params(seq_len=512, kv_len=128, num_heads=36, head_dim=32, window='full'),
        ]
    if level >= 2:
        params += [
            _params(seq_len=128, kv_len=DSV32_MAX_SEQ_LEN),
            _params(seq_len=3, kv_len=256),
            _params(seq_len=64, kv_len=512, num_heads=128, head_dim=64),
            _params(seq_len=2048, kv_len=DSV32_MAX_SEQ_LEN, window='causal'),
            _params(seq_len=4096, kv_len=DSV32_MAX_SEQ_LEN, window='full'),
        ]
    return params


@pytest.mark.parametrize('params', generate_test_params(get_test_level()), ids=make_param_id)
def test_lightning_indexer(params):
    _check_case(params)


def test_lightning_indexer_full_window_fast_path():
    """Omitted windows must match an explicit all-row window and the reference."""
    params = _params(seq_len=128, kv_len=1024, window='full')
    actual = _check_case(params)

    explicit = cann_ops_tilelang.lightning_indexer(*_make_inputs({**params, 'window': 'explicit_full'}))
    _assert_matches_reference(actual, explicit)


def test_lightning_indexer_empty_and_point_windows():
    """Empty windows must be entirely -inf; single-position windows only one finite."""
    seq_len, kv_len, num_heads, head_dim = 16, 512, 64, 128
    q, k, k_scale, weights, _, _ = _make_inputs(
        _params(seq_len=seq_len, kv_len=kv_len, num_heads=num_heads, head_dim=head_dim), seed=11
    )
    device = get_device()
    cu_ks = torch.tensor([0, 511, 100, 100] * 4, dtype=torch.int32, device=device)
    cu_ke = torch.tensor([0, 512, 100, 101] * 4, dtype=torch.int32, device=device)

    actual = cann_ops_tilelang.lightning_indexer(q, k, k_scale, weights, cu_ks, cu_ke)
    expected = lightning_indexer_ref(q, k, k_scale, weights, cu_ks, cu_ke)
    _assert_matches_reference(actual, expected)

    finite_per_row = torch.isfinite(actual).sum(dim=1).cpu()
    assert finite_per_row.tolist() == [0, 1, 0, 1] * 4


def test_lightning_indexer_clamps_out_of_range_windows():
    seq_len, kv_len, num_heads, head_dim = 16, 512, 64, 128
    q, k, k_scale, weights, _, _ = _make_inputs(
        _params(seq_len=seq_len, kv_len=kv_len, num_heads=num_heads, head_dim=head_dim), seed=13
    )
    device = get_device()
    cu_ks = torch.tensor([-100, 0, kv_len + 50, 256] * 4, dtype=torch.int32, device=device)
    cu_ke = torch.tensor([-50, kv_len + 100, kv_len + 100, 256] * 4, dtype=torch.int32, device=device)

    actual = cann_ops_tilelang.lightning_indexer(q, k, k_scale, weights, cu_ks, cu_ke)
    expected = lightning_indexer_ref(q, k, k_scale, weights, cu_ks, cu_ke)
    _assert_matches_reference(actual, expected)


@torch.inference_mode()
def test_lightning_indexer_compile():
    params = _params(seq_len=64, kv_len=512, window='random')
    q, k, k_scale, weights, cu_ks, cu_ke = _make_inputs(params, seed=41)
    compiled = torch.compile(
        cann_ops_tilelang.lightning_indexer,
        backend='npugraph_ex',
        fullgraph=True,
        dynamic=False,
    )

    for step in range(3):
        if step:
            fresh = _make_inputs(params, seed=41 + step)
            q.copy_(fresh.q)
            k.copy_(fresh.k)
            k_scale.copy_(fresh.k_scale)
            weights.copy_(fresh.weights)
            cu_ks.copy_(fresh.cu_ks)
            cu_ke.copy_(fresh.cu_ke)

        expected = lightning_indexer_ref(q, k, k_scale, weights, cu_ks, cu_ke)
        result = compiled(q, k, k_scale, weights, cu_ks, cu_ke)
        _assert_matches_reference(result, expected)
        del result


def test_lightning_indexer_custom_op_check():
    params = _params(seq_len=8, kv_len=256, window='full')
    q, k, k_scale, weights, cu_ks, cu_ke = _make_inputs(params, seed=43)
    args = (q, k, k_scale, weights, cu_ks, cu_ke)
    op = torch.ops.cann_ops_tilelang.lightning_indexer.default
    # The schema checker would execute the kernel with arbitrary window values;
    # only the metadata-only fake path is safe to exercise here.
    torch.library.opcheck(op, args, test_utils=('test_faketensor',))


def test_lightning_indexer_empty_tensors():
    device = get_device()
    q_empty = torch.empty((0, 64, 128), dtype=torch.float8_e4m3fn, device=device)
    k = torch.empty((512, 128), dtype=torch.float8_e4m3fn, device=device)
    k_scale = torch.ones(512, dtype=torch.float32, device=device)
    weights = torch.empty((0, 64), dtype=torch.float32, device=device)

    out = cann_ops_tilelang.lightning_indexer(q_empty, k, k_scale, weights)
    assert out.shape == (0, 512)
    assert out.dtype == torch.float32

    q = torch.empty((4, 64, 128), dtype=torch.float8_e4m3fn, device=device)
    weights = torch.empty((4, 64), dtype=torch.float32, device=device)
    k_empty = torch.empty((0, 128), dtype=torch.float8_e4m3fn, device=device)
    k_scale_empty = torch.empty((0,), dtype=torch.float32, device=device)
    out = cann_ops_tilelang.lightning_indexer(q, k_empty, k_scale_empty, weights)
    assert out.shape == (4, 0)


@pytest.mark.parametrize('invalid', [float('nan'), float('inf')])
def test_lightning_indexer_mask_rejects_invalid_values(invalid):
    expected = torch.tensor([[float('-inf'), 1.0]], device=get_device())
    actual = torch.tensor([[invalid, 1.0]], device=get_device())
    with pytest.raises(AssertionError, match='negative infinity'):
        _assert_matches_reference(actual, expected)


def test_lightning_indexer_fake_rejects_invalid_tiling():
    from torch._subclasses.fake_tensor import FakeTensorMode

    args = _make_inputs(_params(seq_len=8, kv_len=256, num_heads=3, window='full'))
    with FakeTensorMode() as mode, pytest.raises(ValueError, match='multiple of 16'):
        cann_ops_tilelang.lightning_indexer(*(mode.from_tensor(x) for x in args[:4]))


@pytest.mark.parametrize('window', ['full', 'random'])
def test_lightning_indexer_reuses_kv_bucket(window):
    _check_case(_params(seq_len=1, kv_len=129, window=window))
    before = _compiled_kernels.cache_info()
    for length in (130, 131, 255, 256):
        actual = _check_case(_params(seq_len=1, kv_len=length, window=window))
        assert actual.stride() == (length, 1)
    after = _compiled_kernels.cache_info()
    assert after.misses == before.misses
    assert after.hits == before.hits + 4


def test_lightning_indexer_rejects_l1_overflow():
    from torch._subclasses.fake_tensor import FakeTensorMode

    args = _make_inputs(_params(seq_len=2, kv_len=128, head_dim=4096, window='full'))
    with pytest.raises(ValueError, match='bytes of L1'):
        cann_ops_tilelang.lightning_indexer(*args)
    with FakeTensorMode() as mode, pytest.raises(ValueError, match='bytes of L1'):
        cann_ops_tilelang.lightning_indexer(*(mode.from_tensor(x) for x in args[:4]))


def test_lightning_indexer_empty_rows_do_not_expand_scan():
    q, k, scale, weights, _, _ = _make_inputs(_params(seq_len=2, kv_len=512))
    for starts, ends, written in [
        ([384, 0], [512, 0], 128),
        ([384, 100], [512, 90], 128),
        ([17, 510], [17, 510], 0),
    ]:
        ks = torch.tensor(starts, dtype=torch.int32, device=q.device)
        ke = torch.tensor(ends, dtype=torch.int32, device=q.device)
        args = (q, k, scale, weights, ks, ke)
        config = _build_config(q, k, True, True, 1)
        main, clean = _compiled_kernels(config)
        # Inspect stores before masking, since the final logits alone cannot detect excess work.
        out = torch.full((2, 512), float('nan'), dtype=torch.float32, device=q.device)
        main(q.flatten(0, 1), k, scale, weights, ks, ke, out)
        assert torch.isfinite(out[0]).sum().item() == written
        clean(out, ks, ke)
        _assert_matches_reference(out, lightning_indexer_ref(*args))


def test_lightning_indexer_short_decode_window():
    q, k, scale, weights, _, _ = _make_inputs(_params(seq_len=1, kv_len=16384))
    ks = torch.tensor([16256], dtype=torch.int32, device=q.device)
    ke = torch.tensor([16384], dtype=torch.int32, device=q.device)
    args = (q, k, scale, weights, ks, ke)
    main, _ = _compiled_kernels(_build_config(q, k, True, True, 1))
    out = torch.full((1, 16384), float('nan'), dtype=torch.float32, device=q.device)
    main(q.flatten(0, 1), k, scale, weights, ks, ke, out)
    assert torch.isnan(out[:, :16256]).all().item()
    assert torch.isfinite(out[:, 16256:]).all().item()
    _assert_matches_reference(cann_ops_tilelang.lightning_indexer(*args), lightning_indexer_ref(*args))


@pytest.mark.parametrize('seq_len,kv_len', [(3, 7), (5, 129), (512, 129), (513, 131)])
def test_lightning_indexer_tail(seq_len, kv_len):
    q, k, scale, weights, _, _ = _make_inputs(_params(seq_len=seq_len, kv_len=kv_len))
    ks = torch.zeros(seq_len, dtype=torch.int32, device=q.device)
    ke = torch.full_like(ks, kv_len)
    ks[0] = kv_len - 1
    ke[1] = 1
    ks[2], ke[2] = kv_len, 0
    args = (q, k, scale, weights, ks, ke)
    actual = cann_ops_tilelang.lightning_indexer(*args)
    assert actual.stride() == (kv_len, 1)
    _assert_matches_reference(actual, lightning_indexer_ref(*args))


def test_lightning_indexer_block_q_selection():
    assert _choose_block_q(64, 64) == 2
    assert _choose_block_q(127, 64) == 2
    assert _choose_block_q(128, 64) == 4
    assert _choose_block_q(511, 32) == 4
    assert _choose_block_q(512, 32) == 8
    assert _choose_block_q(512, 64) == 4
    assert _choose_block_q(512, 128) == 2


def test_lightning_indexer_manual_l0_capacity():
    assert _manual_l0_fits(4, 128, 64, 128)
    assert not _manual_l0_fits(4, 128, 64, 512)
    assert not _manual_l0_fits(4, 128, 64, 1024)
    assert not _manual_l0_fits(4, 128, 36, 32)


@pytest.mark.parametrize(
    'params',
    [
        _params(seq_len=5, kv_len=1000),
        _params(seq_len=1, kv_len=129, window='full'),
    ],
    ids=make_param_id,
)
def test_lightning_indexer_output_is_contiguous(params):
    actual = _check_case(params)
    assert actual.shape == (params['S'], params['SKV'])
    assert actual.is_contiguous()
    assert actual.stride() == (params['SKV'], 1)


@pytest.mark.parametrize('use_start', [True, False])
def test_lightning_indexer_one_sided_window(use_start):
    q, k, scale, weights, ks, ke = _make_inputs(_params(seq_len=5, kv_len=129))
    args = (q, k, scale, weights, ks if use_start else None, None if use_start else ke)
    _assert_matches_reference(cann_ops_tilelang.lightning_indexer(*args), lightning_indexer_ref(*args))


def test_lightning_indexer_rejects_invalid_inputs():
    params = _params(seq_len=8, kv_len=256)
    q, k, k_scale, weights, _, _ = _make_inputs(params, seed=31)

    with pytest.raises((TypeError, RuntimeError)):
        cann_ops_tilelang.lightning_indexer(q.tolist(), k, k_scale, weights)
    with pytest.raises(TypeError):
        cann_ops_tilelang.lightning_indexer(q, k, k_scale, weights.half())
    with pytest.raises(TypeError):
        cann_ops_tilelang.lightning_indexer(q, k, k_scale.half(), weights)
    with pytest.raises(TypeError):
        cann_ops_tilelang.lightning_indexer(q.float(), k, k_scale, weights)
    with pytest.raises(ValueError):
        cann_ops_tilelang.lightning_indexer(q, k, k_scale, weights, torch.zeros(7, dtype=torch.int32, device=q.device))
    with pytest.raises(ValueError):
        cann_ops_tilelang.lightning_indexer(q.reshape(8, 64 * 128), k, k_scale, weights)
    with pytest.raises(ValueError):
        cann_ops_tilelang.lightning_indexer(q, k, torch.rand(512, device=q.device)[::2], weights)
    with pytest.raises(ValueError):
        cann_ops_tilelang.lightning_indexer(q.view(8, 128, 64).transpose(1, 2), k, k_scale, weights)
    with pytest.raises(ValueError):
        q_odd_heads = torch.empty(8, 3, 128, dtype=torch.float8_e4m3fn, device=q.device)
        w_odd_heads = torch.empty(8, 3, dtype=torch.float32, device=q.device)
        cann_ops_tilelang.lightning_indexer(q_odd_heads, k, k_scale, w_odd_heads)


def _gemm_flops(params):
    """Count scheduled GEMM tiles including padded rows and columns."""
    s, kv, h, d = (params[key] for key in ('S', 'SKV', 'H', 'D'))
    bq, bn = _choose_block_q(s, h), DEFAULT_BLOCK_N
    if params['window'] == 'full':
        tiles = ((s + bq - 1) // bq) * ((kv + bn - 1) // bn)
    elif params['window'] == 'causal':
        # The last query in each tile has the widest visible prefix.
        tiles = sum((kv - s + min(i + bq, s) + bn - 1) // bn for i in range(0, s, bq))
    else:
        raise ValueError('unsupported benchmark window')
    return 2 * bq * bn * h * d * tiles


def test_lightning_indexer_causal_flops():
    params = _params(seq_len=4096, kv_len=16384, window='causal')
    assert _gemm_flops(params) == 2 * 4 * 128 * 64 * 128 * 115200


@pytest.mark.benchmark
@pytest.mark.parametrize(
    'params',
    [
        _params(seq_len=1, kv_len=DSV32_MAX_SEQ_LEN, window='full'),
        _params(seq_len=8, kv_len=DSV32_MAX_SEQ_LEN, window='full'),
        _params(seq_len=32, kv_len=DSV32_MAX_SEQ_LEN, window='full'),
        _params(seq_len=128, kv_len=DSV32_MAX_SEQ_LEN, window='full'),
        _params(seq_len=4096, kv_len=DSV32_MAX_SEQ_LEN, window='full'),
        _params(seq_len=4096, kv_len=DSV32_MAX_SEQ_LEN, window='causal'),
        _params(seq_len=8192, kv_len=DSV32_MAX_SEQ_LEN, window='full'),
        _params(seq_len=DSV32_MAX_SEQ_LEN, kv_len=DSV32_MAX_SEQ_LEN, window='full'),
        _params(seq_len=4096, kv_len=8192, num_heads=32, head_dim=64, window='full'),
    ],
    ids=make_param_id,
)
def test_lightning_indexer_benchmark(benchmark_timer, benchmark_record, params):
    q, k, k_scale, weights, cu_ks, cu_ke = _make_inputs(params)
    out = cann_ops_tilelang.lightning_indexer(q, k, k_scale, weights, cu_ks, cu_ke)

    time_us = benchmark_timer(lambda: cann_ops_tilelang.lightning_indexer(q, k, k_scale, weights, cu_ks, cu_ke))
    flops = _gemm_flops(params)
    benchmark_record(
        kernel='lightning_indexer',
        operation='fwd',
        params=params,
        time_us=time_us,
        bandwidth_gbs=count_bytes(q, k, k_scale, weights, out) / time_us / 1e3,
        extras={'tflops': flops / (time_us * 1e-6) / 1e12},
    )
