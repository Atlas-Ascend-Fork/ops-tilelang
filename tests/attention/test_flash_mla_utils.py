from collections.abc import Callable
from typing import Any

import pytest
import torch

from cann_ops_tilelang import config
from cann_ops_tilelang.attention import flash_mla_utils
from cann_ops_tilelang.attention.flash_mla_utils import _convert_kv_index_fake, convert_kv_index
from cann_ops_tilelang.config import get_device
from tests.attention.graph_test_utils import (
    CORE_CONFIG_PHASES,
    apply_core_phase,
    assert_capture_and_replay,
    assert_core_config_graphs,
    assert_kernel_core_counts,
    capture_graph_events,
    core_configuration_session,
    track_kernel_cores,
)

pytestmark = pytest.mark.npu


def convert_kv_index_ref(
    topk_idxs: torch.Tensor, block_size: int, context_lens: torch.Tensor, block_tables: torch.Tensor
) -> None:
    """PyTorch reference for the in-place logical-to-physical index conversion."""
    _, s, k = topk_idxs.shape
    valid = torch.arange(k, device=topk_idxs.device, dtype=torch.int32).view(1, 1, k) < context_lens.unsqueeze(-1)
    safe_topk_idxs = torch.where(valid, topk_idxs, 0)
    logical_blocks = torch.div(safe_topk_idxs, block_size, rounding_mode='floor').long()
    physical_blocks = torch.gather(block_tables[:, None, :].expand(-1, s, -1), 2, logical_blocks)
    converted = physical_blocks * block_size + torch.remainder(safe_topk_idxs, block_size)
    topk_idxs.copy_(torch.where(valid, converted, -1))


def _make_convert_kv_index_inputs(
    b: int, s: int, k: int, n: int, block_size: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    device = get_device()
    topk_idxs = torch.randint(0, n * block_size, (b, s, k), dtype=torch.int32, device=device)
    context_lens = torch.randint(0, k + 1, (b, s), dtype=torch.int32, device=device)
    if context_lens.numel() == 1:
        context_lens.fill_(k + 17)
    else:
        context_lens.view(-1)[0] = 0
        context_lens.view(-1)[-1] = k + 17
    valid = torch.arange(k, device=device, dtype=torch.int32).view(1, 1, k) < context_lens.unsqueeze(-1)
    topk_idxs.masked_fill_(~valid, n * block_size + 7)
    block_tables = (
        torch.stack([torch.randperm(n * 2, device=device)[:n] for _ in range(b)]).to(torch.int32).contiguous()
    )
    return (topk_idxs, context_lens, block_tables)


def test_convert_kv_index_known_values() -> None:
    device = get_device()
    topk_idxs = torch.tensor([[[0, 3, 4, 6, 999]]], dtype=torch.int32, device=device)
    context_lens = torch.tensor([[4]], dtype=torch.int32, device=device)
    block_tables = torch.tensor([[7, 2, 9]], dtype=torch.int32, device=device)
    expected = torch.tensor([[[28, 31, 8, 10, -1]]], dtype=torch.int32, device=device)
    convert_kv_index(topk_idxs, 4, context_lens, block_tables)
    assert torch.equal(topk_idxs, expected), f'topk_idxs={topk_idxs!r} vs expected={expected!r}'


@pytest.mark.parametrize(
    'b,s,k,n,block_size', [(1, 1, 1, 4, 1), (2, 3, 127, 17, 16), (4, 1, 512, 128, 32), (3, 2, 513, 65, 64)]
)
def test_convert_kv_index(b: int, s: int, k: int, n: int, block_size: int) -> None:
    topk_idxs, context_lens, block_tables = _make_convert_kv_index_inputs(b, s, k, n, block_size)
    expected = topk_idxs.clone()
    actual = topk_idxs.clone()
    actual_again = topk_idxs.clone()
    convert_kv_index_ref(expected, block_size, context_lens, block_tables)
    convert_kv_index(actual, block_size, context_lens, block_tables)
    convert_kv_index(actual_again, block_size, context_lens, block_tables)
    assert torch.equal(actual, expected), f'FAIL b={b!r}, s={s!r}, k={k!r}, n={n!r}, block_size={block_size!r}'
    assert torch.equal(actual, actual_again), 'FAIL: non-deterministic output'


@pytest.mark.benchmark
@pytest.mark.parametrize('b', [1, 128, 512])
def test_convert_kv_index_benchmark(
    b: int, benchmark_timer: Callable[..., Any], benchmark_record: Callable[..., Any]
) -> Any:
    s = 1
    k = 512
    n = 4096
    block_size = 32
    device = get_device()
    topk_idxs = torch.randint(0, n * block_size, (b, s, k), dtype=torch.int32, device=device)
    context_lens = torch.full((b, s), k, dtype=torch.int32, device=device)
    block_tables = torch.arange(n, dtype=torch.int32, device=device).expand(b, n).contiguous()

    def fn() -> None:
        convert_kv_index(topk_idxs, block_size, context_lens, block_tables)

    t_us = benchmark_timer(fn)
    index_bytes = topk_idxs.numel() * topk_idxs.element_size()
    data_bytes = index_bytes * 3 + context_lens.numel() * context_lens.element_size()
    benchmark_record(
        kernel='flash_mla_utils',
        operation='convert_kv_index',
        params={'b': b, 's': s, 'k': k, 'n': n, 'block_size': block_size},
        time_us=t_us,
        extras={'bandwidth_gbs': data_bytes / 1000000000.0 / (t_us / 1000000.0)},
    )


@torch.inference_mode()
def test_convert_kv_index_compile():
    compiled = torch.compile(convert_kv_index, backend='npugraph_ex', fullgraph=True, dynamic=False)
    topk = torch.tensor([[[0, 3, 4, 6, 999]]], dtype=torch.int32, device='npu')
    context = torch.tensor([[4]], dtype=torch.int32, device='npu')
    blocks = torch.tensor([[7, 2, 9]], dtype=torch.int32, device='npu')
    events = []
    for step in range(3):
        if step == 1:
            topk.copy_(torch.tensor([[[1, 2, 5, 7, 999]]], dtype=torch.int32, device='npu'))
        if step == 2:
            topk = torch.tensor([[[2, 3, 6, 7, 999]]], dtype=torch.int32, device='npu')
        expected = topk.clone()
        convert_kv_index_ref(expected, 4, context, blocks)
        with capture_graph_events(events):
            result = compiled(topk, 4, context, blocks)
        assert result is None
        assert torch.equal(topk, expected)
    assert_capture_and_replay(events)


def test_convert_kv_index_opcheck():
    topk = torch.tensor([[[0, 1, 2, 3]]], dtype=torch.int32, device='npu')
    context = torch.tensor([[4]], dtype=torch.int32, device='npu')
    blocks = torch.tensor([[7]], dtype=torch.int32, device='npu')
    torch.library.opcheck(convert_kv_index, (topk, 4, context, blocks), test_utils=('test_schema', 'test_faketensor'))


@pytest.mark.parametrize('call', [convert_kv_index, _convert_kv_index_fake], ids=['eager', 'fake'])
@pytest.mark.parametrize(
    ('case', 'error'), [('dtype', TypeError), ('context_shape', ValueError), ('block_size', ValueError)]
)
def test_convert_kv_index_invalid_metadata(call, case, error):
    topk = torch.zeros((1, 1, 4), dtype=torch.int32, device='npu')
    context = torch.zeros((1, 1), dtype=torch.int32, device='npu')
    blocks = torch.zeros((1, 1), dtype=torch.int32, device='npu')
    inputs = {
        'dtype': (topk.long(), 4, context, blocks),
        'context_shape': (topk, 4, context.expand(1, 2).contiguous(), blocks),
        'block_size': (topk, 0, context, blocks),
    }
    args = inputs.get(case)
    assert args is not None, f'unknown metadata case: {case}'
    with pytest.raises(error):
        call(*args)


@pytest.mark.parametrize('topk_tokens', [5, 129])
@torch.inference_mode()
def test_convert_kv_index_compile_core_config(topk_tokens, monkeypatch):
    with core_configuration_session(monkeypatch) as (default_ai_cores, environment):
        kernels = track_kernel_cores(environment, flash_mla_utils, '_convert_kv_index_tl_ascend')
        compiled = torch.compile(convert_kv_index, backend='npugraph_ex', fullgraph=True, dynamic=False)
        topk = torch.empty((1, 1, topk_tokens), dtype=torch.int32, device='npu')
        context = torch.tensor([[4]], dtype=torch.int32, device='npu')
        blocks = torch.tensor([[7, 2, 9]], dtype=torch.int32, device='npu')
        events, observations = [], []
        for step, phase in enumerate(CORE_CONFIG_PHASES):
            apply_core_phase(phase, default_ai_cores, environment)
            topk.copy_(((torch.arange(topk_tokens, device='npu') + step) % 8).view(1, 1, -1))
            topk[..., 4:] = 999
            expected = topk.clone()
            convert_kv_index_ref(expected, 4, context, blocks)
            before_context, before_blocks = context.clone(), blocks.clone()
            with capture_graph_events(events):
                result = compiled(topk, 4, context, blocks)
            assert result is None and torch.equal(topk, expected)
            assert torch.equal(context, before_context) and torch.equal(blocks, before_blocks)
            observations.append((phase, config.get_num_vector_cores(), events[-1]))
            assert_kernel_core_counts(kernels)
        assert_core_config_graphs(observations)
