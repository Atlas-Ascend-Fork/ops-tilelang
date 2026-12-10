from collections.abc import Callable
from typing import Any

import pytest
import torch

from cann_ops_tilelang.config import get_device
from cann_ops_tilelang.sampling.structure_output import apply_token_bitmask_inplace

pytestmark = pytest.mark.npu

BITS_PER_BLOCK = 32


def apply_token_bitmask_inplace_ref(
    logits: torch.Tensor,
    bitmask: torch.Tensor,
    indices: torch.Tensor,
) -> None:
    vocab_size = min(logits.shape[1], bitmask.shape[1] * BITS_PER_BLOCK)
    rows = indices.cpu()
    cols = torch.arange(vocab_size, device=logits.device)
    word_ids = cols // BITS_PER_BLOCK
    bit_ids = cols % BITS_PER_BLOCK
    for row in rows:
        row_idx = int(row)
        allowed = ((bitmask[row_idx, word_ids] >> bit_ids) & 1).bool()
        logits[row_idx, :vocab_size].masked_fill_(~allowed, -torch.inf)


@pytest.mark.parametrize('dtype', [torch.float32])
def test_apply_token_bitmask_inplace(dtype: torch.dtype) -> None:
    batch_size = 17
    vocab_size = 8193
    bitmask_size = (vocab_size + BITS_PER_BLOCK - 1) // BITS_PER_BLOCK
    device = get_device()
    logits = torch.randn((batch_size, vocab_size), dtype=dtype, device=device)
    bitmask = torch.randint(-(2**31), 2**31 - 1, (batch_size, bitmask_size), dtype=torch.int32, device=device)
    indices = torch.tensor([0, 2, 5, 8, 13], dtype=torch.int32, device=device)

    logits_ref = logits.clone()
    logits_tl = logits.clone()
    apply_token_bitmask_inplace_ref(logits_ref, bitmask, indices)
    apply_token_bitmask_inplace(logits_tl, bitmask, indices)
    assert torch.equal(logits_ref, logits_tl)


@pytest.mark.benchmark
@pytest.mark.parametrize('batch_size', [1, 256, 512])
def test_apply_token_bitmask_inplace_benchmark(
    batch_size: int,
    benchmark_timer: Callable[..., Any],
    benchmark_record: Callable[..., Any],
) -> None:
    vocab_size = 129280
    bitmask_size = (vocab_size + BITS_PER_BLOCK - 1) // BITS_PER_BLOCK
    device = get_device()
    logits = torch.randn((batch_size, vocab_size), dtype=torch.float32, device=device)
    bitmask = torch.randint(-(2**31), 2**31 - 1, (batch_size, bitmask_size), dtype=torch.int32, device=device)
    indices = torch.arange(batch_size, dtype=torch.int32, device=device)

    io_bytes = batch_size * vocab_size * logits.element_size()
    io_bytes += batch_size * bitmask_size * bitmask.element_size()
    io_bytes += batch_size * indices.element_size()
    t_us = benchmark_timer(lambda: apply_token_bitmask_inplace(logits, bitmask, indices))
    benchmark_record(
        kernel='structure_output',
        operation='apply_token_bitmask_inplace',
        params={'batch_size': batch_size, 'vocab_size': vocab_size},
        time_us=t_us,
        extras={'bandwidth_gbs': io_bytes / 1e9 / (t_us / 1e6)},
    )


@pytest.mark.parametrize('selected_rows', [1, 5])
@torch.inference_mode()
def test_apply_token_bitmask_inplace_compile(selected_rows):
    from tests.sampling.test_sampler import check_sampling_graph

    device = get_device()
    logits = torch.randn((9, 272), device=device)[:, 3:262]
    bitmask = torch.randint(-(2**31), 2**31 - 1, (9, 10), dtype=torch.int32, device=device)[:, 1:9]
    indices = torch.arange(selected_rows, dtype=torch.int32, device=device) * 2
    check_sampling_graph(
        apply_token_bitmask_inplace,
        apply_token_bitmask_inplace_ref,
        (logits, bitmask, indices),
        mutates_input=True,
        rtol=0,
        atol=0,
    )


@torch.inference_mode()
def test_apply_token_bitmask_inplace_compile_core_config(monkeypatch):
    from importlib import import_module

    from tests.sampling.test_sampler import SamplingGraphCase, check_sampling_core_config

    device = get_device()
    args = (
        torch.randn((9, 257), device=device),
        torch.randint(-(2**31), 2**31 - 1, (9, 9), dtype=torch.int32, device=device),
        torch.arange(9, dtype=torch.int32, device=device),
    )
    case = SamplingGraphCase(
        apply_token_bitmask_inplace,
        apply_token_bitmask_inplace_ref,
        args,
        import_module('cann_ops_tilelang.sampling.structure_output'),
        '_apply_token_bitmask_inplace_tl_ascend',
        mutates_input=True,
    )
    check_sampling_core_config(case, monkeypatch)


@pytest.mark.parametrize('entry', ['structure_output', 'schedule_mtp_varlen'])
def test_mask_schedule_fake_without_runtime_queries(entry, monkeypatch):
    from importlib import import_module

    from torch._subclasses.fake_tensor import FakeTensorMode

    module = (
        import_module('cann_ops_tilelang.sampling.structure_output')
        if entry == 'structure_output'
        else import_module('cann_ops_tilelang.sampling.schedule_mtp_varlen')
    )

    def reject_query(*args, **kwargs):
        raise AssertionError('Fake execution must not query runtime configuration or build kernels.')

    names = ['require_ascend', 'get_num_vector_cores', 'should_print_kernel_source']
    if entry == 'structure_output':
        names.append('_apply_token_bitmask_inplace_tl_ascend')
    else:
        names.extend(
            (
                '_compute_seqlens_q_by_confidence_rates_tl_ascend',
                '_compute_seqlens_q_by_confidence_rates_tl_ascend_fallback',
            )
        )
    for name in names:
        monkeypatch.setattr(module, name, reject_query)
    with FakeTensorMode():
        indices = torch.empty((3,), dtype=torch.int32, device='npu')
        if entry == 'structure_output':
            result = module.apply_token_bitmask_inplace(
                torch.empty((3, 65), device='npu'), torch.empty((3, 3), dtype=torch.int32, device='npu'), indices
            )
        else:
            result = module.compute_seqlens_q_by_confidence_rates(
                7, indices, torch.empty((4, 3), device='npu'), torch.empty_like(indices)
            )
        assert result is None
