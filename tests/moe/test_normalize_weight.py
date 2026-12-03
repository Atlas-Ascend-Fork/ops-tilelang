import os

import pytest
import torch

import cann_ops_tilelang
from cann_ops_tilelang.config import get_device
from tests.moe.normalize_weight_ref import normalize_weight as torch_normalize_weight
from tests.testing.bench import make_param_id
from tests.testing.generator import generate_moe_params, generate_topk_idx, get_test_level
from tests.testing.numeric import count_bytes

# Disable TileLang prints
os.environ['TILELANG_PRINT_ON_COMPILATION'] = '0'
pytestmark = pytest.mark.npu


def generate_test_data(params):
    num_topk = params['num_topk']

    topk_idx = generate_topk_idx(params)
    num_tokens = topk_idx.shape[0]
    topk_weights = torch.rand((num_tokens, num_topk), dtype=torch.float32, device=get_device())

    return (topk_weights, num_tokens)


@pytest.mark.parametrize('params', list(generate_moe_params(get_test_level())), ids=make_param_id)
def test_normalize_weight(params):
    topk_weights, _ = generate_test_data(params)

    denominator, normalized_weights = cann_ops_tilelang.normalize_weight(topk_weights)

    denom_ref, norm_ref = torch_normalize_weight(topk_weights)
    torch.testing.assert_close(denominator, denom_ref, atol=2e-6, rtol=0)
    torch.testing.assert_close(normalized_weights, norm_ref, atol=2e-6, rtol=0)


@pytest.mark.benchmark
@pytest.mark.parametrize('params', list(generate_moe_params(0)), ids=make_param_id)
def test_normalize_weight_benchmark(benchmark_timer, benchmark_record, params):
    topk_weights, num_tokens = generate_test_data(params)

    denominator, normalized_weights = cann_ops_tilelang.normalize_weight(topk_weights)

    t_us = benchmark_timer(lambda: cann_ops_tilelang.normalize_weight(topk_weights))
    num_bytes = count_bytes(topk_weights, denominator, normalized_weights)
    bandwidth_gbs = num_bytes / t_us / 1e3

    params.pop('num_send_tokens')
    benchmark_record(
        kernel='normalize_weight',
        operation='fwd',
        params={'num_tokens': num_tokens, **params},
        time_us=t_us,
        bandwidth_gbs=bandwidth_gbs,
    )


def normalize_weight_graph_reference(weights):
    denominator = weights.sum(dim=1) + 1e-20
    return denominator, weights / denominator.unsqueeze(1)


@pytest.mark.parametrize('tokens', [0, 129])
@torch.inference_mode()
def test_normalize_weight_compile(tokens):
    from tests.sampling.test_sampler import check_sampling_graph

    # Keep the replay updates non-negative, as in the existing routing-weight tests.
    weights = torch.rand((tokens, 9), device=get_device()) * 0.25
    weights[::2] = 0
    check_sampling_graph(
        cann_ops_tilelang.normalize_weight, normalize_weight_graph_reference, (weights,), rtol=0, atol=2e-6
    )
