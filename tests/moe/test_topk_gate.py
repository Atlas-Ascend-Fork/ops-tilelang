import itertools
import os

import pytest
import torch

import cann_ops_tilelang
from cann_ops_tilelang.config import get_device
from tests.moe.topk_ref import stable_topk as torch_stable_topk
from tests.testing.bench import make_param_id
from tests.testing.generator import generate_num_tokens, get_test_level
from tests.testing.numeric import assert_equal, count_bytes

# Disable TileLang prints
os.environ['TILELANG_PRINT_ON_COMPILATION'] = '0'
pytestmark = pytest.mark.npu


_EXPERT_CONFIGS = [
    (72, 6),   # oss-ignore-note: V3 lite
    (32, 6),   # oss-ignore-note: V3 MM 0
    (64, 6),   # oss-ignore-note: V3 MM 1
    (96, 6),   # oss-ignore-note: V3 MM 2
    (16, 6),   # oss-ignore-note: V3 MM 3
    (36, 6),   # oss-ignore-note: V3 MM 4
    (108, 6),  # oss-ignore-note: V3 MM 5
    (128, 6),  # oss-ignore-note: V3 MM 6
    (144, 6),  # oss-ignore-note: V3 MM 7
    (256, 8),  # oss-ignore-note: V3 full
    (8, 2),    # oss-ignore-line: V33 lite
    (128, 4),  # oss-ignore-line: V33 mid
    (384, 6),  # oss-ignore-line: V33 full
    (256, 6),  # oss-ignore-line: V33 infra V1
]  # fmt: off


def generate_test_data(params):
    num_tokens = params['num_tokens']
    num_experts = params['num_experts']
    scores = torch.randn((num_tokens, num_experts), dtype=torch.float, device=get_device())
    return scores


def generate_test_params(level: int) -> list[dict]:
    return [
        {
            'num_tokens': num_tokens,
            'num_experts': num_experts,
            'num_topk': num_topk,
        }
        for num_tokens in generate_num_tokens(level)
        # oss-ignore-note: Researcher may use various combination of num_experts and num_topk, so we try to support a wide range of configurations  # noqa: E501
        for num_experts, num_topk in itertools.product([1, 35, 1025], [1, 9, 32])
        if num_experts >= num_topk
    ]


@pytest.mark.parametrize('params', generate_test_params(get_test_level()), ids=make_param_id)
def test_topk_gate(params):
    scores = generate_test_data(params)
    num_topk = params['num_topk']

    topk_idx_ref = torch_stable_topk(scores, num_topk)
    topk_idx = cann_ops_tilelang.topk_gate(scores, num_topk)
    assert_equal(topk_idx, topk_idx_ref)


@pytest.mark.benchmark
@pytest.mark.parametrize(
    'params',
    [
        {'num_tokens': num_tokens, 'num_experts': num_experts, 'num_topk': num_topk}
        for num_tokens in generate_num_tokens(0)
        for num_experts, num_topk in _EXPERT_CONFIGS
    ],
    ids=make_param_id,
)
def test_topk_gate_benchmark(benchmark_timer, benchmark_record, params):
    scores = generate_test_data(params)
    num_topk = params['num_topk']

    topk_idx = cann_ops_tilelang.topk_gate(scores, num_topk)

    t_us = benchmark_timer(lambda: cann_ops_tilelang.topk_gate(scores, num_topk))
    num_bytes = count_bytes(scores, topk_idx)
    bandwidth_gbs = num_bytes / t_us / 1e3

    benchmark_record(
        kernel='topk_gate',
        operation='fwd',
        params=params,
        time_us=t_us,
        bandwidth_gbs=bandwidth_gbs,
    )


@pytest.mark.parametrize('tokens', [0, 17])
@torch.inference_mode()
def test_topk_gate_compile(tokens):
    from tests.sampling.test_sampler import check_sampling_graph

    scores = torch.randint(-2, 3, (tokens, 35), device=get_device()).float()
    check_sampling_graph(cann_ops_tilelang.topk_gate, torch_stable_topk, (scores, 9))


@pytest.mark.parametrize('entry', ['topk_gate', 'normalize_weight', 'moe_topk_gate'])
@torch.inference_mode()
def test_moe_compile_core_config(entry, monkeypatch):
    from importlib import import_module

    from tests.moe.test_moe_topk_gate import routing_graph_case
    from tests.moe.test_normalize_weight import normalize_weight_graph_reference
    from tests.sampling.test_sampler import SamplingGraphCase, check_sampling_core_config

    scores = torch.rand((257, 35), device=get_device())
    cases = {
        'topk_gate': SamplingGraphCase(
            cann_ops_tilelang.topk_gate,
            torch_stable_topk,
            (scores, 9),
            import_module('cann_ops_tilelang.moe.topk_gate'),
            '_get_cached_topk_gate_kernel',
        ),
        'normalize_weight': SamplingGraphCase(
            cann_ops_tilelang.normalize_weight,
            normalize_weight_graph_reference,
            (scores,),
            import_module('cann_ops_tilelang.moe.normalize_weight'),
            'get_normalize_weight_kernel',
        ),
        'moe_topk_gate': routing_graph_case('sigmoid', False),
    }
    case = cases.get(entry)
    if case is None:
        raise ValueError(f'Unknown MoE test entry: {entry}')
    check_sampling_core_config(case, monkeypatch)


@torch.inference_mode()
def test_topk_gate_compile_min_cores(monkeypatch):
    from importlib import import_module

    from cann_ops_tilelang import config
    from cann_ops_tilelang.moe.topk_gate import _get_cached_topk_gate_kernel as factory
    from tests.testing.quant import call_quant_graph, compile_quant_graph

    module = import_module('cann_ops_tilelang.moe.topk_gate')
    factory_name = '_get_cached_topk_gate_kernel'
    calls = []

    def record(*args, **kwargs):
        calls.append(kwargs.get('num_cores'))
        return factory(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(module, factory_name, record)
        patch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        patch.delenv('OPS_TILELANG_TOPK_MIN_CORES', raising=False)
        config.reset_runtime_config()
        try:
            scores = torch.rand((3, 35), device=get_device())
            compiled = compile_quant_graph(cann_ops_tilelang.topk_gate)
            for cap, recapture in [('1', True), ('1', False), ('4', True), (None, True)]:
                _set_topk_min_cores(patch, cap)
                result, events = call_quant_graph(compiled, scores, 9)
                assert bool(events['acl_graph_capture']) is recapture
                assert events['acl_graph_replay'] > 0 and events['fx_run_eagerly'] == 0
                cores = config.get_num_vector_cores()
                minimum = max(1, cores // 2) if cap is None else min(int(cap), cores)
                assert calls[-1] == max(min(cores, scores.shape[0]), minimum)
                assert_equal(result, torch_stable_topk(scores, 9))
                del result
        finally:
            patch.undo()
            config.clear_runtime_caches()


def _set_topk_min_cores(patch, cap):
    from cann_ops_tilelang import config

    if cap is None:
        patch.delenv('OPS_TILELANG_TOPK_MIN_CORES')
    else:
        patch.setenv('OPS_TILELANG_TOPK_MIN_CORES', cap)
    config.clear_runtime_caches()


@pytest.mark.parametrize('entry', ['topk_gate', 'normalize_weight', 'moe_topk_gate', 'unmapped'])
def test_moe_fake_without_runtime_queries(entry, monkeypatch):
    from importlib import import_module

    from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

    from tests.moe.test_moe_topk_gate import routing_graph_case

    def reject_query(*args, **kwargs):
        raise AssertionError('Fake execution must not query runtime configuration or compile kernels.')

    name = 'moe_topk_gate' if entry == 'unmapped' else entry
    modules = {
        'topk_gate': (import_module('cann_ops_tilelang.moe.topk_gate'), 'get_topk_gate_kernel'),
        'normalize_weight': (import_module('cann_ops_tilelang.moe.normalize_weight'), 'get_normalize_weight_kernel'),
        'moe_topk_gate': (import_module('cann_ops_tilelang.moe.moe_topk_gate'), 'get_moe_topk_gate_kernel'),
    }
    target = modules.get(name)
    if target is None:
        raise ValueError(f'Unknown MoE test module: {name}')
    operator_module, factory_name = target
    with FakeTensorMode():
        scores = torch.empty((17, 35), device='npu')
        cases = {
            'topk_gate': (cann_ops_tilelang.topk_gate, (scores, 9)),
            'normalize_weight': (cann_ops_tilelang.normalize_weight, (scores,)),
        }
        case = routing_graph_case('identity', entry == 'unmapped', device='npu')
        op, args = cases.get(entry, (case.op, case.args))
        for query in ('require_ascend', 'get_num_vector_cores'):
            monkeypatch.setattr(operator_module, query, reject_query)
        monkeypatch.setattr(operator_module, factory_name, reject_query)
        result = op(*args)
        tensors = (result,) if isinstance(result, torch.Tensor) else result
        assert all(isinstance(tensor, FakeTensor) for tensor in tensors)
