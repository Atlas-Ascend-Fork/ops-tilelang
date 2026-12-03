import os

import pytest
import torch

import cann_ops_tilelang
from cann_ops_tilelang.config import get_device
from cann_ops_tilelang.moe.scoring import ScoringFunc
from tests.moe.topk_ref import moe_topk_gate as torch_moe_topk_gate
from tests.testing.bench import make_param_id
from tests.testing.generator import generate_num_tokens, get_test_level
from tests.testing.numeric import assert_equal, count_bytes

# Disable TileLang prints
os.environ['TILELANG_PRINT_ON_COMPILATION'] = '0'
pytestmark = pytest.mark.npu


_CORE_CONFIGS = [
    (256, 2, 8),  # oss-ignore-note: V3 free
    (256, 1, 6),  # oss-ignore-line: V33 infra V1
    (384, 1, 6),  # oss-ignore-line: V33 full
]

_FULL_CONFIGS = [
    (72, 1, 6),  # oss-ignore-note: V3 lite
    (32, 2, 6),  # oss-ignore-note: V3 MM 0
    (64, 2, 6),  # oss-ignore-note: V3 MM 1
    (96, 2, 6),  # oss-ignore-note: V3 MM 2
    (16, 2, 6),  # oss-ignore-note: V3 MM 3
    (36, 2, 6),  # oss-ignore-note: V3 MM 4
    (108, 2, 6),  # oss-ignore-note: V3 MM 5
    (128, 2, 6),  # oss-ignore-note: V3 MM 6
    (144, 2, 6),  # oss-ignore-note: V3 MM 7
    (256, 2, 8),  # oss-ignore-note: V3 free
    (8, 1, 2),  # oss-ignore-line: V33 lite
    (128, 1, 4),  # oss-ignore-line: V33 mid
    (384, 1, 6),  # oss-ignore-line: V33 full
    (256, 1, 6),  # oss-ignore-line: V33 infra V1
]


def generate_test_params(level: int) -> list[dict]:
    configs = _CORE_CONFIGS if level == 0 else _FULL_CONFIGS
    params = [
        {
            'num_tokens': num_tokens,
            'num_padded_tokens': num_padded_tokens,
            'num_topk': num_topk,
            'num_routed_experts': num_routed_experts,
            'num_shared_experts': num_shared_experts,
            'scoring_func': sf,
            'with_bias': with_bias,
            'with_image_bias': with_image_bias,
            'with_force_random': with_force_random,
            'use_shared_as_routed': use_shared_as_routed,
        }
        for num_tokens in generate_num_tokens(level)
        for num_padded_tokens in (0, 10)
        for num_routed_experts, num_shared_experts, num_topk in configs
        for sf in ScoringFunc
        for with_bias in ([True] if level == 0 else [True, False])
        for with_image_bias in ([True] if level == 0 else [True, False])
        for with_force_random in ([True] if level == 0 else [True, False])
        for use_shared_as_routed in (
            (False, True)
            if num_topk % num_shared_experts == 0 and num_routed_experts % (num_topk // num_shared_experts) == 0
            else (False,)
        )
    ]
    return params


# noinspection PyShadowingNames
def get_kwargs(params, fix_routing):
    num_tokens, num_padded_tokens = params['num_tokens'], params['num_padded_tokens']
    num_routed_experts = params['num_routed_experts']
    num_shared_experts = params['num_shared_experts']
    use_shared_as_routed = params['use_shared_as_routed']
    num_topk = params['num_topk']
    with_bias, with_image_bias = params['with_bias'], params['with_image_bias']
    with_force_random = params['with_force_random']
    mask = None
    if num_padded_tokens > 0:
        mask = torch.ones(num_tokens + num_padded_tokens, dtype=torch.bool, device=get_device())
        mask[-num_padded_tokens:] = False

    to_physical_map = None
    logical_count = None
    fix_routing_mask = None
    force_random = None
    unmapped_topk_idx = torch.zeros((num_tokens + num_padded_tokens, num_topk), dtype=torch.int64, device=get_device())

    bias = torch.randn(num_routed_experts, dtype=torch.float, device=get_device()) if with_bias else None
    image_bias = torch.randn(num_routed_experts, dtype=torch.float, device=get_device()) if with_image_bias else None
    image_token_mask = (
        torch.rand(num_tokens + num_padded_tokens, dtype=torch.float, device=get_device()) < 0.5
        if with_image_bias
        else None
    )

    if use_shared_as_routed:
        to_physical_map = torch.arange(
            0,
            num_routed_experts + num_shared_experts,
            dtype=torch.int,
            device=get_device(),
        )
        to_physical_map = to_physical_map.view(-1, 1).contiguous()
        logical_count = torch.ones((num_routed_experts + num_shared_experts,), dtype=torch.int, device=get_device())

    if fix_routing:
        fix_routing_mask = torch.ones((num_tokens + num_padded_tokens,), dtype=torch.bool, device=get_device())
        unmapped_topk_idx = torch.randint(
            0,
            num_routed_experts,
            (num_tokens + num_padded_tokens, num_topk),
            dtype=torch.int64,
            device=get_device(),
        )

    if with_force_random:
        force_random = torch.rand(num_tokens + num_padded_tokens, device=get_device()) < 0.5
        # Force random do not appear with fix_routing, which leads to conflict
        if fix_routing:
            force_random = torch.logical_and(torch.logical_not(fix_routing_mask), force_random)

    return dict(
        mask=mask,
        bias=bias,
        image_bias=image_bias,
        image_token_mask=image_token_mask,
        fix_routing_mask=fix_routing_mask,
        to_physical_map=to_physical_map,
        logical_count=logical_count,
        unmapped_topk_idx=unmapped_topk_idx,
        force_random=force_random,
    )


def _call_moe_topk_gate(*args, **kwargs):
    unmapped = kwargs.pop('unmapped_topk_idx', None)
    if unmapped is None:
        return cann_ops_tilelang.moe_topk_gate(*args, **kwargs)
    return cann_ops_tilelang.moe_topk_gate_with_unmapped_topk_idx(*args[:6], unmapped, *args[6:], **kwargs)


def assert_uniform_distribution(values: torch.Tensor, num_bins: int, description: str):
    """Assert that values are approximately uniformly distributed across [0, num_bins) using chi-squared test."""
    if values.numel() < num_bins * 10:
        return
    counts = torch.bincount(values.to(torch.int64), minlength=num_bins).float()
    expected = values.numel() / num_bins
    chi_squared = ((counts - expected) ** 2 / expected).sum().item()
    # Use a lenient threshold: chi-squared < 4 * degrees_of_freedom
    # (p-value threshold is very loose to avoid flaky tests)
    degrees_of_freedom = num_bins - 1
    assert chi_squared < 4 * degrees_of_freedom, (
        f'Force random expert distribution is not uniform ({description}): '
        f'chi_squared={chi_squared:.2f}, threshold={4 * degrees_of_freedom}, '
        f'counts={counts.tolist()}, expected={expected:.1f}'
    )


@pytest.mark.parametrize('params', generate_test_params(get_test_level()), ids=make_param_id)
def test_moe_topk_gate(params):
    num_tokens, num_padded_tokens = params['num_tokens'], params['num_padded_tokens']
    num_routed_experts = params['num_routed_experts']
    num_shared_experts = params['num_shared_experts']
    num_topk = params['num_topk']
    scoring_func = params['scoring_func']
    use_shared_as_routed = params['use_shared_as_routed']

    routed_scaling_factor = 1.5
    ep_rank = 0

    # Correctness test
    for fix_routing in (False, True):
        logits = torch.randn(
            (num_tokens + num_padded_tokens, num_routed_experts), dtype=torch.float, device=get_device()
        )
        args = (
            logits,
            num_topk,
            use_shared_as_routed,
            num_shared_experts,
            routed_scaling_factor,
            ep_rank,
            str(scoring_func),
        )
        kwargs = get_kwargs(params, fix_routing)

        def clone(tensor_dict: dict):
            return {k: v.clone() if k == 'unmapped_topk_idx' else v for (k, v) in tensor_dict.items()}

        kwargs_ref = clone(kwargs)

        topk_idx, topk_weights = _call_moe_topk_gate(*args, **kwargs)
        # Compare against torch reference for tokens where force_random is False
        kwargs_ref_no_fr = {k: v for k, v in kwargs_ref.items() if k != 'force_random'}
        topk_idx_ref, topk_weights_ref = torch_moe_topk_gate(*args, **kwargs_ref_no_fr)

        # Mask to select tokens that are NOT force_random (i.e. should match ref)
        force_random_mask = kwargs['force_random']
        mask = kwargs['mask']
        logical_count = kwargs['logical_count']
        if force_random_mask is not None:
            force_random_mask = torch.logical_and(
                force_random_mask,
                mask
                if mask is not None
                else torch.ones(num_tokens + num_padded_tokens, dtype=torch.bool, device=get_device()),
            )
            compare_mask = ~force_random_mask
        else:
            compare_mask = torch.ones(topk_idx.size(0), dtype=torch.bool, device=get_device())

        unmapped_topk_idx = kwargs['unmapped_topk_idx']
        unmapped_topk_idx_ref = kwargs_ref['unmapped_topk_idx']

        sorted_topk_idx, _ = topk_idx[compare_mask].sort(dim=1)
        sorted_topk_idx_ref, _ = topk_idx_ref[compare_mask].sort(dim=1)

        sorted_unmapped_topk_idx = unmapped_topk_idx[compare_mask].sort(dim=1)[0]
        sorted_unmapped_topk_idx_ref = unmapped_topk_idx_ref[compare_mask].sort(dim=1)[0]

        sorted_topk_weights, _ = topk_weights[compare_mask].sort(dim=1)
        sorted_topk_weights_ref, _ = topk_weights_ref[compare_mask].sort(dim=1)

        assert_equal(sorted_topk_idx, sorted_topk_idx_ref)
        assert_equal(sorted_unmapped_topk_idx, sorted_unmapped_topk_idx_ref)
        assert torch.allclose(sorted_topk_weights, sorted_topk_weights_ref), (
            f'{sorted_topk_weights=}\n'
            f'{sorted_topk_weights_ref=}\n'
            f'{scoring_func=}, {num_routed_experts=}, {num_shared_experts=}, {num_topk=}, {fix_routing=}\n'
            'Different topk weights: \n{}'.format(
                [
                    (sorted_topk_weights[i], sorted_topk_weights_ref[i])
                    for i in range(topk_weights.size(0))
                    if not torch.equal(sorted_topk_weights[i], sorted_topk_weights_ref[i])
                ]
            )
        )

        # Check distribution for force random tokens
        if force_random_mask is not None and force_random_mask.any():
            fr_topk_idx = topk_idx[force_random_mask]
            fr_topk_weights = topk_weights[force_random_mask]
            num_logical_experts = num_routed_experts + (num_shared_experts if use_shared_as_routed else 0)
            num_physical_experts = torch.sum(logical_count).item() if logical_count is not None else num_logical_experts

            # Weights should be positive
            if fr_topk_weights.numel() > 0:
                assert (fr_topk_weights > 0).all(), (
                    'Force random tokens should have positive weights for valid experts, got: '
                    f'{fr_topk_weights[fr_topk_weights <= 0]}'
                )

            # Validity: random experts should in range
            assert torch.all(torch.logical_and(fr_topk_idx < num_physical_experts, fr_topk_idx >= 0)).item()

            # Uniformity: random experts should be uniformly distributed
            assert_uniform_distribution(fr_topk_idx.view(-1), num_physical_experts, 'rank')

            # all -1 for unmapped
            assert torch.all(unmapped_topk_idx[force_random_mask] == -1).item()

    # Check sort stability
    if not params['with_force_random']:
        logits = torch.zeros(
            (num_tokens + num_padded_tokens, num_routed_experts), dtype=torch.float, device=get_device()
        )
        args = (
            logits,
            num_topk,
            use_shared_as_routed,
            num_shared_experts,
            routed_scaling_factor,
            ep_rank,
            str(ScoringFunc.SIGMOID),
        )
        fix_routing = False
        kwargs = get_kwargs(params, fix_routing)
        kwargs['bias'], kwargs['image_bias'], kwargs['image_token_mask'] = None, None, None
        topk_idx, topk_weights = _call_moe_topk_gate(*args, **kwargs)
        assert torch.all(
            topk_idx[:num_tokens, :num_topk] == torch.arange(0, num_topk, dtype=topk_idx.dtype, device=topk_idx.device)
        )


def generate_benchmark_func(params):
    num_tokens, num_padded_tokens = params['num_tokens'], params['num_padded_tokens']
    num_routed_experts = params['num_routed_experts']
    routed_scaling_factor = 1.5
    ep_rank = 0
    fix_routing = False

    logits = torch.randn((num_tokens + num_padded_tokens, num_routed_experts), dtype=torch.float, device=get_device())
    kwargs = get_kwargs(params, fix_routing)

    args = (
        logits,
        params['num_topk'],
        params['use_shared_as_routed'],
        params['num_shared_experts'],
        routed_scaling_factor,
        ep_rank,
        str(params['scoring_func']),
    )

    def run_moe_topk_gate():
        return _call_moe_topk_gate(*args, **kwargs)

    num_bytes = count_bytes(logits)
    return run_moe_topk_gate, num_bytes


def test_moe_topk_gate_multi_group():
    """Experts beyond the first six SIMD vectors must participate in TopK."""
    num_routed_experts = 448
    logits = torch.zeros((1, num_routed_experts), dtype=torch.float32, device=get_device())
    logits[0, -1] = 100.0

    topk_idx, topk_weights = _call_moe_topk_gate(
        logits,
        num_topk=1,
        use_shared_as_routed=False,
        num_shared_experts=1,
        routed_scaling_factor=1.0,
        ep_rank=0,
        scoring_func='identity',
    )

    assert_equal(topk_idx, torch.tensor([[447]], dtype=torch.int64, device=get_device()))
    assert_equal(topk_weights, torch.tensor([[1.0]], dtype=torch.float32, device=get_device()))


def test_moe_topk_gate_force_random_is_unique():
    num_tokens = 64
    num_routed_experts = 256
    num_topk = 8
    logits = torch.zeros((num_tokens, num_routed_experts), dtype=torch.float32, device=get_device())
    force_random = torch.ones((num_tokens,), dtype=torch.bool, device=get_device())

    topk_idx, _ = _call_moe_topk_gate(
        logits,
        num_topk=num_topk,
        use_shared_as_routed=False,
        num_shared_experts=1,
        routed_scaling_factor=1.0,
        ep_rank=0,
        scoring_func='identity',
        force_random=force_random,
    )

    sorted_idx = topk_idx.sort(dim=1).values
    assert torch.all(sorted_idx[:, 1:] != sorted_idx[:, :-1])
    assert torch.all(torch.logical_and(topk_idx >= 0, topk_idx < num_routed_experts))


@pytest.mark.benchmark
@pytest.mark.parametrize('params', generate_test_params(0), ids=make_param_id)
def test_moe_topk_gate_benchmark(benchmark_timer, benchmark_record, params):
    func, num_bytes = generate_benchmark_func(params)
    t_us = benchmark_timer(func)
    bandwidth_gbs = num_bytes / t_us / 1e3

    benchmark_record(
        kernel='moe_topk_gate',
        operation='fwd',
        params=params,
        time_us=t_us,
        bandwidth_gbs=bandwidth_gbs,
    )


def routing_graph_reference(*args):
    if isinstance(args[6], torch.Tensor):
        return torch_moe_topk_gate(*args[:6], *args[7:-1], unmapped_topk_idx=args[6])
    return torch_moe_topk_gate(*args[:-1])


def routing_graph_case(scoring_func, with_unmapped, tokens=17, device=None, shared=True):
    from importlib import import_module

    from tests.sampling.test_sampler import SamplingGraphCase

    device = get_device() if device is None else device
    logits = torch.randn((tokens, 16), device=device)
    args = (logits, 4, shared, 2, 1.5, 1)
    logical_experts = 18 if shared else 16
    options = (
        scoring_func,
        torch.arange(tokens, device=device) % 3 != 0,
        torch.randn(16, device=device),
        torch.randn(16, device=device),
        torch.arange(tokens, device=device) % 2 == 0,
        None,
        torch.arange(logical_experts * 2, dtype=torch.int32, device=device).reshape(logical_experts, 2),
        torch.full((logical_experts,), 2, dtype=torch.int32, device=device),
        None,
    )
    op = cann_ops_tilelang.moe_topk_gate
    if with_unmapped:
        op = cann_ops_tilelang.moe_topk_gate_with_unmapped_topk_idx
        # A strided logical-index buffer checks the kernel's existing stride support.
        backing = torch.zeros((tokens, 8), dtype=torch.int64, device=device)
        args += (backing[:, :4],)
    return SamplingGraphCase(
        op,
        routing_graph_reference,
        args + options,
        import_module('cann_ops_tilelang.moe.moe_topk_gate'),
        'get_moe_topk_gate_kernel',
        with_unmapped,
    )


@pytest.mark.parametrize(
    ('scoring_func', 'with_unmapped', 'shared'),
    [('identity', False, False), ('sigmoid', True, True), ('softmax', False, True), ('sqrtsoftplus', True, False)],
)
@torch.inference_mode()
def test_moe_topk_gate_compile(scoring_func, with_unmapped, shared):
    from tests.sampling.test_sampler import check_sampling_graph

    case = routing_graph_case(scoring_func, with_unmapped, shared=shared)
    check_sampling_graph(case.op, case.reference, case.args, mutates_input=case.mutates_input, rtol=1e-5, atol=1e-8)


@pytest.mark.parametrize('with_unmapped', [False, True])
@torch.inference_mode()
def test_moe_topk_gate_compile_empty(with_unmapped):
    from tests.sampling.test_sampler import check_sampling_graph

    case = routing_graph_case('identity', with_unmapped, tokens=0)
    check_sampling_graph(case.op, case.reference, case.args, mutates_input=case.mutates_input, rtol=1e-5, atol=1e-8)


def routing_binding_inputs(with_unmapped, use_defaults):
    required = dict(
        logits=torch.empty((1, 4)),
        num_topk=2,
        use_shared_as_routed=False,
        num_shared_experts=0,
        routed_scaling_factor=1.5,
        ep_rank=1,
    )
    if with_unmapped:
        required['unmapped_topk_idx'] = torch.empty((1, 2), dtype=torch.int64)
    optional = dict(
        scoring_func='sigmoid',
        mask=torch.ones(1, dtype=torch.bool),
        bias=torch.ones(4),
        image_bias=torch.zeros(4),
        image_token_mask=torch.zeros(1, dtype=torch.bool),
        fix_routing_mask=torch.zeros(1, dtype=torch.bool),
        to_physical_map=torch.arange(4, dtype=torch.int32).reshape(4, 1),
        logical_count=torch.ones(4, dtype=torch.int32),
        force_random=torch.ones(1, dtype=torch.bool),
    )
    if use_defaults:
        optional = dict.fromkeys(optional)
        optional['scoring_func'] = 'identity'
    return required, optional


def check_routing_bound_value(actual, expected):
    if isinstance(expected, torch.Tensor) or expected is None:
        assert actual is expected
    elif isinstance(expected, float):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    else:
        assert actual == expected


@pytest.mark.parametrize('with_unmapped', [False, True])
@pytest.mark.parametrize('style', ['defaults', 'positional', 'keywords'])
def test_moe_topk_gate_schema_binding(with_unmapped, style, monkeypatch):
    from importlib import import_module
    from unittest.mock import Mock

    module = import_module('cann_ops_tilelang.moe.moe_topk_gate')
    required, optional = routing_binding_inputs(with_unmapped, style == 'defaults')
    implementation = Mock(return_value=(torch.empty((1, 2), dtype=torch.int64), torch.empty((1, 2))))
    # Exercise dispatcher binding without launching an NPU kernel.
    monkeypatch.setattr(module, '_moe_topk_gate_impl', implementation)
    op = cann_ops_tilelang.moe_topk_gate_with_unmapped_topk_idx if with_unmapped else cann_ops_tilelang.moe_topk_gate
    if style == 'defaults':
        op(**required)
    elif style == 'positional':
        op(*(required | optional).values())
    else:
        op(**(required | optional))
    implementation.assert_called_once()
    bound = implementation.call_args.args[0]
    for name, value in (required | optional).items():
        check_routing_bound_value(getattr(bound, name), value)
    if not with_unmapped:
        assert bound.unmapped_topk_idx is None
