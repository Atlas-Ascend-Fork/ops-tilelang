# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT

import re
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import chain
from threading import Barrier

import pytest
import torch
from torch import _amp_foreach_non_finite_check_and_unscale_ as cann_unscale
from torch import _amp_update_scale_ as cann_update_scale

import cann_ops_tilelang
from cann_ops_tilelang.config import (
    clear_runtime_caches,
    get_num_ai_cores,
    get_num_vector_cores,
    reset_runtime_config,
    set_num_ai_cores,
)
from cann_ops_tilelang.optim import amp_unscale, amp_update_scale
from cann_ops_tilelang.optim.loss_scale import (
    _check_disjoint,
    _prepare_unscale,
    _run_amp_kernel,
    _validate_grads,
    _validate_state,
    _validate_update_parameters,
)
from tests.testing.generator import get_test_level


def run_amp_stages(groups, found_inf, inv_scale, scale, tracker, growth_factor, backoff_factor, growth_interval):
    for grads in groups:
        amp_unscale(grads, found_inf, inv_scale)
    return amp_update_scale(scale, tracker, found_inf, growth_factor, backoff_factor, growth_interval)


def unscale_groups_and_update(
    groups,
    found_inf,
    inv_scale,
    scale,
    tracker,
    growth_factor=2.0,
    backoff_factor=0.5,
    growth_interval=2000,
    *,
    run=run_amp_stages,
):
    growth_factor, backoff_factor = _validate_update_parameters(growth_factor, backoff_factor, growth_interval)
    if not groups:
        raise ValueError('Expected at least one gradient group.')
    if len(groups) == 1 and run is run_amp_stages:
        amp_unscale(groups[0], found_inf, inv_scale, scale, tracker)
        return amp_update_scale(scale, tracker, found_inf, growth_factor, backoff_factor, growth_interval)
    _validate_state(scale, tracker, found_inf)
    for grads in groups:
        _validate_grads(grads, found_inf, inv_scale)
    _check_disjoint([*chain.from_iterable(groups), found_inf, inv_scale, scale, tracker])
    return run(groups, found_inf, inv_scale, scale, tracker, growth_factor, backoff_factor, growth_interval)


pytestmark = pytest.mark.npu

# Preserve the same tail and graph contracts at L0 with a smaller JIT signature.
_TEST_LEVEL = get_test_level()
_LIST_COUNT = 64 if _TEST_LEVEL >= 1 else 8
# Backward accuracy covers all three dtypes at every level.
_VIEW_DTYPES = (torch.float16, torch.bfloat16, torch.float32) if _TEST_LEVEL >= 1 else (torch.bfloat16,)


def _extra_cases(*cases, level=1):
    return cases if level <= _TEST_LEVEL else ()


@pytest.fixture
def amp_graph_rng():
    # An earlier inference graph can keep the default generator's capture buffers alive.
    # Use fresh buffers for training-mode capture, then restore that graph's RNG state.
    device = torch.npu.current_device()
    generator = torch.npu.default_generators[device]
    previous = generator.graphsafe_get_state()
    generator.graphsafe_set_state(generator.clone_state())
    try:
        yield
    finally:
        generator.graphsafe_set_state(previous)


@pytest.fixture
def reset_compile_cache():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def loss_scale(grads, *args, **kwargs):
    return unscale_groups_and_update([grads], *args, **kwargs)


def single_group_graph(grads, found, inverse, scale, tracker, growth=2.0, backoff=0.5, interval=2000):
    return run_amp_stages([grads], found, inverse, scale, tracker, growth, backoff, interval)


def amp_state(*, inverse=0.5, scale=8.0, count=0, device='npu'):
    flag = torch.zeros(1, dtype=torch.float32, device=device)
    return (
        flag,
        torch.full_like(flag, inverse),
        torch.full_like(flag, scale),
        torch.full((1,), count, dtype=torch.int32, device=device),
    )


def profile_graph_call(fn, *args):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        result = fn(*args)
        torch.npu.synchronize()
    return result, {event.key: event.count for event in prof.key_averages()}


def make_inputs(sizes=(333, 1)):
    grads = [torch.full((size,), v, device='npu') for size, v in zip(sizes, (16.0, -8.0), strict=True)]
    return grads, *amp_state(inverse=0.125, count=1)


def test_opcheck():
    grads, found, inv, scale, tracker = make_inputs()
    for op, args in [
        (amp_unscale, (grads, found, inv)),
        (amp_unscale, (grads, found, inv, scale, tracker)),
        (amp_update_scale, (scale, tracker, found, 2.0, 0.5, 2)),
    ]:
        torch.library.opcheck(op, args, test_utils=('test_schema', 'test_faketensor'))


@pytest.mark.usefixtures('reset_compile_cache')
@pytest.mark.parametrize(
    'parameter,value,error',
    [
        ('growth_factor', True, TypeError),
        *_extra_cases(('backoff_factor', True, TypeError)),
        ('growth_interval', True, TypeError),
        *_extra_cases(('growth_interval', 2.5, TypeError)),
        ('growth_interval', 0, ValueError),
        *_extra_cases(('growth_interval', 2**31, ValueError)),
    ],
)
def test_update_rejects_invalid_public_scalars(parameter, value, error):
    from torch._subclasses.fake_tensor import FakeTensorMode

    flag, _, scale, tracker = amp_state()
    flag.fill_(1)
    args = (scale, tracker, flag)
    kwargs = dict(growth_factor=2.0, backoff_factor=0.5, growth_interval=2)
    kwargs[parameter] = value
    with pytest.raises(error, match=parameter):
        amp_update_scale(*args, **kwargs)
    with FakeTensorMode() as mode, pytest.raises(error, match=parameter):
        amp_update_scale(*(mode.from_tensor(t) for t in args), **kwargs)
    compiled = torch.compile(amp_update_scale, backend='npugraph_ex', fullgraph=True, dynamic=False)
    with pytest.raises((error, RuntimeError), match=parameter):
        compiled(*args, **kwargs)
    assert (scale.item(), tracker.item(), flag.item()) == (8.0, 0, 1.0)


def test_update_accepts_integer_factor():
    flag, _, scale, tracker = amp_state()
    ns, nt = amp_update_scale(scale, tracker, flag, 2, 0.5, 1)
    assert (ns.item(), nt.item()) == (16.0, 0)


@pytest.mark.usefixtures('reset_compile_cache')
def test_registered_stages_and_composition():
    grads, found, inverse, scale, tracker = make_inputs()
    assert cann_ops_tilelang.amp_unscale is amp_unscale
    assert cann_ops_tilelang.amp_update_scale is amp_update_scale
    assert 'loss_scale' not in dir(cann_ops_tilelang)
    registered = torch.ops.cann_ops_tilelang
    assert not hasattr(registered, 'loss_scale')
    targets = []

    def record(gm, _):
        for node in gm.graph.nodes:
            if node.op == 'call_function' and 'cann_ops_tilelang.' in str(node.target):
                targets.append(str(node.target))
        return gm.forward

    compiled = torch.compile(single_group_graph, backend=record, fullgraph=True)
    compiled(grads, found, inverse, scale, tracker)
    assert targets == ['cann_ops_tilelang.amp_unscale.default', 'cann_ops_tilelang.amp_update_scale.default']


def test_mixed_groups_share_overflow_and_update_once():
    first = torch.tensor([float('inf'), 8.0], device='npu', dtype=torch.float16)
    second = torch.tensor([16.0], device='npu', dtype=torch.bfloat16)
    found, inverse, scale, tracker = amp_state(inverse=0.25, scale=4.0, count=1)
    next_scale, next_tracker = unscale_groups_and_update(
        [[first], [second]], found, inverse, scale, tracker, 2.0, 0.5, 2
    )
    assert first[1].item() == 2.0 and second.item() == 4.0
    assert (found.item(), next_scale.item(), next_tracker.item()) == (1.0, 2.0, 0)


def test_invalid_state_leaves_grads_untouched():
    grads, found, inv, scale, tracker = make_inputs()
    with pytest.raises(ValueError):
        loss_scale(grads, found, inv, scale, tracker, growth_interval=0)
    assert (grads[0] == 16.0).all().item()


@pytest.mark.parametrize('factor', ['growth_factor', *_extra_cases('backoff_factor')])
def test_unrepresentable_factor_leaves_inputs_untouched(factor):
    grads, found, inverse, scale, tracker = make_inputs()
    grads[1][0] = float('inf')
    before = [t.clone() for t in (*grads, found, scale, tracker)]
    with pytest.raises(OverflowError):
        loss_scale(grads, found, inverse, scale, tracker, **{factor: 10**400})
    for actual, expected in zip((*grads, found, scale, tracker), before, strict=True):
        assert torch.equal(actual, expected)


@pytest.mark.parametrize('case', ['partial', 'duplicate', 'flag', 'inverse', 'scale', 'tracker', 'mixed'])
def test_overlapping_inputs_rejected_before_first_write(case):
    buf = torch.full((4,), 8.0, device='npu')
    grads = [buf[:3]]
    found, inverse, scale, tracker = amp_state()
    if case == 'partial':
        grads.append(buf[2:])
    elif case == 'duplicate':
        grads.append(grads[0])
    elif case == 'flag':
        found = buf[1:2]
    elif case == 'inverse':
        inverse = buf[2:3]
    elif case == 'scale':
        scale = buf[:1]
    elif case == 'tracker':
        tracker = buf[1:2].view(torch.int32)
    before = [t.clone() for t in (buf, found, scale, tracker)]
    with pytest.raises(ValueError, match='disjoint'):
        if case == 'mixed':
            groups = [grads, [buf.view(torch.float16)[5:7]]]
            unscale_groups_and_update(groups, found, inverse, scale, tracker)
        elif case in ('scale', 'tracker'):
            loss_scale(grads, found, inverse, scale, tracker)
        else:
            amp_unscale(grads, found, inverse)
    for actual, expected in zip((buf, found, scale, tracker), before, strict=True):
        assert torch.equal(actual, expected)


def test_update_rejects_overlapping_state_views():
    _, _, scale, tracker = amp_state()
    with pytest.raises(ValueError, match='disjoint'):
        amp_update_scale(scale, tracker, scale[:], 2.0, 0.5, 2)
    assert (scale.item(), tracker.item()) == (8.0, 0)


@torch.no_grad()
@pytest.mark.usefixtures('amp_graph_rng', 'reset_compile_cache')
def test_compile_rejects_overlapping_views_and_replays_disjoint():
    def direct_step(grads, flag, inverse, scale, tracker):
        amp_unscale(grads, flag, inverse, scale, tracker)
        return amp_update_scale(scale, tracker, flag, 2.0, 0.5, 2000)

    compiled = torch.compile(direct_step, backend='npugraph_ex', fullgraph=True, dynamic=False)
    flag, inverse, scale, tracker = amp_state()
    buf = torch.full((4,), 8.0, device='npu')
    # Directly call the compiled public entry with overlapping views (no test-helper guard).
    with pytest.raises((ValueError, RuntimeError), match='disjoint'):
        compiled([buf[:2], buf[1:3]], flag, inverse, scale, tracker)
    assert torch.equal(buf, torch.full_like(buf, 8.0))
    assert flag.item() == 0.0

    torch.compiler.reset()
    compiled_disjoint = torch.compile(direct_step, backend='npugraph_ex', fullgraph=True, dynamic=False)
    for _ in range(2):
        compiled_disjoint([buf[:2], buf[2:]], flag, inverse, scale, tracker)
    assert torch.equal(buf, torch.full_like(buf, 2.0))
    assert flag.item() == 0.0


@torch.no_grad()
def test_noncontiguous_grad_rejected_before_first_write():
    grad = torch.full((17, 17), 8.0, dtype=torch.float16, device='npu')
    flag, inverse, scale, tracker = amp_state()
    strided = grad.clone().t()
    assert not strided.is_contiguous()
    with pytest.raises(ValueError, match='contiguous'):
        amp_unscale([grad, strided], flag, inverse, scale, tracker)
    assert grad.eq(8.0).all().item() and strided.eq(8.0).all().item()
    assert flag.item() == 0.0


@torch.no_grad()
def test_contiguous_nd_gradient_and_state_views():
    grad = torch.full((120,), -8.0, dtype=torch.float16, device='npu').view(2, 3, 4, 5)
    state = torch.tensor([-1.0, 0.0, 0.5, 2.0, -1.0], device='npu')
    flag, inverse, scale = state[1:2], state[2:3], state[3:4]
    tracker = torch.zeros(1, dtype=torch.int32, device='npu')
    amp_unscale([grad], flag, inverse, scale, tracker)
    next_scale, next_tracker = amp_update_scale(scale, tracker, flag, 2.0, 0.5, 1)
    assert grad.eq(-4.0).all().item()
    assert state.cpu().tolist() == [-1.0, 0.0, 0.5, 2.0, -1.0]
    assert tracker.item() == 0
    assert (next_scale.item(), next_tracker.item()) == (4.0, 0)


@torch.no_grad()
def test_amp_stages_use_caller_bound_device():
    target = (torch.npu.current_device() + 1) % torch.npu.device_count()
    device = torch.device('npu', target)
    with torch.npu.device(device):
        grad = torch.full((1024,), 8.0, dtype=torch.float16, device=device)
        found, inv, scale, tracker = amp_state(device=device)
        amp_unscale([grad], found, inv, scale, tracker)
        assert torch.npu.current_device() == target
        next_scale, next_tracker = amp_update_scale(scale, tracker, found, 2.0, 0.5, 2)
        assert torch.npu.current_device() == target
        assert next_scale.device == next_tracker.device == device
        assert grad.eq(4.0).all().item()
        assert (found.item(), next_scale.item(), next_tracker.item()) == (0.0, 8.0, 1)


def test_amp_stages_reject_cpu_before_device_query(monkeypatch):
    from cann_ops_tilelang.optim import loss_scale as module

    def unexpected_call(*args):
        pytest.fail('CPU input reached Ascend runtime setup.')

    monkeypatch.setattr(module, 'require_ascend', unexpected_call)
    monkeypatch.setattr(torch.npu, 'current_device', unexpected_call)
    grad, flag, inverse = torch.tensor([8.0]), torch.zeros(1), torch.tensor([0.5])
    with pytest.raises(ValueError, match='same NPU'):
        amp_unscale([grad], flag, inverse)
    tracker = torch.zeros(1, dtype=torch.int32)
    with pytest.raises(ValueError, match='same NPU'):
        amp_update_scale(grad, tracker, flag, 2.0, 0.5, 2)
    assert (grad.item(), flag.item(), tracker.item()) == (8.0, 0.0, 0)


def test_amp_stages_reject_mixed_npus_before_first_write():
    if torch.npu.device_count() < 2:
        pytest.skip('Requires two visible NPUs.')
    other = (torch.npu.current_device() + 1) % torch.npu.device_count()
    foreign = torch.zeros(1, device=torch.device('npu', other))
    grad = torch.full((16,), 8.0, device='npu')
    found, inv, scale, tracker = amp_state()
    with pytest.raises(ValueError, match='same NPU'):
        amp_unscale([grad, foreign], found, inv)
    with pytest.raises(ValueError, match='same NPU'):
        amp_update_scale(scale, tracker, foreign, 2.0, 0.5, 2)
    assert grad.eq(8.0).all().item()
    assert (found.item(), scale.item(), tracker.item()) == (0.0, 8.0, 0)


def test_grad_numel_limit_rejected_before_first_write(monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from cann_ops_tilelang.optim import loss_scale as loss_scale_mod

    with FakeTensorMode():
        oversized = torch.empty((2**31,), dtype=torch.bfloat16, device='npu')
        small = torch.empty((16,), dtype=torch.bfloat16, device='npu')
        found = torch.zeros(1, dtype=torch.float32, device='npu')
        inv = torch.ones(1, dtype=torch.float32, device='npu')
        with pytest.raises(ValueError, match='2147483647'):
            amp_unscale([small, oversized], found, inv)

    # Verify the eager validation path rejects oversized tensors before writing earlier gradients.
    g0 = torch.full((8,), 8.0, dtype=torch.float16, device='npu')
    g1 = torch.full((16,), 8.0, dtype=torch.float16, device='npu')
    found = torch.zeros(1, dtype=torch.float32, device='npu')
    inv = torch.full_like(found, 0.5)
    monkeypatch.setattr(loss_scale_mod, '_MAX_GRAD_NUMEL', 10)
    with pytest.raises(ValueError, match='at most 10 elements'):
        amp_unscale([g0, g1], found, inv)
    assert g0.eq(8.0).all().item() and g1.eq(8.0).all().item() and found.item() == 0.0


@torch.no_grad()
def test_single_tensor_dispatch_consistent_for_leftover_tail(monkeypatch):
    from cann_ops_tilelang.optim import loss_scale as loss_scale_mod

    dispatched = []
    for kind in ('scalar', 'vector', 'list'):
        name = f'get_unscale_{kind}_kernel'
        original = getattr(loss_scale_mod, name)

        def record(*args, factory=original, label=kind, **kwargs):
            dispatched.append(label)
            return factory(*args, **kwargs)

        monkeypatch.setattr(loss_scale_mod, name, record)

    found = torch.zeros(1, device='npu')
    inv = torch.full_like(found, 0.5)
    single = [torch.full((128,), 8.0, dtype=torch.bfloat16, device='npu')]
    amp_unscale(single, found, inv)
    assert dispatched == ['scalar']
    assert single[0].eq(4.0).all().item()

    dispatched.clear()
    batch_plus_one = [torch.full((128,), 8.0, dtype=torch.bfloat16, device='npu') for _ in range(65)]
    amp_unscale(batch_plus_one, found, inv)
    assert dispatched == ['list', 'scalar']
    assert all(g.eq(4.0).all().item() for g in batch_plus_one)


@torch.no_grad()
@pytest.mark.parametrize(
    'sizes,dtype',
    [
        *_extra_cases(((777,) * 2, torch.float16), ((1000,) * 7, torch.bfloat16)),
        ((1023,) * _LIST_COUNT, torch.bfloat16),
        ((4097,) * _LIST_COUNT, torch.float32),
        ((1023, 1000, 777), torch.bfloat16),
        ((13, 50, 25), torch.float16),
        *_extra_cases(
            ((1048576, 17, 13, 50, 25), torch.bfloat16),
            ((65536, 4097, 257, 19), torch.float32),
            ((5376, 5376), torch.bfloat16),
        ),
        *_extra_cases(((128256,) * 64, torch.bfloat16), level=2),
    ],
)
def test_aligned_list_preserves_guards_and_detects_nonfinite(sizes, dtype):
    pad = 16
    backings = [torch.full((n + 2 * pad,), 123.0, dtype=dtype, device='npu') for n in sizes]
    grads = [b[pad:-pad] for b in backings]
    assert all(g.data_ptr() % 32 == 0 for g in grads)
    found = torch.zeros(1, device='npu')
    inverse = torch.full_like(found, 0.5)
    for index, pos, value in ((None, 0, 0), (len(grads) - 1, -1, float('nan')), (0, 0, -float('inf'))):
        for grad in grads:
            grad.fill_(8.0)
        found.zero_()
        if index is not None:
            grads[index][pos] = value
        amp_unscale(grads, found, inverse)
        assert found.item() == float(index is not None)
        for i, backing in enumerate(backings):
            expected = torch.full((sizes[i] + 2 * pad,), 123.0, dtype=dtype)
            expected[pad:-pad].fill_(4.0)
            if i == index:
                expected[pad:-pad][pos] = value
            torch.testing.assert_close(backing.cpu(), expected, rtol=0, atol=0, equal_nan=True)


def test_uniform_list_tile_uses_wider_transfers_when_cores_stay_busy():
    from cann_ops_tilelang.optim.loss_scale import _select_list_tile

    cores = 32
    for n in (128256, 85760):
        tile = _select_list_tile([n] * 64, 'bfloat16', cores)
        assert 8192 <= tile <= 16384 and tile % 64 == 0 and n % tile == 0
        assert 64 * (n // tile) >= cores
    # The widest block already leaves only a 256-element tail.
    assert _select_list_tile([1048832] * 64, 'bfloat16', cores) == 16384
    assert _select_list_tile([5376] * 64, 'bfloat16', cores) == 256
    assert _select_list_tile([8448] * 64, 'float32', cores) == 256
    assert _select_list_tile([128256] * 2, 'bfloat16', cores) == 256


_LIST_LAUNCH_CASES = [
    pytest.param((1023,) * _LIST_COUNT, 1, id='equal-1023'),
    *_extra_cases(pytest.param((1023, 1000, 777), 1, id='mixed')),
    pytest.param((4160, 4160), 2, id='split-4096-plus-64'),
    *_extra_cases(
        pytest.param((1000,) * 7, 1, id='equal-1000'),
        pytest.param((13, 50, 25), 1, id='tiny'),
        pytest.param((1048576, *range(13, 12 + _LIST_COUNT)), 1, id='large-and-tiny'),
        level=2,
    ),
]


def _list_unscale_inputs(sizes):
    grads = [torch.full((n,), 8.0, dtype=torch.bfloat16, device='npu') for n in sizes]
    found = torch.zeros(1, device='npu')
    return grads, found, torch.full_like(found, 0.5)


@torch.no_grad()
@pytest.mark.parametrize('sizes,launches', _LIST_LAUNCH_CASES)
def test_list_unscale_launch_count(sizes, launches, monkeypatch):
    from cann_ops_tilelang.optim import loss_scale as module

    batches = []

    def record(kernel, inv_scale, found_inf, *batch):
        _run_amp_kernel(kernel, inv_scale, found_inf, *batch)
        batches.append(tuple(grad.numel() for grad in batch))

    monkeypatch.setattr(module, '_run_amp_kernel', record)
    grads, found, inverse = _list_unscale_inputs(sizes)
    amp_unscale(grads, found, inverse)
    assert len(batches) == launches
    assert batches == ([sizes] if launches == 1 else [(4096, 4096), (64, 64)])
    assert found.item() == 0.0
    assert all(grad.eq(4.0).all().item() for grad in grads)


@pytest.mark.benchmark
@torch.no_grad()
@pytest.mark.parametrize('sizes,launches', _LIST_LAUNCH_CASES)
def test_list_unscale_device_launch_count(sizes, launches, tmp_path):
    import csv

    from torch_npu import profiler

    grads, found, inverse = _list_unscale_inputs(sizes)
    with profiler.profile(
        activities=[profiler.ProfilerActivity.NPU],
        schedule=profiler.schedule(wait=0, warmup=1, active=1, repeat=1),
        on_trace_ready=profiler.tensorboard_trace_handler(str(tmp_path)),
    ) as prof:
        for _ in range(2):
            amp_unscale(grads, found, inverse)
            torch.npu.synchronize()
            prof.step()
    traces = list(tmp_path.rglob('kernel_details.csv'))
    assert len(traces) == 1, f'Expected one kernel_details.csv under {tmp_path}, found {traces}'
    with traces[0].open() as fh:
        names = [row['Name'] for row in csv.DictReader(fh) if 'unscale' in row['Name'].lower()]
    assert len(names) == launches, names
    expected = 'unscale_list_kernel' if launches == 1 else 'unscale_list_direct_kernel'
    assert all(expected in name for name in names), names


@torch.no_grad()
@pytest.mark.parametrize('dtype', _VIEW_DTYPES)
def test_bucket_unscale_rechecks_current_storage(dtype):
    bucket = torch.full((2080,), 8.0, dtype=dtype, device='npu')
    grads = [bucket[16:1040].view(32, 32), bucket[1040:-16]]
    states = amp_state(inverse=0.25)
    _, flat, sizes, _ = _prepare_unscale(grads, *states)
    assert sizes == [2048] and flat[0].data_ptr() == grads[0].data_ptr()
    guards = save_version_guards([bucket])
    amp_unscale(grads, *states)
    assert_version_changes(guards, [len(grads)])
    assert bucket[16:-16].eq(2.0).all().item()
    assert bucket[:16].eq(8.0).all().item() and bucket[-16:].eq(8.0).all().item()

    # Reusing the same list and tensor objects must not reuse the previous storage span.
    independent = torch.full_like(bucket, 12.0)
    grads[1].set_(independent[1040:-16])
    _, flat, sizes, _ = _prepare_unscale(grads, *states)
    assert sizes == [1024, 1024] and flat[1].data_ptr() == grads[1].data_ptr()
    amp_unscale(grads, *states)
    assert grads[0].eq(0.5).all().item() and grads[1].eq(3.0).all().item()
    assert bucket[1040:-16].eq(2.0).all().item() and states[0].item() == 0.0


@torch.no_grad()
def test_bucket_checks_last_slice_against_state_before_writing():
    bucket = torch.full((2048,), 8.0, device='npu')
    flag, inv, _, tracker = amp_state()
    with pytest.raises(ValueError, match='disjoint'):
        amp_unscale(list(bucket.chunk(2)), flag, inv, bucket[-1:], tracker)
    assert bucket.eq(8.0).all().item() and flag.item() == 0.0


@torch.no_grad()
def test_packed_unaligned_tail_preserves_bucket_guard():
    bucket = torch.full((64 * 1023 + 16,), 8.0, dtype=torch.bfloat16, device='npu')
    bucket[-16:] = 123.0
    grads = list(bucket[:-16].view(64, 1023).unbind())
    assert any(g.data_ptr() % 32 != 0 for g in grads)
    grads[-1][-1] = float('nan')
    found = torch.zeros(1, device='npu')
    amp_unscale(grads, found, torch.full_like(found, 0.5))
    assert found.item() == 1.0
    assert bucket[:-17].eq(4.0).all().item()
    assert torch.isnan(bucket[-17]).item()
    assert bucket[-16:].eq(123.0).all().item()


def _amp_graph_step(grads, flag, inverse, scale, tracker, interval, cann):
    flag.zero_()
    torch.reciprocal(scale, out=inverse)
    if cann:
        cann_unscale(grads, flag, inverse)
        cann_update_scale(scale, tracker, flag, 2.0, 0.5, interval)
    else:
        amp_unscale(grads, flag, inverse, scale, tracker)
        new_scale, new_tracker = amp_update_scale(scale, tracker, flag, 2.0, 0.5, interval)
        scale.copy_(new_scale)
        tracker.copy_(new_tracker)


def _capture_amp_replay(args, backend, *, interval=2, cann=False):
    if backend == 'npugraph_ex':
        compiled = torch.compile(_amp_graph_step, backend=backend, fullgraph=True, dynamic=False)
        replay = partial(compiled, *args, interval, cann)
        replay()
    else:
        step = partial(_amp_graph_step, *args, interval, cann)
        step()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            step()
        replay = graph.replay
    torch.npu.synchronize()
    return replay


@torch.no_grad()
@pytest.mark.parametrize(
    'sizes',
    [
        pytest.param((1023,) * _LIST_COUNT, id='equal-1023'),
        *_extra_cases(pytest.param((1023, 1000, 777), id='mixed')),
        *_extra_cases(pytest.param((1000,) * 7, id='equal-1000'), level=2),
    ],
)
@pytest.mark.parametrize('backend', ['npugraph_ex', 'native'])
@pytest.mark.usefixtures('amp_graph_rng', 'reset_compile_cache')
def test_list_tail_graph_replay(sizes, backend):
    grads = [torch.full((n,), 8.0, dtype=torch.bfloat16, device='npu') for n in sizes]
    found = torch.zeros(1, device='npu')
    inverse = torch.empty_like(found)
    scale = torch.full_like(found, 16.0)
    tracker = torch.zeros(1, dtype=torch.int32, device='npu')
    args = (grads, found, inverse, scale, tracker)
    replay = _capture_amp_replay(args, backend)
    if backend == 'npugraph_ex':
        _, names = profile_graph_call(replay)
        assert 'acl_graph_replay' in names and not {'acl_graph_capture', 'fx_run_eagerly'}.intersection(names)
    scale.fill_(16.0)
    tracker.zero_()

    # The steps after backoff and growth must each consume the new scale.
    for bad, grad_value, state in ((True, 0.5, (8, 0)), (False, 1, (8, 1)), (False, 1, (16, 0)), (False, 0.5, (16, 1))):
        for grad in grads:
            grad.fill_(8.0)
        expected = torch.full((sum(sizes),), grad_value, dtype=torch.bfloat16)
        if bad:
            value = float('inf') if backend == 'npugraph_ex' else float('nan')
            grads[-1][-1] = value
            expected[-1] = value
        replay()
        torch.npu.synchronize()
        assert found.item() == float(bad)
        assert (scale.item(), tracker.item()) == state
        torch.testing.assert_close(torch.cat(grads).cpu(), expected, rtol=0, atol=0, equal_nan=True)


def test_adjacent_disjoint_views_and_empty_gradient():
    buf = torch.full((4,), 8.0, device='npu')
    found = torch.zeros(1, device='npu')
    amp_unscale([buf[2:], buf[:0], buf[:2]], found, torch.full_like(found, 0.5))
    assert torch.equal(buf, torch.full_like(buf, 4.0))
    assert found.item() == 0.0


@torch.no_grad()
@pytest.mark.parametrize('sizes', [(333, 1), *_extra_cases((1024, 1024))])
@pytest.mark.usefixtures('amp_graph_rng', 'reset_compile_cache')
def test_compile(sizes):
    grads, found, inv, scale, tracker = make_inputs(sizes)
    compiled = torch.compile(single_group_graph, backend='npugraph_ex', fullgraph=True, dynamic=False)
    events = []
    for bad in (False, True, False, True):
        grads[0].fill_(16.0)
        grads[1].fill_(float('inf') if bad else -8.0)
        found.zero_()
        (new_scale, new_tracker), names = profile_graph_call(compiled, grads, found, inv, scale, tracker, 2.0, 0.5, 2)
        events.append([names.get(k, 0) for k in ('acl_graph_capture', 'acl_graph_replay', 'fx_run_eagerly')])
        assert torch.all(grads[0] == 2.0).item()
        assert (grads[1] == (float('inf') if bad else -1.0)).all().item()
        assert found.item() == bad
        assert new_scale.item() == (4.0 if bad else 16.0)
        assert new_tracker.item() == 0
        del new_scale, new_tracker
    assert any(capture for capture, _, _ in events)
    assert any(replay and not capture for capture, replay, _ in events[1:])
    assert all(eager == 0 for _, _, eager in events)
    fresh = [torch.full_like(g, 12.0) for g in grads]
    found.zero_()
    inv.fill_(0.5)
    tracker.zero_()
    (new_scale, new_tracker), counts = profile_graph_call(compiled, fresh, found, inv, scale, tracker, 2.0, 0.5, 2)
    assert counts.get('acl_graph_replay', 0) > 0 and counts.get('fx_run_eagerly', 0) == 0
    assert all(torch.all(g == 6.0).item() for g in fresh)
    assert torch.all(grads[0] == 2.0).item()
    assert (found.item(), new_scale.item(), new_tracker.item()) == (0.0, 8.0, 1)


def test_multiple_groups_and_unaligned_view():
    # The first group signals an overflow. All later groups must still be unscaled.
    xs = [torch.full((64,), float(i + 1)) for i in range(65)]
    xs[0][0] = float('nan')
    storage = torch.arange(66, dtype=torch.float32).npu()
    grads = [x.npu() for x in xs] + [storage[1:-1]]
    flag = torch.zeros(1, device='npu')
    amp_unscale(grads, flag, torch.full_like(flag, 0.375))
    for x, grad in zip(xs, grads[:-1], strict=True):
        torch.testing.assert_close(grad.cpu(), x * 0.375, rtol=0, atol=0, equal_nan=True)
    expected = torch.arange(66, dtype=torch.float32)
    expected[1:-1] *= 0.375
    torch.testing.assert_close(storage.cpu(), expected, rtol=0, atol=0)
    assert flag.item() == 1.0


@torch.no_grad()
@pytest.mark.parametrize('dtype', _VIEW_DTYPES)
def test_single_element_inverse_preserves_gradient_shapes(dtype):
    grads = [
        torch.tensor(8.0, device='npu', dtype=dtype),
        torch.tensor([8.0, -4.0], device='npu', dtype=dtype),
        torch.empty(0, device='npu', dtype=dtype),
    ]
    inv = torch.full((1, 1, 1), 0.25, device='npu')
    found = torch.tensor([2.0], device='npu')
    scale = torch.tensor([8.0], device='npu')
    tracker = torch.zeros(1, device='npu', dtype=torch.int32)
    scale_out, tracker_out = loss_scale(grads, found, inv, scale, tracker)
    for grad, expected in zip(grads, (torch.tensor(2.0), torch.tensor([2.0, -1.0]), torch.empty(0)), strict=True):
        torch.testing.assert_close(grad.cpu(), expected.to(dtype), rtol=0, atol=0)
    assert (found.item(), scale_out.item(), tracker_out.item()) == (2.0, 4.0, 0)


@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
def test_scaled_backward_unscale_matches_unscaled_grad(dtype):
    # Reference: direct backward on loss = w^2 at w = 3 gives grad = 6.
    w_ref = torch.tensor([3.0], device='npu', dtype=dtype, requires_grad=True)
    (w_ref * w_ref).sum().backward()
    assert w_ref.grad.item() == 6.0

    # Dynamic AMP flow: scale loss by 8 before backward (grad = 48), then unscale by 1/8 -> 6.
    w = torch.tensor([3.0], device='npu', dtype=dtype, requires_grad=True)
    scale = torch.full((1,), 8.0, device='npu', dtype=torch.float32)
    tracker = torch.zeros(1, device='npu', dtype=torch.int32)
    found_inf = torch.zeros_like(scale)
    loss = (w * w).sum()
    (loss * scale).backward()
    assert w.grad.item() == 48.0

    with torch.no_grad():
        inv_scale = scale.reciprocal()
        amp_unscale([w.grad], found_inf, inv_scale, scale, tracker)
        next_scale, next_tracker = amp_update_scale(scale, tracker, found_inf, 2.0, 0.5, 2)
    torch.testing.assert_close(w.grad.cpu(), w_ref.grad.cpu(), rtol=0, atol=0)
    assert (found_inf.item(), next_scale.item(), next_tracker.item()) == (0.0, 8.0, 1)


@torch.no_grad()
@pytest.mark.parametrize('dtype,exponent,precision', [(torch.float16, 15, 11), (torch.bfloat16, 127, 8)])
def test_scale_at_output_rounding_boundary(dtype, exponent, precision):
    scale = torch.tensor([2.0**exponent], device='npu', dtype=dtype)
    tracker = torch.zeros(1, device='npu', dtype=torch.int32)
    found = torch.zeros_like(scale)
    for adjustment in (-1, 0, 1):
        growth = 2.0 - 2.0 ** (-precision) + adjustment * 2.0 ** (-23)
        next_scale, next_tracker = amp_update_scale(scale, tracker, found, growth, 0.5, 1)
        product = scale.cpu().float() * growth
        expected = torch.where(product.isfinite(), product, scale.cpu().float()).to(dtype)
        torch.testing.assert_close(next_scale.cpu(), expected, rtol=0, atol=0)
        assert next_tracker.item() == 0


@torch.no_grad()
def test_repeated_list_validation_after_replacing_storage():
    storage = torch.arange(1025, device='npu', dtype=torch.float32)
    grads = [torch.ones(1024, device='npu'), storage[1:]]
    found, inv, scale, tracker = amp_state()
    for _ in range(3):
        loss_scale(grads, found, inv, scale, tracker)
    original = grads[0].cpu()
    grads[-1].data = torch.ones(1024, device='npu', dtype=torch.float16)
    with pytest.raises(TypeError):
        loss_scale(grads, found, inv, scale, tracker)
    torch.testing.assert_close(grads[0].cpu(), original, rtol=0, atol=0)


@torch.no_grad()
def test_fp32_factor_bits_at_both_entries():
    for value, found, growth, backoff, expected in (
        (8.0, 1.0, 2.0, 0.0, 0.0),
        (8.0, 1.0, 2.0, -0.0, -0.0),
        (8.0, 1.0, 2.0, 0.0, 0.0),
        (2.0**-100, 0.0, 2.0**128, 0.5, 2.0**-100),
        (2.0**100, 1.0, 2.0, 2.0**-160, 0.0),
        (1.0 + 2.0**-23, 0.0, 1.0 + 2.0**-24, 0.5, 1.0 + 2.0**-23),
    ):
        scale = torch.tensor([value], device='npu')
        flag = torch.tensor([found], device='npu')
        tracker = torch.zeros(1, dtype=torch.int32, device='npu')
        grad = torch.ones(64, device='npu')
        for new_scale, new_tracker in (
            amp_update_scale(scale, tracker, flag, growth, backoff, 1),
            loss_scale([grad], flag, torch.ones_like(scale), scale, tracker, growth, backoff, 1),
        ):
            assert new_scale.cpu().view(torch.int32).item() == torch.tensor([expected]).view(torch.int32).item()
            assert new_tracker.item() == 0


def observe_list_cores(monkeypatch):
    from cann_ops_tilelang.optim import loss_scale as module

    launches = []
    factory = module.get_unscale_list_kernel

    def record(*args):
        launches.append(args[3])
        return factory(*args)

    monkeypatch.setattr(module, 'get_unscale_list_kernel', record)
    return launches


@torch.no_grad()
def test_active_device_core_override(monkeypatch):
    detected = get_num_ai_cores()
    launches = observe_list_cores(monkeypatch)
    try:
        grads = [torch.ones(64, device='npu') for _ in range(16)]
        flag = torch.zeros(1, device='npu')
        tracker = torch.zeros(1, dtype=torch.int32, device='npu')
        for cube in (detected, 1, detected):
            set_num_ai_cores(cube)
            scale, count = loss_scale(grads, flag, torch.ones_like(flag), torch.ones_like(flag), tracker)
            assert launches[-1] == min(len(grads), get_num_vector_cores())
            assert scale.item() == 1.0 and count.item() == 1
    finally:
        reset_runtime_config()


def _exercise_env_overrides(env, default, exercise):
    for override in ('1', '2', None):
        if override is None:
            env.delenv('OPS_TILELANG_NUM_VECTOR_CORES')
        else:
            env.setenv('OPS_TILELANG_NUM_VECTOR_CORES', override)
        clear_runtime_caches()
        exercise(int(override) if override else default, True)


@pytest.mark.usefixtures('amp_graph_rng', 'reset_compile_cache')
def test_compiled_unscale_observes_core_changes(monkeypatch):
    launches = observe_list_cores(monkeypatch)
    gradients = [torch.ones(64, device='npu') for _ in range(8)]
    flag = torch.zeros(1, device='npu')
    inverse = torch.full_like(flag, 0.5)
    compiled = torch.compile(amp_unscale, backend='npugraph_ex', fullgraph=True, dynamic=False)

    def exercise(cores, capture):
        launches.clear()
        counts = []
        for _ in range(2):
            for grad in gradients:
                grad.fill_(8)
            _, events = profile_graph_call(compiled, gradients, flag, inverse)
            assert not events.get('fx_run_eagerly') and events.get('acl_graph_replay', 0)
            counts.append(events.get('acl_graph_capture', 0))
            assert flag.item() == 0 and all(grad.eq(4).all().item() for grad in gradients)
        assert bool(counts[0]) == capture and counts[1] == 0
        assert (launches and all(n == cores for n in launches)) if capture else not launches

    with monkeypatch.context() as env:
        try:
            env.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
            reset_runtime_config()
            default = min(len(gradients), get_num_vector_cores())
            exercise(default, True)
            set_num_ai_cores(1)
            exercise(2, True)
            set_num_ai_cores(1)
            exercise(2, False)
            with pytest.raises(ValueError):
                set_num_ai_cores(0)
            exercise(2, False)
            reset_runtime_config()
            exercise(default, True)
            _exercise_env_overrides(env, default, exercise)
        finally:
            env.undo()
            reset_runtime_config()
            clear_runtime_caches()


def test_concurrent_scalar_specializations():
    ready = Barrier(2)

    def worker(growth):
        with torch.no_grad(), torch.npu.stream(torch.npu.Stream()):
            scale = torch.full((1,), 8.0, device='npu')
            flag = torch.zeros_like(scale)
            tracker = torch.zeros(1, dtype=torch.int32, device='npu')
            amp_update_scale(scale, tracker, flag, growth, 0.5, 1)
            ready.wait(timeout=90)
            outputs = [amp_update_scale(scale, tracker, flag, growth, 0.5, 1) for _ in range(48)]
            torch.npu.current_stream().synchronize()
            return [(s.item(), t.item()) for s, t in outputs]

    with ThreadPoolExecutor(max_workers=2) as pool:
        low, high = pool.map(worker, (2.0, 4.0))
    assert low == [(16.0, 0)] * 48
    assert high == [(32.0, 0)] * 48


@pytest.mark.usefixtures('amp_graph_rng', 'reset_compile_cache')
def test_fixed_sign_graph_snapshots():
    def positive(grads, flag, inverse, scale, tracker):
        return single_group_graph(grads, flag, inverse, scale, tracker, 0.0, 0.0, 1)

    def negative(grads, flag, inverse, scale, tracker):
        return single_group_graph(grads, flag, inverse, scale, tracker, -0.0, -0.0, 1)

    flag, inverse, scale, tracker = amp_state(inverse=1.0)
    grads = [torch.ones(1024, device='npu')]
    for fn, expected_bits in ((positive, 0), (negative, -(2**31))):
        graph = torch.compile(fn, backend='npugraph_ex', fullgraph=True, dynamic=False)
        for found in (0, 1, 0):
            flag.fill_(found)
            result, count = graph(grads, flag, inverse, scale, tracker)
            assert result.view(torch.int32).item() == expected_bits and count.item() == 0


@pytest.mark.usefixtures('amp_graph_rng', 'reset_compile_cache')
def test_keep_graph_results_after_replay():
    def step(grads, flag, inverse, scale, tracker):
        return single_group_graph(grads, flag, inverse, scale, tracker, 2.0, 0.5, 2)

    graph = torch.compile(step, backend='npugraph_ex', fullgraph=True, dynamic=False)
    grads = [torch.ones(1024, device='npu')]
    flag = torch.zeros(1, device='npu')
    scale = torch.empty_like(flag)
    inverse = torch.ones_like(flag)
    tracker = torch.zeros(1, device='npu', dtype=torch.int32)
    snapshots = []
    for value, overflow in ((8.0, 0), (16.0, 1), (24.0, 0), (32.0, 1)):
        scale.fill_(value)
        flag.fill_(overflow)
        new_scale, new_tracker = graph(grads, flag, inverse, scale, tracker)
        snapshots.append((new_scale.clone(), new_tracker.clone()))
    assert [(s.item(), t.item()) for s, t in snapshots] == [(8.0, 1), (8.0, 0), (24.0, 1), (16.0, 0)]


@pytest.mark.parametrize('dtype', _VIEW_DTYPES)
def test_aligned_list_and_offset_view(dtype):
    roots = [torch.empty(1088, dtype=dtype, device='npu') for _ in range(64)]
    flag, inv, scale, tracker = amp_state(inverse=0.25)
    # Include both sides of a group boundary as well as the final, offset gradient.
    for bad_index, offset in ((None, 0), (0, 0), (31, 0), (32, 0), (56, 0), (63, 1)):
        grads = []
        expected = []
        for j, backing in enumerate(roots):
            start = 32 + (offset if j == 63 else 0)
            backing.fill_(13.0)
            stop = start + 1024
            grad = backing[start:stop]
            grad.fill_(2 + j)
            if j == bad_index:
                grad[0] = -float('inf')
            grads.append(grad)
            expected.append((start, stop, (grad.cpu().float() * 0.25).to(dtype)))
        flag.zero_()
        new_scale, new_tracker = loss_scale(grads, flag, inv, scale, tracker, 2.0, 0.5, 1)
        bad = bad_index is not None
        assert (new_scale.item(), new_tracker.item(), flag.item()) == (4.0 if bad else 16.0, 0, float(bad))
        for backing, (start, stop, reference) in zip(roots, expected, strict=True):
            data = backing.cpu()
            torch.testing.assert_close(data[start:stop], reference, rtol=0, atol=0)
            assert torch.all(data[:start] == 13.0) and torch.all(data[stop:] == 13.0)


class SavedVersionProbe(torch.autograd.Function):
    @staticmethod
    def forward(ctx, anchor, tensor):
        ctx.save_for_backward(tensor)
        return anchor.view_as(anchor)


@torch.enable_grad()
def save_version_guards(tensors):
    anchor = torch.ones((), requires_grad=True)
    return [SavedVersionProbe.apply(anchor, tensor) for tensor in tensors]


def assert_version_changes(guards, expected):
    for guard, delta in zip(guards, expected, strict=True):
        if delta == 0:
            assert len(guard.grad_fn.saved_tensors) == 1
            continue
        # Autograd reports both counters when unpacking a saved tensor modified in place.
        with pytest.raises(RuntimeError, match='modified by an inplace operation') as error:
            tuple(guard.grad_fn.saved_tensors)
        versions = re.search(r'version (\d+); expected version (\d+)', str(error.value))
        assert versions is not None
        assert int(versions[1]) - int(versions[2]) == delta


@pytest.mark.parametrize('shared', [False, True])
def test_mutation_versions_for_gradient_lists(shared):
    base = torch.full((64, 128), 8.0, device='npu')
    grads = list(base.unbind()) if shared else [row.clone() for row in base.unbind()]
    _, flag, inverse, scale, tracker = make_inputs()
    tensors = [*grads, flag, inverse, scale, tracker]
    guards = save_version_guards(tensors)
    new_scale, new_tracker = loss_scale(grads, flag, inverse, scale, tracker, 2.0, 0.5, 3)
    assert_version_changes(guards, [64 if shared else 1] * 64 + [1, 0, 0, 0])
    assert all((g == 1.0).all().item() for g in grads)
    assert (flag.item(), new_scale.item(), new_tracker.item()) == (0.0, 8.0, 2)


@pytest.mark.parametrize('dtype', _VIEW_DTYPES)
def test_unaligned_gradient_views_preserve_sentinels(dtype):
    reference = torch.arange(1, 65, dtype=torch.float32).to(dtype).view(64, 1).expand(64, 1024)
    backing = torch.full((64, 1026), -19.0, dtype=dtype, device='npu')
    grads = list(backing[:, 1:-1].unbind())
    flag, inverse, scale, tracker = amp_state(inverse=0.25, count=1)
    assert all(g.data_ptr() % 32 != 0 for g in grads)
    for row, column in ((None, None), (0, 0), (32, 512), (63, 1023)):
        backing[:, 1:-1].copy_(reference * 4)
        expected = torch.full((64, 1026), -19.0, dtype=dtype)
        expected[:, 1:-1].copy_(reference)
        flag.zero_()
        if row is not None:
            grads[row][column] = float('inf')
            expected[row, 1 + column] = float('inf')
        new_scale, new_tracker = loss_scale(grads, flag, inverse, scale, tracker, 2.0, 0.5, 2)
        assert torch.equal(backing.cpu(), expected)
        assert (flag.item(), new_scale.item(), new_tracker.item()) == (
            (1.0, 4.0, 0) if row is not None else (0.0, 16.0, 0)
        )


@pytest.mark.parametrize('enabled', [False, True])
def test_gradient_list_dispatch_preserves_autograd(enabled):
    grads, found, inv, scale, tracker = make_inputs((1024, 1024))
    grads[-1].requires_grad_()
    scale.requires_grad_()
    mutated = [*grads, found]
    guards = save_version_guards(mutated)

    with torch.set_grad_enabled(enabled):
        next_scale, next_tracker = loss_scale(grads, found, inv, scale, tracker, growth_interval=2)
        assert_version_changes(guards, [1, 1, 1])
        assert next_scale.requires_grad == enabled
        assert (found.item(), next_scale.item(), next_tracker.item()) == (0.0, 16.0, 0)
        assert grads[-1].detach().eq(-1.0).all().item()
        if enabled:
            with pytest.raises(RuntimeError, match='no autograd formula'):
                next_scale.sum().backward()


@torch.no_grad()
@pytest.mark.parametrize(
    'count,size,dtype',
    [*_extra_cases((1, 1048576, torch.float16), level=2), (_LIST_COUNT, 1024, torch.bfloat16)],
)
def test_repeated_intervals_with_fresh_state(count, size, dtype):
    gradients = [torch.empty(size, dtype=dtype, device='npu') for _ in range(count)]
    flag, inverse, scale, tracker = amp_state(inverse=0.25, count=1)
    outputs = []
    for trial, interval in enumerate((2, 3) * 4):
        for gradient in gradients:
            gradient.fill_(8.0)
        if trial == 5:
            gradients[-1][-1] = float('inf')
        flag.zero_()
        new_scale, new_tracker = loss_scale(gradients, flag, inverse, scale, tracker, 2.0, 0.5, interval)
        expected = (4.0, 0) if trial == 5 else ((16.0, 0) if interval == 2 else (8.0, 2))
        outputs.append((new_scale, new_tracker, expected))
        assert flag.item() == (trial == 5)
        for index, gradient in enumerate(gradients):
            assert gradient[:-1].eq(2.0).all().item()
            assert gradient[-1].item() == (float('inf') if trial == 5 and index == count - 1 else 2.0)
    assert all((s.item(), t.item()) == expected for s, t, expected in outputs)


@torch.no_grad()
def test_regular_unscale_rebinds_inputs_on_another_stream():
    streams = (torch.npu.current_stream(), torch.npu.Stream())
    samples = []
    for stream, value, overflow in zip(
        (streams[0], streams[1], streams[0]), (8.0, 16.0, 32.0), (False, True, False), strict=True
    ):
        with torch.npu.stream(stream):
            grads = [torch.full((1024,), value, dtype=torch.float16, device='npu') for _ in range(64)]
            if overflow:
                grads[-1][-1] = float('inf')
            flag, inverse, scale, tracker = amp_state(inverse=0.25, scale=value)
            result, count = loss_scale(grads, flag, inverse, scale, tracker, growth_interval=1)
            samples.append((grads, flag, result, count, value, overflow))
    for stream in streams:
        stream.synchronize()
    for grads, flag, result, count, value, overflow in samples:
        expected = torch.full((64, 1024), value * 0.25, dtype=torch.float16)
        if overflow:
            expected[-1, -1] = float('inf')
        assert torch.equal(torch.stack(grads).cpu(), expected)
        assert (flag.item(), result.item(), count.item()) == (float(overflow), value * (0.5 if overflow else 2.0), 0)


@torch.no_grad()
def test_regular_list_sets_only_the_supplied_flag_element():
    grads = [torch.full((1024,), 8.0, device='npu') for _ in range(64)]
    inverse = torch.full((1,), 0.5, device='npu')
    sentinel_bits = 0x7FC12345
    backing = torch.tensor([3, sentinel_bits, 7], dtype=torch.int32, device='npu')
    flag = backing[1:2].view(torch.float32)
    amp_unscale(grads, flag, inverse)
    assert backing.tolist() == [3, sentinel_bits, 7]
    grads[-1][-1] = float('-inf')
    amp_unscale(grads, flag, inverse)
    assert backing.tolist() == [3, 0x3F800000, 7]
    assert grads[0][0].item() == 2.0


@torch.no_grad()
@pytest.mark.parametrize('count,size', [*_extra_cases((1, 1048576), level=2), (_LIST_COUNT, 1024)])
def test_regular_unscale_rechecks_scalar_inputs_before_writing(count, size):
    grads = [torch.full((size,), 8.0, device='npu') for _ in range(count)]
    found, inv, scale, tracker = amp_state(inverse=1.0)
    amp_unscale(grads, found, inv, scale, tracker)
    inv.fill_(0.5)

    with pytest.raises(TypeError):
        amp_unscale(grads, found, inv, scale, tracker.float())
    with pytest.raises(ValueError):
        amp_unscale(grads, found, inv, scale.view(1, 1), tracker)
    with pytest.raises(ValueError, match='disjoint'):
        amp_unscale(grads, found, inv, torch.from_dlpack(grads[-1][-1:]), tracker)
    assert all(grad.eq(8).all().item() for grad in grads)
    assert found.item() == 0

    amp_unscale(grads, found, inv)
    assert all(grad.eq(4).all().item() for grad in grads)


@torch.no_grad()
@pytest.mark.parametrize('alias', ['partial_dlpack', 'duplicate_after_group_switch', 'state'])
def test_warm_list_rechecks_storage(alias):
    grads = [torch.full((1024,), 8.0, device='npu') for _ in range(64)]
    flag, inverse, scale, tracker = amp_state(inverse=1.0)
    for _ in range(3):
        amp_unscale(grads, flag, inverse, scale, tracker)
    if alias == 'duplicate_after_group_switch':
        amp_unscale(grads, flag, inverse)
    inverse.fill_(0.5)

    if alias == 'state':
        for bad_scale in (torch.from_dlpack(grads[23][:1]), torch.from_dlpack(inverse)):
            with pytest.raises(ValueError, match='disjoint'):
                amp_unscale(grads, flag, inverse, bad_scale, tracker)
        scale, tracker = scale.clone(), tracker.clone()
    else:
        backing = torch.full((2048,), 8.0, device='npu')
        grads[12] = torch.from_dlpack(backing[:1024])
        offset = 1 if alias == 'partial_dlpack' else 0
        stop = offset + 1024
        grads[13] = torch.from_dlpack(backing[offset:stop])
        assert grads[13].data_ptr() == grads[12].data_ptr() + offset * backing.element_size()
        with pytest.raises(ValueError, match='disjoint'):
            amp_unscale(grads, flag, inverse, scale, tracker)
        grads[13] = torch.from_dlpack(backing[1024:])
    assert flag.item() == 0 and all(g.eq(8).all().item() for g in grads)
    amp_unscale(grads, flag, inverse, scale, tracker)
    assert all(g.eq(4).all().item() for g in grads)


@torch.no_grad()
def test_regular_unscale_releases_exported_arguments_and_rebinds_storage():
    import gc
    import weakref

    grads = [torch.full((1024,), 8.0, device='npu') for _ in range(64)]
    found = torch.zeros(1, device='npu')
    inv = torch.ones_like(found)
    for _ in range(3):
        amp_unscale(grads, found, inv)
    saved = grads[-1].detach()
    new = torch.full_like(saved, 12.0)
    grads[-1].set_(new)
    inv.fill_(0.5)
    amp_unscale(grads, found, inv)
    assert new.eq(6.0).all().item() and saved.eq(8.0).all().item()
    amp_unscale(grads, found, inv)
    weak_grad = weakref.ref(grads[0])
    weak_storage = weakref.ref(grads[0].untyped_storage())
    del grads
    torch.npu.current_stream().synchronize()
    gc.collect()
    assert weak_grad() is None and weak_storage() is None


def test_unscale_public_dispatch_preserves_saved_tensor_versions():
    grads = [torch.full((1024,), 8.0, device='npu', requires_grad=True) for _ in range(64)]
    flag = torch.zeros(1, device='npu')
    inverse = torch.full_like(flag, 0.5)
    saved = grads[-1].square().sum()
    guards = save_version_guards((*grads, flag))
    with torch.no_grad():
        torch.ops.cann_ops_tilelang.amp_unscale.default(grads, flag, inverse)
    assert_version_changes(guards, [1] * 65)
    assert grads[-1][0].item() == 4.0
    with pytest.raises(RuntimeError, match='modified by an inplace operation'):
        saved.backward()


@torch.no_grad()
def test_regular_unscale_checks_resized_backing_storage():
    grads = [torch.full((1024,), 8.0, dtype=torch.bfloat16, device='npu') for _ in range(64)]
    flag = torch.zeros(1, device='npu')
    inv = torch.ones_like(flag)
    for _ in range(3):
        amp_unscale(grads, flag, inv)

    # Keep the original tensor shape and change its backing capacity.
    owner = grads[-1]
    backing = owner.untyped_storage()
    backing.resize_(4096)
    owner.fill_(8)
    # Rebind another 1024-element gradient to an overlapping, offset slice.
    other = torch.empty(0, dtype=owner.dtype, device=owner.device).set_(backing, 1, (1024,), (1,))
    grads[-2] = torch.from_dlpack(other)
    inv.fill_(0.5)
    with pytest.raises(ValueError, match='disjoint'):
        amp_unscale(grads, flag, inv)
    assert owner.eq(8).all().item() and flag.item() == 0
    grads[-2] = torch.full_like(owner, 8)
    amp_unscale(grads, flag, inv)
    assert all(grad.eq(4).all().item() for grad in grads)


@pytest.mark.parametrize(
    'dtype,value,inverse',
    [
        (torch.float16, 65504.0, 2.0),
        (torch.float32, 0.0, float('inf')),
    ],
)
def test_unscale_checks_input_before_multiplication(dtype, value, inverse):
    grad = torch.tensor([value], device='npu', dtype=dtype)
    reference = grad.clone()
    flag = torch.zeros(1, device='npu')
    reference_flag = flag.clone()
    inv = torch.full_like(flag, inverse)
    cann_unscale([reference], reference_flag, inv)
    amp_unscale([grad], flag, inv)
    assert flag.item() == reference_flag.item() == 0
    torch.testing.assert_close(grad, reference, rtol=0, atol=0, equal_nan=True)


@pytest.mark.parametrize(
    'count,flag,growth,backoff',
    [
        (0, 0.0, float('nan'), 0.5),
        (0, 1.0, 2.0, float('inf')),
        (2**31 - 1, 0.0, 2.0, 0.5),
    ],
)
def test_update_special_state_matches_cann(count, flag, growth, backoff):
    scale = torch.full((1,), 8.0, device='npu')
    tracker = torch.tensor([count], dtype=torch.int32, device='npu')
    found = torch.full_like(scale, flag)
    expected_scale, expected_tracker = scale.clone(), tracker.clone()
    cann_update_scale(expected_scale, expected_tracker, found, growth, backoff, 1)
    actual = amp_update_scale(scale, tracker, found, growth, backoff, 1)
    torch.testing.assert_close(actual, (expected_scale, expected_tracker), rtol=0, atol=0, equal_nan=True)


@pytest.mark.benchmark
@pytest.mark.parametrize(
    'count,shape,dtype',
    [
        (1, (1048576,), torch.float16),
        (1, (1048576,), torch.bfloat16),
        (1, (1048576,), torch.float32),
        (64, (1024,), torch.float16),
        (64, (1024,), torch.bfloat16),
        (64, (1024,), torch.float32),
        (1, (16160, 4096), torch.float32),
        (1, (16160, 4096), torch.bfloat16),
        (1, (4096, 4096), torch.bfloat16),
        (1, (7168,), torch.bfloat16),
        (1, (1024,), torch.bfloat16),
        (1, (128,), torch.bfloat16),
        (64, (256, 256), torch.bfloat16),
        (64, (512, 512), torch.bfloat16),
        (64, (128256,), torch.bfloat16),
        (64, (1048832,), torch.bfloat16),
    ],
)
@torch.no_grad()
def test_amp_unscale_benchmark(count, shape, dtype, benchmark_timer, benchmark_record):
    grads = [torch.randn(shape, dtype=dtype, device='npu') for _ in range(count)]
    _benchmark_unscale(grads, 'x'.join(map(str, shape)), benchmark_timer, benchmark_record)


@pytest.mark.benchmark
@pytest.mark.parametrize('sizes', [pytest.param((1023, 1000, 777), id='bf16_1023_1000_777')])
@torch.no_grad()
def test_amp_unscale_mixed_length_benchmark(sizes, benchmark_timer, benchmark_record):
    grads = [torch.randn(size, dtype=torch.bfloat16, device='npu') for size in sizes]
    _benchmark_unscale(grads, ','.join(map(str, sizes)), benchmark_timer, benchmark_record)


def _benchmark_unscale(grads, shape_label, benchmark_timer, benchmark_record):
    found_inf = torch.zeros(1, dtype=torch.float32, device='npu')
    inv_scale = torch.ones(1, dtype=torch.float32, device='npu')
    t_us = benchmark_timer(lambda: amp_unscale(grads, found_inf, inv_scale))
    cann_us = benchmark_timer(lambda: cann_unscale(grads, found_inf, inv_scale))

    total_bytes = sum(g.numel() * g.element_size() for g in grads) * 2
    benchmark_record(
        kernel='amp_unscale',
        operation='amp_unscale',
        params={'count': len(grads), 'shape': shape_label, 'dtype': str(grads[0].dtype).split('.')[-1]},
        time_us=t_us,
        bandwidth_gbs=total_bytes / 1e9 / (t_us / 1e6),
        extras={'cann_us': cann_us, 'speedup': cann_us / t_us},
    )


@pytest.mark.benchmark
@torch.no_grad()
def test_amp_update_scale_benchmark(benchmark_timer, benchmark_record):
    scale = torch.full((1,), 128.0, dtype=torch.float32, device='npu')
    tracker = torch.zeros(1, dtype=torch.int32, device='npu')
    found = torch.zeros_like(scale)
    t_us = benchmark_timer(lambda: amp_update_scale(scale, tracker, found, 2.0, 0.5, 2**31 - 1))
    cann_us = benchmark_timer(lambda: cann_update_scale(scale, tracker, found, 2.0, 0.5, 2**31 - 1))
    benchmark_record(
        kernel='amp_update_scale',
        operation='amp_update_scale',
        params={'dtype': 'float32', 'shape': '1'},
        time_us=t_us,
        extras={'cann_us': cann_us, 'speedup': cann_us / t_us},
    )


def _prepare_amp_replay(count, size, dtype, *, cann=False):
    grads = [torch.full((size,), 8.0, dtype=dtype, device='npu') for _ in range(count)]
    flag, inverse, scale, tracker = amp_state(inverse=1.0, scale=1.0)
    args = (grads, flag, inverse, scale, tracker)
    replay = _capture_amp_replay(args, 'native', interval=2000, cann=cann)
    # Restore capture side effects and check that replay consumes fresh state.
    tracker.zero_()
    scale.fill_(2.0)
    for g in grads:
        g.fill_(8.0)
    replay()
    torch.npu.synchronize()
    assert tracker.item() == 1 and flag.item() == 0 and all(g.eq(4).all().item() for g in grads)
    scale.fill_(1.0)
    tracker.zero_()
    return replay, args  # The captured graph requires these storage addresses to stay alive.


def _time_amp_steps(steps, rounds, repeats):
    # Rotate the first implementation each round. Time a single step through synchronization.
    samples = [[] for _ in steps]
    for step in steps:
        step()
    torch.npu.synchronize()
    for round_idx in range(rounds):
        for offset in range(len(steps)):
            index = (round_idx + offset) % len(steps)
            step = steps[index]
            times = []
            for _ in range(repeats):
                start = time.perf_counter_ns()
                step()
                torch.npu.synchronize()
                times.append((time.perf_counter_ns() - start) / 1000)
            samples[index].append(statistics.median(times))
    return samples


@pytest.mark.benchmark
@pytest.mark.parametrize('count,size', [(1, 1048576), (64, 1024)])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16, torch.float32])
@torch.no_grad()
@pytest.mark.usefixtures('amp_graph_rng')
def test_amp_graph_replay_benchmark(count, size, dtype, benchmark_record):
    prepared = [_prepare_amp_replay(count, size, dtype, cann=cann) for cann in (False, True)]
    steps = [replay for replay, _ in prepared]
    for cann, (_, args) in zip((False, True), prepared, strict=True):
        steps.append(partial(_amp_graph_step, *args, 2000, cann))
    rounds, repeats = 24, 10
    tl_us, cann_us, eager_us, cann_eager_us = map(statistics.median, _time_amp_steps(steps, rounds, repeats))
    for _, (_, flag, _, scale, tracker) in prepared:
        # Native replay and eager calls share the same stable addresses and each advance the tracker.
        assert flag.item() == 0 and scale.item() == 1 and tracker.item() == 2 * (1 + rounds * repeats)
    benchmark_record(
        kernel='amp_unscale',
        operation='amp_unscale_update_graph_replay_e2e',
        params={'count': count, 'shape': str(size), 'dtype': str(dtype).split('.')[-1], 'graph': 'NPUGraph'},
        time_us=tl_us,
        extras={'cann_us': cann_us, 'speedup': cann_us / tl_us, 'eager_us': eager_us, 'cann_eager_us': cann_eager_us},
    )
