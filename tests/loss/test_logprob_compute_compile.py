# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import sys

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from cann_ops_tilelang import logprob_compute_forward
from cann_ops_tilelang.config import (
    clear_runtime_caches,
    get_num_vector_cores,
    reset_runtime_config,
    set_num_ai_cores,
)
from cann_ops_tilelang.loss.logprob_compute_kernel import (
    get_logprob_row_kernel,
    get_logprob_split_v_kernel,
)

from .logprob_compute_ref import assert_logprob_close, logprob_compute_golden

pytestmark = pytest.mark.npu


@pytest.fixture
def isolated_graph_rng():
    device_index = torch.npu.current_device()
    generator = torch.npu.default_generators[device_index]
    original = generator.graphsafe_get_state()
    generator.graphsafe_set_state(generator.clone_state())
    try:
        yield
    finally:
        generator.graphsafe_set_state(original)


@pytest.fixture(autouse=True)
def reset_compile_cache():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _make_inputs(dtype: torch.dtype, n: int = 7, v: int = 33, pad: int = 8):
    device = torch.device('npu:0')
    logits = torch.randn((n, v + pad), device=device, dtype=dtype)[:, :v]
    targets_cpu = torch.arange(n, dtype=torch.int64) % v
    if n > 0:
        targets_cpu[::3] = -100
    return logits, targets_cpu.to(device)


def _inspect_graph_events(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        out = fn()
        torch.npu.synchronize()
    events = {event.key: event.count for event in profile.key_averages()}
    names = ('acl_graph_capture', 'acl_graph_replay', 'fx_run_eagerly')
    return out, {name: events.get(name, 0) for name in names}


def _check_output(forward, logits, targets, temperature, return_perplexity):
    caller_mode = torch.is_grad_enabled()
    before_x = logits.detach().cpu().clone()
    before_y = targets.cpu().clone()
    expected = logprob_compute_golden(
        before_x,
        before_y,
        temperature=temperature,
        ignore_index=-100,
        return_perplexity=return_perplexity,
    )
    with torch.no_grad():
        actual = forward(
            logits,
            targets,
            temperature=temperature,
            ignore_index=-100,
            return_perplexity=return_perplexity,
        )
        torch.npu.synchronize()
        assert_logprob_close(
            actual,
            expected,
            logits_dev=logits,
            targets_dev=targets,
            targets_cpu=before_y,
            ignore_index=-100,
            return_perplexity=return_perplexity,
        )
        torch.testing.assert_close(logits.detach().cpu(), before_x, rtol=0, atol=0)
        torch.testing.assert_close(targets.cpu(), before_y, rtol=0, atol=0)
    if torch.is_grad_enabled() != caller_mode:
        raise AssertionError('compiled call changed caller grad mode')


@pytest.mark.usefixtures('isolated_graph_rng')
@pytest.mark.parametrize('dtype', (torch.float32, torch.bfloat16, torch.float16))
@pytest.mark.parametrize('return_perplexity', (False, True))
def test_logprob_compile_replay(dtype: torch.dtype, return_perplexity: bool):
    logits, targets = _make_inputs(dtype, n=7, v=33, pad=8)
    direct = torch.ops.cann_ops_tilelang.logprob_compute_forward.default
    compiled = torch.compile(logprob_compute_forward, backend='npugraph_ex', fullgraph=True, dynamic=False)
    for step in range(3):
        if step == 1:
            logits.mul_(0.5).add_(0.25)
            new_y = torch.tensor([32, -100, 5, 4, -100, 9, 1], dtype=torch.int64).to(targets.device)
            targets.copy_(new_y)
        elif step == 2:
            logits, targets = _make_inputs(dtype, n=7, v=33, pad=8)
        for fn in (logprob_compute_forward, direct, compiled):
            _check_output(fn, logits, targets, 0.6, return_perplexity)


@pytest.mark.usefixtures('isolated_graph_rng')
@pytest.mark.parametrize('return_perplexity', (False, True))
@pytest.mark.parametrize(('n', 'v'), ((64, 257), (4, 4096)), ids=('row', 'split_v'))
@torch.inference_mode()
def test_logprob_graph_capture_and_pure_replay(n: int, v: int, return_perplexity: bool):
    logits, targets = _make_inputs(torch.bfloat16, n=n, v=v, pad=0)
    compiled = torch.compile(logprob_compute_forward, backend='npugraph_ex', fullgraph=True, dynamic=False)
    expected1 = logprob_compute_golden(
        logits.cpu(), targets.cpu(), temperature=0.6, return_perplexity=return_perplexity
    )
    out1, ev1 = _inspect_graph_events(
        lambda: compiled(logits, targets, temperature=0.6, return_perplexity=return_perplexity)
    )
    assert_logprob_close(
        out1,
        expected1,
        logits_dev=logits,
        targets_dev=targets,
        targets_cpu=targets.cpu(),
        ignore_index=-100,
        return_perplexity=return_perplexity,
    )
    if ev1.get('fx_run_eagerly') or not ev1.get('acl_graph_capture'):
        raise AssertionError(f'expected ACL graph capture on first call: {ev1}')
    logits.mul_(0.75).add_(0.125)
    expected2 = logprob_compute_golden(
        logits.cpu(), targets.cpu(), temperature=0.6, return_perplexity=return_perplexity
    )
    out2, ev2 = _inspect_graph_events(
        lambda: compiled(logits, targets, temperature=0.6, return_perplexity=return_perplexity)
    )
    assert_logprob_close(
        out2,
        expected2,
        logits_dev=logits,
        targets_dev=targets,
        targets_cpu=targets.cpu(),
        ignore_index=-100,
        return_perplexity=return_perplexity,
    )
    if ev2.get('fx_run_eagerly') or ev2.get('acl_graph_capture') or not ev2.get('acl_graph_replay'):
        raise AssertionError(f'expected pure ACL graph replay on second call: {ev2}')


@pytest.mark.usefixtures('isolated_graph_rng')
@torch.inference_mode()
def test_logprob_compile_composite_model():
    def model(x, y):
        lp, ppl = logprob_compute_forward(x * 1.25, y, temperature=0.8, return_perplexity=True)
        return lp.sum() + ppl

    compiled = torch.compile(model, backend='npugraph_ex', fullgraph=True, dynamic=False)
    logits, targets = _make_inputs(torch.float32, n=16, v=128, pad=0)
    for idx in range(2):
        if idx == 1:
            logits.add_(0.2)
        exp_lp, exp_ppl = logprob_compute_golden(
            (logits * 1.25).cpu(), targets.cpu(), temperature=0.8, return_perplexity=True
        )
        out = compiled(logits, targets)
        torch.npu.synchronize()
        torch.testing.assert_close(out.cpu(), exp_lp.sum() + exp_ppl, rtol=1e-4, atol=1e-4)


@pytest.mark.usefixtures('isolated_graph_rng')
@pytest.mark.parametrize('return_perplexity', (False, True))
def test_logprob_compile_empty_and_all_ignored(return_perplexity: bool):
    logits_empty, targets_empty = _make_inputs(torch.float32, n=0, v=33, pad=0)
    compiled_npu = torch.compile(logprob_compute_forward, backend='npugraph_ex', fullgraph=True, dynamic=False)
    for _ in range(2):
        _check_output(compiled_npu, logits_empty, targets_empty, 1.0, return_perplexity)
    logits_ign, _ = _make_inputs(torch.float32, n=7, v=33, pad=0)
    targets_ign = torch.full((7,), -100, dtype=torch.int64).to(logits_ign.device)
    _check_output(compiled_npu, logits_ign, targets_ign, 1.0, return_perplexity)
    logits_n1 = torch.randn((1, 33), device=torch.device('npu:0'), dtype=torch.float32)
    targets_n1 = torch.tensor(5, dtype=torch.int64).to(logits_n1.device).expand(1)
    _check_output(compiled_npu, logits_n1, targets_n1, 0.6, return_perplexity)
    logits_exp = torch.randn((100,), device=logits_n1.device, dtype=torch.float32)[10:43].expand(4, 33)[:1]
    if logits_exp.stride() != (0, 1) or logits_exp.storage_offset() != 10:
        raise AssertionError(f'expected stride (0, 1) offset 10, got {logits_exp.stride()}')
    _check_output(compiled_npu, logits_exp, targets_n1, 0.6, return_perplexity)
    v1_t = torch.randn((1, 4), device=logits_n1.device, dtype=torch.float32).T
    y_v1 = torch.tensor([0, -100, 0, 0], dtype=torch.int64).to(logits_n1.device)
    _check_output(compiled_npu, v1_t, y_v1, 0.6, return_perplexity)
    x4_nchw = torch.ops.npu.npu_format_cast(
        torch.randn((1, 1, 7, 33), device=logits_n1.device, dtype=torch.float32),
        0,
    ).reshape(7, 33)
    y_valid = torch.tensor([0, 5, -100, 12, 32, 1, 7], dtype=torch.int64).to(logits_n1.device)
    _check_output(compiled_npu, x4_nchw, y_valid, 0.6, return_perplexity)
    x4_nchw.mul_(0.5).add_(0.25)
    _check_output(compiled_npu, x4_nchw, y_valid, 0.6, return_perplexity)


def _assert_fake_outputs(fake_x, fake_y, out1, out2, n: int, return_perplexity: bool):
    lp1, ppl1 = out1
    lp2, ppl2 = out2
    for lp in (lp1, lp2):
        if lp.shape != (n,) or lp.dtype != torch.float32 or lp.device != fake_x.device:
            raise AssertionError('fake logprobs metadata mismatch')
        if not lp.is_contiguous() or lp.requires_grad:
            raise AssertionError('fake logprobs must be contiguous without grad')
        if lp.untyped_storage() is fake_x.untyped_storage() or lp.untyped_storage() is fake_y.untyped_storage():
            raise AssertionError('fake logprobs must not alias inputs')
    if lp1.untyped_storage() is lp2.untyped_storage():
        raise AssertionError('repeated fake calls must allocate distinct storage')
    if return_perplexity:
        for ppl in (ppl1, ppl2):
            if ppl is None or ppl.shape != () or ppl.dtype != torch.float32:
                raise AssertionError('fake perplexity metadata mismatch')
            if ppl.device != fake_x.device or ppl.requires_grad:
                raise AssertionError('fake perplexity device or grad mismatch')
        if ppl1.untyped_storage() is ppl2.untyped_storage():
            raise AssertionError('repeated fake perplexity must allocate distinct storage')
    elif ppl1 is not None or ppl2 is not None:
        raise AssertionError('fake perplexity must be None when return_perplexity=False')


def _check_fake_isolation(monkeypatch, return_perplexity: bool):
    module = sys.modules.get('cann_ops_tilelang.loss.logprob_compute')
    if module is None:
        raise AssertionError('logprob_compute module must be loaded')

    def fail_runtime(*args, **kwargs):
        raise AssertionError('fake execution must not invoke real runtime, format query, or JIT')

    for attr in (
        '_logprob_compute_forward_impl',
        'require_ascend',
        'get_num_vector_cores',
        '_validate_npu_formats',
        'get_logprob_row_kernel',
        'get_logprob_split_v_kernel',
    ):
        monkeypatch.setattr(module, attr, fail_runtime)
    monkeypatch.setattr(torch.ops.npu, 'get_npu_format', fail_runtime)
    with FakeTensorMode():
        for n in (0, 5):
            fake_x = torch.empty((n, 41), device='npu:0', dtype=torch.bfloat16)[:, :33]
            fake_y = torch.empty((n,), device='npu:0', dtype=torch.int64)
            out1 = logprob_compute_forward(fake_x, fake_y, temperature=0.6, return_perplexity=return_perplexity)
            out2 = logprob_compute_forward(fake_x, fake_y, temperature=0.6, return_perplexity=return_perplexity)
            _assert_fake_outputs(fake_x, fake_y, out1, out2, n, return_perplexity)
        for bad_kw in ({'temperature': True}, {'ignore_index': True}, {'return_perplexity': 1}):
            with pytest.raises(TypeError):
                logprob_compute_forward(fake_x, fake_y, **bad_kw)


@pytest.mark.parametrize('return_perplexity', (False, True))
def test_logprob_opcheck_and_fake_isolation(monkeypatch, return_perplexity: bool):
    empty_x, empty_y = _make_inputs(torch.float32, n=0, v=33, pad=0)
    torch.library.opcheck(
        logprob_compute_forward,
        (empty_x, empty_y),
        kwargs={'temperature': 0.6, 'ignore_index': -100, 'return_perplexity': return_perplexity},
        test_utils=('test_schema', 'test_faketensor'),
    )
    x, y = _make_inputs(torch.float32, n=7, v=33, pad=8)
    torch.library.opcheck(
        logprob_compute_forward,
        (x, y),
        kwargs={'temperature': 0.6, 'ignore_index': -100, 'return_perplexity': return_perplexity},
        test_utils=('test_faketensor',),
    )
    _check_fake_isolation(monkeypatch, return_perplexity)


@pytest.mark.usefixtures('isolated_graph_rng')
@pytest.mark.parametrize('grad_enabled', (False, True))
@pytest.mark.parametrize('requires_grad', (False, True))
def test_logprob_compile_preserves_grad_mode(grad_enabled: bool, requires_grad: bool):
    logits, targets = _make_inputs(torch.float32, n=7, v=33, pad=0)
    logits.requires_grad_(requires_grad)
    direct = torch.ops.cann_ops_tilelang.logprob_compute_forward.default
    compiled = torch.compile(logprob_compute_forward, backend='npugraph_ex', fullgraph=True, dynamic=False)
    caller_mode = torch.is_grad_enabled()
    with torch.set_grad_enabled(grad_enabled):
        for fn in (logprob_compute_forward, direct, compiled, compiled):
            _check_output(fn, logits, targets, 0.6, True)
            if torch.is_grad_enabled() != grad_enabled or logits.requires_grad != requires_grad:
                raise AssertionError('call mutated grad mode or input requires_grad')
    if torch.is_grad_enabled() != caller_mode:
        raise AssertionError('outer grad mode changed')


@pytest.mark.usefixtures('isolated_graph_rng')
@torch.inference_mode()
def test_logprob_compile_strict_scalar_guard_after_replay():
    logits, targets = _make_inputs(torch.float32, n=7, v=33, pad=0)
    compiled = torch.compile(logprob_compute_forward, backend='npugraph_ex', fullgraph=True, dynamic=False)
    for _ in range(2):
        _check_output(compiled, logits, targets, 1.0, True)
    bad_calls = (
        {'temperature': True, 'ignore_index': 1, 'return_perplexity': True},
        {'temperature': False, 'ignore_index': 1, 'return_perplexity': True},
        {'temperature': 1.0, 'ignore_index': True, 'return_perplexity': True},
        {'temperature': 1.0, 'ignore_index': False, 'return_perplexity': True},
        {'temperature': 1.0, 'ignore_index': 1, 'return_perplexity': 1},
        {'temperature': 1.0, 'ignore_index': 1, 'return_perplexity': 0},
    )
    for kwargs in bad_calls:
        with pytest.raises((TypeError, RuntimeError)):
            compiled(logits, targets, **kwargs)


def _check_core_switch(compiled, logits, targets, launched, expected_entry):
    launched.clear()
    _check_output(compiled, logits, targets, 1.0, True)
    if not launched or set(launched) != {expected_entry}:
        raise AssertionError(f'expected {expected_entry}, got {launched}')


def _install_core_recorder(monkeypatch):
    module = sys.modules.get('cann_ops_tilelang.loss.logprob_compute')
    if module is None:
        raise AssertionError('logprob_compute module must be loaded')
    launched = []

    def record_row(dtype, block, cores, temp_mode, return_perplexity):
        launched.append(('row', cores))
        return get_logprob_row_kernel(dtype, block, cores, temp_mode, return_perplexity)

    def record_split(dtype, block, cores, slots, temp_mode, return_perplexity):
        launched.append(('split_v', cores))
        return get_logprob_split_v_kernel(dtype, block, cores, slots, temp_mode, return_perplexity)

    monkeypatch.setattr(module, 'get_logprob_row_kernel', record_row)
    monkeypatch.setattr(module, 'get_logprob_split_v_kernel', record_split)
    return launched


@pytest.mark.usefixtures('isolated_graph_rng')
def test_logprob_compile_recaptures_core_config(monkeypatch):
    launched = _install_core_recorder(monkeypatch)
    monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
    try:
        reset_runtime_config()
        available = get_num_vector_cores()
        n = max(64, available)
        logits, targets = _make_inputs(torch.float32, n=n, v=257, pad=0)
        compiled = torch.compile(logprob_compute_forward, backend='npugraph_ex', fullgraph=True, dynamic=False)
        _check_core_switch(compiled, logits, targets, launched, ('row', available))
        with torch.no_grad():
            _, ev_replay = _inspect_graph_events(
                lambda: compiled(logits, targets, temperature=1.0, ignore_index=-100, return_perplexity=True)
            )
        if (
            ev_replay.get('fx_run_eagerly')
            or ev_replay.get('acl_graph_capture')
            or not ev_replay.get('acl_graph_replay')
        ):
            raise AssertionError(f'expected pure replay when core config unchanged: {ev_replay}')

        set_num_ai_cores(1)
        _check_core_switch(compiled, logits, targets, launched, ('row', 2))

        monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '1')
        clear_runtime_caches()
        _check_core_switch(compiled, logits, targets, launched, ('row', 1))

        if available >= 4:
            set_num_ai_cores(2)
            monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '3')
            clear_runtime_caches()
            _check_core_switch(compiled, logits, targets, launched, ('row', 3))
            logits_sv = torch.randn((2, 8192), device=logits.device, dtype=torch.float32)
            targets_sv = torch.tensor([100, 6000], dtype=torch.int64).to(logits.device)
            _check_core_switch(compiled, logits_sv, targets_sv, launched, ('split_v', 3))

        monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        reset_runtime_config()
        _check_core_switch(compiled, logits, targets, launched, ('row', available))

        monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '0')
        clear_runtime_caches()
        with pytest.raises(ValueError, match='OPS_TILELANG_NUM_VECTOR_CORES'):
            get_num_vector_cores()
    finally:
        monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        reset_runtime_config()
