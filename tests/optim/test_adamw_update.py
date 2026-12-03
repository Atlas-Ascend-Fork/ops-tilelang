# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import math
import struct
import sys
from fractions import Fraction

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

import cann_ops_tilelang
from cann_ops_tilelang import adamw_update
from cann_ops_tilelang.config import (
    clear_runtime_caches,
    get_device,
    get_num_vector_cores,
    reset_runtime_config,
    set_num_ai_cores,
)
from cann_ops_tilelang.optim.adamw_update_kernel import get_adamw_small_kernel, get_adamw_staged_kernel
from tests.optim.adamw_update_ref import adamw_update_golden, assert_adamw_close
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level

_FLT_MAX = struct.unpack('f', struct.pack('f', 3.4028234663852886e38))[0]

_DEFAULTS = {
    'lr': 2.7e-4,
    'beta1': 0.9,
    'beta2': 0.95,
    'weight_decay': 0.1,
    'eps': 1e-20,
}

_STEP_DTYPES = {
    'int64': torch.int64,
    'float32': torch.float32,
}


def _make_base_inputs(shape, update=1):
    total = math.prod(shape)
    idx = torch.arange(total, dtype=torch.float32).reshape(shape)
    p = ((idx % 13) - 6) * 0.125
    m = ((idx % 5) - 2) * 0.003
    v = (idx % 7) * 0.001
    g = (((idx * 13 + update * 7) % 101) - 50) * 0.002
    if total > 0:
        p.view(-1)[0] = 0.0
        g.view(-1)[0] = 2.0 if update % 2 else -1.0
    return idx, p, m, v, g


def _apply_tiny_pattern(idx, p, m, v, pattern):
    exponent = int(pattern.split('_')[1])
    magnitude = 10.0 ** (-exponent)
    p.zero_()
    m.zero_()
    v.zero_()
    return torch.where(idx % 2 == 0, magnitude, -magnitude).float()


def _apply_extreme_pattern(idx, states, g, pattern):
    p, m, v = states
    if pattern == 'large_gradient':
        p.zero_()
        m.zero_()
        v.zero_()
        return torch.where(idx % 2 == 0, 1e20, -1e20).float()
    if pattern == 'large_second':
        p.zero_()
        m.fill_(1e20)
        v.fill_(3e38)
        g.zero_()
        return g
    if pattern == 'large_first':
        p.zero_()
        m.fill_(3e38)
        v.fill_(1e38)
        g.zero_()
        return g
    if pattern in ('subnormal_second', 'minimal_second'):
        p.zero_()
        m.fill_(1e-21)
        g.zero_()
        v.fill_(5e-42 if pattern == 'subnormal_second' else 2.0**-149)
        return g
    return _apply_overflow_pattern(idx, states, g, pattern)


def _apply_overflow_pattern(idx, states, g, pattern):
    p, m, v = states
    if pattern == 'second_boundary':
        p.zero_()
        m.fill_(1e-21)
        g.zero_()
        raw = torch.tensor([0, 1, 0x7FFFFF, 0x800000, 0x800001], dtype=torch.int32)
        v.copy_(raw[idx.long() % 5].view(torch.float32))
        return g
    if pattern in ('large_m_small_lr', 'large_m_tiny_lr'):
        p.zero_()
        m.fill_(1e30)
        v.zero_()
        g.zero_()
        return g
    if pattern == 'decay_product_overflow':
        p.fill_(2.0**-100)
        m.zero_()
        v.zero_()
        g.zero_()
        return g
    if pattern == 'subnormal_lr_ratio':
        p.zero_()
        m.fill_(1e-6)
        v.zero_()
        g.zero_()
        return g
    if pattern == 'super_fltmax_cancel':
        p.fill_(-1.990269675057768e35)
        m.fill_(3.2764202493034846e34)
        v.fill_(2.065369367675995)
        g.fill_(-1.069562636739744e-29)
        return g
    if pattern in ('large_lr_bias_ratio', 'near_max_grad_square', 'near_max_grad_square_clamp'):
        p.zero_()
        m.zero_()
        v.zero_()
        values = {
            'large_lr_bias_ratio': 1.0,
            'near_max_grad_square': 2.204807566323404e19,
            'near_max_grad_square_clamp': 2.3814643403395695e19,
        }
        g.fill_(values.get(pattern, 0.0))
        return g
    return g


def _build_pattern_inputs(shape, pattern='ordinary', update=1):
    idx, p, m, v, g = _make_base_inputs(shape, update=update)
    if pattern == 'first':
        m.zero_()
        v.zero_()
    elif pattern in ('zero', 'zero_subnormal_eps'):
        m.zero_()
        v.zero_()
        g.zero_()
    elif pattern == 'zero_gradient':
        g.zero_()
    elif pattern.startswith('tiny_'):
        g = _apply_tiny_pattern(idx, p, m, v, pattern)
    elif pattern != 'ordinary':
        g = _apply_extreme_pattern(idx, (p, m, v), g, pattern)
    return (p, m, v), g


def _make_case(shape, step_dtype='int64', raw_step=0, pattern='ordinary', options=None):
    return {
        'shape': shape,
        'step_dtype': step_dtype,
        'raw_step': raw_step,
        'pattern': pattern,
        'options': {} if options is None else options,
    }


_L0_PARAMS = (
    _make_case((1,), 'int64'),
    _make_case((37,), 'int64', raw_step=0, pattern='first'),
    _make_case((256,), 'int64', raw_step=16),
    _make_case((257,), 'int64', raw_step=2),
    _make_case((14336,), 'int64', raw_step=38),
    _make_case((65537,), 'float32', raw_step=99999),
    _make_case((3670029,), 'int64', raw_step=38),
    _make_case((16160, 256), 'int64', raw_step=38),
    _make_case((16160, 256), 'float32', raw_step=38),
    _make_case((2, 3), 'int64'),
    _make_case((2, 1, 1, 3), 'float32'),
    _make_case((2, 1, 1, 1, 1, 1, 1, 3), 'int64'),
    _make_case((37,), 'int64', raw_step=2**31 - 2),
    _make_case((37,), 'float32', raw_step=2**31 - 128),
    _make_case((37,), 'int64', options={'beta1': 0.0, 'beta2': 0.0}),
    _make_case((37,), 'int64', options={'beta1': 0.0}),
    _make_case((37,), 'int64', options={'beta2': 0.0}),
    _make_case((37,), 'int64', options={'lr': 0.0}),
    _make_case((37,), 'int64', options={'weight_decay': 0.0}),
    _make_case((37,), 'int64', options={'beta1': 1.0 - 2.0**-24, 'beta2': 1.0 - 2.0**-24}),
    _make_case(
        (37,),
        'int64',
        options={'beta1': math.exp(-0.125) - 2.0**-24, 'beta2': math.exp(-0.125) + 2.0**-24},
    ),
    _make_case(
        (37,),
        'int64',
        options={'beta1': 0.875 - 2.0**-24, 'beta2': 0.875 + 2.0**-24},
    ),
    _make_case((37,), 'int64', pattern='zero'),
    _make_case((37,), 'int64', pattern='zero_gradient'),
    _make_case((37,), 'int64', pattern='zero_subnormal_eps', options={'eps': 2.0**-149}),
    _make_case((37,), 'int64', pattern='tiny_22', options={'lr': 0.01}),
    _make_case((37,), 'int64', pattern='large_gradient', options={'beta2': 0.999}),
    _make_case((37,), 'int64', pattern='large_second'),
    _make_case((37,), 'int64', pattern='large_first', options={'beta1': 0.999}),
    _make_case((37,), 'int64', pattern='subnormal_second', options={'lr': 0.01}),
    _make_case((37,), 'int64', pattern='minimal_second', options={'lr': 0.01}),
    _make_case((37,), 'int64', pattern='second_boundary', options={'lr': 0.01}),
    _make_case((37,), 'int64', pattern='large_m_small_lr', options={'lr': 1e-14}),
    _make_case((37,), 'int64', pattern='large_m_tiny_lr', options={'lr': 1e-30}),
    _make_case((37,), 'int64', pattern='decay_product_overflow', options={'lr': 1e20, 'weight_decay': 1e20}),
    _make_case((37,), 'int64', pattern='subnormal_lr_ratio', options={'lr': 2.0**-149, 'eps': 2.0**-149}),
    _make_case(
        (37,),
        'int64',
        pattern='large_lr_bias_ratio',
        options={'lr': 2.0**127, 'beta1': 0.75, 'beta2': 0.0, 'weight_decay': 0.0, 'eps': 1.0},
    ),
    _make_case((37,), 'int64', pattern='near_max_grad_square', options={'beta2': 0.3}),
    _make_case((37,), 'int64', pattern='near_max_grad_square_clamp', options={'beta2': 0.4}),
    _make_case(
        (37,),
        'int64',
        raw_step=38,
        pattern='super_fltmax_cancel',
        options={'lr': 2.0**40, 'eps': 2.0**-80},
    ),
    _make_case(
        (37,),
        'float32',
        raw_step=2**31 - 128,
        options={'beta1': 1.0 - 2.0**-24, 'beta2': 1.0 - 2.0**-24},
    ),
    _make_case(
        (37,),
        'int64',
        options={'lr': 0.0, 'beta1': 1.0 - 2.0**-24, 'beta2': 1.0 - 2.0**-24},
    ),
)

_L1_EXTRA_PARAMS = (
    _make_case((2,), 'float32'),
    _make_case((31,), 'int64'),
    _make_case((32,), 'float32'),
    _make_case((33,), 'int64'),
    _make_case((127,), 'float32'),
    _make_case((128,), 'int64'),
    _make_case((255,), 'float32'),
    _make_case((14335,), 'int64'),
    _make_case((14337,), 'float32'),
    _make_case((28671,), 'int64'),
    _make_case((28672,), 'float32'),
    _make_case((28673,), 'int64'),
    _make_case((2, 1, 3), 'int64'),
    _make_case((2, 1, 1, 1, 3), 'float32'),
    _make_case((2, 1, 1, 1, 1, 3), 'int64'),
    _make_case((2, 1, 1, 1, 1, 1, 3), 'float32'),
    _make_case((37,), 'float32', raw_step=2**24 - 1, pattern='first'),
    _make_case((37,), 'float32', raw_step=2**24, pattern='first'),
    _make_case((37,), 'float32', pattern='tiny_20', options={'lr': 0.01}),
    _make_case((37,), 'float32', pattern='tiny_18', options={'lr': 0.01}),
    _make_case((37,), 'float32', options={'beta1': 1e-30, 'beta2': 1e-30}),
    _make_case((37,), 'float32', options={'lr': 0.01, 'eps': 1e-8}),
)

_L2_EXTRA_PARAMS = (
    _make_case((7,), 'int64'),
    _make_case((63,), 'float32'),
    _make_case((64,), 'int64'),
    _make_case((65,), 'float32'),
    _make_case((129,), 'int64'),
    _make_case((16160, 4096), 'int64', raw_step=38),
)


def _generate_precision_params(level):
    if level == 0:
        return list(_L0_PARAMS)
    if level == 1:
        return list(_L0_PARAMS + _L1_EXTRA_PARAMS)
    return list(_L0_PARAMS + _L1_EXTRA_PARAMS + _L2_EXTRA_PARAMS)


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


@pytest.fixture
def reset_compile_cache():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


def _run_and_verify(device, case):
    shape = case.get('shape')
    step_dtype_name = case.get('step_dtype')
    step_dtype = _STEP_DTYPES.get(step_dtype_name)
    if step_dtype is None:
        raise KeyError(step_dtype_name)
    raw_step = case.get('raw_step')
    pattern = case.get('pattern')
    cfg = dict(_DEFAULTS, **case.get('options'))

    cpu_states, cpu_grad = _build_pattern_inputs(shape, pattern=pattern)
    cpu_step = torch.tensor([raw_step], dtype=step_dtype)
    expected = adamw_update_golden(*cpu_states, cpu_grad, cpu_step, **cfg)

    dev_states = tuple(x.to(device) for x in cpu_states)
    dev_grad = cpu_grad.to(device)
    dev_step = cpu_step.to(device)
    ptrs_before = tuple(x.data_ptr() for x in dev_states)
    storages_before = tuple(x.untyped_storage() for x in dev_states)

    returned = cann_ops_tilelang.adamw_update(*dev_states, dev_grad, dev_step, **cfg)
    if returned is not None:
        raise AssertionError(f'expected None return, got {returned!r}')
    if tuple(x.data_ptr() for x in dev_states) != ptrs_before:
        raise AssertionError('data pointers changed during in-place update')
    for tensor, prev_storage in zip(dev_states, storages_before, strict=True):
        if tensor.untyped_storage() is not prev_storage:
            raise AssertionError('storage changed during in-place update')

    assert_adamw_close(dev_states, expected)
    torch.testing.assert_close(dev_grad.cpu(), cpu_grad, rtol=0, atol=0)
    torch.testing.assert_close(dev_step.cpu(), cpu_step, rtol=0, atol=0)
    if cfg.get('lr') == 0.0:
        torch.testing.assert_close(dev_states[0].cpu(), cpu_states[0], rtol=0, atol=0)


def test_adamw_reference_manual_example():
    var = torch.tensor([1.0], dtype=torch.float32)
    m = torch.tensor([0.0], dtype=torch.float32)
    v = torch.tensor([0.0], dtype=torch.float32)
    grad = torch.tensor([0.5], dtype=torch.float32)
    step = torch.tensor([0], dtype=torch.int64)
    next_p, next_m, next_v = adamw_update_golden(
        var, m, v, grad, step, lr=0.1, beta1=0.9, beta2=0.95, weight_decay=0.1, eps=1e-8
    )
    torch.testing.assert_close(next_m, torch.tensor([0.05], dtype=torch.float64), rtol=1e-7, atol=1e-7)
    torch.testing.assert_close(next_v, torch.tensor([0.0125], dtype=torch.float64), rtol=1e-7, atol=1e-7)
    torch.testing.assert_close(next_p, torch.tensor([0.89], dtype=torch.float64), rtol=1e-6, atol=1e-6)


def test_adamw_reference_negative_control():
    good = (
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([0.1], dtype=torch.float64),
        torch.tensor([0.01], dtype=torch.float64),
    )
    bad_cases = (
        (torch.tensor([float('nan')]), torch.tensor([0.1]), torch.tensor([0.01])),
        (torch.tensor([float('inf')]), torch.tensor([0.1]), torch.tensor([0.01])),
        (torch.tensor([1.0]), torch.tensor([0.1]), torch.tensor([-1e-9])),
        (torch.tensor([1.01]), torch.tensor([0.1]), torch.tensor([0.01])),
    )
    for bad in bad_cases:
        with pytest.raises(AssertionError):
            assert_adamw_close(bad, good)
    good_f32 = tuple(x.float() for x in good)
    for bad_exp in (float('nan'), float('inf')):
        with pytest.raises(AssertionError):
            assert_adamw_close(good_f32, (torch.tensor([bad_exp], dtype=torch.float64), good[1], good[2]))
    zeros = (torch.zeros((1,)), torch.zeros((1,)), torch.zeros((1,)), torch.zeros((1,)))
    step = torch.zeros((1,), dtype=torch.int64)
    with pytest.raises(ValueError):
        adamw_update_golden(*zeros, step, lr=10**400)
    with pytest.raises(ValueError, match='supported range'):
        adamw_update_golden(
            torch.tensor([1e30]),
            torch.zeros((1,)),
            torch.zeros((1,)),
            torch.zeros((1,)),
            step,
            lr=2.0**100,
            weight_decay=2.0**100,
        )
    near_one = Fraction(2**24 - 1, 2**24) + Fraction(1, 2**25) - Fraction(1, 2**100)
    out = adamw_update_golden(*zeros, step, beta1=near_one)
    torch.testing.assert_close(out[0], torch.zeros((1,), dtype=torch.float64), rtol=0, atol=0)


@pytest.mark.npu
@pytest.mark.parametrize('params', _generate_precision_params(get_test_level()), ids=make_param_id)
def test_adamw_update_precision(params):
    _run_and_verify(get_device(), params)


def _f32_hex(bits):
    return struct.unpack('>f', struct.pack('>I', bits))[0]


def _f32_val(value):
    return struct.unpack('f', struct.pack('f', float(value)))[0]


def _boundary_common_cases(d25):
    return [
        (0.0, 0.0, 0.0, 1.0, 0, dict(lr=2.0**127, beta1=0.75, beta2=0.0, weight_decay=0.0, eps=1.0)),
        (0.0, 0.0, 0.0, 2.204807566323404e19, 0, dict(_DEFAULTS, beta2=0.3)),
        (0.0, 0.0, 0.0, 2.3814643403395695e19, 0, dict(_DEFAULTS, beta2=0.4)),
        (0.0, 1e38, 2.6839840572279172e-08, 0.0, 0, dict(_DEFAULTS)),
        (0.0, 1e38, 4.798119235260856e-09, 0.0, 38, dict(_DEFAULTS)),
        (1000.0, 0.0, 0.0, 0.0, 0, dict(_DEFAULTS, lr=0.1, weight_decay=10.0)),
        (-2e38, 2e38, 0.0, 0.0, 0, dict(lr=3.0, beta1=0.5, beta2=0.0, weight_decay=1.0, eps=1.5)),
        (0.0, 0.0, 0.0, 2.0**-130, 0, dict(_DEFAULTS)),
        (1e-10, 0.0, 0.0, 0.0, 0, dict(_DEFAULTS, lr=25.0, weight_decay=d25)),
        (2.0**-100, 0.0, 0.0, 0.0, 0, dict(_DEFAULTS, lr=1e20, weight_decay=1e20)),
        (0.0, 0.0, 0.0, 2.0**-140, 0, dict(lr=1.0, beta1=0.0, beta2=1.0 - 2.0**-24, weight_decay=0.0, eps=2.0**-149)),
        (0.0, 1.0, 0.0, 0.0, 1, dict(_DEFAULTS, lr=2.0**-149, eps=2.0**-149)),
        (
            -1.990269675057768e35,
            3.2764202493034846e34,
            2.065369367675995,
            -1.069562636739744e-29,
            38,
            dict(_DEFAULTS, lr=2.0**40, eps=2.0**-80),
        ),
    ]


def _boundary_scale_extra_cases(d25, d100):
    return [
        (0.0, 0.0, 0.0, 0.0, 0, dict(_DEFAULTS, lr=25.0, weight_decay=d25)),
        (0.0, 0.0, 0.0, 0.0, 0, dict(_DEFAULTS, lr=100.0, weight_decay=d100)),
        (1e-20, 0.0, 0.0, 0.0, 0, dict(_DEFAULTS, lr=100.0, weight_decay=d100)),
        (0.0, _f32_hex(0xE3C604DF), 0.0, 0.0, 6, dict(_DEFAULTS)),
        (0.0, 3.0, 0.0, 0.0, 0, dict(lr=2.0**-149, beta1=0.25, beta2=0.0, weight_decay=0.0, eps=2.0**-149)),
        (
            0.0,
            0.0,
            0.0,
            (1.0 + 2.0**-12) * 2.0**-126,
            0,
            dict(lr=1.0, beta1=0.0, beta2=1.0 - 2.0**-24, weight_decay=0.0, eps=2.0**-149),
        ),
        (
            0.0,
            2.0**-145,
            3.0 * 2.0**-149,
            0.0,
            0,
            dict(lr=1.0, beta1=0.5, beta2=2.0**-149, weight_decay=0.0, eps=2.0**-149),
        ),
        (0.0, 1.0, 2.0**100, 0.0, 0, dict(lr=1.0, beta1=0.5, beta2=2.0**-130, weight_decay=0.0, eps=1e-20)),
        (0.0, 0.0, 0.0, 2.0**-126, 0, dict(lr=1.0, beta1=1.0 - 2.0**-24, beta2=0.0, weight_decay=0.0, eps=2.0**-149)),
    ]


def _boundary_decay_extra_cases():
    return [
        (0.0, 2.0**-30, 0.0, 0.0, 0, dict(lr=2.0**120, beta1=2.0**-126, beta2=0.0, weight_decay=0.0, eps=2.0**-126)),
        (2.0**-149, 0.0, 0.0, 0.0, 0, dict(_DEFAULTS, lr=1.5, weight_decay=_FLT_MAX)),
        (
            0.0,
            0.0,
            0.0,
            _f32_hex(0x347D70A4),
            0,
            dict(lr=2.0**127, beta1=0.0, beta2=0.0, weight_decay=0.0, eps=_FLT_MAX),
        ),
        (0.0, 0.0, 0.0, 0.5, 0, dict(lr=2.0**126, beta1=0.0, beta2=0.0, weight_decay=0.0, eps=2.0**126)),
        (2.0**46, 0.0, 0.0, 0.0, 0, dict(_DEFAULTS, lr=1.0 + 2.0**-23, weight_decay=1.0 - 2.0**-23)),
        (0.0, 0.0, 0.0, 2.0**-130, 0, dict(lr=1.0, beta1=0.0, beta2=0.0, weight_decay=0.0, eps=2.0**-149)),
        (
            1.1174283250264952e38,
            -1.7423846573741507e-17,
            2.4020368004848827e33,
            -5.141454197889047e-24,
            2,
            dict(lr=1.0, beta1=0.0, beta2=0.0, weight_decay=1.0, eps=1e-20),
        ),
        (
            1.0,
            0.5,
            0.25,
            -0.1,
            2**31 - 2,
            dict(lr=2.0**40, beta1=1.0 - 2.0**-24, beta2=1.0 - 2.0**-24, weight_decay=1.0, eps=2.0**-100),
        ),
    ]


def _boundary_guard_cases(is_large):
    d25 = _f32_val(_FLT_MAX / _f32_val(25.0))
    common = _boundary_common_cases(d25)
    if is_large:
        return common
    d100 = _f32_val(_FLT_MAX / _f32_val(100.0))
    return common + _boundary_scale_extra_cases(d25, d100) + _boundary_decay_extra_cases()


def _verify_uniform_case(device, shape, spec):
    p_val, m_val, v_val, g_val, step_val, cfg = spec
    step = torch.tensor([step_val], dtype=torch.int64, device=device)
    var = torch.full(shape, _f32_val(p_val), dtype=torch.float32, device=device)
    m = torch.full(shape, _f32_val(m_val), dtype=torch.float32, device=device)
    v = torch.full(shape, _f32_val(v_val), dtype=torch.float32, device=device)
    grad = torch.full(shape, _f32_val(g_val), dtype=torch.float32, device=device)
    golden_scalar = adamw_update_golden(
        torch.full((1,), _f32_val(p_val), dtype=torch.float32),
        torch.full((1,), _f32_val(m_val), dtype=torch.float32),
        torch.full((1,), _f32_val(v_val), dtype=torch.float32),
        torch.full((1,), _f32_val(g_val), dtype=torch.float32),
        torch.tensor([step_val], dtype=torch.int64),
        **cfg,
    )
    expected = tuple(item.expand(shape) for item in golden_scalar)
    adamw_update(var, m, v, grad, step, **cfg)
    assert_adamw_close((var, m, v), expected)
    torch.testing.assert_close(grad.cpu(), torch.full(shape, _f32_val(g_val), dtype=torch.float32), rtol=0, atol=0)
    torch.testing.assert_close(step.cpu(), torch.tensor([step_val], dtype=torch.int64), rtol=0, atol=0)


@pytest.mark.npu
@pytest.mark.parametrize('shape', [(37,), (16160, 256)], ids=['small', 'staged_rank2'])
def test_adamw_update_overflow_boundary_guards(shape):
    device = get_device()
    for spec in _boundary_guard_cases(math.prod(shape) > 1000):
        _verify_uniform_case(device, shape, spec)
    step = torch.zeros((1,), dtype=torch.int64, device=device)
    var_inf = torch.zeros(shape, dtype=torch.float32, device=device)
    m_inf = torch.full(shape, 1e38, dtype=torch.float32, device=device)
    v_inf = torch.zeros_like(var_inf)
    g_inf = torch.full(shape, 2.5e19, dtype=torch.float32, device=device)
    adamw_update(var_inf, m_inf, v_inf, g_inf, step, lr=10.0, beta1=0.0, beta2=0.0, weight_decay=0.0, eps=1.0)
    if not bool(torch.isposinf(v_inf).all()):
        raise AssertionError('true v overflow must preserve +inf')
    var_p = torch.zeros(shape, dtype=torch.float32, device=device)
    m_p = torch.full(shape, 1e38, dtype=torch.float32, device=device)
    v_p = torch.zeros_like(var_p)
    g_p = torch.zeros_like(var_p)
    adamw_update(var_p, m_p, v_p, g_p, step, lr=10.0, beta1=0.5, beta2=0.0, weight_decay=0.0, eps=1.0)
    if not bool(torch.isneginf(var_p).all()):
        raise AssertionError('true var overflow must preserve -inf')
    var_s = torch.full(shape, -1e38, dtype=torch.float32, device=device)
    m_s = torch.zeros_like(var_s)
    v_s = torch.zeros_like(var_s)
    g_s = torch.full(shape, 2.5e19, dtype=torch.float32, device=device)
    adamw_update(var_s, m_s, v_s, g_s, step, lr=2.0**40, beta1=0.0, beta2=0.0, weight_decay=0.1, eps=2.0**-80)
    if not bool(torch.isposinf(var_s).all()) or not bool(torch.isposinf(v_s).all()):
        raise AssertionError('safe path true overflow must preserve +inf')


@pytest.mark.npu
@pytest.mark.parametrize(
    ('shape', 'step_dtype'),
    [
        ((0,), torch.int64),
        ((0,), torch.float32),
        ((3, 0), torch.int64),
        ((3, 0), torch.float32),
    ],
    ids=['empty_1d_i64', 'empty_1d_f32', 'empty_2d_i64', 'empty_2d_f32'],
)
def test_adamw_update_empty(shape, step_dtype):
    device = get_device()
    var = torch.empty(shape, dtype=torch.float32, device=device)
    m = torch.empty(shape, dtype=torch.float32, device=device)
    v = torch.empty(shape, dtype=torch.float32, device=device)
    grad = torch.empty(shape, dtype=torch.float32, device=device)
    step = torch.zeros((1,), dtype=step_dtype, device=device)
    returned = adamw_update(var, m, v, grad, step)
    if returned is not None:
        raise AssertionError(f'expected None for empty input, got {returned!r}')


def _check_guard_regions(base, old_cpu, views):
    current = base.cpu()
    mask = torch.ones(base.numel(), dtype=torch.bool)
    for tensor in views:
        start = tensor.storage_offset()
        mask[slice(start, start + tensor.numel())] = False
    torch.testing.assert_close(current[mask], old_cpu[mask], rtol=0, atol=0)


@pytest.mark.npu
@pytest.mark.parametrize('shared', [False, True], ids=['separate_offset', 'shared_storage'])
def test_adamw_update_offset_and_shared_guards(shared):
    device = get_device()
    shape = (257,) if shared else (513,)
    offset = 7 if shared else 5
    count = shape[0]
    width = count + 2 * offset
    cpu_states, cpu_grad = _build_pattern_inputs(shape)
    cpu_step = torch.tensor([9], dtype=torch.int64)
    expected = adamw_update_golden(*cpu_states, cpu_grad, cpu_step, **_DEFAULTS)

    bases = [torch.full((width * (4 if shared else 1),), 12345.0, device=device) for _ in range(1 if shared else 4)]
    views = []
    for idx, src in enumerate((*cpu_states, cpu_grad)):
        base = bases[0] if shared else bases[idx]
        start = idx * width + offset if shared else offset
        view = base[slice(start, start + count)].view(shape)
        view.copy_(src)
        views.append(view)
    snapshots = [base.cpu().clone() for base in bases]

    step_base = torch.tensor([444, 9, 555], dtype=torch.int64, device=device)
    step_view = step_base[1:2]
    adamw_update(views[0], views[1], views[2], views[3], step_view)
    assert_adamw_close(views[:3], expected)
    torch.testing.assert_close(views[3].cpu(), cpu_grad, rtol=0, atol=0)
    torch.testing.assert_close(step_base.cpu(), torch.tensor([444, 9, 555], dtype=torch.int64), rtol=0, atol=0)
    if shared:
        _check_guard_regions(bases[0], snapshots[0], views)
    else:
        for base, old, view in zip(bases, snapshots, views, strict=True):
            _check_guard_regions(base, old, (view,))


@pytest.mark.npu
def test_adamw_update_unaligned_large_reuse_path():
    device = get_device()
    vector_cores = get_num_vector_cores()
    size = 256 * 256 * vector_cores + 17
    backing = [torch.full((size + 8,), 999.0, dtype=torch.float32, device=device) for _ in range(4)]
    views = [buf[slice(1, 1 + size)] for buf in backing]
    if views[0].data_ptr() % 32 == 0:
        raise AssertionError('expected non-32B aligned view for reuse path')
    cpu_states, cpu_grad = _build_pattern_inputs((size,))
    for view, src in zip(views, (*cpu_states, cpu_grad), strict=True):
        view.copy_(src)
    snapshots = [buf.cpu().clone() for buf in backing]
    step = torch.tensor([12], dtype=torch.int64, device=device)
    expected = adamw_update_golden(*cpu_states, cpu_grad, torch.tensor([12], dtype=torch.int64), **_DEFAULTS)
    adamw_update(views[0], views[1], views[2], views[3], step)
    assert_adamw_close(views[:3], expected)
    for buf, old, view in zip(backing, snapshots, views, strict=True):
        _check_guard_regions(buf, old, (view,))


@pytest.mark.npu
@pytest.mark.parametrize('is_rank2', [False, True], ids=['staged_1d_tail', 'rank2_2d_tail'])
def test_adamw_update_large_aligned_tail_guards(is_rank2):
    device = get_device()
    vector_cores = get_num_vector_cores()
    min_size = 256 * 256 * vector_cores
    if is_rank2:
        rows = (min_size // 257) + 2
        if (rows * 257) % 8 == 0:
            rows += 1
        shape = (rows, 257)
    else:
        shape = (min_size + 17,)
    total = math.prod(shape)
    backing = [torch.full((total + 32,), 999.0, dtype=torch.float32, device=device) for _ in range(4)]
    views = [buf[:total].view(shape) for buf in backing]
    if any(view.data_ptr() % 32 != 0 for view in views):
        raise AssertionError('expected 32B aligned slices for staged/rank2 path')
    cpu_states, cpu_grad = _build_pattern_inputs(shape)
    for view, src in zip(views, (*cpu_states, cpu_grad), strict=True):
        view.copy_(src)
    snapshots = [buf.cpu().clone() for buf in backing]
    step = torch.tensor([5], dtype=torch.int64, device=device)
    expected = adamw_update_golden(*cpu_states, cpu_grad, torch.tensor([5], dtype=torch.int64), **_DEFAULTS)
    adamw_update(views[0], views[1], views[2], views[3], step)
    assert_adamw_close(views[:3], expected)
    torch.testing.assert_close(views[3].cpu(), cpu_grad, rtol=0, atol=0)
    torch.testing.assert_close(step.cpu(), torch.tensor([5], dtype=torch.int64), rtol=0, atol=0)
    for buf, old, view in zip(backing, snapshots, views, strict=True):
        _check_guard_regions(buf, old, (view,))


@pytest.mark.npu
def test_adamw_update_wrapper_variants():
    device = get_device()
    cpu_states, cpu_grad = _build_pattern_inputs((64,))
    params = tuple(torch.nn.Parameter(x.to(device), requires_grad=False) for x in cpu_states)
    dev_grad = cpu_grad.to(device)
    scalar_step = torch.tensor(4, dtype=torch.int64, device=device)
    cfg = dict(_DEFAULTS, lr=-0.0, weight_decay=-0.0)
    expected = adamw_update_golden(*cpu_states, cpu_grad, torch.tensor([4], dtype=torch.int64), **cfg)
    adamw_update(*params, dev_grad, scalar_step, **cfg)
    assert_adamw_close(params, expected)

    cpu_2d, grad_2d = _build_pattern_inputs((8, 8))
    dev_2d = tuple(x.to(device) for x in cpu_2d)
    step_2d = torch.tensor([[3]], dtype=torch.int64, device=device)
    exp_2d = adamw_update_golden(*cpu_2d, grad_2d, torch.tensor([3], dtype=torch.int64), **_DEFAULTS)
    adamw_update(*dev_2d, grad_2d.to(device), step_2d)
    assert_adamw_close(dev_2d, exp_2d)

    module = sys.modules.get('cann_ops_tilelang.optim.adamw_update')
    impl_fn = vars(module).get('_adamw_update_impl')
    named = tuple(x.to(device).rename('N') for x in cpu_states)
    named_grad = cpu_grad.to(device).rename('N')
    named_step = torch.tensor([2], dtype=torch.int64, device=device).rename('S')
    near_one = Fraction(2**24 - 1, 2**24) + Fraction(1, 2**25) - Fraction(1, 2**100)
    frac_cfg = dict(_DEFAULTS, beta1=near_one)
    exp_named = adamw_update_golden(*cpu_states, cpu_grad, torch.tensor([2], dtype=torch.int64), **frac_cfg)
    opts = tuple(frac_cfg.get(k) for k in ('lr', 'beta1', 'beta2', 'weight_decay', 'eps'))
    impl_fn((*named, named_grad, named_step), opts)
    assert_adamw_close(tuple(t.rename(None) for t in named), exp_named)
    with pytest.raises(TypeError):
        impl_fn((*dev_2d, grad_2d.to(device), step_2d), (True, 0.9, 0.95, 0.1, 1e-20))


def _run_trajectory(device, step_dtype, pattern, weight_decay, base_lr):
    initial_states, _ = _build_pattern_inputs((37,), pattern=pattern, update=1)
    dev_states = tuple(x.to(device) for x in initial_states)
    ref_states = tuple(x.clone() for x in initial_states)
    dev_step = torch.zeros((1,), dtype=step_dtype, device=device)
    for update in range(1, 33):
        _, cpu_grad = _build_pattern_inputs((37,), pattern=pattern, update=update)
        if pattern == 'ordinary' and update == 15:
            cpu_grad.zero_()
        lr = 0.0 if (pattern == 'ordinary' and update == 13) else base_lr * (1.0 + (update % 7) * 0.025)
        cfg = dict(_DEFAULTS, lr=lr, weight_decay=weight_decay)
        dev_step.fill_(update - 1)
        dev_grad = cpu_grad.to(device)
        adamw_update(*dev_states, dev_grad, dev_step, **cfg)
        cpu_step = torch.tensor([update - 1], dtype=step_dtype)
        expected = adamw_update_golden(*ref_states, cpu_grad, cpu_step, **cfg)
        assert_adamw_close(dev_states, expected)
        torch.testing.assert_close(dev_grad.cpu(), cpu_grad, rtol=0, atol=0)
        torch.testing.assert_close(dev_step.cpu(), cpu_step, rtol=0, atol=0)
        ref_states = tuple(x.float() for x in expected)


@pytest.mark.npu
@pytest.mark.parametrize(
    ('step_dtype', 'pattern', 'weight_decay', 'base_lr'),
    [
        (torch.int64, 'ordinary', 0.1, 2.7e-4),
        (torch.float32, 'ordinary', 0.0, 2.7e-4),
        (torch.int64, 'tiny_22', 0.1, 0.01),
        (torch.float32, 'tiny_20', 0.1, 0.01),
        (torch.int64, 'tiny_18', 0.1, 0.01),
    ],
    ids=['seq_i64_decay', 'seq_f32_nodecay', 'tiny22_i64', 'tiny20_f32', 'tiny18_i64'],
)
def test_adamw_update_trajectories(step_dtype, pattern, weight_decay, base_lr):
    _run_trajectory(get_device(), step_dtype, pattern, weight_decay, base_lr)


@pytest.mark.npu
def test_adamw_update_stream_and_queued():
    device = get_device()
    cpu_states, cpu_grad = _build_pattern_inputs((64,))
    dev_states = tuple(x.to(device) for x in cpu_states)
    dev_grad = torch.zeros_like(dev_states[0])
    dev_step = torch.zeros((1,), dtype=torch.int64, device=device)

    original = torch.npu.current_stream()
    ready = torch.npu.Event()
    ready.record(original)
    alternate = torch.npu.Stream()
    with torch.npu.stream(alternate):
        alternate.wait_event(ready)
        dev_grad.copy_(cpu_grad)
        dev_step.fill_(16)
        adamw_update(*dev_states, dev_grad, dev_step)
        finished = torch.npu.Event()
        finished.record(alternate)
    original.wait_event(finished)
    expected = adamw_update_golden(*cpu_states, cpu_grad, torch.tensor([16], dtype=torch.int64), **_DEFAULTS)
    assert_adamw_close(dev_states, expected)

    q_states_cpu, _ = _build_pattern_inputs((128,), pattern='first')
    q_states = tuple(x.to(device) for x in q_states_cpu)
    q_grad = torch.empty_like(q_states[0])
    q_step = torch.zeros((1,), dtype=torch.int64, device=device)
    ref = tuple(x.clone() for x in q_states_cpu)
    for update in range(1, 9):
        val = (1.0 if update % 2 else -1.0) * 0.01 * update
        cfg = dict(_DEFAULTS, lr=_DEFAULTS.get('lr') * update)
        q_grad.fill_(val)
        q_step.fill_(update - 1)
        adamw_update(*q_states, q_grad, q_step, **cfg)
        cpu_g = torch.full((128,), val, dtype=torch.float32)
        expected = adamw_update_golden(*ref, cpu_g, torch.tensor([update - 1], dtype=torch.int64), **cfg)
        ref = tuple(x.float() for x in expected)
    torch.npu.current_stream().synchronize()
    assert_adamw_close(q_states, expected)
    torch.testing.assert_close(q_step.cpu(), torch.tensor([7], dtype=torch.int64), rtol=0, atol=0)


def _invalid_tensor_case(kind, base_args, cpu_var, device):
    var, m, v, grad, step = base_args
    overlap_buf = torch.ones((38,), dtype=torch.float32, device=device)
    byte_buf = torch.zeros((40,), dtype=torch.float32, device=device)
    i64_step = byte_buf.view(torch.int64)[:1]
    broadcast = torch.ones((1,), dtype=torch.float32, device=device).expand(37)
    cases = {
        'cpu_var': (cpu_var, m, v, grad, step),
        'wrong_dtype': (var, m.half(), v, grad, step),
        'wrong_shape': (var, m, v[:-1], grad, step),
        'noncontiguous': (var, m, v, torch.ones((74,), device=device)[::2], step),
        'broadcast_zero_stride': (var, m, v, broadcast, step),
        'cpu_step': (var, m, v, grad, torch.tensor([0], dtype=torch.int64)),
        'step_two_elems': (var, m, v, grad, torch.zeros((2,), dtype=torch.int64, device=device)),
        'step_int32': (var, m, v, grad, step.int()),
        'step_alias': (var, m, v, grad, var[:1]),
        'step_int64_overlap': (byte_buf[1:38], m, v, grad, i64_step),
        'exact_alias': (var, var, v, grad, step),
        'var_grad_alias': (var, m, v, var, step),
        'partial_overlap': (overlap_buf[:-1], m, v, overlap_buf[1:], step),
        'rank_0': (*[torch.empty((), device=device) for _ in range(4)], step),
        'rank_9': (*[torch.empty((1,) * 9, device=device) for _ in range(4)], step),
        'non_tensor': ('not_a_tensor', m, v, grad, step),
    }
    found = cases.get(kind)
    if found is None:
        raise KeyError(kind)
    return found


@pytest.mark.npu
@pytest.mark.parametrize(
    'kind',
    [
        'cpu_var',
        'wrong_dtype',
        'wrong_shape',
        'noncontiguous',
        'broadcast_zero_stride',
        'cpu_step',
        'step_two_elems',
        'step_int32',
        'step_alias',
        'step_int64_overlap',
        'exact_alias',
        'var_grad_alias',
        'partial_overlap',
        'rank_0',
        'rank_9',
        'non_tensor',
    ],
)
def test_adamw_update_tensor_validation(kind):
    device = get_device()
    cpu_states, cpu_grad = _build_pattern_inputs((37,))
    dev_states = tuple(x.to(device) for x in cpu_states)
    dev_grad = cpu_grad.to(device)
    dev_step = torch.zeros((1,), dtype=torch.int64, device=device)
    before = tuple(x.cpu().clone() for x in dev_states)
    bad_args = _invalid_tensor_case(kind, (*dev_states, dev_grad, dev_step), cpu_states[0], device)
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        adamw_update(*bad_args)
    for tensor, old in zip(dev_states, before, strict=True):
        torch.testing.assert_close(tensor.cpu(), old, rtol=0, atol=0)


@pytest.mark.npu
@pytest.mark.parametrize(
    'options',
    [
        {'lr': -1.0},
        {'lr': float('nan')},
        {'lr': float('inf')},
        {'lr': 1e100},
        {'lr': 10**400},
        {'lr': 1 + 2j},
        {'beta1': 1.0},
        {'beta1': 1.0 - 2.0**-30},
        {'beta2': -0.1},
        {'beta2': 1.0 - 2.0**-30},
        {'weight_decay': -0.1},
        {'eps': 0.0},
        {'eps': 1e-50},
    ],
    ids=[
        'neg_lr',
        'nan_lr',
        'inf_lr',
        'overflow_lr',
        'big_int_lr',
        'complex_lr',
        'beta1_one',
        'beta1_rounds_to_one',
        'neg_beta2',
        'beta2_rounds_to_one',
        'neg_decay',
        'zero_eps',
        'underflow_eps',
    ],
)
def test_adamw_update_scalar_validation(options):
    device = get_device()
    cpu_states, cpu_grad = _build_pattern_inputs((37,))
    dev_states = tuple(x.to(device) for x in cpu_states)
    dev_grad = cpu_grad.to(device)
    dev_step = torch.zeros((1,), dtype=torch.int64, device=device)
    before = tuple(x.cpu().clone() for x in dev_states)
    with pytest.raises((TypeError, ValueError, RuntimeError)):
        adamw_update(*dev_states, dev_grad, dev_step, **options)
    for tensor, old in zip(dev_states, before, strict=True):
        torch.testing.assert_close(tensor.cpu(), old, rtol=0, atol=0)


def _make_compile_state(shape, step_dtype, device, update):
    cpu_states, cpu_grad = _build_pattern_inputs(shape, update=update)
    dev_states = tuple(x.to(device) for x in cpu_states)
    dev_grad = cpu_grad.to(device)
    dev_step = torch.tensor([update - 1], dtype=step_dtype, device=device)
    return dev_states, dev_grad, dev_step


def _advance_compile_state(state_bundle, shape, step_dtype, device, step_idx):
    dev_states, dev_grad, dev_step = state_bundle
    if step_idx == 1:
        _, next_grad = _build_pattern_inputs(shape, update=2)
        dev_grad.copy_(next_grad)
        dev_step.fill_(1)
        return dev_states, dev_grad, dev_step
    if step_idx == 2:
        return _make_compile_state(shape, step_dtype, device, update=3)
    return state_bundle


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
@pytest.mark.parametrize(
    ('shape', 'step_dtype'),
    [
        ((64,), torch.int64),
        ((512,), torch.float32),
        ((16160, 256), torch.int64),
        ((0,), torch.int64),
    ],
    ids=['single_i64', 'small_f32', 'rank2_i64', 'empty_i64'],
)
@torch.inference_mode()
def test_adamw_update_compile(shape, step_dtype):
    device = get_device()
    compiled = torch.compile(adamw_update, backend='npugraph_ex', fullgraph=True, dynamic=False)
    bundle = _make_compile_state(shape, step_dtype, device, update=1)
    for step_idx in range(3):
        bundle = _advance_compile_state(bundle, shape, step_dtype, device, step_idx)
        dev_states, dev_grad, dev_step = bundle
        cpu_before = tuple(x.cpu().clone() for x in dev_states)
        cpu_grad = dev_grad.cpu().clone()
        cpu_step = dev_step.cpu().clone()
        expected = adamw_update_golden(*cpu_before, cpu_grad, cpu_step, **_DEFAULTS)
        compiled(*dev_states, dev_grad, dev_step)
        assert_adamw_close(dev_states, expected)
        torch.testing.assert_close(dev_grad.cpu(), cpu_grad, rtol=0, atol=0)
        torch.testing.assert_close(dev_step.cpu(), cpu_step, rtol=0, atol=0)


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
def test_adamw_update_compile_no_grad():
    device = get_device()
    dev_states, dev_grad, dev_step = _make_compile_state((128,), torch.int64, device, update=1)
    compiled = torch.compile(adamw_update, backend='npugraph_ex', fullgraph=True, dynamic=False)
    grad_before = torch.is_grad_enabled()
    with torch.no_grad():
        for step_idx in range(2):
            dev_step.fill_(step_idx)
            expected = adamw_update_golden(
                *(x.cpu().clone() for x in dev_states),
                dev_grad.cpu().clone(),
                dev_step.cpu().clone(),
                **_DEFAULTS,
            )
            compiled(*dev_states, dev_grad, dev_step)
            assert_adamw_close(dev_states, expected)
            dev_grad.mul_(0.5)
    if torch.is_grad_enabled() != grad_before:
        raise AssertionError('compiled call changed caller grad mode')


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
@torch.inference_mode()
def test_adamw_update_compile_model():
    def model(var, m, v, grad, step):
        scaled_grad = grad * 2.0
        adamw_update(var, m, v, scaled_grad, step)
        return var.sum()

    device = get_device()
    compiled = torch.compile(model, backend='npugraph_ex', fullgraph=True, dynamic=False)
    bundle = _make_compile_state((256,), torch.int64, device, update=1)
    for step_idx in range(3):
        bundle = _advance_compile_state(bundle, (256,), torch.int64, device, step_idx)
        dev_states, dev_grad, dev_step = bundle
        expected = adamw_update_golden(
            *(x.cpu().clone() for x in dev_states),
            (dev_grad * 2.0).cpu(),
            dev_step.cpu().clone(),
            **_DEFAULTS,
        )
        out = compiled(*dev_states, dev_grad, dev_step)
        assert_adamw_close(dev_states, expected)
        torch.testing.assert_close(out.cpu(), expected[0].float().sum(), rtol=1e-4, atol=1e-4)
        del out


def _inspect_graph_events(fn):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        fn()
        torch.npu.synchronize()
    events = {event.key: event.count for event in profile.key_averages()}
    names = ('acl_graph_capture', 'acl_graph_replay', 'fx_run_eagerly')
    return {name: events.get(name, 0) for name in names}


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
@torch.inference_mode()
def test_adamw_update_graph_replay():
    device = get_device()
    dev_states, dev_grad, dev_step = _make_compile_state((512,), torch.int64, device, update=1)
    compiled = torch.compile(adamw_update, backend='npugraph_ex', fullgraph=True, dynamic=False)

    expected1 = adamw_update_golden(
        *(x.cpu().clone() for x in dev_states), dev_grad.cpu().clone(), dev_step.cpu().clone(), **_DEFAULTS
    )
    events1 = _inspect_graph_events(lambda: compiled(*dev_states, dev_grad, dev_step))
    assert_adamw_close(dev_states, expected1)
    if events1.get('fx_run_eagerly') or not events1.get('acl_graph_capture'):
        raise AssertionError(f'expected ACL graph capture on first call: {events1}')

    dev_grad.add_(0.125)
    dev_step.fill_(1)
    expected2 = adamw_update_golden(
        *(x.cpu().clone() for x in dev_states), dev_grad.cpu().clone(), dev_step.cpu().clone(), **_DEFAULTS
    )
    events2 = _inspect_graph_events(lambda: compiled(*dev_states, dev_grad, dev_step))
    assert_adamw_close(dev_states, expected2)
    if events2.get('fx_run_eagerly') or events2.get('acl_graph_capture') or not events2.get('acl_graph_replay'):
        raise AssertionError(f'expected pure ACL graph replay on second call: {events2}')


@pytest.mark.npu
def test_adamw_update_registration_and_fake(monkeypatch):
    device = get_device()
    dev_states, dev_grad, dev_step = _make_compile_state((64,), torch.int64, device, update=1)
    torch.library.opcheck(
        adamw_update,
        (*dev_states, dev_grad, dev_step),
        kwargs=_DEFAULTS,
        test_utils=('test_schema', 'test_faketensor'),
    )
    module = sys.modules.get('cann_ops_tilelang.optim.adamw_update')
    if module is None:
        raise AssertionError('adamw_update module must be loaded')

    def fail(*args, **kwargs):
        raise AssertionError('fake execution must not call implementation or device query')

    monkeypatch.setattr(module, '_adamw_update_impl', fail)
    monkeypatch.setattr(module, 'get_num_vector_cores', fail)
    monkeypatch.setattr(module, 'get_adamw_small_kernel', fail)
    with FakeTensorMode():
        base = torch.empty((128,), dtype=torch.float32, device='npu')
        fs = torch.empty((1,), dtype=torch.int64, device='npu')
        adamw_update(base[0:16], base[16:32], base[32:48], base[48:64], fs)
        with pytest.raises(ValueError, match='overlap'):
            adamw_update(base[0:16], base[8:24], base[32:48], base[48:64], fs)


def _verify_safe_graph_replay(compiled, device):
    safe_cfg = dict(_DEFAULTS, lr=2.0**40, eps=2.0**-80)
    s_var = torch.empty((64,), dtype=torch.float32, device=device)
    s_m = torch.empty_like(s_var)
    s_v = torch.empty_like(s_var)
    s_g = torch.empty_like(s_var)
    s_step = torch.empty((1,), dtype=torch.int64, device=device)
    rounds = (
        (-1.990269675057768e35, 3.2764202493034846e34, 2.065369367675995, -1.069562636739744e-29, 38),
        (-1.990269675057768e35, 3.2764202493034846e34, 2.065369367675995, -1.069562636739744e-29, 38),
        (0.0, 1.0, 1.0, 0.0, 39),
    )
    for idx, (pv, mv, vv, gv, sv) in enumerate(rounds):
        s_var.fill_(pv)
        s_m.fill_(mv)
        s_v.fill_(vv)
        s_g.fill_(gv)
        s_step.fill_(sv)
        expected = adamw_update_golden(
            s_var.cpu().clone(),
            s_m.cpu().clone(),
            s_v.cpu().clone(),
            s_g.cpu().clone(),
            s_step.cpu().clone(),
            **safe_cfg,
        )
        events = _inspect_graph_events(lambda: compiled(s_var, s_m, s_v, s_g, s_step, **safe_cfg))
        assert_adamw_close((s_var, s_m, s_v), expected)
        if idx == 0:
            if events.get('fx_run_eagerly') or not events.get('acl_graph_capture'):
                raise AssertionError(f'expected safe ACL graph capture on first call: {events}')
        elif events.get('fx_run_eagerly') or events.get('acl_graph_capture') or not events.get('acl_graph_replay'):
            raise AssertionError(f'expected pure safe ACL graph replay on call {idx + 1}: {events}')


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
@torch.inference_mode()
def test_adamw_update_compile_extra_paths():
    device = get_device()
    compiled = torch.compile(adamw_update, backend='npugraph_ex', fullgraph=True, dynamic=False)
    size = 256 * 256 * get_num_vector_cores() + 17
    backing = [torch.zeros((size + 8,), dtype=torch.float32, device=device) for _ in range(4)]
    cpu_states, cpu_grad = _build_pattern_inputs((size,))
    for buf, src in zip(backing, (*cpu_states, cpu_grad), strict=True):
        buf[:size].copy_(src)
        buf[slice(1, 1 + size)].copy_(src)
    for offset in (0, 1):
        views = [buf[slice(offset, offset + size)] for buf in backing]
        dev_step = torch.tensor([2], dtype=torch.int64, device=device)
        for step_idx in range(2):
            dev_step.fill_(step_idx + 2)
            expected = adamw_update_golden(
                *(x.cpu().clone() for x in views[:3]),
                views[3].cpu().clone(),
                dev_step.cpu().clone(),
                **_DEFAULTS,
            )
            compiled(views[0], views[1], views[2], views[3], dev_step)
            assert_adamw_close(views[:3], expected)
    _verify_safe_graph_replay(compiled, device)


def _check_core_switch(compiled, bundle, launched_cores, expected_cores):
    dev_states, dev_grad, dev_step = bundle
    launched_cores.clear()
    cpu_grad = dev_grad.cpu().clone()
    cpu_step = dev_step.cpu().clone()
    expected = adamw_update_golden(*(x.cpu().clone() for x in dev_states), cpu_grad, cpu_step, **_DEFAULTS)
    compiled(*dev_states, dev_grad, dev_step)
    assert_adamw_close(dev_states, expected)
    torch.testing.assert_close(dev_grad.cpu(), cpu_grad, rtol=0, atol=0)
    torch.testing.assert_close(dev_step.cpu(), cpu_step, rtol=0, atol=0)
    if not launched_cores or set(launched_cores) != {expected_cores}:
        raise AssertionError(f'expected cores {expected_cores}, got {launched_cores}')


@pytest.mark.npu
@pytest.mark.usefixtures('isolated_graph_rng', 'reset_compile_cache')
@torch.inference_mode()
def test_adamw_update_compile_core_config(monkeypatch):
    module = sys.modules.get('cann_ops_tilelang.optim.adamw_update')
    if module is None:
        raise AssertionError('adamw_update module must be loaded')
    launched_cores = []

    def record_small(step_dtype, cores, single_wave=False):
        launched_cores.append(cores)
        return get_adamw_small_kernel(step_dtype, cores, single_wave)

    def record_staged(step_dtype, cores):
        launched_cores.append(cores)
        return get_adamw_staged_kernel(step_dtype, cores)

    monkeypatch.setattr(module, 'get_adamw_small_kernel', record_small)
    monkeypatch.setattr(module, 'get_adamw_staged_kernel', record_staged)
    monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
    try:
        reset_runtime_config()
        available = get_num_vector_cores()
        bundle = _make_compile_state((512,), torch.int64, get_device(), update=1)
        compiled = torch.compile(adamw_update, backend='npugraph_ex', fullgraph=True, dynamic=False)
        _check_core_switch(compiled, bundle, launched_cores, available)

        set_num_ai_cores(1)
        bundle[2].fill_(1)
        _check_core_switch(compiled, bundle, launched_cores, 2)

        monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '1')
        clear_runtime_caches()
        bundle[2].fill_(2)
        _check_core_switch(compiled, bundle, launched_cores, 1)

        big_bundle = _make_compile_state((256 * 256 + 17,), torch.int64, get_device(), update=1)
        _check_core_switch(compiled, big_bundle, launched_cores, 1)

        monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '0')
        clear_runtime_caches()
        with pytest.raises(ValueError, match='OPS_TILELANG_NUM_VECTOR_CORES'):
            get_num_vector_cores()
    finally:
        monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        reset_runtime_config()


@pytest.mark.npu
@pytest.mark.benchmark
@pytest.mark.parametrize(
    'shape',
    [
        (32320, 7168),
        (32320, 4096),
        (16160, 7168),
        (16160, 4096),
    ],
    ids=['32320x7168', '32320x4096', '16160x7168', '16160x4096'],
)
def test_adamw_update_benchmark(benchmark_timer, benchmark_record, shape):
    device = get_device()
    var = torch.randn(shape, dtype=torch.float32, device=device)
    m = torch.zeros_like(var)
    v = torch.zeros_like(var)
    grad = torch.randn_like(var)
    step = torch.tensor([38], dtype=torch.int64, device=device)
    adamw_update(var, m, v, grad, step)
    time_us = benchmark_timer(lambda: adamw_update(var, m, v, grad, step))
    num_bytes = 28 * var.numel() + 8
    benchmark_record(
        kernel='adamw_update',
        operation='update',
        params={'shape': 'x'.join(map(str, shape)), 'dtype': 'float32'},
        time_us=time_us,
        bandwidth_gbs=num_bytes / time_us / 1e3,
    )
