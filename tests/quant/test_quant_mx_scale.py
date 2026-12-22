# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

from __future__ import annotations

import math
import os
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import ShapeEnv

import cann_ops_tilelang
from cann_ops_tilelang import quant_mx_scale
from cann_ops_tilelang.config import (
    clear_runtime_caches,
    get_device,
    get_num_ai_cores,
    get_num_vector_cores,
    reset_runtime_config,
    set_num_ai_cores,
)
from cann_ops_tilelang.quant.quant_mx_scale import (
    _compute_int_encoder_params,
    _quant_mx_scale_fake,
    _quant_mx_scale_impl,
    _ScaleOptions,
)
from tests.quant.quant_mx_scale_ref import (
    ELEM_DTYPE_SPECS,
    assert_quant_mx_scale_exact,
    quant_mx_scale_golden,
    unpack_cann_pair,
)
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level
from tests.testing.numeric import count_bytes
from tests.testing.quant import call_quant_graph, check_quant_graph_replay, compile_quant_graph

_DTYPES = {
    'bfloat16': torch.bfloat16,
    'float16': torch.float16,
    'float32': torch.float32,
}


def _case(
    shape: tuple[int, ...],
    dtype: str,
    block_size: int,
    elem_dtype: str = 'fp8_e4m3fn',
    scale_alg: str = 'rceil',
    clamp_min: float = 0.0,
    layout: str = 'compact',
    dst_type_max: float | None = None,
) -> dict:
    item = {
        'shape': shape,
        'dtype': dtype,
        'block_size': block_size,
        'elem_dtype': elem_dtype,
        'scale_alg': scale_alg,
        'clamp_min': clamp_min,
        'layout': layout,
    }
    if dst_type_max is not None:
        item['dst_type_max'] = dst_type_max
    return item


_L0_PARAMS = (
    _case((1, 512), 'bfloat16', 32, clamp_min=1e-4),
    _case((32, 448), 'bfloat16', 64, clamp_min=1e-4),
    _case((64, 512), 'bfloat16', 32),
    _case((2048, 512), 'bfloat16', 32, clamp_min=1e-4),
    _case((2048, 512), 'float16', 32, layout='cann_pair'),
    _case((1024, 512), 'float32', 32, layout='cann_pair'),
    _case((1024, 512), 'bfloat16', 128, clamp_min=1e-4),
    _case((1024, 512), 'float32', 128, clamp_min=1e-4),
    _case((1024, 512), 'bfloat16', 32, scale_alg='ocp_floor', layout='cann_pair'),
    _case((16, 64, 128), 'bfloat16', 32, elem_dtype='fp4_e2m1', clamp_min=6.0 * (2.0**-126)),
    _case((101, 448), 'bfloat16', 64, layout='cann_pair'),
    _case((101, 500), 'bfloat16', 32),
    _case((65, 500), 'float32', 32),
    _case((16, 17), 'bfloat16', 17),
    _case((16, 17), 'float16', 17, elem_dtype='fp6_e3m2', scale_alg='ocp_floor', layout='cann_pair'),
    _case((8, 17), 'float32', 17, dst_type_max=0.25),
)

_L1_EXTRA_PARAMS = (
    _case((4096, 1280), 'bfloat16', 32, clamp_min=1e-4),
    _case((2048, 24, 256), 'bfloat16', 32, scale_alg='ocp_floor'),
    _case((2048, 448), 'bfloat16', 64, clamp_min=1e-4),
    _case((65, 1000), 'bfloat16', 32),
    _case((913, 2000), 'float16', 64, elem_dtype='fp8_e5m2'),
    _case((33, 4070), 'bfloat16', 32),
    _case((128,), 'bfloat16', 32, elem_dtype='fp4_e1m2'),
    _case((448,), 'bfloat16', 64, layout='cann_pair'),
    _case((2, 3, 4, 128), 'float16', 64, elem_dtype='fp6_e2m3', layout='cann_pair'),
    _case((6, 100), 'bfloat16', 48, elem_dtype='none'),
    _case((4, 512), 'float32', 256, scale_alg='ocp_floor'),
)

_L2_EXTRA_PARAMS = (
    _case((16384, 5120), 'bfloat16', 32, clamp_min=1e-4),
    _case((16384, 4096), 'bfloat16', 128, clamp_min=1e-4),
    _case((16384, 4096), 'float16', 32, layout='cann_pair'),
    _case((8192, 4096), 'float32', 128, clamp_min=1e-4),
    _case((16453, 500), 'bfloat16', 32),
    _case((14343, 32), 'bfloat16', 32),
)

_BENCHMARK_PARAMS = (
    _case((65536, 7168), 'bfloat16', 32, elem_dtype='fp4_e2m1', clamp_min=6.0 * (2.0**-126)),
    _case((32768, 7168), 'bfloat16', 128, clamp_min=1e-4),
    _case((32768, 5120), 'bfloat16', 32, layout='cann_pair'),
    _case((32768, 4096), 'float16', 32, layout='cann_pair'),
    _case((16384, 4096), 'float32', 32, layout='cann_pair'),
    _case((32768, 448), 'bfloat16', 64, layout='cann_pair'),
    _case((16453, 500), 'bfloat16', 32),
    _case((64, 512), 'bfloat16', 32, clamp_min=1e-4),
)


def _generate_precision_params(level: int) -> list[dict]:
    if level == 0:
        return list(_L0_PARAMS)
    if level == 1:
        return list(_L0_PARAMS + _L1_EXTRA_PARAMS)
    return list(_L0_PARAMS + _L1_EXTRA_PARAMS + _L2_EXTRA_PARAMS)


def _bits_to_f32(bits: int) -> float:
    return struct.unpack('<f', struct.pack('<I', bits))[0]


def _default_opts(**overrides) -> _ScaleOptions:
    return _ScaleOptions(**overrides)


def _check_matches_golden(x_cpu: torch.Tensor, block_size: int = 32, *, msg: str = '', **kwargs) -> torch.Tensor:
    device = get_device()
    expected = quant_mx_scale_golden(x_cpu, block_size, **kwargs)
    x_npu = x_cpu.to(device)
    before = x_cpu.clone()
    actual = quant_mx_scale(x_npu, block_size, **kwargs)
    if actual.device != x_npu.device:
        raise AssertionError(f'{msg} device mismatch: {actual.device} vs {x_npu.device}')
    if actual.untyped_storage() is x_npu.untyped_storage():
        raise AssertionError(f'{msg} output must not alias input storage')
    assert_quant_mx_scale_exact(actual, expected, msg=msg)
    if not bool(torch.equal(x_npu.cpu().view(torch.uint8), before.view(torch.uint8))):
        raise AssertionError(f'{msg} input tensor was modified')
    return actual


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


def test_quant_mx_scale_public_exports():
    if cann_ops_tilelang.quant_mx_scale is not quant_mx_scale:
        raise AssertionError('quant_mx_scale root export mismatch')
    if cann_ops_tilelang.quant.quant_mx_scale is not quant_mx_scale:
        raise AssertionError('quant_mx_scale domain export mismatch')


def test_quant_mx_scale_cold_import_no_npu_init():
    src_dir = str(Path(__file__).resolve().parents[2] / 'src')
    env = dict(os.environ)
    old_pp = env.get('PYTHONPATH', '')
    env['PYTHONPATH'] = f'{src_dir}{os.pathsep}{old_pp}' if old_pp else src_dir
    code = 'import torch, cann_ops_tilelang; assert not hasattr(torch, "npu") or not torch.npu.is_initialized()'
    proc = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, check=False)
    if proc.returncode != 0:
        raise AssertionError(f'Cold import initialized NPU or failed: {proc.stderr}')


def test_quant_mx_scale_reference_examples_and_negative_controls():
    x_zero = torch.zeros((1, 32), dtype=torch.float32)
    if int(quant_mx_scale_golden(x_zero, 32, scale_alg='rceil', clamp_min=0.0).item()) != 0:
        raise AssertionError('zero block without clamp_min must encode to 0')
    if int(quant_mx_scale_golden(x_zero, 32, scale_alg='rceil', clamp_min=1e-4).item()) != 105:
        raise AssertionError('zero block with E4M3 clamp_min=1e-4 must encode to 105')
    if int(quant_mx_scale_golden(x_zero, 32, elem_dtype='fp4_e2m1', clamp_min=6.0 * (2.0**-126)).item()) != 1:
        raise AssertionError('zero block with FP4 clamp_min=6*2^-126 must encode to 1')
    x_448 = torch.full((1, 32), 448.0, dtype=torch.float32)
    if int(quant_mx_scale_golden(x_448, 32, scale_alg='rceil').item()) != 127:
        raise AssertionError('amax=448 with E4M3 rceil must encode to 127')
    if int(quant_mx_scale_golden(x_448, 32, scale_alg='ocp_floor').item()) != 127:
        raise AssertionError('amax=448 with E4M3 ocp_floor must encode to 127')
    good = quant_mx_scale_golden(x_448, 32)
    assert_quant_mx_scale_exact(good, good)
    with pytest.raises(AssertionError, match='bit mismatch'):
        assert_quant_mx_scale_exact(torch.tensor([[128]], dtype=torch.uint8), good)
    with pytest.raises(AssertionError, match='NaN/0xFF position mismatch'):
        assert_quant_mx_scale_exact(torch.tensor([[255]], dtype=torch.uint8), good)
    with pytest.raises(AssertionError, match='shape mismatch'):
        assert_quant_mx_scale_exact(torch.tensor([127], dtype=torch.uint8), good)
    with pytest.raises(AssertionError, match='contiguous'):
        assert_quant_mx_scale_exact(torch.zeros((2, 2), dtype=torch.uint8).t(), torch.zeros((2, 2), dtype=torch.uint8))


def test_quant_mx_scale_encoder_params_cpu():
    enc, need_sub = _compute_int_encoder_params('rceil', 'fp8_e4m3fn', None, 0.0)
    if need_sub or enc[0] != 0 or enc[2] != -8:
        raise AssertionError(f'Unexpected E4M3 rceil params: {enc}, {need_sub}')
    enc_sub, need_sub_small = _compute_int_encoder_params('rceil', 'fp8_e4m3fn', 2.0**-149, 0.0)
    if not need_sub_small or enc_sub[3] != 0 or enc_sub[4] != 0:
        raise AssertionError(f'Unexpected subnormal q_max params: {enc_sub}, {need_sub_small}')


def test_quant_mx_scale_validation_cpu():
    cpu_x = torch.randn((4, 64), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match='NPU'):
        quant_mx_scale(cpu_x, 32)
    with pytest.raises(TypeError, match='torch.Tensor'):
        _quant_mx_scale_impl([[1.0]], 32, _default_opts())
    with FakeTensorMode():
        fx = torch.empty((4, 64), dtype=torch.bfloat16, device='npu')
        with pytest.raises(ValueError, match='at least 1'):
            quant_mx_scale(torch.empty((), dtype=torch.bfloat16, device='npu'), 32)
        with pytest.raises(TypeError, match='bfloat16'):
            quant_mx_scale(torch.empty((4, 64), dtype=torch.int32, device='npu'), 32)
        with pytest.raises(ValueError, match='contiguous'):
            quant_mx_scale(fx.t(), 32)
        with pytest.raises(ValueError, match='positive'):
            quant_mx_scale(fx, 0)
        with pytest.raises(TypeError, match='positive integer'):
            _quant_mx_scale_fake(fx, True)
        with pytest.raises(ValueError, match='elem_dtype'):
            quant_mx_scale(fx, 32, elem_dtype='bad')
        with pytest.raises(ValueError, match='scale_alg'):
            quant_mx_scale(fx, 32, scale_alg='rtne')
        with pytest.raises(TypeError, match='out_dtype'):
            quant_mx_scale(fx, 32, out_dtype=torch.int8)
        with pytest.raises(ValueError, match='layout'):
            quant_mx_scale(fx, 32, layout='bad')
        with pytest.raises(ValueError, match='divisible'):
            quant_mx_scale(torch.empty((4, 50), dtype=torch.bfloat16, device='npu'), 32, allow_tail_pad=False)
        for bad_cmin in (-1e-4, -1e-50, float('nan'), float('inf'), float('-inf'), 1e40):
            with pytest.raises(ValueError):
                quant_mx_scale(fx, 32, clamp_min=bad_cmin)
        with pytest.raises(ValueError, match="scale_alg='rceil'"):
            quant_mx_scale(fx, 32, scale_alg='ocp_floor', clamp_min=1e-50)
        for bad_dmax in (0.0, -1.0, 1e-50, float('nan'), float('inf'), 1e40):
            with pytest.raises(ValueError):
                quant_mx_scale(fx, 32, dst_type_max=bad_dmax)
        with pytest.raises(ValueError, match="scale_alg='rceil'"):
            quant_mx_scale(fx, 32, scale_alg='ocp_floor', dst_type_max=448.0)


def test_quant_mx_scale_scalar_guards_cpu():
    with FakeTensorMode():
        fx = torch.empty((4, 64), dtype=torch.bfloat16, device='npu')
        with pytest.raises((ValueError, RuntimeError)):
            quant_mx_scale(fx, 32, clamp_min=10**400)
        with pytest.raises((ValueError, RuntimeError)):
            quant_mx_scale(fx, 32, dst_type_max=10**400)
        with pytest.raises(ValueError, match='finite FP32'):
            _quant_mx_scale_impl(fx, 32, _default_opts(clamp_min=10**400))
        with pytest.raises(TypeError, match='real scalar'):
            _quant_mx_scale_fake(fx, 32, clamp_min=True)
        with pytest.raises(TypeError, match='real scalar'):
            _quant_mx_scale_fake(fx, 32, dst_type_max=True)
        with pytest.raises(TypeError, match='real scalar'):
            _quant_mx_scale_fake(fx, 32, scale_alg='ocp_floor', dst_type_max=True)
        with pytest.raises(TypeError, match='allow_tail_pad'):
            _quant_mx_scale_fake(fx, 32, allow_tail_pad=1)
    with pytest.raises(TypeError, match='real scalar'):
        quant_mx_scale_golden(torch.zeros((1, 32), dtype=torch.float32), 32, scale_alg='ocp_floor', dst_type_max=True)


def test_quant_mx_scale_symint_divisibility_cpu():
    se_backed = ShapeEnv()
    mode_backed = FakeTensorMode(shape_env=se_backed)
    meta_bad = torch.empty((4, 50), dtype=torch.bfloat16, device='meta')
    meta_ok = torch.empty((4, 64), dtype=torch.bfloat16, device='meta')
    with mode_backed:
        fx_bad = mode_backed.from_tensor(meta_bad, static_shapes=False).to('npu')
        fx_ok = mode_backed.from_tensor(meta_ok, static_shapes=False).to('npu')
        if not isinstance(fx_bad.shape[1], torch.SymInt) or not isinstance(fx_ok.shape[1], torch.SymInt):
            raise AssertionError(f'Expected backed SymInt dims: {fx_bad.shape}, {fx_ok.shape}')
        with pytest.raises(ValueError, match='divisible'):
            quant_mx_scale(fx_bad, 32, allow_tail_pad=False)
        out_ok = quant_mx_scale(fx_ok, 32, allow_tail_pad=False)
        if not isinstance(out_ok.shape[1], torch.SymInt) or int(out_ok.shape[1]) != 2:
            raise AssertionError(f'backed SymInt shape mismatch: {out_ok.shape}')
    se_unbacked = ShapeEnv()
    with FakeTensorMode(shape_env=se_unbacked):
        u0 = se_unbacked.create_unbacked_symint()
        u1 = se_unbacked.create_unbacked_symint()
        out_u = quant_mx_scale(torch.empty((u0, u1), dtype=torch.bfloat16, device='npu'), 32, allow_tail_pad=False)
        if not isinstance(out_u.shape[0], torch.SymInt) or not isinstance(out_u.shape[1], torch.SymInt):
            raise AssertionError(f'unbacked 2D SymInt shape mismatch: {out_u.shape}')


def test_quant_mx_scale_fake_isolation_and_symint_cpu(monkeypatch):
    module = sys.modules.get('cann_ops_tilelang.quant.quant_mx_scale')
    if module is None:
        raise AssertionError('quant_mx_scale module must be loaded')

    def fail(*args, **kwargs):
        raise AssertionError('fake execution must not call runtime implementation or device queries')

    monkeypatch.setattr(module, '_quant_mx_scale_impl', fail)
    monkeypatch.setattr(module, 'get_num_vector_cores', fail)

    with FakeTensorMode():
        fx = torch.empty((4, 448), dtype=torch.bfloat16, device='npu')
        fc = quant_mx_scale(fx, 64, layout='compact')
        fp = quant_mx_scale(fx, 64, layout='cann_pair')
        if tuple(fc.shape) != (4, 7) or fc.dtype != torch.uint8:
            raise AssertionError(f'compact fake metadata mismatch: {fc.shape}, {fc.dtype}')
        if tuple(fp.shape) != (4, 4, 2) or fp.untyped_storage() is fx.untyped_storage():
            raise AssertionError(f'cann_pair fake metadata mismatch: {fp.shape}')
        e8m0 = getattr(torch, 'float8_e8m0fnu', None)
        if e8m0 is not None:
            fe = quant_mx_scale(fx, 64, out_dtype=e8m0)
            if fe.dtype != e8m0:
                raise AssertionError(f'e8m0 fake dtype mismatch: {fe.dtype}')

    se_unbacked = ShapeEnv()
    with FakeTensorMode(shape_env=se_unbacked):
        u0 = se_unbacked.create_unbacked_symint()
        fx_u = torch.empty((u0, 500), dtype=torch.bfloat16, device='npu')
        fy_c = quant_mx_scale(fx_u, 32, layout='compact')
        fy_p = quant_mx_scale(fx_u, 32, layout='cann_pair')
        if not isinstance(fy_c.shape[0], torch.SymInt) or fy_c.shape[1] != 16:
            raise AssertionError(f'unbacked compact SymInt mismatch: {fy_c.shape}')
        if not isinstance(fy_p.shape[0], torch.SymInt) or tuple(fy_p.shape[1:]) != (8, 2):
            raise AssertionError(f'unbacked cann_pair SymInt mismatch: {fy_p.shape}')


@pytest.mark.npu
@pytest.mark.parametrize('params', _generate_precision_params(get_test_level()), ids=make_param_id)
def test_quant_mx_scale_precision(params):
    shape = params.get('shape')
    dtype = _DTYPES.get(params.get('dtype'))
    block_size = params.get('block_size')
    x_cpu = torch.randn(shape, dtype=dtype) * 12.0
    flat = x_cpu.reshape(-1, shape[-1])
    flat[0, : min(block_size, shape[-1])] = 0.0
    if flat.shape[0] > 1:
        flat[1, 0] = 65504.0 if dtype is torch.float16 else 1e5
    _check_matches_golden(
        x_cpu,
        block_size,
        elem_dtype=params.get('elem_dtype'),
        scale_alg=params.get('scale_alg'),
        dst_type_max=params.get('dst_type_max'),
        clamp_min=params.get('clamp_min'),
        layout=params.get('layout'),
        msg=make_param_id(params),
    )


@pytest.mark.npu
def test_quant_mx_scale_exhaustive_fp16_and_bf16_patterns():
    u16 = torch.arange(65536, dtype=torch.int32).to(torch.uint16)
    fp16_vals = u16.view(torch.float16)
    bf16_vals = u16.view(torch.bfloat16)
    x_fp16_simd = fp16_vals.unsqueeze(-1).expand(65536, 32).contiguous()
    x_bf16_simd = bf16_vals.unsqueeze(-1).expand(65536, 32).contiguous()
    for alg in ('rceil', 'ocp_floor'):
        _check_matches_golden(x_fp16_simd, 32, scale_alg=alg, msg=f'fp16_simd_{alg}')
        _check_matches_golden(x_bf16_simd, 32, scale_alg=alg, msg=f'bf16_simd_{alg}')
    _check_matches_golden(fp16_vals.unsqueeze(-1).contiguous(), 1, scale_alg='rceil', msg='fp16_simt')
    _check_matches_golden(
        bf16_vals.unsqueeze(-1).contiguous(), 1, elem_dtype='none', scale_alg='rceil', msg='bf16_simt'
    )


@pytest.mark.npu
def test_quant_mx_scale_fp32_subnormal_and_ulp_boundaries():
    test_bits = (
        0x00000000,
        0x80000000,
        0x00000001,
        0x003FFFFF,
        0x00400000,
        0x00400001,
        0x007FFFFF,
        0x00800000,
        0x00800001,
        0x045FFFFF,
        0x04600000,
        0x04600001,
        0x04600002,
        0x04E00000,
        0x04E00001,
        0x43DFFFFF,
        0x43E00000,
        0x43E00001,
        0x7F000000,
        0x7F000001,
        0x7F7FFFFF,
        0x7F800000,
        0xFF800000,
        0x7F800001,
        0x7FC00000,
        0xFFFFFFFF,
    )
    vals = torch.tensor([_bits_to_f32(b) for b in test_bits], dtype=torch.float32)
    x_simd = vals.unsqueeze(-1).expand(len(test_bits), 32).contiguous()
    for ed in ('none', 'fp8_e4m3fn', 'fp8_e5m2', 'fp4_e2m1', 'fp4_e1m2'):
        for alg in ('rceil', 'ocp_floor'):
            _check_matches_golden(x_simd, 32, elem_dtype=ed, scale_alg=alg, msg=f'f32_{ed}_{alg}')
    flt_max = _bits_to_f32(0x7F7FFFFF)
    x_sn = torch.tensor([[2.0**-149, 2.0**-140, 2.0**-128, 2.0**-126, 2.0, 4.0, flt_max, 0.0]], dtype=torch.float32)
    for dmax in (2.0**-149, 3.0 * (2.0**-149), 2.0**-130, 0.25, 0.3, _bits_to_f32(0x3F7FFFFF), flt_max):
        _check_matches_golden(x_sn, 1, dst_type_max=dmax, msg=f'subnorm_dmax_{dmax}')
    bf16_sn = torch.tensor([[0x0001, 0x0040, 0x007F, 0x8001, 0xFF81]], dtype=torch.uint16).view(torch.bfloat16)
    _check_matches_golden(bf16_sn, 1, dst_type_max=2.0**-149, msg='bf16_subnorm_dmax')
    fp16_sn = torch.tensor([[0.0, 2.0**-24, 1.0]], dtype=torch.float16)
    _check_matches_golden(fp16_sn, 1, clamp_min=2.0**-140, dst_type_max=0.25, msg='fp16_subnorm_clamp')


@pytest.mark.npu
def test_quant_mx_scale_padded_2d_and_tail_paths():
    x_tiny = torch.zeros((2, 1), dtype=torch.bfloat16)
    x_tiny[1, 0] = 448.0
    _check_matches_golden(x_tiny, 128, clamp_min=1e-4, layout='cann_pair', msg='p2d_bs128_2x1')
    p2d_cases = (
        ((65, 129), torch.float32, 128, 'rceil', 1e-4, 'compact'),
        ((129, 255), torch.float16, 128, 'rceil', 1e-4, 'compact'),
        ((33, 384), torch.bfloat16, 128, 'rceil', 1e-4, 'cann_pair'),
        ((17, 4095), torch.float32, 128, 'rceil', 1e-4, 'compact'),
        ((33, 500), torch.bfloat16, 32, 'ocp_floor', 0.0, 'compact'),
        ((1025, 64), torch.bfloat16, 64, 'rceil', 1e-4, 'compact'),
        ((1025, 128), torch.bfloat16, 128, 'rceil', 1e-4, 'compact'),
        ((130, 128), torch.float32, 128, 'rceil', 1e-4, 'compact'),
        ((1, 128), torch.float16, 128, 'rceil', 1e-4, 'compact'),
        ((3, 128), torch.float32, 128, 'rceil', 1e-4, 'compact'),
    )
    for shape, dt, bs, alg, cmin, layout in p2d_cases:
        x = torch.randn(shape, dtype=dt) * 10.0
        _check_matches_golden(x, bs, scale_alg=alg, clamp_min=cmin, layout=layout, msg=f'tail_{shape}_{bs}')
    out_p2d = _check_matches_golden(
        torch.zeros((1, 448), dtype=torch.bfloat16), 64, clamp_min=1e-4, layout='cann_pair', msg='p2d_odd_pad_zero'
    )
    if int(out_p2d.cpu()[0, -1, 1].item()) != 0 or int(out_p2d.cpu()[0, 0, 0].item()) != 105:
        raise AssertionError(f'padded_2d odd cann_pair pad byte polluted: {out_p2d.cpu()}')
    out_simt = _check_matches_golden(
        torch.zeros((1, 17), dtype=torch.float16), 17, clamp_min=1e-4, layout='cann_pair', msg='simt_odd_pad_zero'
    )
    if int(out_simt.cpu()[0, 0, 1].item()) != 0 or int(out_simt.cpu()[0, 0, 0].item()) != 105:
        raise AssertionError(f'simt odd cann_pair pad byte polluted: {out_simt.cpu()}')


@pytest.mark.npu
def test_quant_mx_scale_nan_and_snan_propagation_all_paths():
    specs = ((torch.float32, 0x7F800001), (torch.bfloat16, 0x7F81), (torch.float16, 0x7C01))
    for dt, bits in specs:
        if dt is torch.float32:
            snan = torch.tensor([bits], dtype=torch.int32).view(torch.float32)[0]
        else:
            snan = torch.tensor([bits], dtype=torch.uint16).view(dt)[0]
        snan_cases = (
            ((4, 32), 32, 17),
            ((3, 128), 128, 127),
            ((2051, 32), 32, 31),
            ((1025, 64), 64, 63),
            ((65, 500), 32, 499),
            ((4, 17), 17, 16),
        )
        for shape, bs, pos in snan_cases:
            x = torch.full(shape, 1.0, dtype=dt)
            x[0, pos] = snan
            x[-1, 0] = float('inf')
            out = _check_matches_golden(x, bs, clamp_min=1e-4, msg=f'snan_{dt}_{shape}')
            if int(out.cpu()[0, -1].item()) != 255 or int(out.cpu()[-1, 0].item()) != 255:
                raise AssertionError(f'sNaN/Inf did not propagate to 255 for {dt} {shape}')


@pytest.mark.npu
def test_quant_mx_scale_all_elem_dtypes_and_out_dtypes():
    exps = torch.randint(-12, 12, (11, 256), dtype=torch.int32)
    x_base = (torch.rand(11, 256) * 2.0 - 1.0) * torch.pow(2.0, exps.float())
    x_base[0, :64] = 0.0
    x_base[1, :64] = -0.0
    e8m0 = getattr(torch, 'float8_e8m0fnu', None)
    for dt in (torch.bfloat16, torch.float16, torch.float32):
        x_cpu = x_base.to(dt)
        for ed in ELEM_DTYPE_SPECS:
            _check_matches_golden(x_cpu, 64, elem_dtype=ed, scale_alg='rceil', msg=f'ed_{dt}_{ed}')
            _check_matches_golden(x_cpu, 64, elem_dtype=ed, scale_alg='ocp_floor', msg=f'ed_fl_{dt}_{ed}')
    if e8m0 is not None:
        for layout in ('compact', 'cann_pair'):
            _check_matches_golden(x_base.to(torch.bfloat16), 32, out_dtype=e8m0, layout=layout, msg=f'e8m0_{layout}')


def _check_unaligned_slice(device, total_len: int, offset: int, shape: tuple[int, int], dtype, bs: int, msg: str):
    backing = torch.randn((total_len,), dtype=dtype, device=device)
    before = backing.cpu().clone()
    count = shape[0] * shape[1]
    end = offset + count
    unaligned = backing[offset:end].view(shape)
    if (unaligned.data_ptr() & 31) == 0:
        raise AssertionError(f'{msg} expected non-32B-aligned pointer')
    out_u = quant_mx_scale(unaligned, bs)
    assert_quant_mx_scale_exact(out_u, quant_mx_scale_golden(unaligned.cpu(), bs), msg=msg)
    torch.testing.assert_close(backing.cpu(), before, rtol=0, atol=0)


@pytest.mark.npu
def test_quant_mx_scale_empty_unaligned_and_subclasses():
    device = get_device()
    for shape in ((0,), (0, 128), (16, 0), (0, 0)):
        for layout in ('compact', 'cann_pair'):
            _check_matches_golden(torch.empty(shape, dtype=torch.bfloat16), 32, layout=layout, msg=f'empty_{shape}')
    _check_unaligned_slice(device, 4096, 3, (32, 32), torch.bfloat16, 32, 'unaligned_1c')
    _check_unaligned_slice(device, 40000, 3, (1100, 32), torch.float32, 32, 'unaligned_flat')
    _check_unaligned_slice(device, 12000, 3, (17, 500), torch.float16, 32, 'unaligned_p2d')
    _check_unaligned_slice(device, 1024, 3, (8, 17), torch.bfloat16, 17, 'unaligned_simt')
    _check_matches_golden(torch.randn((16, 64), dtype=torch.bfloat16), 32, allow_tail_pad=False, msg='no_tail_pad')
    _check_matches_golden(torch.randn((4, 64), dtype=torch.bfloat16), 2**62, msg='huge_block_size')

    class WrapTensor(torch.Tensor):
        pass

    param = torch.nn.Parameter(torch.randn((4, 64), dtype=torch.bfloat16, device=device))
    out_param = quant_mx_scale(param, 32)
    assert_quant_mx_scale_exact(out_param, quant_mx_scale_golden(param.cpu(), 32), msg='parameter')
    wrapped = torch.randn((4, 64), dtype=torch.bfloat16, device=device).as_subclass(WrapTensor)
    out_wrap = quant_mx_scale(wrapped, 32)
    assert_quant_mx_scale_exact(out_wrap, quant_mx_scale_golden(wrapped.detach().cpu(), 32), msg='subclass')
    named = torch.randn((4, 64), dtype=torch.bfloat16, device=device, names=('N', 'D'))
    with pytest.raises(RuntimeError, match='Named tensors'):
        quant_mx_scale(named, 32)


@pytest.mark.npu
def test_quant_mx_scale_cann_native_3way():
    import torch_npu

    native_fn = getattr(torch_npu, 'npu_dynamic_mx_quant', None)
    if native_fn is None:
        pytest.skip('npu_dynamic_mx_quant is unavailable in this environment')
    device = get_device()
    cases = (
        ((64, 512), torch.bfloat16, 32, 'fp8_e4m3fn', 292, 'rceil', 1, 'cann_pair'),
        ((64, 512), torch.bfloat16, 32, 'fp8_e4m3fn', 292, 'ocp_floor', 0, 'cann_pair'),
        ((64, 512), torch.float16, 32, 'fp8_e4m3fn', 292, 'rceil', 1, 'cann_pair'),
        ((64, 512), torch.float32, 32, 'fp8_e4m3fn', 292, 'rceil', 1, 'cann_pair'),
        ((65, 448), torch.bfloat16, 64, 'fp8_e4m3fn', 292, 'rceil', 1, 'cann_pair'),
        ((65, 500), torch.bfloat16, 32, 'fp8_e4m3fn', 292, 'rceil', 1, 'compact'),
    )
    for shape, dt, bs, ed, dst_enum, alg, cann_alg, layout in cases:
        x_cpu = torch.randn(shape, dtype=dt) * 10.0
        actual = _check_matches_golden(x_cpu, bs, elem_dtype=ed, scale_alg=alg, layout=layout, msg=f'cann_{shape}')
        _, s_cann = native_fn(
            x_cpu.to(device), axis=-1, round_mode='rint', dst_type=dst_enum, block_size=bs, scale_alg=cann_alg
        )
        s_ref = s_cann.cpu() if layout == 'cann_pair' else unpack_cann_pair(s_cann.cpu(), math.ceil(shape[-1] / bs))
        assert_quant_mx_scale_exact(actual, s_ref, msg=f'cann_3way_{shape}_{alg}')


@pytest.mark.npu
def test_quant_mx_scale_opcheck():
    device = get_device()
    x_bf16 = torch.randn((32, 512), dtype=torch.bfloat16, device=device)
    x_tail = torch.randn((17, 500), dtype=torch.float32, device=device)
    registered = torch.ops.cann_ops_tilelang.quant_mx_scale.default
    torch.library.opcheck(
        registered,
        (x_bf16, 32),
        {'elem_dtype': 'fp8_e4m3fn', 'scale_alg': 'rceil', 'clamp_min': 1e-4, 'layout': 'compact'},
        test_utils=('test_schema', 'test_faketensor'),
    )
    torch.library.opcheck(
        registered,
        (x_tail, 32),
        {'elem_dtype': 'fp8_e4m3fn', 'scale_alg': 'ocp_floor', 'layout': 'cann_pair'},
        test_utils=('test_schema', 'test_faketensor'),
    )
    e8m0 = getattr(torch, 'float8_e8m0fnu', None)
    if e8m0 is not None:
        torch.library.opcheck(
            registered,
            (x_bf16, 64),
            {'out_dtype': e8m0, 'layout': 'cann_pair'},
            test_utils=('test_schema', 'test_faketensor'),
        )


@pytest.mark.npu
@pytest.mark.parametrize('use_no_grad', [False, True])
def test_quant_mx_scale_compile_replay(use_no_grad, isolated_graph_rng, reset_compile_cache):
    _ = isolated_graph_rng, reset_compile_cache
    device = get_device()

    def fn(inp):
        return quant_mx_scale(inp * 1.5, 32, elem_dtype='fp8_e4m3fn', scale_alg='rceil', clamp_min=1e-4)

    compiled = compile_quant_graph(fn)
    x = torch.randn((128, 512), dtype=torch.bfloat16, device=device)
    records = []
    ctx = torch.no_grad() if use_no_grad else torch.inference_mode()
    with ctx:
        for step in range(3):
            if step == 1:
                x.normal_()
            elif step == 2:
                x = torch.randn_like(x)
            before = x.cpu().clone()
            expected = quant_mx_scale_golden((x * 1.5).cpu(), 32, clamp_min=1e-4)
            result, events = call_quant_graph(compiled, x)
            records.append(events)
            assert_quant_mx_scale_exact(result, expected, msg=f'compile_step_{step}')
            if not bool(torch.equal(x.cpu().view(torch.uint8), before.view(torch.uint8))):
                raise AssertionError('compiled call mutated input')
    check_quant_graph_replay(records)


def _replay_compile_case(device, shape: tuple[int, ...], bs: int, odt: torch.dtype, layout: str) -> None:
    compiled = compile_quant_graph(lambda inp, b=bs, od=odt, ly=layout: quant_mx_scale(inp, b, out_dtype=od, layout=ly))
    x = torch.randn(shape, dtype=torch.bfloat16, device=device)
    recs = []
    for step in range(2):
        if step == 1:
            x.normal_()
        res, ev = call_quant_graph(compiled, x)
        recs.append(ev)
        assert_quant_mx_scale_exact(
            res, quant_mx_scale_golden(x.cpu(), bs, out_dtype=odt, layout=layout), msg=f'cp_{shape}_{step}'
        )
    check_quant_graph_replay(recs)


@pytest.mark.npu
def test_quant_mx_scale_compile_paths_and_dynamic_block_size(isolated_graph_rng, reset_compile_cache):
    _ = isolated_graph_rng, reset_compile_cache
    device = get_device()
    e8m0 = getattr(torch, 'float8_e8m0fnu', None)
    path_cases = [
        ((16, 32), 32, torch.uint8, 'compact'),
        ((33, 500), 32, torch.uint8, 'compact'),
        ((8, 17), 17, torch.uint8, 'cann_pair'),
    ]
    if e8m0 is not None:
        path_cases.append(((32, 64), 32, e8m0, 'cann_pair'))
    with torch.inference_mode():
        for shape, bs, odt, layout in path_cases:
            _replay_compile_case(device, shape, bs, odt, layout)
        dyn_fn = torch.compile(quant_mx_scale, backend='npugraph_ex', fullgraph=True, dynamic=True)
        x_dyn = torch.randn((32, 128), dtype=torch.bfloat16, device=device)
        assert_quant_mx_scale_exact(dyn_fn(x_dyn, 32), quant_mx_scale_golden(x_dyn.cpu(), 32), msg='dyn_bs32')
        assert_quant_mx_scale_exact(dyn_fn(x_dyn, 64), quant_mx_scale_golden(x_dyn.cpu(), 64), msg='dyn_bs64')


def _check_graph_config_step(compiled, x, expected, expect_capture: bool, label: str) -> None:
    out, ev = call_quant_graph(compiled, x, 32)
    assert_quant_mx_scale_exact(out, expected, msg=label)
    if ev.get('fx_run_eagerly', 0) != 0:
        raise AssertionError(f'{label} fell back to eager: {ev}')
    if expect_capture and ev.get('acl_graph_capture', 0) <= 0:
        raise AssertionError(f'{label} expected graph capture: {ev}')
    if not expect_capture and (ev.get('acl_graph_capture', 0) != 0 or ev.get('acl_graph_replay', 0) <= 0):
        raise AssertionError(f'{label} expected graph replay: {ev}')


@pytest.mark.npu
def test_quant_mx_scale_compile_config_changes(monkeypatch, isolated_graph_rng, reset_compile_cache):
    _ = isolated_graph_rng, reset_compile_cache
    device = get_device()
    module = sys.modules.get('cann_ops_tilelang.quant.quant_mx_scale')
    if module is None:
        raise AssertionError('quant_mx_scale module must be loaded')
    orig_factory = module.get_quant_mx_scale_flat_kernel
    seen_cores: list[int] = []

    def spy_factory(dtype_str: str, block_size: int, tile_kib: int, cores: int):
        seen_cores.append(cores)
        return orig_factory(dtype_str, block_size, tile_kib, cores)

    monkeypatch.setattr(module, 'get_quant_mx_scale_flat_kernel', spy_factory)
    compiled = compile_quant_graph(quant_mx_scale)
    x = torch.randn((256, 512), dtype=torch.bfloat16, device=device)
    expected = quant_mx_scale_golden(x.cpu(), 32)
    try:
        with torch.inference_mode():
            _check_graph_config_step(compiled, x, expected, True, 'cfg_base')
            if seen_cores[-1] != get_num_vector_cores():
                raise AssertionError(f'Initial cores mismatch: {seen_cores}')
            set_num_ai_cores(max(1, get_num_ai_cores() // 2))
            _check_graph_config_step(compiled, x, expected, True, 'cfg_half_ai')
            if seen_cores[-1] != get_num_vector_cores():
                raise AssertionError(f'Half AI cores mismatch: {seen_cores}')
            with pytest.raises(ValueError):
                set_num_ai_cores(0)
            _check_graph_config_step(compiled, x, expected, False, 'cfg_after_bad')
            monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '1')
            clear_runtime_caches()
            _check_graph_config_step(compiled, x, expected, True, 'cfg_1core')
            if seen_cores[-1] != 1:
                raise AssertionError(f'1-core env mismatch: {seen_cores}')
            _check_matches_golden(torch.randn((17, 500), dtype=torch.bfloat16), 32, msg='1core_p2d')
            _check_matches_golden(torch.randn((8, 17), dtype=torch.bfloat16), 17, msg='1core_simt')
            monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
            reset_runtime_config()
            clear_runtime_caches()
            _check_graph_config_step(compiled, x, expected, True, 'cfg_restored')
    finally:
        monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        reset_runtime_config()
        clear_runtime_caches()


@pytest.mark.npu
@pytest.mark.benchmark
@pytest.mark.parametrize('params', _BENCHMARK_PARAMS, ids=make_param_id)
def test_quant_mx_scale_benchmark(benchmark_timer, benchmark_record, params):
    device = get_device()
    dtype = _DTYPES.get(params.get('dtype'))
    x = torch.randn(params.get('shape'), dtype=dtype, device=device)
    bs = params.get('block_size')
    kw = {
        'elem_dtype': params.get('elem_dtype'),
        'scale_alg': params.get('scale_alg'),
        'clamp_min': params.get('clamp_min'),
        'layout': params.get('layout'),
    }
    out = quant_mx_scale(x, bs, **kw)
    time_us = benchmark_timer(lambda: quant_mx_scale(x, bs, **kw))
    num_bytes = count_bytes(x, out)
    benchmark_record(
        kernel='quant_mx_scale',
        operation='fwd',
        params=params,
        time_us=time_us,
        bandwidth_gbs=num_bytes / time_us / 1e3,
    )
