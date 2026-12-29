# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import os
from typing import NamedTuple

import pytest
import torch
import torch_npu  # noqa: F401  (registers the NPU device and npugraph_ex backend)

import cann_ops_tilelang
from cann_ops_tilelang.config import get_device
from cann_ops_tilelang.normalization.gemma_fused_add_rmsnorm_kernel import get_gemma_fused_add_rmsnorm_kernel
from tests.normalization.test_norm import assert_core_config_recompiles
from tests.testing.generator import get_test_level

os.environ['TILELANG_PRINT_ON_COMPILATION'] = '0'
pytestmark = pytest.mark.npu

_EPS = 1e-6
_TEST_LEVEL = get_test_level()

_TOLERANCE = {
    torch.float32: {'atol': 1e-4, 'rtol': 1e-4},
    torch.float16: {'atol': 1e-3, 'rtol': 1e-3},
    torch.bfloat16: {'atol': 4e-3, 'rtol': 1e-2},
}


def assert_close(actual: torch.Tensor, expected: torch.Tensor, *, name: str = '') -> None:
    """Compare two tensors using the dtype-specific tolerance table."""
    msg = (lambda text: f'{name}: {text}') if name else None
    torch.testing.assert_close(actual, expected, msg=msg, **_TOLERANCE[actual.dtype])


def gemma_fused_add_rmsnorm_ref(x, weight, eps, residual):
    """Gemma fused add + RMSNorm reference: x -> (1 + w) * (x + residual) / sqrt(E[(x + residual)^2] + eps)."""
    out_dtype = x.dtype
    summed = x.to(torch.float32) + residual.to(torch.float32)
    residual_out = summed.to(out_dtype)
    mean_square = torch.mean(summed * summed, dim=-1, keepdim=True)
    rstd = torch.rsqrt(mean_square + eps)
    normalized = summed * rstd * (1.0 + weight.to(torch.float32))
    return normalized.to(out_dtype), residual_out


class GemmaInputs(NamedTuple):
    x: torch.Tensor
    residual: torch.Tensor
    weight: torch.Tensor


def _make_inputs(num_tokens: int, hidden_size: int, dtype: torch.dtype, weight_std: float = 0.1) -> GemmaInputs:
    weight = torch.empty((hidden_size,), dtype=dtype, device=get_device())
    weight.normal_(mean=0.0, std=weight_std)
    x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=get_device())
    residual = torch.randn_like(x)
    return GemmaInputs(x, residual, weight)


def _gemma_fused_add_rmsnorm_test_params() -> list[tuple]:
    """Hidden sizes x token counts x dtypes; level 0 is a core subset, level 2 adds wider shapes."""
    if _TEST_LEVEL == 0:
        hidden_sizes = [2560, 3584]
        token_counts = [1, 128]
    elif _TEST_LEVEL == 1:
        hidden_sizes = [2560, 3584, 4608, 5376]
        token_counts = [1, 128, 4096]
    else:
        hidden_sizes = [1024, 2560, 3584, 4608, 5376, 8192]
        token_counts = [1, 128, 4096]
    params: list[tuple] = []
    for hidden_size in hidden_sizes:
        for num_tokens in token_counts:
            for dtype in [torch.float32, torch.float16, torch.bfloat16]:
                params.append((num_tokens, hidden_size, dtype))
    return params


def _row_tail_test_params() -> list[tuple]:
    """num_tokens not divisible by the kernel's rows-per-task (block_m), so the last task holds valid + padding rows."""
    if _TEST_LEVEL == 0:
        return [
            (57, 2560, torch.float32),
            (57, 4608, torch.bfloat16),
        ]
    params = [
        (57, 2560, torch.float32),
        (57, 2560, torch.bfloat16),
        (57, 4608, torch.bfloat16),
        (57, 5376, torch.bfloat16),
        (4095, 2560, torch.bfloat16),
    ]
    if _TEST_LEVEL >= 2:
        params += [
            (4095, 5376, torch.bfloat16),
            (1000, 3584, torch.float16),
        ]
    return params


_UNALIGNED_L1 = (1, 33, 63, 65)
_UNALIGNED_L2 = (1, 33, 63, 65, 127)


def _unaligned_hidden_sizes() -> list[int]:
    if _TEST_LEVEL == 0:
        return [33, 65]
    if _TEST_LEVEL == 1:
        return list(_UNALIGNED_L1)
    return list(_UNALIGNED_L2)


def _run_and_check(num_tokens: int, hidden_size: int, dtype: torch.dtype, eps: float = _EPS) -> None:
    torch.manual_seed(0)
    x, residual, weight = _make_inputs(num_tokens, hidden_size, dtype)
    weight_before = weight.clone()
    x_ptr, residual_ptr = x.data_ptr(), residual.data_ptr()
    x_stride, residual_stride = x.stride(), residual.stride()

    # Reference (pure PyTorch), computed before the in-place kernel call
    ref_input, ref_residual = gemma_fused_add_rmsnorm_ref(x, weight, eps, residual)

    # Kernel under test (in-place on x and residual; returns None)
    assert cann_ops_tilelang.gemma_fused_add_rmsnorm(x, residual, weight, eps) is None
    torch.npu.synchronize()
    assert x.data_ptr() == x_ptr and residual.data_ptr() == residual_ptr
    assert x.stride() == x_stride and residual.stride() == residual_stride
    assert torch.equal(weight, weight_before), 'weight must not be modified'
    assert torch.equal(residual, ref_residual), 'residual: exact cast_T(input.float() + residual.float()) expected'
    assert_close(x, ref_input, name='input')


@pytest.mark.parametrize('num_tokens,hidden_size,dtype', _gemma_fused_add_rmsnorm_test_params())
def test_gemma_fused_add_rmsnorm(num_tokens: int, hidden_size: int, dtype: torch.dtype) -> None:
    _run_and_check(num_tokens, hidden_size, dtype)


@pytest.mark.parametrize('num_tokens,hidden_size,dtype', _row_tail_test_params())
def test_gemma_fused_add_rmsnorm_row_tail(num_tokens: int, hidden_size: int, dtype: torch.dtype) -> None:
    _run_and_check(num_tokens, hidden_size, dtype)


@pytest.mark.parametrize('hidden_size', _unaligned_hidden_sizes())
@pytest.mark.parametrize('dtype', [torch.float32, torch.float16, torch.bfloat16])
def test_gemma_fused_add_rmsnorm_unaligned_hidden(hidden_size: int, dtype: torch.dtype) -> None:
    """Hidden sizes below and just above one SIMD vector exercise the padded tail lanes."""
    _run_and_check(3, hidden_size, dtype)


def test_gemma_fused_add_rmsnorm_overflow_to_inf() -> None:
    """16-bit casts follow IEEE overflow semantics (±inf) like the PyTorch reference, without saturation."""
    dtype = torch.float16
    hidden_size = 64
    max_finite = 65504.0
    weight_zero = torch.zeros(hidden_size, dtype=dtype, device=get_device())

    # residual overflow case
    x = torch.full((1, hidden_size), max_finite, dtype=dtype, device=get_device())
    residual = torch.full_like(x, max_finite)
    ref_input, ref_residual = gemma_fused_add_rmsnorm_ref(x, weight_zero, _EPS, residual)
    assert torch.isinf(ref_residual).all() and (ref_residual > 0).all()
    cann_ops_tilelang.gemma_fused_add_rmsnorm(x, residual, weight_zero, _EPS)
    torch.npu.synchronize()
    assert torch.equal(residual, ref_residual)
    assert torch.equal(x, ref_input)

    # input overflow case
    weight_big = torch.full((hidden_size,), max_finite, dtype=dtype, device=get_device())
    x = torch.zeros((1, hidden_size), dtype=dtype, device=get_device())
    x[0, 0] = 1000.0
    residual = torch.zeros_like(x)
    ref_input, ref_residual = gemma_fused_add_rmsnorm_ref(x, weight_big, _EPS, residual)
    assert torch.isinf(ref_input[0, 0]) and ref_input[0, 0] > 0
    cann_ops_tilelang.gemma_fused_add_rmsnorm(x, residual, weight_big, _EPS)
    torch.npu.synchronize()
    assert torch.equal(residual, ref_residual)
    assert torch.equal(x, ref_input)


def test_gemma_fused_add_rmsnorm_large_token_index_uses_int64() -> None:
    """Huge token counts must lower with int64 row/task arithmetic instead of overflowing int32."""
    cases = [
        (8589934400, 1, 'float16', 4, 2, 48),
        (2147483600, 1, 'float16', 1, 1, 48),
        (2147483599, 1, 'float16', 1, 1, 48),
        (2147483647, 1, 'float16', 1, 1, 48),
        (2147483647, 1, 'float16', 4, 2, 48),
        (8589934584, 65, 'float16', 4, 2, 1),
        (8589934584, 64, 'bfloat16', 4, 2, 1),
        (2147483647, 16384, 'bfloat16', 1, 1, 1),
    ]
    for num_tokens, hidden_size, dtype, block_m, num_stages, num_cores in cases:
        kernel = get_gemma_fused_add_rmsnorm_kernel(
            num_tokens, hidden_size, dtype, _EPS, block_m, num_stages, num_cores
        )
        source = kernel.get_kernel_source()
        case = (num_tokens, hidden_size, dtype, block_m, num_stages, num_cores)
        assert 'int64_t' in source or 'pto.i64' in source, case
        assert 'for (' in source or 'for ' in source, case
        assert 'inp' in source and 'residual' in source, case


def test_gemma_fused_add_rmsnorm_exact_values() -> None:
    """Hand-computed values: checks the (1 + w) scaling, the eps placement after the mean, and the residual output."""
    dtype = torch.float32
    hidden_size = 64
    x = torch.zeros((2, hidden_size), dtype=dtype, device=get_device())
    residual = torch.zeros_like(x)
    weight = torch.full((hidden_size,), 0.5, dtype=dtype, device=get_device())
    x[0], residual[0] = 1.0, 0.0  # row 0: x = 1, mean(x^2) = 1
    x[1], residual[1] = 2.0, 1.0  # row 1: x = 3, mean(x^2) = 9
    cann_ops_tilelang.gemma_fused_add_rmsnorm(x, residual, weight, _EPS)
    torch.npu.synchronize()
    expected = torch.tensor([1.5 / (1.0 + _EPS) ** 0.5, 4.5 / (9.0 + _EPS) ** 0.5], dtype=dtype, device=get_device())
    assert_close(x[:, 0], expected, name='input')
    assert torch.equal(residual[0], torch.ones(hidden_size, dtype=dtype, device=get_device()))
    assert torch.equal(residual[1], torch.full((hidden_size,), 3.0, dtype=dtype, device=get_device()))


def test_gemma_fused_add_rmsnorm_eps() -> None:
    """A non-default eps must be honoured after the mean; small inputs make a misplaced or ignored eps visible."""
    dtype = torch.float32
    eps = 1e-3
    torch.manual_seed(0)
    x, residual, weight = _make_inputs(4, 64, dtype)
    x, residual = x * 0.1, residual * 0.1
    ref_input, ref_residual = gemma_fused_add_rmsnorm_ref(x, weight, eps, residual)
    cann_ops_tilelang.gemma_fused_add_rmsnorm(x, residual, weight, eps)
    torch.npu.synchronize()
    assert torch.equal(residual, ref_residual)
    assert_close(x, ref_input, name='input')
    wrong_eps = gemma_fused_add_rmsnorm_ref(residual, weight, _EPS, torch.zeros_like(residual))[0]
    assert not torch.allclose(x, wrong_eps, **_TOLERANCE[dtype]), 'kernel result is indistinguishable from eps=1e-6'


def test_gemma_fused_add_rmsnorm_reproducible() -> None:
    """Deterministic operator: two runs on identical inputs must agree bitwise."""
    dtype = torch.bfloat16
    torch.manual_seed(0)
    x, residual, weight = _make_inputs(128, 3584, dtype)
    outs = []
    for _ in range(2):
        x_run, residual_run = x.clone(), residual.clone()
        cann_ops_tilelang.gemma_fused_add_rmsnorm(x_run, residual_run, weight, _EPS)
        torch.npu.synchronize()
        outs.append(x_run.clone())
    assert torch.equal(outs[0], outs[1])


# Batch sizes and hidden sizes (including values that are not multiples of the
# 64-element SIMD vector) follow the reference operator test grid. The reference
# operator's ``enable_pdl`` argument is not applicable on NPU and is omitted.
if _TEST_LEVEL == 0:
    _REF_BATCH_SIZES = [1, 99]
    _REF_HIDDEN_SIZES = [111, 3584, 16384]
elif _TEST_LEVEL == 1:
    _REF_BATCH_SIZES = [1, 19, 99, 989]
    _REF_HIDDEN_SIZES = [111, 500, 1024, 3072, 3584, 4096, 8192, 16384]
else:
    _REF_BATCH_SIZES = [1, 19, 99, 989]
    _REF_HIDDEN_SIZES = [64, 111, 500, 1024, 2048, 3072, 3584, 4096, 8192, 16384]


@pytest.mark.parametrize('contiguous', [True, False])
@pytest.mark.parametrize('hidden_size', _REF_HIDDEN_SIZES)
@pytest.mark.parametrize('batch_size', _REF_BATCH_SIZES)
def test_gemma_fused_add_rmsnorm_reference_cases(batch_size: int, hidden_size: int, contiguous: bool) -> None:
    dtype = torch.float16
    eps = 1e-6
    torch.manual_seed(0)
    if contiguous:
        x = torch.randn(batch_size, hidden_size, dtype=dtype, device=get_device())
    else:
        x = torch.randn(batch_size, hidden_size * 2, device=get_device()).to(dtype)[:, :hidden_size]
    residual = torch.randn_like(x)
    weight = torch.randn(hidden_size, dtype=dtype, device=get_device())

    ref_input, ref_residual = gemma_fused_add_rmsnorm_ref(x, weight, eps, residual)
    assert cann_ops_tilelang.gemma_fused_add_rmsnorm(x, residual, weight, eps) is None
    torch.npu.synchronize()
    # residual comes from randn_like(x), which may or may not keep x's strides.
    assert x.stride() == ((hidden_size * 2, 1) if not contiguous else (hidden_size, 1))
    assert torch.equal(residual, ref_residual)
    # Same tolerance as the reference test.
    assert_close(x, ref_input, name=f'input at batch {batch_size}, hidden {hidden_size}, contiguous {contiguous}')


@torch.inference_mode()
def test_gemma_fused_add_rmsnorm_rejects_invalid_inputs() -> None:
    dtype = torch.bfloat16
    torch.manual_seed(0)
    x, residual, weight = _make_inputs(8, 2560, dtype)

    with pytest.raises(ValueError, match='2D'):
        cann_ops_tilelang.gemma_fused_add_rmsnorm(x[0], residual[0], weight)
    with pytest.raises(ValueError, match='unsupported dtype'):
        cann_ops_tilelang.gemma_fused_add_rmsnorm(x.int(), residual.int(), weight.int())
    with pytest.raises(ValueError, match='residual must match'):
        cann_ops_tilelang.gemma_fused_add_rmsnorm(x, residual.float(), weight)
    with pytest.raises(ValueError, match='residual must match'):
        cann_ops_tilelang.gemma_fused_add_rmsnorm(x, residual[:, :2558], weight)
    with pytest.raises(ValueError, match='weight must have shape'):
        cann_ops_tilelang.gemma_fused_add_rmsnorm(x, residual, weight[:-1])
    with pytest.raises(ValueError, match='weight must have shape'):
        cann_ops_tilelang.gemma_fused_add_rmsnorm(x, residual, weight.float())
    for bad_eps in (0.0, -1e-6, float('nan'), float('inf'), 5.877471754111438e-39, 1e-40):
        with pytest.raises(ValueError, match='eps'):
            cann_ops_tilelang.gemma_fused_add_rmsnorm(x, residual, weight, bad_eps)


@torch.inference_mode()
def test_gemma_fused_add_rmsnorm_empty_input() -> None:
    """Empty tensors are a no-op: validation still runs and no kernel is launched."""
    dtype = torch.float16
    for num_tokens, hidden_size in [(0, 2560), (4, 0), (0, 0)]:
        x = torch.empty((num_tokens, hidden_size), dtype=dtype, device=get_device())
        residual = torch.empty_like(x)
        weight = torch.empty((hidden_size,), dtype=dtype, device=get_device())
        assert cann_ops_tilelang.gemma_fused_add_rmsnorm(x, residual, weight, _EPS) is None
        torch.library.opcheck(
            torch.ops.cann_ops_tilelang.gemma_fused_add_rmsnorm,
            (x, residual, weight),
            kwargs={'eps': _EPS},
            test_utils=('test_faketensor',),
        )
    with pytest.raises(ValueError, match='eps'):
        cann_ops_tilelang.gemma_fused_add_rmsnorm(
            torch.empty((0, 2560), dtype=dtype, device=get_device()),
            torch.empty((0, 2560), dtype=dtype, device=get_device()),
            torch.empty((2560,), dtype=dtype, device=get_device()),
            0.0,
        )


@torch.inference_mode()
def test_gemma_fused_add_rmsnorm_schema_and_fake() -> None:
    dtype = torch.bfloat16
    torch.manual_seed(0)
    x, residual, weight = _make_inputs(4, 2560, dtype)
    torch.library.opcheck(
        torch.ops.cann_ops_tilelang.gemma_fused_add_rmsnorm,
        (x, residual, weight),
        kwargs={'eps': _EPS},
        test_utils=('test_schema', 'test_faketensor'),
    )


def _compile_op():
    return torch.compile(
        cann_ops_tilelang.gemma_fused_add_rmsnorm,
        backend='npugraph_ex',
        fullgraph=True,
        dynamic=False,
    )


@torch.inference_mode()
def test_gemma_fused_add_rmsnorm_compile() -> None:
    dtype = torch.bfloat16
    hidden_size = 3584
    torch.manual_seed(0)
    x, residual, weight = _make_inputs(128, hidden_size, dtype)
    weight_before = weight.clone()
    compiled = _compile_op()
    for step in range(3):
        if step == 1:
            # Update values while keeping the input storage unchanged.
            x.copy_(torch.randn_like(x))
            residual.copy_(torch.randn_like(residual))
        elif step == 2:
            # Replace both inputs with new tensors of the same shape.
            x, residual, _ = _make_inputs(128, hidden_size, dtype)

        x_ptr, residual_ptr = x.data_ptr(), residual.data_ptr()
        ref_input, ref_residual = gemma_fused_add_rmsnorm_ref(x, weight, _EPS, residual)
        assert compiled(x, residual, weight, _EPS) is None
        torch.npu.synchronize()
        assert x.data_ptr() == x_ptr and residual.data_ptr() == residual_ptr
        assert torch.equal(weight, weight_before), 'weight must not be modified'
        assert torch.equal(residual, ref_residual), f'residual at step {step}'
        assert_close(x, ref_input, name=f'input at step {step}')


@torch.inference_mode()
@pytest.mark.parametrize(
    'num_tokens,hidden_size,contiguous',
    [(19, 111, True), (99, 500, False), (128, 1024, False), (1, 16384, True)],
    ids=['unaligned-hidden', 'unaligned-strided', 'aligned-strided', 'wide-hidden'],
)
def test_gemma_fused_add_rmsnorm_compile_tail_strided_wide(num_tokens: int, hidden_size: int, contiguous: bool) -> None:
    dtype = torch.float16
    compiled = _compile_op()
    for step in range(2):
        torch.manual_seed(step)
        if contiguous:
            x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=get_device())
        else:
            x = torch.randn(num_tokens, hidden_size * 2, device=get_device()).to(dtype)[:, :hidden_size]
        residual = torch.randn_like(x)
        weight = torch.randn(hidden_size, dtype=dtype, device=get_device())
        weight_before = weight.clone()
        x_ptr, residual_ptr = x.data_ptr(), residual.data_ptr()
        ref_input, ref_residual = gemma_fused_add_rmsnorm_ref(x, weight, _EPS, residual)
        assert compiled(x, residual, weight, _EPS) is None
        torch.npu.synchronize()
        assert x.data_ptr() == x_ptr and residual.data_ptr() == residual_ptr
        assert torch.equal(weight, weight_before), 'weight must not be modified'
        assert torch.equal(residual, ref_residual), f'residual at step {step}'
        assert_close(x, ref_input, name=f'input at step {step}')


@torch.inference_mode()
def test_gemma_fused_add_rmsnorm_compile_core_configuration(monkeypatch) -> None:
    torch.manual_seed(0)
    x, residual, weight = _make_inputs(128, 3584, torch.bfloat16)
    run = _compile_op()
    assert_core_config_recompiles(
        lambda: run(x, residual, weight, _EPS), get_gemma_fused_add_rmsnorm_kernel, monkeypatch
    )


_BENCH_DTYPES = {'bf16': torch.bfloat16, 'fp16': torch.float16, 'fp32': torch.float32}


@pytest.mark.benchmark
@pytest.mark.parametrize('dtype', list(_BENCH_DTYPES))
@pytest.mark.parametrize('hidden_size', [2560, 3584, 4608, 5376])
@pytest.mark.parametrize('num_tokens', [4096])
def test_gemma_fused_add_rmsnorm_benchmark(
    num_tokens: int, hidden_size: int, dtype: str, benchmark_timer, benchmark_record
) -> None:
    torch_dtype = _BENCH_DTYPES[dtype]
    torch.manual_seed(0)
    x, residual, weight = _make_inputs(num_tokens, hidden_size, torch_dtype)
    cann_ops_tilelang.gemma_fused_add_rmsnorm(x, residual, weight, _EPS)
    time_us = benchmark_timer(lambda: cann_ops_tilelang.gemma_fused_add_rmsnorm(x, residual, weight, _EPS))
    # input and residual are each read and written once; weight is read once.
    io_bytes = (4 * x.numel() + weight.numel()) * x.element_size()
    benchmark_record(
        kernel='gemma_fused_add_rmsnorm',
        operation='fwd',
        params={'num_tokens': num_tokens, 'hidden_size': hidden_size, 'dtype': dtype},
        time_us=time_us,
        bandwidth_gbs=io_bytes / time_us / 1e3,
    )


def _inspect_call(compiled, *args):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        compiled(*args)
        torch.npu.synchronize()
    events = {event.key: event.count for event in profile.key_averages()}
    names = ('acl_graph_capture', 'acl_graph_replay', 'fx_run_eagerly')
    return {name: events.get(name, 0) for name in names}


@torch.inference_mode()
@pytest.mark.parametrize(
    'num_tokens,hidden_size,contiguous',
    [(128, 3584, True), (19, 111, True), (99, 500, False), (1, 16384, True)],
    ids=['aligned', 'unaligned-hidden', 'unaligned-strided', 'wide-hidden'],
)
def test_gemma_fused_add_rmsnorm_compile_capture_and_replay(
    num_tokens: int, hidden_size: int, contiguous: bool
) -> None:
    dtype = torch.float16
    torch.manual_seed(0)
    if contiguous:
        x = torch.randn(num_tokens, hidden_size, dtype=dtype, device=get_device())
    else:
        x = torch.randn(num_tokens, hidden_size * 2, device=get_device()).to(dtype)[:, :hidden_size]
    residual = torch.randn_like(x)
    weight = torch.randn(hidden_size, dtype=dtype, device=get_device())
    compiled = _compile_op()

    first = _inspect_call(compiled, x, residual, weight, _EPS)
    assert first['acl_graph_capture'] > 0, first
    assert first['fx_run_eagerly'] == 0, first

    second = _inspect_call(compiled, x, residual, weight, _EPS)
    assert second['acl_graph_replay'] > 0, second
    assert second['fx_run_eagerly'] == 0, second
