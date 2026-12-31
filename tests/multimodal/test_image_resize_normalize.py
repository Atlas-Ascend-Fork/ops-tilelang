# MIT License
#
# Copyright (c) 2026 ops-tilelang contributors
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import pytest
import torch

from cann_ops_tilelang import image_resize_normalize
from cann_ops_tilelang.config import get_device
from tests.multimodal.image_resize_normalize_ref import image_resize_normalize_ref
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level
from tests.testing.numeric import count_bytes

pytestmark = pytest.mark.npu

_TOLERANCE = {torch.float16: 2e-3, torch.bfloat16: 2e-2, torch.float32: 2e-5}


def generate_test_params(level):
    shapes = [((1, 3, 256, 256), (224, 224)), ((1, 3, 7, 13), (11, 129))]
    if level >= 1:
        shapes += [((2, 1, 1, 17), (1, 1)), ((1, 64, 9, 1), (15, 7))]
    if level >= 2:
        shapes += [((1, 3, 17, 33), (1, 65)), ((1, 1, 1, 1), (3, 131))]
    params = []
    for shape, size in shapes:
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for align in (False, True):
                params.append(dict(shape=shape, size=size, dtype=dtype, align_corners=align))
    return params


def make_inputs(params):
    x = torch.randn(params['shape'], dtype=params['dtype'], device=get_device())
    mean = torch.randn(x.shape[1], dtype=x.dtype, device=x.device)
    std = torch.rand_like(mean) + 0.5
    return x, mean, std


@pytest.mark.parametrize('params', generate_test_params(get_test_level()), ids=make_param_id)
def test_image_resize_normalize(params):
    x, mean, std = make_inputs(params)
    result = image_resize_normalize(x, mean, std, *params['size'], params['align_corners'])
    expected = image_resize_normalize_ref(x, mean, std, *params['size'], params['align_corners'])
    assert result.shape == expected.shape
    assert result.dtype == x.dtype and result.device == x.device
    tol = _TOLERANCE[x.dtype]
    torch.testing.assert_close(result, expected, rtol=tol, atol=tol)


@pytest.mark.parametrize(
    ('shape', 'size', 'dtype'),
    [
        ((1, 1, 192, 192), (64, 48), torch.float16),
        ((1, 1, 130, 193), (64, 48), torch.bfloat16),
        ((1, 2, 195, 192), (65, 80), torch.float32),
    ],
)
def test_downsampling_specializations(shape, size, dtype):
    x, mean, std = make_inputs(dict(shape=shape, dtype=dtype))
    out = image_resize_normalize(x, mean, std, *size)
    expected = image_resize_normalize_ref(x.cpu(), mean.cpu(), std.cpu(), *size)
    tol = _TOLERANCE[dtype]
    torch.testing.assert_close(out.cpu(), expected, rtol=tol, atol=tol)


@pytest.mark.parametrize('height', [195, 130])
def test_fp32_half_pixel_coordinate(height):
    # At column 53 in a 192 -> 80 resize, rounding the multiply before the
    # subtraction changes the interpolation weight. Alternating values expose it.
    row = (torch.arange(192) % 2).float()
    x = row.expand(1, 4, height, 192).contiguous()
    mean = torch.zeros(4)
    std = torch.full((4,), 0.1)
    device = get_device()
    result = image_resize_normalize(x.to(device), mean.to(device), std.to(device), 65, 80)
    expected = image_resize_normalize_ref(x, mean, std, 65, 80)
    torch.testing.assert_close(result.cpu(), expected, rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(('hw', 'size'), [((1, 8), (1, 8)), ((128, 128), (128, 128)), ((195, 192), (65, 64))])
def test_tiny_normalization(hw, size, dtype):
    # Build on CPU so the test also checks that device loads preserve the bits.
    tiny = torch.finfo(dtype).tiny
    sub = torch.finfo(dtype).eps * tiny
    mean = torch.tensor([tiny, sub, -sub, 0, 0, tiny], dtype=dtype)
    std = torch.tensor([tiny, sub, -sub, sub, 2, 1], dtype=dtype)
    samples = torch.tensor([1.5 * tiny, 3 * sub, -3 * sub, 0, tiny, 1.5 * tiny], dtype=dtype)
    x = samples.view(1, -1, 1, 1).expand(1, -1, *hw).contiguous()
    device = get_device()
    out = image_resize_normalize(x.to(device), mean.to(device), std.to(device), *size)
    expected = torch.tensor([0.5, 2, 2, 0, tiny / 2, tiny / 2], dtype=dtype).view(1, -1, 1, 1).expand_as(out)
    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


def test_packed_bf16_subnormal_divisor():
    dtype = torch.bfloat16
    unit = torch.finfo(dtype).tiny * torch.finfo(dtype).eps
    x = torch.full((1, 1, 192, 144), 3 * unit, dtype=dtype)
    channel = torch.tensor([unit], dtype=dtype)
    device = get_device()
    out = image_resize_normalize(x.to(device), channel.to(device), channel.to(device), 64, 48)
    torch.testing.assert_close(out.cpu(), torch.full((1, 1, 64, 48), 2, dtype=dtype), rtol=0, atol=0)


def test_noncontiguous_inputs():
    device = get_device()
    x = torch.randn(1, 3, 17, 9, device=device).transpose(2, 3)
    mean = torch.randn(6, device=device)[::2]
    std = torch.ones(6, device=device)[::2]
    out = image_resize_normalize(x, mean, std, 11, 65)
    assert out.is_contiguous()
    torch.testing.assert_close(out, image_resize_normalize_ref(x, mean, std, 11, 65), rtol=2e-5, atol=2e-5)


def test_plain_nd_inputs():
    import torch_npu

    inputs = make_inputs(dict(shape=(1, 3, 7, 13), dtype=torch.float32))
    x, mean, std = (torch_npu.npu_format_cast(t, torch_npu.Format.ND) for t in inputs)
    assert all(torch_npu.get_npu_format(t) == torch_npu.Format.ND for t in (x, mean, std))
    out = image_resize_normalize(x, mean, std, 11, 129)
    expected = image_resize_normalize_ref(x.cpu(), mean.cpu(), std.cpu(), 11, 129)
    torch.testing.assert_close(out.cpu(), expected, rtol=2e-5, atol=2e-5)


def test_empty_batch():
    x, mean, std = make_inputs(dict(shape=(0, 3, 9, 13), dtype=torch.float32))
    out = image_resize_normalize(x, mean, std, 11, 65)
    assert out.shape == (0, 3, 11, 65)
    assert out.device == x.device and out.dtype == x.dtype


def test_default_size_and_independent_output():
    x, mean, std = make_inputs(dict(shape=(1, 3, 224, 224), dtype=torch.float32))
    out = image_resize_normalize(x, mean, std)
    assert out.is_contiguous() and out.data_ptr() != x.data_ptr()
    torch.testing.assert_close(out, image_resize_normalize_ref(x, mean, std), rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize(
    'kind', ['dtype', 'channels', 'mean_shape', 'mean_dtype', 'size', 'bool_size', 'align', 'spatial']
)
def test_invalid_inputs(kind):
    device = get_device()
    x = torch.ones(1, 3, 9, 13, device=device)
    mean = torch.zeros(3, device=device)
    std = torch.ones(3, device=device)
    kwargs = {}
    if kind == 'dtype':
        x, mean, std = x.int(), mean.int(), std.int()
    elif kind == 'channels':
        x = torch.ones(1, 65, 9, 13, device=device)
    elif kind == 'mean_shape':
        mean = mean[:2]
    elif kind == 'mean_dtype':
        mean = mean.half()
    elif kind == 'size':
        kwargs['out_h'] = 0
    elif kind == 'bool_size':
        kwargs['out_w'] = True
    elif kind == 'align':
        kwargs['align_corners'] = 1
    elif kind == 'spatial':
        x = x[:, :, :0]
    with pytest.raises((TypeError, ValueError)):
        image_resize_normalize(x, mean, std, **kwargs)


def test_image_resize_normalize_opcheck():
    args = make_inputs(dict(shape=(1, 3, 7, 13), dtype=torch.float32))
    torch.library.opcheck(
        image_resize_normalize,
        (*args, 11, 129, True),
        test_utils=('test_schema', 'test_faketensor'),
    )


@pytest.fixture
def compiled_resize():
    import torch_npu  # noqa: F401

    torch.compiler.reset()
    try:
        yield torch.compile(image_resize_normalize, backend='npugraph_ex', fullgraph=True, dynamic=False)
    finally:
        torch.compiler.reset()


def _check_graph_call(compiled, inputs, size, align):
    x, mean, std = inputs
    expected = image_resize_normalize_ref(x.cpu(), mean.cpu(), std.cpu(), *size, align)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        result = compiled(*inputs, *size, align)
        torch.npu.synchronize()
    events = {event.key: event.count for event in profile.key_averages()}
    assert not events.get('fx_run_eagerly', 0), events
    assert result.device == x.device and result.is_contiguous() and result.storage_offset() == 0
    tol = _TOLERANCE[x.dtype]
    torch.testing.assert_close(result.cpu(), expected, rtol=tol, atol=tol)
    return events.get('acl_graph_capture', 0), events.get('acl_graph_replay', 0)


@pytest.mark.parametrize(
    ('shape', 'size', 'dtype', 'align'),
    [
        ((1, 1, 192, 192), (64, 48), torch.float16, False),
        ((1, 2, 195, 192), (65, 80), torch.float32, False),
        ((1, 3, 256, 256), (224, 224), torch.bfloat16, False),
        ((1, 3, 7, 13), (11, 129), torch.float32, True),
    ],
)
@torch.inference_mode()
def test_image_resize_normalize_compile(compiled_resize, shape, size, dtype, align):
    params = dict(shape=shape, dtype=dtype)
    inputs = make_inputs(params)
    captures, _ = _check_graph_call(compiled_resize, inputs, size, align)
    assert captures > 0
    # First update the same buffers, then replace them with new storage.
    inputs[0].add_(0.5)
    inputs[1].neg_()
    inputs[2].add_(0.25)
    for current in (inputs, make_inputs(params)):
        captures, replays = _check_graph_call(compiled_resize, current, size, align)
        assert captures == 0 and replays > 0


@torch.inference_mode()
def test_compile_empty_batch(compiled_resize):
    inputs = make_inputs(dict(shape=(0, 3, 9, 13), dtype=torch.bfloat16))
    result = compiled_resize(*inputs)
    assert result.shape == (0, 3, 224, 224)
    assert result.dtype == inputs[0].dtype and result.device == inputs[0].device


@torch.inference_mode()
def test_compile_core_config(compiled_resize, monkeypatch):
    from cann_ops_tilelang import config
    from cann_ops_tilelang.multimodal import image_resize_normalize_kernel as kernels

    inputs = make_inputs(dict(shape=(1, 3, 256, 256), dtype=torch.bfloat16))
    factory = kernels.get_image_resize_normalize_kernel
    observed = []

    def record(*args):
        observed.append(args[-1])
        return factory(*args)

    def check(cores, recapture):
        captures, replays = _check_graph_call(compiled_resize, inputs, (224, 224), False)
        assert observed[-1] == cores
        if recapture:
            assert captures > 0
        else:
            assert captures == 0 and replays > 0

    key = 'OPS_TILELANG_NUM_VECTOR_CORES'
    try:
        with monkeypatch.context() as patch:
            patch.setattr(kernels, 'get_image_resize_normalize_kernel', record)
            patch.delenv(key, raising=False)
            config.clear_runtime_caches()
            default = config.get_num_vector_cores()
            check(default, True)
            config.set_num_ai_cores(1)
            check(2, True)
            config.set_num_ai_cores(1)
            with pytest.raises(ValueError):
                config.set_num_ai_cores(0)
            check(2, False)
            config.reset_runtime_config()
            check(default, True)
            for limit in (2, 4):
                patch.setenv(key, str(limit))
                config.clear_runtime_caches()
                check(limit, True)
            patch.delenv(key)
            config.clear_runtime_caches()
            check(default, True)
    finally:
        config.reset_runtime_config()


@pytest.mark.benchmark
@pytest.mark.parametrize('params', generate_test_params(0), ids=make_param_id)
def test_image_resize_normalize_benchmark(benchmark_timer, benchmark_record, params):
    x, mean, std = make_inputs(params)
    out = image_resize_normalize(x, mean, std, *params['size'], params['align_corners'])
    time_us = benchmark_timer(lambda: image_resize_normalize(x, mean, std, *params['size'], params['align_corners']))
    benchmark_record(
        kernel='image_resize_normalize',
        operation='fwd',
        params={**params, 'dtype': str(params['dtype'])},
        time_us=time_us,
        bandwidth_gbs=count_bytes(x, mean, std, out) / time_us / 1e3,
    )
