# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

import importlib

import pytest
import torch
from torch import _neg_view
from torch._subclasses.fake_tensor import FakeTensorMode

from cann_ops_tilelang import quant, quant_fp4_pack
from cann_ops_tilelang.config import get_device, get_num_vector_cores
from cann_ops_tilelang.quant.quant_fp4_pack import _validate_metadata
from tests.quant.quant_fp4_pack_ref import quant_fp4_pack_ref
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level
from tests.testing.numeric import assert_equal, count_bytes
from tests.testing.quant import (
    call_quant_graph,
    check_quant_config_result,
    check_quant_config_updates,
    check_quant_graph_replay,
    compile_quant_graph,
    quant_config_test_context,
    record_quant_config_factory,
)

# Three single-wave tile sizes and one pipelined stream on 56 vector cores.
_BENCHMARKS = [
    dict(shape='256x1024', dtype='uint8'),
    dict(shape='1024x1024', dtype='uint8'),
    dict(shape='1024x1536', dtype='uint8'),
    dict(shape='8192x8192', dtype='uint8'),
]


def _samples(level):
    shapes = ['2', '1x2', '3x130', '7x512', '31x514', '55x1022', '56x1024', '57x1026', '1x262144']
    if level >= 1:
        shapes += ['6', '2x4', '16x6', '32x8', '111x14', '112x16', '113x30', '169x32', '512x62', '1024x64']
        shapes += ['4096x126', '8192x128', '3x19x128', '2x7x8x256']
    if level >= 2:
        shapes += [f'1x{width}' for width in (254, 256, 258, 510, 2048, 4096, 8192, 16384, 32768, 65536, 131072)]
        shapes += ['1x16777216', '1024x8194']
    return _BENCHMARKS + [dict(shape=shape, dtype='uint8') for shape in shapes]


def _inputs(params):
    shape = tuple(map(int, params['shape'].split('x')))
    original = torch.randint(256, shape, dtype=getattr(torch, params['dtype']))
    return original.to(get_device()), original


def _check(x, result, original):
    assert result.device == x.device and result.is_contiguous() and result.storage_offset() == 0
    assert result.untyped_storage() is not x.untyped_storage()
    assert_equal(result.cpu(), quant_fp4_pack_ref(original))
    assert_equal(x.cpu(), original, check_stride=False)


def _check_invalid(device):
    for dtype in (torch.int8, torch.float16):
        with pytest.raises(TypeError, match='uint8'):
            quant_fp4_pack(torch.empty(8, 6, dtype=dtype, device=device))
    for x in (torch.empty((), dtype=torch.uint8, device=device), torch.empty(8, 6, dtype=torch.uint8, device=device).T):
        with pytest.raises(ValueError, match='contiguous'):
            quant_fp4_pack(x)
    # Even total size alone does not allow pairing across rows.
    for rows in (0, 2):
        with pytest.raises(ValueError, match='even last dimension'):
            quant_fp4_pack(torch.empty(rows, 3, dtype=torch.uint8, device=device))


def test_quant_fp4_pack_public_exports():
    assert quant_fp4_pack is quant.quant_fp4_pack
    assert isinstance(quant_fp4_pack, torch.library.CustomOpDef)


def test_quant_fp4_pack_negative_view_metadata():
    # PyTorch may resolve the negative bit before dispatching to the custom op.
    x = _neg_view(torch.empty(2, 4, dtype=torch.uint8, device='meta'))
    with pytest.raises(ValueError, match='negative view'):
        _validate_metadata(x)


def test_quant_fp4_pack_sparse_layout():
    with FakeTensorMode():
        x = torch.empty(2, 4, dtype=torch.uint8, layout=torch.sparse_coo)
        with pytest.raises(ValueError, match='strided'):
            quant_fp4_pack(x)


def test_quant_fp4_pack_meta():
    _check_invalid('meta')
    for width in (0, 258, 2**32 + 2):
        x = torch.empty(2 * width + 3, dtype=torch.uint8, device='meta')[3:].view(2, width)
        result = quant_fp4_pack(x)
        assert result.shape == (2, width // 2)
        assert result.dtype == torch.uint8 and result.device == x.device
        assert result.stride() == (max(1, width // 2), 1)
        assert result.storage_offset() == 0 and result.untyped_storage() is not x.untyped_storage()


@pytest.mark.npu
@pytest.mark.parametrize('params', _samples(get_test_level()), ids=make_param_id)
def test_quant_fp4_pack(params):
    x, original = _inputs(params)
    _check(x, quant_fp4_pack(x), original)


@pytest.mark.npu
def test_quant_fp4_pack_exhaustive():
    values = torch.arange(256, dtype=torch.uint8)
    pairs = torch.cartesian_prod(values, values).view(256, 256, 2)
    x = pairs.to(get_device())
    _check(x, quant_fp4_pack(x), pairs)


@pytest.mark.npu
def test_quant_fp4_pack_slices():
    # A singleton dimension can have an arbitrary stride in a contiguous tensor.
    original = torch.randint(256, (3, 1, 130), dtype=torch.uint8)
    x = original.to(get_device()).as_strided(original.shape, (130, 999, 1))
    first, second = quant_fp4_pack(x), quant_fp4_pack(x)
    assert first.untyped_storage() is not second.untyped_storage()
    _check(x, first, original)
    _check(x, second, original)


@pytest.mark.npu
@pytest.mark.parametrize('shape', [(0,), (3, 0), (0, 4), (2, 0, 4, 128)])
def test_quant_fp4_pack_empty(shape, monkeypatch):
    def unexpected_launch(*args, **kwargs):
        pytest.fail('empty inputs must skip JIT and launch')

    module = importlib.import_module('cann_ops_tilelang.quant.quant_fp4_pack')
    monkeypatch.setattr(module, 'get_quant_fp4_pack_kernel', unexpected_launch)
    original = torch.empty(shape, dtype=torch.uint8)
    x = original.to(get_device())
    _check(x, quant_fp4_pack(x), original)


def _check_guarded(original):
    # Deliberately misalign the input and guard both sides by more than a vector.
    before = torch.full((original.numel() + 257 + 269,), 0x53, dtype=torch.uint8)
    before[257:-269].copy_(original.flatten())
    src = before.to(get_device())
    x = src[257:-269].view(original.shape)
    assert x.storage_offset() == 257
    assert_equal(quant_fp4_pack(x).cpu(), quant_fp4_pack_ref(original))
    assert_equal(src.cpu(), before)


@pytest.mark.npu
@pytest.mark.parametrize('value', [0, 1, 0xFF, 0xF0, 0x0F, 0x55, 0xAA])
def test_quant_fp4_pack_patterns(value):
    _check_guarded(torch.full((3, 1026), value, dtype=torch.uint8))


@pytest.mark.npu
@pytest.mark.parametrize('pairs_per_core', [1536, 6144, 12288, 16384])
def test_quant_fp4_pack_tile_switch(pairs_per_core):
    boundary = get_num_vector_cores() * pairs_per_core
    for pairs in (boundary - 1, boundary, boundary + 1):
        _check_guarded(torch.randint(256, (2 * pairs,), dtype=torch.uint8))


@pytest.mark.npu
@pytest.mark.parametrize('tail', [-1, 0, 1])
def test_quant_fp4_pack_tail_guards(tail):
    sizes = [256, 512, 1024, 4096, 6144, 12288, 16384, 19456]
    if get_test_level() == 2:
        wave = get_num_vector_cores() * 19456
        sizes += [wave, 4 * wave, 8 * wave, 24 << 20]
    for size in sizes:
        _check_guarded(torch.randint(256, (2 * (size + tail),), dtype=torch.uint8))


@pytest.mark.npu
def test_quant_fp4_pack_invalid():
    with pytest.raises(TypeError, match=r'x must be a torch\.Tensor'):
        quant_fp4_pack(None)
    _check_invalid(get_device())


@pytest.mark.npu
@pytest.mark.parametrize('shape', [(2, 3, 4, 258), (5, 1026), (0, 64)])
def test_quant_fp4_pack_fake(shape):
    x = torch.randint(256, shape, dtype=torch.uint8).to(get_device())
    torch.library.opcheck(quant_fp4_pack, (x,), test_utils=('test_schema', 'test_faketensor'))


@pytest.mark.npu
def test_quant_fp4_pack_print_source(monkeypatch, caplog):
    x = torch.ones(34, dtype=torch.uint8, device=get_device())
    logger_name = 'cann_ops_tilelang.quant.quant_fp4_pack'
    for value, expected in [('0', 0), ('1', 1), ('0', 0)]:
        caplog.clear()
        monkeypatch.setenv('OPS_TILELANG_PRINT_KERNEL_SOURCE', value)
        quant_fp4_pack(x)
        messages = [msg for name, _, msg in caplog.record_tuples if name == logger_name]
        assert len(messages) == expected
        if messages:
            assert 'quant_fp4_pack' in messages[0] and '\n' in messages[0]


@pytest.mark.npu
def test_quant_fp4_pack_caller_manages_device_and_format(monkeypatch):
    import torch_npu

    def unexpected(*args, **kwargs):
        raise AssertionError('the caller supplies ND tensors on the current device')

    original = torch.randint(256, (3, 130), dtype=torch.uint8)
    x = original.to(get_device())
    device = torch.npu.current_device()
    # Compile first so we only check the operator's launch path.
    quant_fp4_pack(x)
    with monkeypatch.context() as patch:
        patch.setattr(torch.npu, 'set_device', unexpected)
        patch.setattr(torch.npu, 'device', unexpected)
        patch.setattr(torch_npu, 'get_npu_format', unexpected)
        packed = quant_fp4_pack(x)
    assert torch.npu.current_device() == device
    _check(x, packed, original)


@pytest.mark.npu
def test_quant_fp4_pack_large_offsets():
    if get_test_level() < 2:
        pytest.skip('The >2**31 packed byte check runs at level 2.')
    if torch.npu.mem_get_info()[0] < 7 * 2**30:
        pytest.skip('Need 6 GiB for tensors plus 1 GiB headroom.')
    # Include a full tile beyond the boundary so a DMA starts above 2**32
    # input bytes. Vary each chunk so wrapped offsets cannot match.
    n, chunk = 2**31 + 19456 + 257, 2**24
    pattern = torch.randint(256, (chunk, 2), dtype=torch.uint8)

    def chunks():
        for i, start in enumerate(range(0, n, chunk)):
            stop = min(start + chunk, n)
            # Encode the chunk index in the two low nibbles that survive packing.
            mask = torch.tensor([i & 15, i >> 4], dtype=torch.uint8)
            original = (pattern[: stop - start] ^ mask).flatten()
            yield slice(start, stop), slice(2 * start, 2 * stop), original

    codes = torch.empty(2 * n, dtype=torch.uint8, device=get_device())
    for _, c, original in chunks():
        codes[c].copy_(original)
    packed = quant_fp4_pack(codes)
    assert packed.shape == (n,) and packed.dtype == torch.uint8 and packed.device == codes.device
    for p, c, original in chunks():
        assert torch.equal(packed[p].cpu(), quant_fp4_pack_ref(original))
        assert torch.equal(codes[c].cpu(), original)


@pytest.fixture
def graph_context():
    # current_device initializes the generators when this is the first test.
    device_index = torch.npu.current_device()
    generator = torch.npu.default_generators[device_index]
    original = generator.graphsafe_get_state()
    generator.graphsafe_set_state(generator.clone_state())
    try:
        yield
    finally:
        torch.compiler.reset()
        generator.graphsafe_set_state(original)


@pytest.mark.npu
@pytest.mark.usefixtures('graph_context')
@pytest.mark.parametrize(
    'shape,offset',
    [
        ((2, 3, 4, 258), 0),
        ((5, 1026), 257),
        ((0, 64), 0),
        # On 56 cores the fifth wave reuses slot zero for just one pair.
        pytest.param((1, 2 * (4 * 56 * 19456 + 1)), 257, id='four-slot-tail'),
    ],
)
@torch.inference_mode()
def test_quant_fp4_pack_graph(shape, offset):
    def make_input(data):
        buf = torch.empty(offset + data.numel(), dtype=data.dtype, device=get_device())
        x = buf[offset:].view(data.shape)
        x.copy_(data)
        return x

    original = torch.randint(256, shape, dtype=torch.uint8)
    x = make_input(original)

    def pack_heads(data):
        return torch.unflatten(quant_fp4_pack(data.flatten(0, 1)), 0, shape[:2])

    compiled = compile_quant_graph(pack_heads if len(shape) == 4 else quant_fp4_pack)
    records = []
    for step in range(3):
        if step == 1:
            original = ~original
            x.copy_(original)
        elif step == 2:
            original = original ^ 0x55
            replacement = make_input(original)
            if x.numel():
                assert replacement.data_ptr() != x.data_ptr()
            x = replacement
        assert x.storage_offset() == offset
        result, events = call_quant_graph(compiled, x)
        records.append(events)
        _check(x, result, original)
        del result
    if x.numel():
        check_quant_graph_replay(records)
        assert records[0]['acl_graph_capture'] > 0
        assert records[2]['acl_graph_replay'] > 0 and records[2]['acl_graph_capture'] == 0


@pytest.mark.npu
@pytest.mark.usefixtures('graph_context')
@torch.inference_mode()
def test_quant_fp4_pack_core_config(monkeypatch):
    module = importlib.import_module('cann_ops_tilelang.quant.quant_fp4_pack')
    with quant_config_test_context(monkeypatch) as patch:
        calls = record_quant_config_factory(module, 'get_quant_fp4_pack_kernel', patch)
        original = torch.randint(256, (1024, 1024), dtype=torch.uint8)
        x = original.to(get_device())
        expected = quant_fp4_pack_ref(original).to(x.device)
        compiled = compile_quant_graph(quant_fp4_pack)

        def check(recapture):
            return check_quant_config_result(compiled, (x,), expected, calls, recapture, quant_clamp=False)

        check_quant_config_updates(check, patch, quant_clamp=False)


@pytest.mark.npu
@pytest.mark.benchmark
@pytest.mark.parametrize('params', _BENCHMARKS, ids=make_param_id)
def test_quant_fp4_pack_benchmark(benchmark_timer, benchmark_record, params):
    x, original = _inputs(params)
    out = quant_fp4_pack(x)
    _check(x, out, original)
    time_us = benchmark_timer(lambda: quant_fp4_pack(x))
    benchmark_record(
        kernel='quant_fp4_pack',
        operation='fwd',
        params=params,
        time_us=time_us,
        bandwidth_gbs=count_bytes(x, out) / time_us / 1e3,
    )
