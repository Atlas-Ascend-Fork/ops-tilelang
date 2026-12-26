# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental.symbolic_shapes import DimDynamic, ShapeEnv, StatelessSymbolicContext

import cann_ops_tilelang
from cann_ops_tilelang import (
    paged_kv_gather,
    paged_kv_gather_kv,
    paged_kv_gather_kv_out,
    paged_kv_gather_out,
)
from cann_ops_tilelang.attention.impl.paged_kv_gather_common import (
    GatherOptions,
    strided_cache_overlaps_interval,
    validate_cache,
    validate_metadata,
    validate_out_tensor,
    validate_total_tokens,
)
from cann_ops_tilelang.config import (
    clear_runtime_caches,
    get_device,
    reset_runtime_config,
)
from tests.attention.compile_utils import (
    assert_capture_and_replay,
    assert_core_config_recompiles,
    profiled_call,
    record_jit_core_counts,
)
from tests.attention.paged_kv_gather_ref import assert_bit_exact, paged_kv_gather_kv_ref, paged_kv_gather_ref
from tests.testing.bench import make_param_id
from tests.testing.generator import get_test_level
from tests.testing.numeric import count_bytes

_DTYPES = {
    'bfloat16': torch.bfloat16,
    'float16': torch.float16,
    'float32': torch.float32,
    'uint8': torch.uint8,
    'int8': torch.int8,
    'int16': torch.int16,
    'int32': torch.int32,
    'float8_e4m3fn': torch.float8_e4m3fn,
    'float8_e5m2': torch.float8_e5m2,
}
_UINT16 = torch.uint16 if hasattr(torch, 'uint16') else None
_UINT32 = torch.uint32 if hasattr(torch, 'uint32') else None
if _UINT16 is not None:
    _DTYPES['uint16'] = _UINT16
if _UINT32 is not None:
    _DTYPES['uint32'] = _UINT32
_IDX_DTYPES = {'int32': torch.int32, 'int64': torch.int64}


def _make_random_tensor(shape: tuple[int, ...], dtype: torch.dtype, seed: int) -> torch.Tensor:
    gen = torch.Generator(device='cpu')
    gen.manual_seed(seed)
    numel = math.prod(shape) if shape else 1
    elem = torch.empty((), dtype=dtype).element_size()
    raw = torch.randint(0, 256, (numel * elem,), dtype=torch.uint8, generator=gen)
    return raw.view(dtype).reshape(shape).clone()


def _make_strided_cache(
    num_blocks: int, block_size: int, entry_shape: tuple[int, ...], dtype: torch.dtype, pad_elems: int, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    blk_elems = block_size * math.prod(entry_shape)
    full_stride = blk_elems + pad_elems
    backing = _make_random_tensor((num_blocks, full_stride), dtype, seed)
    view = backing[:, :blk_elems].view(num_blocks, block_size, *entry_shape)
    return backing, view


def _build_meta(
    lengths: list[int],
    num_blocks: int,
    block_size: int,
    idx_dtype: torch.dtype,
    is_cumsum: bool,
    offsets: list[int] | None,
    seed: int,
    oob_inject: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
    gen = torch.Generator(device='cpu')
    gen.manual_seed(seed)
    batch_size = len(lengths)
    max_need = 0
    for b, req in enumerate(lengths):
        off = offsets[b] if offsets is not None else 0
        if req > 0:
            max_need = max(max_need, (off + req - 1) // block_size + 1)
    max_blocks = max(1, max_need)
    if num_blocks > 0:
        bt = torch.randint(0, num_blocks, (batch_size, max_blocks), dtype=idx_dtype, generator=gen)
    else:
        bt = torch.zeros((batch_size, max_blocks), dtype=idx_dtype)
    if oob_inject and batch_size > 0 and max_blocks > 0:
        bt[0, 0] = -1
        if batch_size > 1:
            bt[1, 0] = num_blocks + 3
    if is_cumsum:
        acc = [0]
        for v in lengths:
            acc.append(acc[-1] + v)
        sl = torch.tensor(acc, dtype=idx_dtype)
    else:
        sl = torch.tensor(lengths, dtype=idx_dtype)
    so = torch.tensor(offsets, dtype=idx_dtype) if offsets is not None else None
    return bt, sl, so, sum(lengths)


_SINGLE_L0 = (
    {
        'name': 'tiny_bf16',
        'nb': 8,
        'bs': 64,
        'es': (1, 512),
        'dt': 'bfloat16',
        'lens': [48],
        'idx': 'int32',
        'cs': False,
        'off': None,
        'pad': 0,
        'oob': False,
    },
    {
        'name': 'packed_u8_68',
        'nb': 64,
        'bs': 64,
        'es': (1, 68),
        'dt': 'uint8',
        'lens': [128, 192, 64, 96],
        'idx': 'int32',
        'cs': False,
        'off': None,
        'pad': 0,
        'oob': False,
    },
    {
        'name': 'lockstep_584_pad',
        'nb': 32,
        'bs': 64,
        'es': (1, 584),
        'dt': 'uint8',
        'lens': [128, 192, 64],
        'idx': 'int32',
        'cs': True,
        'off': None,
        'pad': 64,
        'oob': False,
    },
    {
        'name': 'lockstep_off_unaligned',
        'nb': 48,
        'bs': 64,
        'es': (1, 544),
        'dt': 'uint8',
        'lens': [130, 95, 192],
        'idx': 'int32',
        'cs': True,
        'off': [19, 37, 61],
        'pad': 0,
        'oob': False,
    },
    {
        'name': 'packed_fp8_oob_i64',
        'nb': 24,
        'bs': 16,
        'es': (2, 64),
        'dt': 'float8_e4m3fn',
        'lens': [40, 50, 20],
        'idx': 'int64',
        'cs': False,
        'off': [5, 0, 17],
        'pad': 0,
        'oob': True,
    },
    {
        'name': 'lockstep_fp16_i64_oob',
        'nb': 16,
        'bs': 64,
        'es': (1, 512),
        'dt': 'float16',
        'lens': [100, 150],
        'idx': 'int64',
        'cs': True,
        'off': [11, 64],
        'pad': 0,
        'oob': True,
    },
    {
        'name': 'packed_fp32_odd_bs',
        'nb': 32,
        'bs': 17,
        'es': (1, 32),
        'dt': 'float32',
        'lens': [50, 35, 17],
        'idx': 'int32',
        'cs': False,
        'off': [3, 19, 0],
        'pad': 0,
        'oob': False,
    },
)

_SINGLE_L1 = (
    {
        'name': 'bs128_u8_528',
        'nb': 32,
        'bs': 128,
        'es': (1, 528),
        'dt': 'uint8',
        'lens': [256, 384, 128],
        'idx': 'int32',
        'cs': True,
        'off': None,
        'pad': 0,
        'oob': False,
    },
    {
        'name': 'skewed_bf16',
        'nb': 64,
        'bs': 32,
        'es': (2, 128),
        'dt': 'bfloat16',
        'lens': [512, 17, 0, 64, 31],
        'idx': 'int32',
        'cs': False,
        'off': [7, 0, 0, 33, 15],
        'pad': 0,
        'oob': True,
    },
    {
        'name': 'fp8_e5m2_pad',
        'nb': 24,
        'bs': 32,
        'es': (1, 128),
        'dt': 'float8_e5m2',
        'lens': [96, 64],
        'idx': 'int64',
        'cs': True,
        'off': None,
        'pad': 32,
        'oob': False,
    },
)

_SINGLE_L2 = (
    {
        'name': 'prefix_dup_1to4',
        'nb': 16,
        'bs': 64,
        'es': (1, 512),
        'dt': 'bfloat16',
        'lens': [256, 256, 256, 256],
        'idx': 'int32',
        'cs': False,
        'off': None,
        'pad': 0,
        'oob': False,
    },
    {
        'name': 'bs129_nonpow2',
        'nb': 16,
        'bs': 129,
        'es': (1, 64),
        'dt': 'int16',
        'lens': [200, 130],
        'idx': 'int64',
        'cs': True,
        'off': [13, 128],
        'pad': 0,
        'oob': False,
    },
)

_DUAL_L0 = (
    {
        'name': 'gqa_bf16_bs128',
        'nbk': 16,
        'nbv': 16,
        'bs': 128,
        'ek': (2, 128),
        'ev': (2, 128),
        'dtk': 'bfloat16',
        'dtv': 'bfloat16',
        'lens': [256, 128],
        'idx': 'int32',
        'cs': False,
        'off': None,
        'oob': False,
    },
    {
        'name': 'gqa_packed_bs16',
        'nbk': 48,
        'nbv': 48,
        'bs': 16,
        'ek': (2, 128),
        'ev': (2, 128),
        'dtk': 'bfloat16',
        'dtv': 'bfloat16',
        'lens': [64, 48, 32, 80],
        'idx': 'int32',
        'cs': False,
        'off': None,
        'oob': False,
    },
    {
        'name': 'mla_hetero_fp8_bf16',
        'nbk': 24,
        'nbv': 20,
        'bs': 64,
        'ek': (1, 448),
        'ev': (1, 64),
        'dtk': 'float8_e4m3fn',
        'dtv': 'bfloat16',
        'lens': [128, 96],
        'idx': 'int32',
        'cs': True,
        'off': [64, 19],
        'oob': True,
    },
    {
        'name': 'dual_fp16_i64',
        'nbk': 16,
        'nbv': 12,
        'bs': 64,
        'ek': (4, 128),
        'ev': (4, 128),
        'dtk': 'float16',
        'dtv': 'float16',
        'lens': [128, 64],
        'idx': 'int64',
        'cs': True,
        'off': None,
        'oob': True,
    },
)

_DUAL_L1 = (
    {
        'name': 'dual_packed_off_i64',
        'nbk': 32,
        'nbv': 28,
        'bs': 16,
        'ek': (1, 128),
        'ev': (1, 64),
        'dtk': 'float8_e4m3fn',
        'dtv': 'bfloat16',
        'lens': [40, 35, 21],
        'idx': 'int64',
        'cs': True,
        'off': [5, 17, 0],
        'oob': True,
    },
    {
        'name': 'dual_skewed',
        'nbk': 24,
        'nbv': 24,
        'bs': 64,
        'ek': (2, 128),
        'ev': (2, 128),
        'dtk': 'bfloat16',
        'dtv': 'bfloat16',
        'lens': [384, 32, 0, 64],
        'idx': 'int32',
        'cs': False,
        'off': None,
        'oob': False,
    },
)

_BENCH_SINGLE = (
    {'case': 'PG01', 'nb': 4096, 'bs': 64, 'es': (1, 584), 'dt': 'uint8', 'b': 16, 'l': 8192, 'pad': 64, 'cs': True},
    {'case': 'PG03', 'nb': 2048, 'bs': 64, 'es': (1, 512), 'dt': 'bfloat16', 'b': 1, 'l': 65536, 'pad': 0, 'cs': False},
    {'case': 'PG05', 'nb': 2048, 'bs': 64, 'es': (1, 68), 'dt': 'uint8', 'b': 32, 'l': 2048, 'pad': 0, 'cs': False},
)

_BENCH_DUAL = (
    {
        'case': 'PG06',
        'nb': 1024,
        'bs': 128,
        'ek': (2, 128),
        'ev': (2, 128),
        'dtk': 'bfloat16',
        'dtv': 'bfloat16',
        'b': 1,
        'l': 65536,
        'cs': False,
    },
    {
        'case': 'PG08',
        'nb': 1536,
        'bs': 128,
        'ek': (2, 128),
        'ev': (2, 128),
        'dtk': 'bfloat16',
        'dtv': 'bfloat16',
        'b': 32,
        'l': 3072,
        'cs': True,
    },
    {
        'case': 'PG12',
        'nb': 512,
        'bs': 16,
        'ek': (2, 128),
        'ev': (2, 128),
        'dtk': 'bfloat16',
        'dtv': 'bfloat16',
        'b': 32,
        'l': 128,
        'cs': False,
    },
)


def _single_params() -> list[dict]:
    lvl = get_test_level()
    items = list(_SINGLE_L0)
    if lvl >= 1:
        items.extend(_SINGLE_L1)
    if lvl >= 2:
        items.extend(_SINGLE_L2)
    return items


def _dual_params() -> list[dict]:
    lvl = get_test_level()
    items = list(_DUAL_L0)
    if lvl >= 1:
        items.extend(_DUAL_L1)
    return items


@pytest.fixture
def isolated_graph_rng():
    torch.npu.current_device()
    dev_idx = torch.npu.current_device()
    gen = torch.npu.default_generators[dev_idx]
    state = gen.get_state()
    torch.compiler.reset()
    try:
        yield
    finally:
        torch.compiler.reset()
        gen.set_state(state)


def test_public_exports_and_reference_negative_controls():
    if (
        cann_ops_tilelang.paged_kv_gather is not paged_kv_gather
        or cann_ops_tilelang.paged_kv_gather_out is not paged_kv_gather_out
    ):
        raise AssertionError('single root package export mismatch')
    if (
        cann_ops_tilelang.paged_kv_gather_kv is not paged_kv_gather_kv
        or cann_ops_tilelang.paged_kv_gather_kv_out is not paged_kv_gather_kv_out
    ):
        raise AssertionError('dual root package export mismatch')
    neg_zero = torch.tensor([-0.0, 1.0], dtype=torch.float32)
    pos_zero = torch.tensor([0.0, 1.0], dtype=torch.float32)
    with pytest.raises(AssertionError):
        assert_bit_exact(neg_zero, pos_zero, 'signed_zero_neg')
    nan_a = torch.tensor([0x7FC00001], dtype=torch.int32).view(torch.float32)
    nan_b = torch.tensor([0x7FC00002], dtype=torch.int32).view(torch.float32)
    with pytest.raises(AssertionError):
        assert_bit_exact(nan_a, nan_b, 'nan_payload_neg')
    pos_inf = torch.tensor([float('inf')], dtype=torch.float32)
    neg_inf = torch.tensor([float('-inf')], dtype=torch.float32)
    with pytest.raises(AssertionError):
        assert_bit_exact(pos_inf, neg_inf, 'inf_sign_neg')
    guard = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    guard_dirty = torch.tensor([1, 2, 3, 9], dtype=torch.int32)
    with pytest.raises(AssertionError):
        assert_bit_exact(guard, guard_dirty, 'guard_band_neg')
    single = torch.tensor([[[7]]], dtype=torch.int16).as_strided((1, 1, 1), (4, 4, 4))
    assert_bit_exact(single, torch.tensor([[[7]]], dtype=torch.int16), 'nonunit_1elem')


def test_cpu_overlap_guard_and_validation():
    if strided_cache_overlaps_interval(1000, 4, 100, 160, 1100, 1160):
        raise AssertionError('false positive inside padding gap')
    if not strided_cache_overlaps_interval(1000, 4, 100, 160, 1150, 1170):
        raise AssertionError('false negative crossing next block')
    with pytest.raises(ValueError, match='3 dims'):
        validate_cache(torch.empty((2, 4), dtype=torch.bfloat16), 'kv_cache', False)
    with pytest.raises(ValueError, match='block_size'):
        validate_cache(torch.empty((2, 0, 4), dtype=torch.bfloat16), 'kv_cache', False)
    with pytest.raises(TypeError, match='unsupported dtype'):
        validate_cache(torch.empty((2, 4, 4), dtype=torch.float64), 'kv_cache', False)
    bad_inner = torch.empty((4, 4, 4), dtype=torch.bfloat16)[:, :, ::2]
    with pytest.raises(ValueError, match='contiguous'):
        validate_cache(bad_inner, 'kv_cache', False)
    bad_expand = torch.empty((1, 4, 4), dtype=torch.bfloat16).expand(4, 4, 4)
    with pytest.raises(ValueError, match='dim0 stride'):
        validate_cache(bad_expand, 'kv_cache', False)
    valid_1sz = torch.empty((64,), dtype=torch.bfloat16).as_strided((4, 1, 8), (16, 99, 1))
    validate_cache(valid_1sz, 'kv_cache', False)
    with pytest.raises(ValueError, match='non-negative'):
        validate_total_tokens(-1)
    bt = torch.zeros((2, 4), dtype=torch.int32)
    sl = torch.zeros((2,), dtype=torch.int64)
    with pytest.raises(TypeError, match='match'):
        validate_metadata(bt, sl, GatherOptions(), True)
    with pytest.raises(ValueError, match='Unsupported oob_mode'):
        validate_metadata(bt, torch.zeros((2,), dtype=torch.int32), GatherOptions(oob_mode='bad'), True)
    with pytest.raises(ValueError, match='contiguous'):
        validate_metadata(
            torch.zeros((2, 8), dtype=torch.int32)[:, ::2], torch.zeros((2,), dtype=torch.int32), GatherOptions(), True
        )
    validate_metadata(
        torch.empty((0, 4), dtype=torch.int32),
        torch.zeros((1,), dtype=torch.int32),
        GatherOptions(is_seq_lens_cumsum=True),
        True,
    )
    with pytest.raises(ValueError, match='trailing shape'):
        validate_out_tensor(torch.empty((4, 3), dtype=torch.bfloat16), 'out', torch.bfloat16, (4,))


def _check_fake_static_and_overlaps() -> None:
    c = torch.empty((8, 64, 2, 128), dtype=torch.bfloat16)
    bt = torch.empty((4, 8), dtype=torch.int32)
    sl = torch.empty((4,), dtype=torch.int32)
    out_buf = torch.empty((128, 2, 128), dtype=torch.bfloat16)
    y = paged_kv_gather(c, bt, sl, 256)
    if tuple(y.shape) != (256, 2, 128) or y.dtype is not torch.bfloat16:
        raise AssertionError(f'unexpected fake single output: {y.shape} {y.dtype}')
    paged_kv_gather_out(c, bt, sl, out_buf)
    with pytest.raises(ValueError, match='overlap'):
        paged_kv_gather_out(c, bt, sl, c[0].view(64, 2, 128))
    ky, vy = paged_kv_gather_kv(c, c, bt, sl, 192)
    if tuple(ky.shape) != (192, 2, 128) or tuple(vy.shape) != (192, 2, 128):
        raise AssertionError(f'unexpected fake dual output: {ky.shape} {vy.shape}')
    paged_kv_gather_kv_out(c, c, bt, sl, out_buf, torch.empty_like(out_buf))
    with pytest.raises(ValueError, match='overlap'):
        paged_kv_gather_kv_out(c, c, bt, sl, out_buf, out_buf)
    for fn, args in (
        (paged_kv_gather, (c, bt, sl, 64)),
        (paged_kv_gather_out, (c, bt, sl, out_buf)),
        (paged_kv_gather_kv, (c, c, bt, sl, 64)),
        (paged_kv_gather_kv_out, (c, c, bt, sl, out_buf, torch.empty_like(out_buf))),
    ):
        with pytest.raises(ValueError, match='FakeTensor'):
            fn(*args, oob_mode='strict')
    pool = torch.empty((4, 16 * 32 + 32), dtype=torch.bfloat16)
    c_pad = pool[:, : 16 * 32].view(4, 16, 1, 32)
    bt1, sl1 = torch.empty((1, 1), dtype=torch.int32), torch.empty((1,), dtype=torch.int32)
    gap_lo, gap_hi = 16 * 32, 16 * 32 + 32
    bad_lo, bad_hi = gap_lo - 1, gap_hi - 1
    paged_kv_gather_out(c_pad, bt1, sl1, pool[0, gap_lo:gap_hi].view(1, 1, 32))
    with pytest.raises(ValueError, match='overlap'):
        paged_kv_gather_out(c_pad, bt1, sl1, pool[0, bad_lo:bad_hi].view(1, 1, 32))
    raw_u8 = torch.empty((512,), dtype=torch.uint8)
    bt_alias = raw_u8[:16].view(torch.int32).view(2, 2)
    out_alias = raw_u8[8:136].view(torch.bfloat16).view(2, 1, 32)
    with pytest.raises(ValueError, match='overlap'):
        paged_kv_gather_out(
            torch.empty((2, 4, 1, 32), dtype=torch.bfloat16), bt_alias, torch.empty((2,), dtype=torch.int32), out_alias
        )
    with pytest.raises(ValueError, match='block_size'):
        paged_kv_gather_kv(c, torch.empty((8, 32, 2, 128), dtype=torch.bfloat16), bt, sl, 64)
    with pytest.raises(ValueError, match='key_out.shape'):
        paged_kv_gather_kv_out(c, c, bt, sl, out_buf, torch.empty((64, 2, 128), dtype=torch.bfloat16))


def _check_fake_backed_and_unbacked_symint(fake_mode: FakeTensorMode, shape_env: ShapeEnv) -> None:
    dyn_1d = StatelessSymbolicContext(dynamic_sizes=[DimDynamic.DYNAMIC])
    dyn_2d = StatelessSymbolicContext(dynamic_sizes=[DimDynamic.DYNAMIC, DimDynamic.STATIC])
    bt_dyn = fake_mode.from_tensor(torch.empty((4, 8), dtype=torch.int32), symbolic_context=dyn_2d)
    s_b = bt_dyn.shape[0]
    sl_dyn = torch.empty((s_b,), dtype=torch.int32)
    so_dyn = torch.empty((s_b,), dtype=torch.int32)
    t_holder = fake_mode.from_tensor(torch.empty((128,), dtype=torch.int32), symbolic_context=dyn_1d)
    s_t = t_holder.shape[0]
    c_static = torch.empty((8, 64, 2, 128), dtype=torch.bfloat16)
    y_dyn = paged_kv_gather(c_static, bt_dyn, sl_dyn, s_t, seq_offsets=so_dyn)
    if y_dyn.shape[0] != s_t:
        raise AssertionError(f'backed SymInt output mismatch: {y_dyn.shape}')
    out_dyn = torch.empty((s_t, 2, 128), dtype=torch.bfloat16)
    paged_kv_gather_out(c_static, bt_dyn, sl_dyn, out_dyn, seq_offsets=so_dyn)
    paged_kv_gather_kv(c_static, c_static, bt_dyn, sl_dyn, s_t)
    paged_kv_gather_kv_out(
        c_static, c_static, bt_dyn, sl_dyn, out_dyn, torch.empty((s_t, 2, 128), dtype=torch.bfloat16)
    )
    if len(shape_env.guards) > 0:
        raise AssertionError(f'backed SymInt specialized unexpectedly: {shape_env.guards}')
    u0 = shape_env.create_unbacked_symint()
    paged_kv_gather(c_static, torch.empty((u0, 8), dtype=torch.int32), torch.empty((u0,), dtype=torch.int32), u0)
    paged_kv_gather(c_static, torch.empty((4, u0), dtype=torch.int32), torch.empty((4,), dtype=torch.int32), 64)
    paged_kv_gather_out(
        c_static,
        torch.empty((4, 8), dtype=torch.int32),
        torch.empty((4,), dtype=torch.int32),
        torch.empty((u0, 2, 128), dtype=torch.bfloat16),
    )
    paged_kv_gather(
        torch.empty((u0, 64, 2, 128), dtype=torch.bfloat16),
        torch.empty((4, 8), dtype=torch.int32),
        torch.empty((4,), dtype=torch.int32),
        64,
    )
    paged_kv_gather(
        torch.empty((8, 64, 2, u0), dtype=torch.bfloat16),
        torch.empty((4, 8), dtype=torch.int32),
        torch.empty((4,), dtype=torch.int32),
        64,
    )


def test_fake_tensor_isolation_and_symint(monkeypatch):
    mod = sys.modules.get('cann_ops_tilelang.attention.paged_kv_gather')
    if mod is None:
        raise AssertionError('paged_kv_gather module must be loaded')

    def _forbid(*args, **kwargs):
        _ = args, kwargs
        raise AssertionError('FakeTensor path must not invoke real implementation')

    monkeypatch.setattr(mod, '_paged_kv_gather_impl', _forbid)
    monkeypatch.setattr(mod, '_paged_kv_gather_out_impl', _forbid)
    monkeypatch.setattr(mod, '_paged_kv_gather_kv_impl', _forbid)
    monkeypatch.setattr(mod, '_paged_kv_gather_kv_out_impl', _forbid)
    shape_env = ShapeEnv()
    fake_mode = FakeTensorMode(shape_env=shape_env)
    with fake_mode:
        _check_fake_static_and_overlaps()
        _check_fake_backed_and_unbacked_symint(fake_mode, shape_env)


@pytest.mark.npu
@pytest.mark.parametrize('params', _single_params(), ids=lambda p: p.get('name', ''))
def test_paged_kv_gather_single(params):
    device = get_device()
    dt = _DTYPES.get(params.get('dt'))
    idx_dt = _IDX_DTYPES.get(params.get('idx'))
    _, cache_cpu = _make_strided_cache(params.get('nb'), params.get('bs'), params.get('es'), dt, params.get('pad'), 101)
    bt_cpu, sl_cpu, so_cpu, t_sum = _build_meta(
        params.get('lens'),
        params.get('nb'),
        params.get('bs'),
        idx_dt,
        params.get('cs'),
        params.get('off'),
        202,
        params.get('oob'),
    )
    t_out = t_sum + 5
    if params.get('pad') > 0:
        back_npu = _make_strided_cache(
            params.get('nb'), params.get('bs'), params.get('es'), dt, params.get('pad'), 101
        )[0].to(device)
        blk_elems = params.get('bs') * math.prod(params.get('es'))
        cache_npu = back_npu[:, :blk_elems].view(params.get('nb'), params.get('bs'), *params.get('es'))
    else:
        cache_npu = cache_cpu.to(device)
    bt_npu = bt_cpu.to(device)
    sl_npu = sl_cpu.to(device)
    so_npu = so_cpu.to(device) if so_cpu is not None else None
    out_alloc = paged_kv_gather(
        cache_npu, bt_npu, sl_npu, t_out, seq_offsets=so_npu, is_seq_lens_cumsum=params.get('cs')
    )
    ref_alloc = paged_kv_gather_ref(
        cache_cpu, bt_cpu, sl_cpu, t_out, seq_offsets=so_cpu, is_seq_lens_cumsum=params.get('cs')
    )
    assert_bit_exact(out_alloc, ref_alloc, f'{params.get("name")}_alloc')
    sentinel_cpu = _make_random_tensor((t_out, *params.get('es')), dt, 303)
    out_pre = sentinel_cpu.to(device)
    paged_kv_gather_out(cache_npu, bt_npu, sl_npu, out_pre, seq_offsets=so_npu, is_seq_lens_cumsum=params.get('cs'))
    ref_pre = paged_kv_gather_ref(
        cache_cpu, bt_cpu, sl_cpu, t_out, seq_offsets=so_cpu, is_seq_lens_cumsum=params.get('cs'), out=sentinel_cpu
    )
    assert_bit_exact(out_pre, ref_pre, f'{params.get("name")}_out')


@pytest.mark.npu
@pytest.mark.parametrize('params', _dual_params(), ids=lambda p: p.get('name', ''))
def test_paged_kv_gather_dual(params):
    device = get_device()
    dtk = _DTYPES.get(params.get('dtk'))
    dtv = _DTYPES.get(params.get('dtv'))
    idx_dt = _IDX_DTYPES.get(params.get('idx'))
    kc_cpu = _make_random_tensor((params.get('nbk'), params.get('bs'), *params.get('ek')), dtk, 401)
    vc_cpu = _make_random_tensor((params.get('nbv'), params.get('bs'), *params.get('ev')), dtv, 402)
    nb_min = min(params.get('nbk'), params.get('nbv'))
    bt_cpu, sl_cpu, so_cpu, t_sum = _build_meta(
        params.get('lens'),
        nb_min,
        params.get('bs'),
        idx_dt,
        params.get('cs'),
        params.get('off'),
        403,
        params.get('oob'),
    )
    t_out = t_sum + 7
    kc_npu, vc_npu = kc_cpu.to(device), vc_cpu.to(device)
    bt_npu, sl_npu = bt_cpu.to(device), sl_cpu.to(device)
    so_npu = so_cpu.to(device) if so_cpu is not None else None
    ko, vo = paged_kv_gather_kv(
        kc_npu, vc_npu, bt_npu, sl_npu, t_out, seq_offsets=so_npu, is_seq_lens_cumsum=params.get('cs')
    )
    rk, rv = paged_kv_gather_kv_ref(
        kc_cpu, vc_cpu, bt_cpu, sl_cpu, t_out, seq_offsets=so_cpu, is_seq_lens_cumsum=params.get('cs')
    )
    assert_bit_exact(ko, rk, f'{params.get("name")}_alloc_k')
    assert_bit_exact(vo, rv, f'{params.get("name")}_alloc_v')
    sk_cpu = _make_random_tensor((t_out, *params.get('ek')), dtk, 404)
    sv_cpu = _make_random_tensor((t_out, *params.get('ev')), dtv, 405)
    ko_pre, vo_pre = sk_cpu.to(device), sv_cpu.to(device)
    paged_kv_gather_kv_out(
        kc_npu, vc_npu, bt_npu, sl_npu, ko_pre, vo_pre, seq_offsets=so_npu, is_seq_lens_cumsum=params.get('cs')
    )
    rk_p, rv_p = paged_kv_gather_kv_ref(
        kc_cpu,
        vc_cpu,
        bt_cpu,
        sl_cpu,
        t_out,
        seq_offsets=so_cpu,
        is_seq_lens_cumsum=params.get('cs'),
        key_out=sk_cpu,
        value_out=sv_cpu,
    )
    assert_bit_exact(ko_pre, rk_p, f'{params.get("name")}_out_k')
    assert_bit_exact(vo_pre, rv_p, f'{params.get("name")}_out_v')


@pytest.mark.npu
def test_special_bit_patterns_and_all_dtypes():
    device = get_device()
    patterns = torch.tensor(
        [0, -2147483648, 1, -2147483647, 0x7F800000, -0x00800000, 0x7FC00001, 0x7FC00002],
        dtype=torch.int32,
    ).view(torch.float32)
    c_f32 = patterns.repeat(8).view(4, 4, 1, 4)
    bt = torch.tensor([[3, 1]], dtype=torch.int32)
    sl = torch.tensor([6], dtype=torch.int32)
    y_f32 = paged_kv_gather(c_f32.to(device), bt.to(device), sl.to(device), 6)
    assert_bit_exact(y_f32, paged_kv_gather_ref(c_f32, bt, sl, 6), 'fp32_special_bits')
    for dt_name, dt in _DTYPES.items():
        c = _make_random_tensor((4, 8, 1, 16), dt, 700 + len(dt_name))
        y = paged_kv_gather(c.to(device), bt.to(device), sl.to(device), 6)
        assert_bit_exact(y, paged_kv_gather_ref(c, bt, sl, 6), f'dtype_{dt_name}')


def _run_packed_1core_single_checks(device) -> None:
    c_misc = _make_random_tensor((16, 64, 1, 64), torch.uint8, 1601)
    bt_m = torch.arange(35, dtype=torch.int32).remainder(16).view(35, 1)
    sl_m = torch.full((35,), 16, dtype=torch.int32)
    y_m = paged_kv_gather(c_misc.to(device), bt_m.to(device), sl_m.to(device), 35 * 16)
    assert_bit_exact(y_m, paged_kv_gather_ref(c_misc, bt_m, sl_m, 35 * 16), 'single_packed_misc_cap_overflow')
    bt_o = torch.full((35, 1), -1, dtype=torch.int32)
    out_o = torch.full((35 * 16, 1, 64), 0xAA, dtype=torch.uint8).to(device)
    paged_kv_gather_out(c_misc.to(device), bt_o.to(device), sl_m.to(device), out_o)
    assert_bit_exact(out_o, torch.zeros((35 * 16, 1, 64), dtype=torch.uint8), 'single_packed_oob_cap_overflow')
    c_q = _make_random_tensor((8, 64, 1, 128), torch.bfloat16, 1602)
    bt_q = torch.arange(128, dtype=torch.int32).remainder(8).view(2, 64)
    sl_q = torch.tensor([4096, 192], dtype=torch.int32)
    y_q = paged_kv_gather(c_q.to(device), bt_q.to(device), sl_q.to(device), 4288)
    assert_bit_exact(y_q, paged_kv_gather_ref(c_q, bt_q, sl_q, 4288), 'single_packed_q_cap_packk_rem')
    c_odd = _make_random_tensor((6, 17, 1, 3), torch.uint8, 1603)
    bt_odd = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32)
    sl_odd = torch.tensor([50, 40], dtype=torch.int32)
    y_odd = paged_kv_gather(c_odd.to(device), bt_odd.to(device), sl_odd.to(device), 90)
    assert_bit_exact(y_odd, paged_kv_gather_ref(c_odd, bt_odd, sl_odd, 90), 'single_packed_unaligned_blk')
    c_bigm = _make_random_tensor((4, 64, 1, 480), torch.uint8, 1604)
    bt_bm = torch.tensor([[0, -1, 1, 2]], dtype=torch.int32)
    sl_bm = torch.tensor([242], dtype=torch.int32)
    y_bm = paged_kv_gather(c_bigm.to(device), bt_bm.to(device), sl_bm.to(device), 242)
    assert_bit_exact(y_bm, paged_kv_gather_ref(c_bigm, bt_bm, sl_bm, 242), 'single_packed_misc_oob_noncontig_flush')


def _run_packed_1core_dual_checks(device) -> None:
    kc = _make_random_tensor((12, 16, 1, 128), torch.float8_e4m3fn, 1611)
    vc = _make_random_tensor((6, 16, 1, 128), torch.bfloat16, 1612)
    bt = torch.arange(200, dtype=torch.int32).remainder(12).view(4, 50)
    bt[0, 3] = 8
    bt[1, 1] = -1
    sl = torch.tensor([0, 720, 816, 826, 880], dtype=torch.int32)
    ko = torch.full((890, 1, 128), 0xAA, dtype=torch.uint8).view(torch.float8_e4m3fn).to(device)
    vo = torch.full((890, 1, 128), 0x5555, dtype=torch.int16).view(torch.bfloat16).to(device)
    paged_kv_gather_kv_out(kc.to(device), vc.to(device), bt.to(device), sl.to(device), ko, vo, is_seq_lens_cumsum=True)
    rk, rv = paged_kv_gather_kv_ref(
        kc,
        vc,
        bt,
        sl,
        890,
        is_seq_lens_cumsum=True,
        key_out=torch.full((890, 1, 128), 0xAA, dtype=torch.uint8).view(torch.float8_e4m3fn),
        value_out=torch.full((890, 1, 128), 0x5555, dtype=torch.int16).view(torch.bfloat16),
    )
    assert_bit_exact(ko, rk, 'dual_packed_multiwave_asym_k')
    assert_bit_exact(vo, rv, 'dual_packed_multiwave_asym_v')


@pytest.mark.npu
def test_packed_multi_wave_and_chunking_whitebox(monkeypatch):
    device = get_device()
    try:
        monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '1')
        clear_runtime_caches()
        _run_packed_1core_single_checks(device)
        _run_packed_1core_dual_checks(device)
    finally:
        monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        reset_runtime_config()
        clear_runtime_caches()
    c_128k = _make_random_tensor((4, 128, 1, 512), torch.bfloat16, 1621)
    bt_128k = torch.tensor([[0, 2]], dtype=torch.int32)
    sl_128k = torch.tensor([256], dtype=torch.int32)
    y_128k = paged_kv_gather(c_128k.to(device), bt_128k.to(device), sl_128k.to(device), 256)
    assert_bit_exact(y_128k, paged_kv_gather_ref(c_128k, bt_128k, sl_128k, 256), 'lockstep_copy_valid_gt_96k')


@pytest.mark.npu
def test_int64_max_saturation_and_negative_offsets():
    device = get_device()
    int64_max = (1 << 63) - 1
    c_sat = _make_random_tensor((4, 64, 1, 64), torch.uint8, 1631)
    bt4 = torch.tensor([[0], [1], [2], [3]], dtype=torch.int64)
    sl1 = torch.tensor([10, int64_max], dtype=torch.int64)
    y1 = paged_kv_gather(c_sat.to(device), bt4[:2].to(device), sl1.to(device), 20)
    assert_bit_exact(y1, paged_kv_gather_ref(c_sat, bt4[:2], sl1, 20), 'int64_max_last_cov')
    sl2 = torch.tensor([10, int64_max, int64_max - 3, 5], dtype=torch.int64)
    y2 = paged_kv_gather(c_sat.to(device), bt4.to(device), sl2.to(device), 20)
    assert_bit_exact(y2, paged_kv_gather_ref(c_sat, bt4, sl2, 20), 'int64_max_advance_running')
    c_bs1 = _make_random_tensor((4, 1, 1, 32), torch.uint8, 1632)
    bt_bs1 = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
    sl_bs1 = torch.tensor([4], dtype=torch.int64)
    so_max = torch.tensor([int64_max], dtype=torch.int64)
    y3 = paged_kv_gather(c_bs1.to(device), bt_bs1.to(device), sl_bs1.to(device), 4, seq_offsets=so_max.to(device))
    assert_bit_exact(y3, paged_kv_gather_ref(c_bs1, bt_bs1, sl_bs1, 4, seq_offsets=so_max), 'int64_max_offset_bs1')
    so_neg = torch.tensor([-7], dtype=torch.int64)
    y4 = paged_kv_gather(c_bs1.to(device), bt_bs1.to(device), sl_bs1.to(device), 4, seq_offsets=so_neg.to(device))
    assert_bit_exact(y4, torch.zeros((4, 1, 32), dtype=torch.uint8), 'neg_offset_oob_zero')
    c_znb = torch.empty((0, 64, 1, 64), dtype=torch.uint8, device=device)
    ko_z, vo_z = paged_kv_gather_kv(
        c_znb, c_sat.to(device), bt4[:1].to(device), torch.tensor([8], dtype=torch.int64, device=device), 8
    )
    assert_bit_exact(ko_z, torch.zeros((8, 1, 64), dtype=torch.uint8), 'dual_zero_nb_k')
    assert_bit_exact(vo_z, c_sat[0, :8], 'dual_zero_nb_v')


@pytest.mark.npu
def test_tiny_and_cumsum_boundaries(monkeypatch):
    device = get_device()
    c_big = _make_random_tensor((4, 64, 1, 1024), torch.bfloat16, 1701)
    bt_t = torch.tensor([[2]], dtype=torch.int32)
    sl_t = torch.tensor([63], dtype=torch.int32)
    y_t = paged_kv_gather(c_big.to(device), bt_t.to(device), sl_t.to(device), 64)
    assert_bit_exact(y_t, paged_kv_gather_ref(c_big, bt_t, sl_t, 64), 'tiny_126k_zero_tail')
    for bt_bad, label in (
        (torch.tensor([[-1]], dtype=torch.int64), 'tiny_i64_neg'),
        (torch.tensor([[9]], dtype=torch.int64), 'tiny_i64_oob'),
        (torch.empty((1, 0), dtype=torch.int32), 'tiny_mb0'),
    ):
        sl_b = torch.tensor([16], dtype=bt_bad.dtype)
        y_b = paged_kv_gather(c_big.to(device), bt_bad.to(device), sl_b.to(device), 20)
        assert_bit_exact(y_b, torch.zeros((20, 1, 1024), dtype=torch.bfloat16), label)
    y_e0 = paged_kv_gather(
        c_big.to(device),
        torch.zeros((1, 1), dtype=torch.int32, device=device),
        torch.zeros((1,), dtype=torch.int32, device=device),
        8,
    )
    assert_bit_exact(y_e0, torch.zeros((8, 1, 1024), dtype=torch.bfloat16), 'tiny_eff_len_0')
    try:
        monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '0')
        clear_runtime_caches()
        with pytest.raises(ValueError):
            paged_kv_gather(c_big.to(device), bt_t.to(device), sl_t.to(device), 64)
    finally:
        monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        reset_runtime_config()
        clear_runtime_caches()
    c_cs = _make_random_tensor((8, 16, 1, 64), torch.bfloat16, 1702)
    bt_cs = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    sl_head = torch.tensor([10, 30, 50], dtype=torch.int32)
    y_head = paged_kv_gather(c_cs.to(device), bt_cs.to(device), sl_head.to(device), 64, is_seq_lens_cumsum=True)
    assert_bit_exact(y_head, paged_kv_gather_ref(c_cs, bt_cs, sl_head, 64, is_seq_lens_cumsum=True), 'cumsum_head_tail')
    sl_neg = torch.tensor([-10, 50], dtype=torch.int32)
    y_neg = paged_kv_gather(c_cs.to(device), bt_cs[:1].to(device), sl_neg.to(device), 50, is_seq_lens_cumsum=True)
    assert_bit_exact(y_neg, torch.zeros((50, 1, 64), dtype=torch.bfloat16), 'cumsum_neg_start_zero')
    sl_drop = torch.tensor([0, 32, 16], dtype=torch.int32)
    y_drop = paged_kv_gather(c_cs.to(device), bt_cs.to(device), sl_drop.to(device), 32, is_seq_lens_cumsum=True)
    assert_bit_exact(
        y_drop, paged_kv_gather_ref(c_cs, bt_cs, sl_drop, 32, is_seq_lens_cumsum=True), 'cumsum_drop_noclobber'
    )
    sl_tr = torch.tensor([24, 24], dtype=torch.int32)
    y_tr = paged_kv_gather(c_cs.to(device), bt_cs.to(device), sl_tr.to(device), 30)
    assert_bit_exact(y_tr, paged_kv_gather_ref(c_cs, bt_cs, sl_tr, 30), 'single_truncation')
    bt_short = torch.tensor([[0], [2]], dtype=torch.int32)
    y_loob = paged_kv_gather(c_cs.to(device), bt_short.to(device), sl_tr.to(device), 48)
    assert_bit_exact(y_loob, paged_kv_gather_ref(c_cs, bt_short, sl_tr, 48), 'logical_blk_oob')


@pytest.mark.npu
def test_edge_cases_empty_zero_cols_strict_and_overlap():
    device = get_device()
    c_empty = torch.empty((0, 16, 1, 32), dtype=torch.bfloat16, device=device)
    bt_empty_b = torch.empty((0, 4), dtype=torch.int32, device=device)
    sl_empty_b = torch.empty((0,), dtype=torch.int32, device=device)
    y_zero = paged_kv_gather(c_empty, bt_empty_b, sl_empty_b, 8)
    assert_bit_exact(y_zero, torch.zeros((8, 1, 32), dtype=torch.bfloat16), 'zero_batch_zero_tail')
    y_zero_t = paged_kv_gather(c_empty, bt_empty_b, sl_empty_b, 0)
    if tuple(y_zero_t.shape) != (0, 1, 32):
        raise AssertionError(f'unexpected zero-token shape: {y_zero_t.shape}')
    bt_pool = torch.zeros((4, 8), dtype=torch.int32, device=device)
    bt_zcol = bt_pool[:2, :0]
    sl2 = torch.tensor([4, 4], dtype=torch.int32, device=device)
    y_zcol = paged_kv_gather(c_empty, bt_zcol, sl2, 8)
    assert_bit_exact(y_zcol, torch.zeros((8, 1, 32), dtype=torch.bfloat16), 'zero_col_oob_zero')
    c_1elem = torch.tensor([[[9]]], dtype=torch.int16, device=device).as_strided((1, 1, 1), (4, 4, 4))
    y_1elem = paged_kv_gather(
        c_1elem,
        torch.zeros((1, 1), dtype=torch.int32, device=device),
        torch.ones((1,), dtype=torch.int32).to(device),
        1,
    )
    assert_bit_exact(y_1elem, torch.tensor([[9]], dtype=torch.int16), 'one_elem_nonunit_stride')
    pool = _make_random_tensor((4, 16 * 32 + 32), torch.bfloat16, 801).to(device)
    c_pad = pool[:, : 16 * 32].view(4, 16, 1, 32)
    gap_start = 16 * 32
    gap_end = gap_start + 32
    gap_out = pool[0, gap_start:gap_end].view(1, 1, 32)
    bt1 = torch.zeros((1, 1), dtype=torch.int32, device=device)
    sl1 = torch.tensor([1], dtype=torch.int32, device=device)
    paged_kv_gather_out(c_pad, bt1, sl1, gap_out)
    assert_bit_exact(gap_out, c_pad[0, :1].cpu(), 'out_in_padding_gap_allowed')
    with pytest.raises(ValueError, match='overlap'):
        paged_kv_gather_out(c_pad, bt1, sl1, c_pad[0, :1])
    c_ztok = torch.empty((4, 16, 0, 32), dtype=torch.bfloat16, device=device)
    y_ztok = paged_kv_gather(c_ztok, bt1, sl1, 4)
    if tuple(y_ztok.shape) != (4, 0, 32):
        raise AssertionError(f'unexpected zero-token-bytes shape: {y_ztok.shape}')
    kc0, vc_ok = c_ztok, _make_random_tensor((4, 16, 1, 32), torch.bfloat16, 802).to(device)
    ko0, vo0 = paged_kv_gather_kv(kc0, vc_ok, bt1, sl1, 4, oob_mode='strict')
    if tuple(ko0.shape) != (4, 0, 32):
        raise AssertionError(f'unexpected dual zero-k shape: {ko0.shape}')
    assert_bit_exact(vo0[:1], vc_ok[0, :1].cpu(), 'dual_zero_k_strict_v')
    ko_eb, vo_eb = paged_kv_gather_kv(vc_ok, vc_ok, bt_empty_b, sl_empty_b, 4)
    assert_bit_exact(ko_eb, torch.zeros((4, 1, 32), dtype=torch.bfloat16), 'dual_empty_b_k')
    assert_bit_exact(vo_eb, torch.zeros((4, 1, 32), dtype=torch.bfloat16), 'dual_empty_b_v')


@pytest.mark.npu
def test_strict_oob_paths():
    device = get_device()
    kc_cpu = _make_random_tensor((6, 16, 1, 32), torch.bfloat16, 1801)
    vc_cpu = _make_random_tensor((4, 16, 1, 32), torch.bfloat16, 1802)
    kc, vc = kc_cpu.to(device), vc_cpu.to(device)
    bt_ok = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
    sl_ok = torch.tensor([20, 24], dtype=torch.int32, device=device)
    so_ok = torch.tensor([3, 5], dtype=torch.int32, device=device)
    y_ok = paged_kv_gather(kc, bt_ok, sl_ok, 44, seq_offsets=so_ok, oob_mode='strict')
    ref_ok = paged_kv_gather_ref(kc_cpu, bt_ok.cpu(), sl_ok.cpu(), 44, seq_offsets=so_ok.cpu(), oob_mode='strict')
    assert_bit_exact(y_ok, ref_ok, 'strict_ok')
    bad_cases = (
        (torch.tensor([[-1, 0]], dtype=torch.int32), torch.tensor([8], dtype=torch.int32), None, False, IndexError),
        (torch.tensor([[6, 0]], dtype=torch.int32), torch.tensor([8], dtype=torch.int32), None, False, IndexError),
        (torch.tensor([[0]], dtype=torch.int32), torch.tensor([20], dtype=torch.int32), None, False, IndexError),
        (bt_ok.cpu(), torch.tensor([-1, 4], dtype=torch.int32), None, False, ValueError),
        (bt_ok.cpu(), torch.tensor([2, 6, 8], dtype=torch.int32), None, True, ValueError),
        (bt_ok.cpu(), torch.tensor([0, 8, 4], dtype=torch.int32), None, True, ValueError),
        (bt_ok.cpu(), sl_ok.cpu(), torch.tensor([-1, 0], dtype=torch.int32), False, ValueError),
    )
    for bt_b, sl_b, so_b, cs, exc in bad_cases:
        so_dev = so_b.to(device) if so_b is not None else None
        with pytest.raises(exc):
            paged_kv_gather(
                kc, bt_b.to(device), sl_b.to(device), 32, seq_offsets=so_dev, is_seq_lens_cumsum=cs, oob_mode='strict'
            )
    bt_asym = torch.tensor([[5, 0]], dtype=torch.int32, device=device)
    with pytest.raises(IndexError):
        paged_kv_gather_kv(kc, vc, bt_asym, torch.tensor([8], dtype=torch.int32, device=device), 8, oob_mode='strict')


@pytest.mark.npu
def test_eager_memory_overlaps():
    device = get_device()
    kc = torch.empty((6, 16, 1, 32), dtype=torch.bfloat16, device=device)
    vc = torch.empty((4, 16, 1, 32), dtype=torch.bfloat16, device=device)
    bt_ok = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
    sl_ok = torch.tensor([20, 24], dtype=torch.int32, device=device)
    raw = torch.empty((1024,), dtype=torch.uint8, device=device)
    bt_m = raw[:16].view(torch.int32).view(2, 2)
    out_m = raw[12:140].view(torch.bfloat16).view(2, 1, 32)
    with pytest.raises(ValueError, match='overlap'):
        paged_kv_gather_out(kc, bt_m, sl_ok, out_m)
    v_het = raw[:128].view(torch.bfloat16).view(2, 1, 32)
    k_het = raw[127:191].view(torch.float8_e4m3fn).view(2, 1, 32)
    kc_fp8 = torch.empty((4, 16, 1, 32), dtype=torch.float8_e4m3fn, device=device)
    with pytest.raises(ValueError, match='overlap'):
        paged_kv_gather_kv_out(kc_fp8, vc, bt_ok, sl_ok, k_het, v_het)
    out_free = torch.empty((2, 1, 32), dtype=torch.bfloat16, device=device)
    with pytest.raises(ValueError, match='overlap'):
        paged_kv_gather_kv_out(kc, vc, bt_ok, sl_ok, vc[0, :2], out_free)
    with pytest.raises(ValueError, match='overlap'):
        paged_kv_gather_kv_out(kc, vc, bt_ok, sl_ok, out_free, kc[0, :2])


@pytest.mark.npu
def test_matches_cann_native_gather_pa_kv_cache():
    import torch_npu

    if not hasattr(torch_npu, 'npu_gather_pa_kv_cache'):
        pytest.skip('npu_gather_pa_kv_cache not available')
    device = get_device()
    kc_cpu = _make_random_tensor((32, 64, 2, 128), torch.bfloat16, 901)
    vc_cpu = _make_random_tensor((32, 64, 2, 128), torch.bfloat16, 902)
    bt_cpu, sl_cpu, _, t_sum = _build_meta([128, 192, 64, 128], 32, 64, torch.int32, False, None, 903)
    kc, vc = kc_cpu.to(device), vc_cpu.to(device)
    bt, sl = bt_cpu.to(device), sl_cpu.to(device)
    ko_tl = torch.empty((t_sum, 2, 128), dtype=torch.bfloat16, device=device)
    vo_tl = torch.empty((t_sum, 2, 128), dtype=torch.bfloat16, device=device)
    ko_cn = torch.empty_like(ko_tl)
    vo_cn = torch.empty_like(vo_tl)
    paged_kv_gather_kv_out(kc, vc, bt, sl, ko_tl, vo_tl)
    torch_npu.npu_gather_pa_kv_cache(kc, vc, bt, sl, ko_cn, vo_cn)
    assert_bit_exact(ko_tl, ko_cn.cpu(), 'cann_parity_k')
    assert_bit_exact(vo_tl, vo_cn.cpu(), 'cann_parity_v')


@pytest.mark.npu
def test_paged_kv_gather_opcheck():
    device = get_device()
    c = _make_random_tensor((8, 16, 2, 64), torch.bfloat16, 1001).to(device)
    bt = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32, device=device)
    sl = torch.tensor([24, 32], dtype=torch.int32, device=device)
    out = torch.empty((56, 2, 64), dtype=torch.bfloat16, device=device)
    ko = torch.empty_like(out)
    vo = torch.empty_like(out)
    torch.library.opcheck(
        torch.ops.cann_ops_tilelang.paged_kv_gather.default,
        (c, bt, sl, 56),
        test_utils=('test_schema', 'test_faketensor'),
    )
    torch.library.opcheck(
        torch.ops.cann_ops_tilelang.paged_kv_gather_out.default,
        (c, bt, sl, out),
        test_utils=('test_schema', 'test_faketensor'),
    )
    torch.library.opcheck(
        torch.ops.cann_ops_tilelang.paged_kv_gather_kv.default,
        (c, c, bt, sl, 56),
        test_utils=('test_schema', 'test_faketensor'),
    )
    torch.library.opcheck(
        torch.ops.cann_ops_tilelang.paged_kv_gather_kv_out.default,
        (c, c, bt, sl, ko, vo),
        test_utils=('test_schema', 'test_faketensor'),
    )


@pytest.mark.npu
@pytest.mark.parametrize('is_cumsum', [False, True])
def test_paged_kv_gather_compile_replay(is_cumsum, isolated_graph_rng):
    _ = isolated_graph_rng
    device = get_device()
    c = _make_random_tensor((16, 64, 1, 512), torch.bfloat16, 1101).to(device)
    bt = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
    sl_vals = [0, 96, 176] if is_cumsum else [96, 80]
    sl = torch.tensor(sl_vals, dtype=torch.int32, device=device)

    def fn(cache, tables, lens):
        return paged_kv_gather(cache, tables, lens, 192, is_seq_lens_cumsum=is_cumsum)

    compiled = torch.compile(fn, backend='npugraph_ex', fullgraph=True, dynamic=False)
    events = []
    with torch.no_grad():
        for step in range(3):
            if step == 1:
                bt.copy_(torch.tensor([[4, 5], [6, 7]], dtype=torch.int32, device=device))
            elif step == 2:
                c = _make_random_tensor((16, 64, 1, 512), torch.bfloat16, 1102).to(device)
            expected = paged_kv_gather_ref(c, bt, sl, 192, is_seq_lens_cumsum=is_cumsum)
            actual, ev = profiled_call(compiled, c, bt, sl)
            assert_bit_exact(actual, expected, f'compile_replay_{is_cumsum}_{step}')
            events.append(ev)
    assert_capture_and_replay(events)


@pytest.mark.npu
def test_paged_kv_gather_out_compile_replay(isolated_graph_rng):
    _ = isolated_graph_rng
    device = get_device()
    kc = _make_random_tensor((16, 16, 1, 128), torch.bfloat16, 1121).to(device)
    vc = _make_random_tensor((16, 16, 1, 128), torch.bfloat16, 1122).to(device)
    bt = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32, device=device)
    sl = torch.tensor([24, 30], dtype=torch.int32, device=device)
    so = torch.tensor([5, 7], dtype=torch.int32, device=device)
    out_s = _make_random_tensor((60, 1, 128), torch.bfloat16, 1123).to(device)
    ko = _make_random_tensor((60, 1, 128), torch.bfloat16, 1124).to(device)
    vo = _make_random_tensor((60, 1, 128), torch.bfloat16, 1125).to(device)

    def fn(k_c, v_c, tables, lens, offs, out_1, k_o, v_o):
        paged_kv_gather_out(k_c, tables, lens, out_1, seq_offsets=offs)
        paged_kv_gather_kv_out(k_c, v_c, tables, lens, k_o, v_o, seq_offsets=offs)
        return out_1, k_o, v_o

    compiled = torch.compile(fn, backend='npugraph_ex', fullgraph=True, dynamic=False)
    events = []
    with torch.no_grad():
        for step in range(3):
            if step == 1:
                bt.copy_(torch.tensor([[6, 7, 8], [9, 10, 11]], dtype=torch.int32, device=device))
            elif step == 2:
                kc = _make_random_tensor((16, 16, 1, 128), torch.bfloat16, 1126).to(device)
            ref_s = paged_kv_gather_ref(kc, bt, sl, 60, seq_offsets=so, out=out_s)
            ref_k, ref_v = paged_kv_gather_kv_ref(kc, vc, bt, sl, 60, seq_offsets=so, key_out=ko, value_out=vo)
            (got_s, got_k, got_v), ev = profiled_call(compiled, kc, vc, bt, sl, so, out_s, ko, vo)
            assert_bit_exact(got_s, ref_s, f'out_replay_s_{step}')
            assert_bit_exact(got_k, ref_k, f'out_replay_k_{step}')
            assert_bit_exact(got_v, ref_v, f'out_replay_v_{step}')
            events.append(ev)
    assert_capture_and_replay(events)


class _CompositeGatherModel(torch.nn.Module):
    def forward(
        self, kc: torch.Tensor, vc: torch.Tensor, tables: torch.Tensor, lens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ko, vo = paged_kv_gather_kv(kc, vc, tables, lens, 192)
        return ko, vo + ko


@pytest.mark.npu
def test_paged_kv_gather_compile_composite(isolated_graph_rng):
    _ = isolated_graph_rng
    device = get_device()
    kc = _make_random_tensor((16, 64, 1, 128), torch.bfloat16, 1151).to(device)
    vc = _make_random_tensor((16, 64, 1, 128), torch.bfloat16, 1152).to(device)
    bt = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
    sl = torch.tensor([96, 80], dtype=torch.int32, device=device)
    compiled = torch.compile(_CompositeGatherModel(), backend='npugraph_ex', fullgraph=True, dynamic=False)
    events = []
    with torch.no_grad():
        for step in range(3):
            if step == 1:
                bt.copy_(torch.tensor([[4, 5], [6, 7]], dtype=torch.int32, device=device))
            elif step == 2:
                kc = _make_random_tensor((16, 64, 1, 128), torch.bfloat16, 1153).to(device)
            ref_k, ref_v = paged_kv_gather_kv_ref(kc, vc, bt, sl, 192)
            ref_sum = (ref_v.to(device) + ref_k.to(device)).cpu()
            (got_k, got_sum), ev = profiled_call(compiled, kc, vc, bt, sl)
            assert_bit_exact(got_k, ref_k, f'composite_k_{step}')
            assert_bit_exact(got_sum, ref_sum, f'composite_sum_{step}')
            events.append(ev)
    assert_capture_and_replay(events)


@pytest.mark.npu
def test_paged_kv_gather_compile_core_config(monkeypatch, isolated_graph_rng):
    _ = isolated_graph_rng
    device = get_device()
    from cann_ops_tilelang.attention import paged_kv_gather_kernel
    from cann_ops_tilelang.attention.impl import paged_kv_gather_packed

    seen_ls = record_jit_core_counts(monkeypatch, paged_kv_gather_kernel, 'get_paged_kv_gather_lockstep_kernel')
    seen_pk = record_jit_core_counts(monkeypatch, paged_kv_gather_packed, 'get_paged_kv_gather_packed_kernel')
    c_ls = _make_random_tensor((16, 64, 1, 512), torch.bfloat16, 1201).to(device)
    c_pk = _make_random_tensor((16, 16, 1, 64), torch.bfloat16, 1202).to(device)
    bt = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)
    sl_ls = torch.tensor([96, 80], dtype=torch.int32, device=device)
    sl_pk = torch.tensor([24, 24], dtype=torch.int32, device=device)
    exp_ls = paged_kv_gather_ref(c_ls, bt, sl_ls, 176)
    exp_pk = paged_kv_gather_ref(c_pk, bt, sl_pk, 48)

    def fn(a_ls, a_pk, tables, s_ls, s_pk):
        return paged_kv_gather(a_ls, tables, s_ls, 176), paged_kv_gather(a_pk, tables, s_pk, 48)

    compiled = torch.compile(fn, backend='npugraph_ex', fullgraph=True, dynamic=False)

    def _run_and_check():
        o_ls, o_pk = compiled(c_ls, c_pk, bt, sl_ls, sl_pk)
        assert_bit_exact(o_ls, exp_ls, 'core_config_ls')
        assert_bit_exact(o_pk, exp_pk, 'core_config_pk')
        return o_ls, o_pk

    try:
        with torch.no_grad():
            assert_core_config_recompiles(_run_and_check, monkeypatch, (seen_ls, seen_pk))
            monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '1')
            clear_runtime_caches()
            _, one_ev = profiled_call(_run_and_check)
            if one_ev.get('acl_graph_capture', 0) <= 0 or seen_ls[-1] != (1, 1) or seen_pk[-1] != (1, 1):
                raise AssertionError(f'single-core recapture mismatch: {one_ev}, {seen_ls}, {seen_pk}')
            monkeypatch.setenv('OPS_TILELANG_NUM_VECTOR_CORES', '0')
            clear_runtime_caches()
            with pytest.raises(ValueError):
                compiled(c_ls, c_pk, bt, sl_ls, sl_pk)
    finally:
        monkeypatch.delenv('OPS_TILELANG_NUM_VECTOR_CORES', raising=False)
        reset_runtime_config()
        clear_runtime_caches()


@pytest.mark.npu
def test_cold_import_no_npu_init():
    src_dir = str(Path(__file__).resolve().parents[2] / 'src')
    env = os.environ.copy()
    existing = env.get('PYTHONPATH')
    env['PYTHONPATH'] = f'{src_dir}{os.pathsep}{existing}' if existing else src_dir
    script = (
        'import torch, torch_npu; '
        'from cann_ops_tilelang import paged_kv_gather, paged_kv_gather_kv; '
        'raise SystemExit(1 if torch.npu.is_initialized() else 0)'
    )
    proc = subprocess.run(
        [sys.executable, '-c', script], capture_output=True, text=True, env=env, check=False, timeout=60
    )
    if proc.returncode != 0:
        raise AssertionError(f'cold import failed:\n{proc.stdout}\n{proc.stderr}')


@pytest.mark.npu
@pytest.mark.large_npu_mem
def test_large_over_2gib_int64_addressing():
    if get_test_level() < 2:
        pytest.skip('over-2GiB addressing check runs at level 2')
    device = get_device()
    c = _make_random_tensor((2, 64, 1, 512), torch.bfloat16, 1301).to(device)
    n_blks = 33792
    t_out = n_blks * 64
    bt = torch.zeros((1, n_blks), dtype=torch.int32, device=device)
    bt[0, n_blks - 1] = 1
    sl = torch.tensor([t_out], dtype=torch.int32, device=device)
    out = paged_kv_gather(c, bt, sl, t_out)
    tail_start = t_out - 64
    assert_bit_exact(out[tail_start:], c[1].cpu(), 'over_2gib_tail_block')


@pytest.mark.npu
@pytest.mark.benchmark
@pytest.mark.parametrize('params', _BENCH_SINGLE, ids=make_param_id)
def test_paged_kv_gather_benchmark(benchmark_timer, benchmark_record, params):
    device = get_device()
    dt = _DTYPES.get(params.get('dt'))
    backing, _ = _make_strided_cache(params.get('nb'), params.get('bs'), params.get('es'), dt, params.get('pad'), 1401)
    backing = backing.to(device)
    blk_elems = params.get('bs') * math.prod(params.get('es'))
    cache = backing[:, :blk_elems].view(params.get('nb'), params.get('bs'), *params.get('es'))
    lens = [params.get('l')] * params.get('b')
    bt, sl, _, t_sum = _build_meta(lens, params.get('nb'), params.get('bs'), torch.int32, params.get('cs'), None, 1402)
    bt, sl = bt.to(device), sl.to(device)
    out = torch.empty((t_sum, *params.get('es')), dtype=dt, device=device)
    paged_kv_gather_out(cache, bt, sl, out, is_seq_lens_cumsum=params.get('cs'))
    time_us = benchmark_timer(lambda: paged_kv_gather_out(cache, bt, sl, out, is_seq_lens_cumsum=params.get('cs')))
    num_bytes = count_bytes(out) * 2
    benchmark_record(
        kernel='paged_kv_gather_out',
        operation='fwd',
        params=params,
        time_us=time_us,
        bandwidth_gbs=num_bytes / time_us / 1e3,
    )


@pytest.mark.npu
@pytest.mark.benchmark
@pytest.mark.parametrize('params', _BENCH_DUAL, ids=make_param_id)
def test_paged_kv_gather_kv_benchmark(benchmark_timer, benchmark_record, params):
    device = get_device()
    dtk, dtv = _DTYPES.get(params.get('dtk')), _DTYPES.get(params.get('dtv'))
    kc = _make_random_tensor((params.get('nb'), params.get('bs'), *params.get('ek')), dtk, 1501).to(device)
    vc = _make_random_tensor((params.get('nb'), params.get('bs'), *params.get('ev')), dtv, 1502).to(device)
    lens = [params.get('l')] * params.get('b')
    bt, sl, _, t_sum = _build_meta(lens, params.get('nb'), params.get('bs'), torch.int32, params.get('cs'), None, 1503)
    bt, sl = bt.to(device), sl.to(device)
    ko = torch.empty((t_sum, *params.get('ek')), dtype=dtk, device=device)
    vo = torch.empty((t_sum, *params.get('ev')), dtype=dtv, device=device)
    paged_kv_gather_kv_out(kc, vc, bt, sl, ko, vo, is_seq_lens_cumsum=params.get('cs'))
    time_us = benchmark_timer(
        lambda: paged_kv_gather_kv_out(kc, vc, bt, sl, ko, vo, is_seq_lens_cumsum=params.get('cs'))
    )
    num_bytes = (count_bytes(ko) + count_bytes(vo)) * 2
    benchmark_record(
        kernel='paged_kv_gather_kv_out',
        operation='fwd',
        params=params,
        time_us=time_us,
        bandwidth_gbs=num_bytes / time_us / 1e3,
    )
