# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Public Torch operators for the four HISA indexing stages."""

import logging
from math import gcd

import torch

from cann_ops_tilelang.config import get_num_ai_cores, get_num_vector_cores, require_ascend, should_print_kernel_source

from .hisa_kernel import (
    _can_fuse_block_score,
    _can_fuse_token_score,
    _pool_tile_rows,
    _pool_vector_columns,
    fused_block_q,
    get_block_sparse_mqa_fp8_kernel,
    get_clean_and_maintain_logits_kernel,
    get_fp8_block_mean_pooling_kernel,
    get_pool_mqa_fp8_kernel,
    get_pool_mqa_fp8_vector_kernel,
)


def _check_tensor(value, name, dtype, shape, device=None):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f'{name} must be a Tensor')
    if value.ndim != len(shape):
        raise ValueError(f'{name} must be {len(shape)}D, got {value.ndim}D')
    if value.dtype != dtype:
        raise TypeError(f'{name} must have dtype {dtype}, got {value.dtype}')
    if value.device.type != 'npu' or (device is not None and value.device != device):
        raise ValueError(f'{name} must be on the same NPU as the other inputs')
    if not value.is_contiguous():
        raise ValueError(f'{name} must be contiguous')
    if any(expected is not None and actual != expected for actual, expected in zip(value.shape, shape, strict=True)):
        raise ValueError(f'{name} must match shape {shape}, got {tuple(value.shape)}')
    return value.shape


def _check_hisa_nd_format(**tensors: torch.Tensor) -> None:
    # A FRACTAL_NZ tensor can have contiguous strides. Only real inputs expose the physical format.
    import torch_npu

    for name, tensor in tensors.items():
        fmt = torch_npu.get_npu_format(tensor)
        if fmt != torch_npu.Format.ND:
            raise ValueError(f'{name} must use the ND NPU format, got {fmt}')


def _check_positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f'{name} must be a positive integer')


def _check_qk_metadata(q, keys, scales, weights):
    m, h, d = _check_tensor(q, 'q', torch.float8_e4m3fn, (None, None, None))
    n, _ = _check_tensor(keys, 'k', torch.float8_e4m3fn, (None, d), q.device)
    _check_tensor(weights, 'weights', torch.float32, (m, h), q.device)
    _check_tensor(scales, 'k_scale', torch.float32, (n,), q.device)
    if min(h, d) < 1:
        raise ValueError('expected positive head count and head dimension')
    return m, h, d, n


def _row_width(d):
    return (d + 31) // 32 * 32


def _align_fp8_rows(x):
    pad = (-x.shape[-1]) % 32
    if not pad:
        if x.storage_offset() % 32:
            # A contiguous slice may still begin partway through a 32-byte block.
            return x.view(torch.int8).clone(memory_format=torch.contiguous_format).view(x.dtype)
        return x
    # Pad the byte representation so NaN encodings and signed zero survive the copy.
    return torch.nn.functional.pad(x.view(torch.int8), (0, pad)).view(x.dtype)


def _check_windows(start, end, rows, device):
    _check_tensor(start, 'window start', torch.int32, (rows,), device)
    _check_tensor(end, 'window end', torch.int32, (rows,), device)


def _resolve_hisa_grid_size(tasks, device, *, mixed=False):
    # The DT launch fails at 65,536 blocks. Keep the existing grid below that boundary.
    if tasks <= 0xFFFF:
        return tasks
    return get_num_ai_cores(device.index) if mixed else get_num_vector_cores(device.index)


def _launch_hisa_kernel(kernel, *args):
    if should_print_kernel_source():
        import sys

        # Use the caller's current stdout without configuring its application logger.
        source_log = logging.Logger(__name__, level=logging.INFO)
        source_log.addHandler(logging.StreamHandler(sys.stdout))
        source_log.info('%s', kernel.get_kernel_source())
    return kernel(*args)


def _validate_fp8_block_mean_pooling(k, k_scale, k_block_size):
    _check_positive(k_block_size, 'k_block_size')
    n, d = _check_tensor(k, 'k', torch.float8_e4m3fn, (None, None))
    _check_tensor(k_scale, 'k_scale', torch.float32, (n,), k.device)
    if not d:
        raise ValueError('expected a positive key dimension')
    if n:
        _pool_tile_rows(d, min(n, k_block_size))
    return (n + k_block_size - 1) // k_block_size


def _fp8_block_mean_pooling_impl(k, k_scale, k_block_size):
    require_ascend()
    blocks = _validate_fp8_block_mean_pooling(k, k_scale, k_block_size)
    _check_hisa_nd_format(k=k, k_scale=k_scale)
    n, d = k.shape
    out = k.new_empty((blocks, d))
    out_scales = k_scale.new_empty((blocks,))
    if n:
        keys = _align_fp8_rows(k)
        width = keys.shape[1]
        rows = min(n, k_block_size)
        pooled = out if width == d else k.new_empty((out.shape[0], width))
        kernel = get_fp8_block_mean_pooling_kernel(n, d, rows, _resolve_hisa_grid_size(blocks, k.device))
        _launch_hisa_kernel(kernel, keys, k_scale, pooled, out_scales)
        if width != d:
            out.view(torch.int8).copy_(pooled.view(torch.int8)[:, :d])
    return out, out_scales


@torch.library.custom_op(
    'cann_ops_tilelang::fp8_block_mean_pooling',
    mutates_args=(),
    schema='(Tensor k, Tensor k_scale, Scalar k_block_size) -> (Tensor, Tensor)',
)
def fp8_block_mean_pooling(
    k: torch.Tensor, k_scale: torch.Tensor, k_block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return _fp8_block_mean_pooling_impl(k, k_scale, k_block_size)


@fp8_block_mean_pooling.register_fake
def _fp8_block_mean_pooling_fake(k, k_scale, k_block_size):
    blocks = _validate_fp8_block_mean_pooling(k, k_scale, k_block_size)
    return k.new_empty((blocks, k.shape[1])), k_scale.new_empty((blocks,))


def _block_score_tile(m, h, d, b):
    # Replicated FP32 scales must start on 32-byte UB boundaries.
    cube_b = max(8, b)
    if (cube_b >= 64 or 64 % cube_b == 0) and _can_fuse_block_score(m, h, d, 64):
        return get_pool_mqa_fp8_kernel, 64, m, cube_b
    width = min(b, _pool_vector_columns(h, d))
    if width >= 1:
        return get_pool_mqa_fp8_vector_kernel, width, m, b
    # The full head tile exceeds vector UB. Complete only the dimensions the Cube tile needs.
    bq = fused_block_q(h)
    physical_m = (m + bq - 1) // bq * bq
    physical_b = 64 if cube_b < 64 and 64 % cube_b else cube_b
    if _can_fuse_block_score(physical_m, h, d, 64):
        return get_pool_mqa_fp8_kernel, 64, physical_m, physical_b
    width = min(b, _pool_vector_columns(h, gcd(d, 256)))
    if width >= 1:
        return get_pool_mqa_fp8_vector_kernel, width, m, b
    raise ValueError('query head tile exceeds both Cube and vector tile capacities')


def _validate_pool_mqa_fp8(
    q_fp8, blocked_kv_fp8, blocked_kv_scale, weights_f32, cu_seqlen_blocked_ks, cu_seqlen_blocked_ke
):
    m, h, d, b = _check_qk_metadata(q_fp8, blocked_kv_fp8, blocked_kv_scale, weights_f32)
    _check_windows(cu_seqlen_blocked_ks, cu_seqlen_blocked_ke, m, q_fp8.device)
    if not (m and b):
        return None
    return _block_score_tile(m, h, _row_width(d), b)


def _pool_mqa_fp8_impl(
    q_fp8, blocked_kv_fp8, blocked_kv_scale, weights_f32, cu_seqlen_blocked_ks, cu_seqlen_blocked_ke
):
    require_ascend()
    layout = _validate_pool_mqa_fp8(
        q_fp8, blocked_kv_fp8, blocked_kv_scale, weights_f32, cu_seqlen_blocked_ks, cu_seqlen_blocked_ke
    )
    _check_hisa_nd_format(
        q_fp8=q_fp8,
        blocked_kv_fp8=blocked_kv_fp8,
        blocked_kv_scale=blocked_kv_scale,
        weights_f32=weights_f32,
        cu_seqlen_blocked_ks=cu_seqlen_blocked_ks,
        cu_seqlen_blocked_ke=cu_seqlen_blocked_ke,
    )
    m, h, _ = q_fp8.shape
    b = blocked_kv_fp8.shape[0]
    if layout is None:
        return weights_f32.new_empty((m, b))
    query = _align_fp8_rows(q_fp8)
    keys = _align_fp8_rows(blocked_kv_fp8)
    width_d = query.shape[-1]
    factory, tile, physical_m, physical_b = layout
    if physical_m != m:
        query = torch.nn.functional.pad(query.view(torch.int8), (0, 0, 0, 0, 0, physical_m - m)).view(query.dtype)
        weights_f32 = torch.nn.functional.pad(weights_f32, (0, 0, 0, physical_m - m))
    if physical_b != b:
        keys = torch.nn.functional.pad(keys.view(torch.int8), (0, 0, 0, physical_b - b)).view(keys.dtype)
        blocked_kv_scale = torch.nn.functional.pad(blocked_kv_scale, (0, physical_b - b))
    out = weights_f32.new_empty((physical_m, physical_b))
    if factory is get_pool_mqa_fp8_kernel:
        grid = _resolve_hisa_grid_size(physical_m // fused_block_q(h), q_fp8.device, mixed=True)
        kernel = factory(physical_m, h, width_d, physical_b, tile, grid)
        query = query.view(physical_m * h, width_d)
    else:
        cores = min(physical_m, get_num_vector_cores(q_fp8.device.index))
        kernel = factory(physical_m, h, width_d, physical_b, tile, cores)
    _launch_hisa_kernel(kernel, query, torch.ones_like(weights_f32), keys, blocked_kv_scale, weights_f32, out)
    if m == 1 and b < physical_b:
        # A contiguous single-row crop can still have the padded row stride.
        return out.view(-1)[:b].view(1, b)
    return out if (m, b) == (physical_m, physical_b) else out[:m, :b].contiguous()


@torch.library.custom_op('cann_ops_tilelang::pool_mqa_fp8', mutates_args=())
def pool_mqa_fp8(
    q_fp8: torch.Tensor,
    blocked_kv_fp8: torch.Tensor,
    blocked_kv_scale: torch.Tensor,
    weights_f32: torch.Tensor,
    cu_seqlen_blocked_ks: torch.Tensor,
    cu_seqlen_blocked_ke: torch.Tensor,
) -> torch.Tensor:
    return _pool_mqa_fp8_impl(
        q_fp8, blocked_kv_fp8, blocked_kv_scale, weights_f32, cu_seqlen_blocked_ks, cu_seqlen_blocked_ke
    )


@pool_mqa_fp8.register_fake
def _pool_mqa_fp8_fake(
    q_fp8, blocked_kv_fp8, blocked_kv_scale, weights_f32, cu_seqlen_blocked_ks, cu_seqlen_blocked_ke
):
    _validate_pool_mqa_fp8(
        q_fp8, blocked_kv_fp8, blocked_kv_scale, weights_f32, cu_seqlen_blocked_ks, cu_seqlen_blocked_ke
    )
    return weights_f32.new_empty((q_fp8.shape[0], blocked_kv_fp8.shape[0]))


def _window_overlaps_logits(logits, window, *, fake):
    if fake:
        # Fake tensors preserve storage identity and offsets but have no device addresses.
        if logits.untyped_storage() is not window.untyped_storage():
            return False
        left = logits.storage_offset() * logits.element_size()
        right = window.storage_offset() * window.element_size()
    else:
        left, right = logits.data_ptr(), window.data_ptr()
    return left < right + window.nbytes and right < left + logits.nbytes


def _validate_clean_and_maintain_logits(logits, cu_seqlen_ks, cu_seqlen_ke, *, fake=False):
    rows, cols = _check_tensor(logits, 'logits', torch.float32, (None, None))
    _check_windows(cu_seqlen_ks, cu_seqlen_ke, rows, logits.device)
    if rows and cols and any(_window_overlaps_logits(logits, w, fake=fake) for w in (cu_seqlen_ks, cu_seqlen_ke)):
        raise ValueError('logits must not overlap either window tensor')


def _clean_and_maintain_logits_impl(logits, cu_seqlen_ks, cu_seqlen_ke):
    require_ascend()
    _validate_clean_and_maintain_logits(logits, cu_seqlen_ks, cu_seqlen_ke)
    _check_hisa_nd_format(logits=logits, cu_seqlen_ks=cu_seqlen_ks, cu_seqlen_ke=cu_seqlen_ke)
    rows, cols = logits.shape
    if rows and cols:
        kernel = get_clean_and_maintain_logits_kernel(rows, cols, _resolve_hisa_grid_size(rows, logits.device))
        _launch_hisa_kernel(kernel, logits, cu_seqlen_ks, cu_seqlen_ke)


@torch.library.custom_op('cann_ops_tilelang::clean_and_maintain_logits', mutates_args=('logits',))
def clean_and_maintain_logits(logits: torch.Tensor, cu_seqlen_ks: torch.Tensor, cu_seqlen_ke: torch.Tensor) -> None:
    """Mask block scores in place using the half-open window for each query."""
    _clean_and_maintain_logits_impl(logits, cu_seqlen_ks, cu_seqlen_ke)


@clean_and_maintain_logits.register_fake
def _clean_and_maintain_logits_fake(logits, cu_seqlen_ks, cu_seqlen_ke):
    _validate_clean_and_maintain_logits(logits, cu_seqlen_ks, cu_seqlen_ke, fake=True)


def _validate_block_sparse_mqa_fp8(q, k, k_scale, topk_block_index, kv_block_size, weights, cu_seqlen_ks, cu_seqlen_ke):
    _check_positive(kv_block_size, 'kv_block_size')
    m, h, d, n = _check_qk_metadata(q, k, k_scale, weights)
    _, bt = _check_tensor(topk_block_index, 'topk_block_index', torch.int64, (m, None), q.device)

    _check_windows(cu_seqlen_ks, cu_seqlen_ke, m, q.device)
    if not (m and bt and n):
        return None
    if max(n, bt * kv_block_size) > torch.iinfo(torch.int32).max:
        raise ValueError('padded token or candidate span exceeds int32 addressing')
    return _block_sparse_mqa_fp8_layout(h, d, n, bt, kv_block_size)


def _block_sparse_mqa_fp8_layout(h, d, n, bt, kv_block_size):
    width = _row_width(d)
    if n * width > torch.iinfo(torch.int32).max:
        raise ValueError('flattened K exceeds int32 addressing after head dimension alignment')
    if kv_block_size % 32 == 0 and _can_fuse_token_score(h, width, kv_block_size, bt):
        tile, tiles = kv_block_size, 1
    else:
        # Block i starts at i*kb; its greatest possible offset in a 32-token tile is 32-gcd(kb,32).
        tiles = (kv_block_size + 32 - gcd(kv_block_size, 32) + 31) // 32
        tile = 32
        if not _can_fuse_token_score(h, width, tile, bt * tiles):
            raise ValueError('token scoring tile exceeds capacity')
    # Both the final DMA end and output tile offsets are signed int32 kernel indices.
    if max((n + tile - 1) // tile, bt * tiles) * tile > torch.iinfo(torch.int32).max:
        raise ValueError('padded token or candidate span exceeds int32 addressing')
    return tile, tiles


def _score_block_indices(indices, n, kb, tile, tiles):
    valid = (indices >= 0) & (indices < (n + kb - 1) // kb)
    starts = torch.where(valid, indices, 0) * kb
    steps = torch.arange(tiles, device=indices.device)
    physical = (starts // tile).unsqueeze(-1) + steps
    offsets = starts % tile if kb % tile else None
    return physical.masked_fill(~valid.unsqueeze(-1), -1).flatten(1), offsets


def _block_sparse_mqa_fp8_impl(q, k, k_scale, topk_block_index, kv_block_size, weights, cu_seqlen_ks, cu_seqlen_ke):
    require_ascend()
    layout = _validate_block_sparse_mqa_fp8(
        q, k, k_scale, topk_block_index, kv_block_size, weights, cu_seqlen_ks, cu_seqlen_ke
    )
    _check_hisa_nd_format(
        q=q,
        k=k,
        k_scale=k_scale,
        topk_block_index=topk_block_index,
        weights=weights,
        cu_seqlen_ks=cu_seqlen_ks,
        cu_seqlen_ke=cu_seqlen_ke,
    )
    m, bt = topk_block_index.shape
    n = k.shape[0]
    if layout is None:
        return weights.new_full((m, bt * kv_block_size), -torch.inf)
    tile, tiles = layout
    indices = topk_block_index
    offsets = None
    if tile != kv_block_size:
        indices, offsets = _score_block_indices(indices, n, kv_block_size, tile, tiles)
    query = _align_fp8_rows(q)
    kernel = get_block_sparse_mqa_fp8_kernel(
        *query.shape, n, tile, indices.shape[1], _resolve_hisa_grid_size(m, q.device, mixed=True)
    )
    position_count = (n + tile - 1) // tile * tile
    positions = torch.arange(position_count, dtype=torch.int32, device=q.device)
    out = weights.new_empty((m, indices.shape[1] * tile))
    _launch_hisa_kernel(
        kernel,
        query,
        torch.ones_like(weights),
        _align_fp8_rows(k),
        k_scale,
        weights,
        indices,
        cu_seqlen_ks,
        cu_seqlen_ke,
        positions,
        out,
    )
    if offsets is not None:
        slots = offsets.unsqueeze(-1) + torch.arange(kv_block_size, device=q.device)
        return out.reshape(m, bt, tiles * tile).gather(2, slots).flatten(1)
    return out


@torch.library.custom_op(
    'cann_ops_tilelang::block_sparse_mqa_fp8',
    mutates_args=(),
    schema='(Tensor q, Tensor k, Tensor k_scale, Tensor topk_block_index, Scalar kv_block_size, '
    'Tensor weights, Tensor cu_seqlen_ks, Tensor cu_seqlen_ke) -> Tensor',
)
def block_sparse_mqa_fp8(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    topk_block_index: torch.Tensor,
    kv_block_size: int,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor,
    cu_seqlen_ke: torch.Tensor,
) -> torch.Tensor:
    """Return FP32 scores. Out-of-range block IDs and tokens outside the query window score -inf."""
    return _block_sparse_mqa_fp8_impl(
        q, k, k_scale, topk_block_index, kv_block_size, weights, cu_seqlen_ks, cu_seqlen_ke
    )


@block_sparse_mqa_fp8.register_fake
def _block_sparse_mqa_fp8_fake(q, k, k_scale, topk_block_index, kv_block_size, weights, cu_seqlen_ks, cu_seqlen_ke):
    _validate_block_sparse_mqa_fp8(q, k, k_scale, topk_block_index, kv_block_size, weights, cu_seqlen_ks, cu_seqlen_ke)
    return weights.new_empty((q.shape[0], topk_block_index.shape[1] * kv_block_size))
