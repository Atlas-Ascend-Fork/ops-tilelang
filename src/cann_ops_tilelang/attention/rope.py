"""Public Ascend interface for rotary embeddings."""

from __future__ import annotations

import torch

from cann_ops_tilelang.config import get_num_vector_cores, require_ascend

from .rope_kernel import _rotary_embedding_tl_ascend


def _validate_rotary_embedding_inputs(positions, query, key, query_out, key_out, head_size, cos_sin_cache) -> None:
    assert positions.ndim == 1 and positions.is_contiguous(), 'positions must be contiguous and one-dimensional'
    assert positions.dtype in (torch.int32, torch.int64), 'positions must use int32 or int64'
    assert query.ndim in (2, 3) and query.dtype in (torch.bfloat16, torch.float32)
    assert head_size > 0 and cos_sin_cache.ndim == 2
    assert cos_sin_cache.dtype == torch.float32, 'cos_sin_cache must use float32'
    assert cos_sin_cache.stride(-1) == 1, 'cos_sin_cache must be contiguous in its last dimension'
    assert positions.device == query.device == cos_sin_cache.device
    rot_dim = cos_sin_cache.shape[1]
    assert rot_dim > 0 and rot_dim % 2 == 0 and rot_dim <= head_size
    for output_name, source, destination in (('query_out', query, query_out), ('key_out', key, key_out)):
        if source is None:
            assert destination is None
            continue
        assert source.ndim in (2, 3) and source.shape[0] == positions.shape[0]
        assert source.shape[-1] == head_size if source.ndim == 3 else source.shape[-1] % head_size == 0
        assert source.dtype == query.dtype and source.device == query.device and source.stride(-1) == 1
        if destination is not None:
            assert destination.shape == source.shape
            assert destination.dtype == source.dtype, f'{output_name} must have the same dtype as its input'
            assert destination.device == source.device and destination.stride(-1) == 1
    assert query.device.type == 'npu', 'inputs must be NPU tensors'


def _view_rotary_tensor(source: torch.Tensor, destination: torch.Tensor | None, head_size: int):
    if source.ndim == 2:
        assert source.shape[1] % head_size == 0
        num_heads = source.shape[1] // head_size
        source = source.view(source.shape[0], num_heads, head_size)
        if destination is not None:
            destination = destination.view(source.shape)
    else:
        assert source.shape[2] == head_size
        num_heads = source.shape[1]
    return source, destination, num_heads


def _rotary_dtypes(positions: torch.Tensor, source: torch.Tensor) -> tuple[str, str]:
    if positions.dtype == torch.int32:
        positions_dtype = 'int32'
    elif positions.dtype == torch.int64:
        positions_dtype = 'int64'
    else:
        raise AssertionError('Unsupported dtype')
    if source.dtype == torch.bfloat16:
        dtype_str = 'bfloat16'
    elif source.dtype == torch.float:
        dtype_str = 'float32'
    else:
        raise AssertionError('Unsupported dtype')
    return dtype_str, positions_dtype


def _apply_rotary_embedding(
    source: torch.Tensor,
    destination: torch.Tensor | None,
    positions: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    head_size: int,
    is_neox: bool,
    conjugate: bool,
    num_cores: int,
) -> None:
    source, destination, num_heads = _view_rotary_tensor(source, destination, head_size)
    dtype_str, positions_dtype = _rotary_dtypes(positions, source)
    output = source if destination is None else destination
    kernel = _rotary_embedding_tl_ascend(
        dtype_str,
        positions_dtype,
        num_heads,
        head_size,
        cos_sin_cache.shape[1],
        True,
        not is_neox,
        conjugate,
        cos_sin_cache.stride(0),
        source.stride(0),
        source.stride(1),
        output.stride(0),
        output.stride(1),
        num_cores,
    )
    kernel(source, cos_sin_cache, positions, output, 0)


def _rotary_embedding_impl(
    positions: torch.Tensor,  # [seqlen]
    query: torch.Tensor,  # [seqlen, num_heads * head_size] or [seqlen, num_heads, head_size]
    key: torch.Tensor | None,  # [seqlen, num_kv_heads * head_size] or [seqlen, num_kv_heads, head_size]
    query_out: torch.Tensor | None,  # The same shape as `query`
    key_out: torch.Tensor | None,  # The same shape as `key`
    head_size: int,
    cos_sin_cache: torch.Tensor,  # [seqlen_ro, rot_dim]
    is_neox: bool,
    conjugate: bool = False,
) -> None:
    _validate_rotary_embedding_inputs(positions, query, key, query_out, key_out, head_size, cos_sin_cache)
    require_ascend()
    cos, sin = cos_sin_cache.chunk(2, dim=-1)
    assert cos.stride(0) == sin.stride(0)
    num_cores = get_num_vector_cores()
    _apply_rotary_embedding(query, query_out, positions, cos_sin_cache, head_size, is_neox, conjugate, num_cores)
    if key is not None:
        _apply_rotary_embedding(key, key_out, positions, cos_sin_cache, head_size, is_neox, conjugate, num_cores)


@torch.library.custom_op('cann_ops_tilelang::rotary_embedding', mutates_args=('query', 'key', 'query_out', 'key_out'))
def rotary_embedding(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor | None,
    query_out: torch.Tensor | None,
    key_out: torch.Tensor | None,
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    conjugate: bool = False,
) -> None:
    return _rotary_embedding_impl(
        positions, query, key, query_out, key_out, head_size, cos_sin_cache, is_neox, conjugate
    )


@rotary_embedding.register_fake
def _rotary_embedding_fake(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor | None,
    query_out: torch.Tensor | None,
    key_out: torch.Tensor | None,
    head_size: int,
    cos_sin_cache: torch.Tensor,
    is_neox: bool,
    conjugate: bool = False,
) -> None:
    del is_neox, conjugate
    _validate_rotary_embedding_inputs(positions, query, key, query_out, key_out, head_size, cos_sin_cache)
    return None
