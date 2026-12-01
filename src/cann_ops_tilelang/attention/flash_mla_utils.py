import torch

from cann_ops_tilelang.attention.flash_mla_utils_kernel import _convert_kv_index_tl_ascend
from cann_ops_tilelang.config import get_num_vector_cores, require_ascend


def _validate_convert_kv_index(
    topk_idxs: torch.Tensor, block_size: int, context_lens: torch.Tensor, block_tables: torch.Tensor
) -> None:
    """Check tensor metadata shared by eager execution and fake tracing."""
    if any(tensor.device.type != 'npu' for tensor in (topk_idxs, context_lens, block_tables)):
        raise ValueError('topk_idxs, context_lens, and block_tables must be NPU tensors.')
    if not (topk_idxs.device == context_lens.device == block_tables.device):
        raise ValueError('topk_idxs, context_lens, and block_tables must be on the same device.')
    if any(tensor.dtype != torch.int32 for tensor in (topk_idxs, context_lens, block_tables)):
        raise TypeError('topk_idxs, context_lens, and block_tables must have dtype torch.int32.')
    assert isinstance(block_size, int)
    if block_size <= 0:
        raise ValueError('block_size must be positive.')
    assert topk_idxs.is_contiguous()
    assert context_lens.is_contiguous()
    assert block_tables.is_contiguous()
    assert topk_idxs.ndim == 3
    assert context_lens.ndim == 2
    assert block_tables.ndim == 2
    b, s, _ = topk_idxs.shape
    assert b == block_tables.shape[0]
    if context_lens.shape != (b, s):
        raise ValueError(f'context_lens must have shape {(b, s)}, got {tuple(context_lens.shape)}.')
    return None


def _convert_kv_index_impl(
    topk_idxs: torch.Tensor, block_size: int, context_lens: torch.Tensor, block_tables: torch.Tensor
) -> None:
    """Convert logical indices to physical KV-cache indices in place."""
    _validate_convert_kv_index(topk_idxs, block_size, context_lens, block_tables)
    require_ascend()
    _, s, k = topk_idxs.shape
    n = block_tables.shape[1]
    kernel = _convert_kv_index_tl_ascend(s, k, n, block_size, get_num_vector_cores())
    kernel(topk_idxs, context_lens, block_tables)


@torch.library.custom_op('cann_ops_tilelang::convert_kv_index', mutates_args=('topk_idxs',))
def convert_kv_index(
    topk_idxs: torch.Tensor, block_size: int, context_lens: torch.Tensor, block_tables: torch.Tensor
) -> None:
    return _convert_kv_index_impl(topk_idxs, block_size, context_lens, block_tables)


@convert_kv_index.register_fake
def _convert_kv_index_fake(topk_idxs, block_size, context_lens, block_tables):
    _validate_convert_kv_index(topk_idxs, block_size, context_lens, block_tables)
    return None
