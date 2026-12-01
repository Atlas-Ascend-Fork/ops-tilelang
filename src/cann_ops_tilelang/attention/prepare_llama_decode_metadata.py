"""Public Ascend interface for LLaMA decode metadata."""

from collections import namedtuple

import torch

from cann_ops_tilelang.config import get_num_vector_cores, require_ascend

from .decode_metadata import mutable_metadata_schema, validate_common_decode_metadata
from .prepare_llama_decode_metadata_kernel import _prepare_llama_decode_metadata_tl_ascend

_LLAMA_INPUT_NAMES = (
    'seqlens_q',
    'seqlens_k',
    'cu_seqlens_q',
    'block_tables_in',
    'block_tables_offsets',
    'is_placeholder',
)
_LLAMA_MUTABLE_OUTPUTS = (
    'positions',
    'valid_token_mask',
    'gate_force_random',
    'fix_routing_mask',
    'context_lens',
    'slot_mapping_store',
    'query_indices',
    'block_tables_out',
)
_LLAMA_TENSOR_NAMES = _LLAMA_INPUT_NAMES + _LLAMA_MUTABLE_OUTPUTS
_LlamaTensors = namedtuple('_LlamaTensors', _LLAMA_TENSOR_NAMES)
_LLAMA_SCHEMA = mutable_metadata_schema(
    _LLAMA_TENSOR_NAMES,
    _LLAMA_MUTABLE_OUTPUTS,
    (
        'SymInt max_seqlen_q',
        'SymInt max_num_blocks',
        'SymInt block_size',
        'bool force_load_balance=False',
    ),
)


def _validate_llama_decode_metadata(*tensor_args: torch.Tensor, **options: int | bool) -> None:
    tensors = _LlamaTensors(*tensor_args)
    _, total_q = validate_common_decode_metadata(tensors, options['max_num_blocks'])
    if options['block_size'] <= 0 or options['max_seqlen_q'] <= 0 or options['max_num_blocks'] <= 0:
        raise ValueError('block size and output limits must be positive')
    output_vectors = (
        tensors.valid_token_mask,
        tensors.gate_force_random,
        tensors.fix_routing_mask,
        tensors.context_lens,
        tensors.slot_mapping_store,
        tensors.query_indices,
    )
    for output in output_vectors:
        if output.shape != (total_q,):
            raise ValueError('invalid per-token output shape')
    return None


def _prepare_llama_decode_metadata_impl(*tensor_args: torch.Tensor, **options: int | bool) -> None:
    """Compute paged KV metadata for LLaMA decoding on Ascend."""
    _validate_llama_decode_metadata(*tensor_args, **options)
    require_ascend()
    tensors = _LlamaTensors(*tensor_args)
    n_seq = tensors.seqlens_q.shape[0]
    num_cores = get_num_vector_cores()
    long_block_table_threshold = 512
    balance_sequences = num_cores < n_seq <= 64 or tensors.block_tables_in.numel() >= n_seq * long_block_table_threshold
    average_num_blocks = tensors.block_tables_in.numel() // max(n_seq, 1)
    use_double_buffer = n_seq >= 4 * num_cores or (n_seq > 2 * num_cores and average_num_blocks >= 128)
    kernel = _prepare_llama_decode_metadata_tl_ascend(
        options['max_seqlen_q'],
        options['max_num_blocks'],
        options['block_size'],
        options.get('force_load_balance', False),
        num_cores,
        balance_sequences,
        2 if use_double_buffer else 1,
    )
    kernel(*tensor_args)


@torch.library.custom_op(
    'cann_ops_tilelang::prepare_llama_decode_metadata',
    mutates_args=_LLAMA_MUTABLE_OUTPUTS,
    schema=_LLAMA_SCHEMA,
)
def prepare_llama_decode_metadata(
    seqlens_q: torch.Tensor,
    seqlens_k: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    block_tables_in: torch.Tensor,
    block_tables_offsets: torch.Tensor,
    is_placeholder: torch.Tensor,
    positions: torch.Tensor,
    valid_token_mask: torch.Tensor,
    gate_force_random: torch.Tensor,
    fix_routing_mask: torch.Tensor,
    context_lens: torch.Tensor,
    slot_mapping_store: torch.Tensor,
    query_indices: torch.Tensor,
    block_tables_out: torch.Tensor,
    *,
    max_seqlen_q: int,
    max_num_blocks: int,
    block_size: int,
    force_load_balance: bool = False,
) -> None:
    return _prepare_llama_decode_metadata_impl(
        seqlens_q,
        seqlens_k,
        cu_seqlens_q,
        block_tables_in,
        block_tables_offsets,
        is_placeholder,
        positions,
        valid_token_mask,
        gate_force_random,
        fix_routing_mask,
        context_lens,
        slot_mapping_store,
        query_indices,
        block_tables_out,
        max_seqlen_q=max_seqlen_q,
        max_num_blocks=max_num_blocks,
        block_size=block_size,
        force_load_balance=force_load_balance,
    )


@prepare_llama_decode_metadata.register_fake
def _prepare_llama_decode_metadata_fake(*tensor_args: torch.Tensor, **options: int | bool) -> None:
    _validate_llama_decode_metadata(*tensor_args, **options)
    return None
