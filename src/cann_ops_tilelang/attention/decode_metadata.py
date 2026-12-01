# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT

"""Shared schema and metadata checks for decode preparation custom ops."""


def mutable_metadata_schema(
    tensor_names: tuple[str, ...],
    mutable_names: tuple[str, ...],
    scalar_fields: tuple[str, ...],
) -> str:
    """Build the same schema as PyTorch inference for positional Tensor arguments."""
    tensor_fields = []
    for index, name in enumerate(tensor_names):
        alias = f'(a{index}!)' if name in mutable_names else ''
        tensor_fields.append(f'Tensor{alias} {name}')
    return f'({", ".join((*tensor_fields, "*", *scalar_fields))}) -> ()'


def validate_common_decode_metadata(tensors, max_num_blocks: int) -> tuple[int, int]:
    """Check shape contracts shared by LLaMA and V33 fake implementations."""
    n_seq = tensors.seqlens_q.shape[0]
    total_q = tensors.positions.shape[0]
    if tensors.seqlens_q.ndim != 1 or tensors.seqlens_k.ndim != 1 or tensors.cu_seqlens_q.ndim != 1:
        raise ValueError('sequence lengths must be one-dimensional')
    if tensors.seqlens_k.shape != (n_seq,) or tensors.cu_seqlens_q.shape != (n_seq,):
        raise ValueError('sequence lengths must have matching shapes')
    if tensors.block_tables_in.ndim != 1 or tensors.block_tables_offsets.shape != (n_seq + 1,):
        raise ValueError('invalid block table metadata shape')
    if tensors.is_placeholder.shape != (n_seq,):
        raise ValueError('invalid placeholder shape')
    if tensors.block_tables_out.shape != (total_q, max_num_blocks):
        raise ValueError('invalid output block table shape')
    return n_seq, total_q
