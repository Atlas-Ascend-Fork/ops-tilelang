# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Attention and KV-cache operators for Ascend."""

__all__ = [
    'block_sparse_mqa_fp8',
    'clean_and_maintain_logits',
    'convert_kv_index',
    'fp8_block_mean_pooling',
    'get_fused_dflash_get_input',
    'kv_index_cat',
    'lightning_indexer',
    'load_index_kv_cache',
    'load_kv_cache',
    'load_kv_cache_llama',
    'load_state_to_cache',
    'mla_prefill',
    'paged_kv_gather',
    'paged_kv_gather_kv',
    'paged_kv_gather_kv_out',
    'paged_kv_gather_out',
    'pool_mqa_fp8',
    'prepare_for_mirror_cp',
    'prepare_llama_decode_metadata',
    'prepare_v33_decode_metadata',
    'rotary_embedding',
    'select_state_slice',
    'sparse_mla_fwd',
    'store_index_kv_cache',
    'store_kv_cache',
    'store_kv_cache_llama',
]

from .cache import (
    load_index_kv_cache,
    load_kv_cache,
    load_kv_cache_llama,
    store_index_kv_cache,
    store_kv_cache,
    store_kv_cache_llama,
)
from .flash_mla_utils import convert_kv_index
from .get_kv_index import get_fused_dflash_get_input
from .hisa import block_sparse_mqa_fp8, clean_and_maintain_logits, fp8_block_mean_pooling, pool_mqa_fp8
from .kv_index_cat import kv_index_cat
from .lightning_indexer import lightning_indexer
from .mla_prefill import mla_prefill
from .paged_kv_gather import paged_kv_gather, paged_kv_gather_kv, paged_kv_gather_kv_out, paged_kv_gather_out
from .prepare_cp_mirror import prepare_for_mirror_cp
from .prepare_llama_decode_metadata import prepare_llama_decode_metadata
from .prepare_v33_decode_metadata import prepare_v33_decode_metadata
from .rope import rotary_embedding
from .sparse_mla_fwd import sparse_mla_fwd
from .state_cache import load_state_to_cache, select_state_slice
