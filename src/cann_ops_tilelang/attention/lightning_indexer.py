# Copyright (c) 2026 ops-tilelang contributors
# SPDX-License-Identifier: MIT
# See LICENSE in the repository root for the full license text.

"""Public interface for the FP8 lightning indexer on Ascend.

The lightning indexer is the sparse-attention scoring stage of DeepSeek-V3.2.
For every query row ``q`` and every KV position ``n`` it computes

    logits[q, n] = k_scale[n] * sum_h max(dot(q[q, h, :], k[n, :]), 0) * w[q, h]

and masks every position outside the caller-provided visible window
``[cu_seqlen_ks[q], cu_seqlen_ke[q])`` to ``-inf``.

The operator consumes already-quantized FP8 E4M3 Q/K, a per-KV-token
dequantization scale, and per-(query, head) weights.  DeepSeek-V3.2 folds the
query dequantization scale, ``softmax_scale`` and ``n_heads**-0.5`` into
``weights`` before invoking the indexer; see
``tests/attention/lightning_indexer_ref.py`` for the exact reference semantics.
"""

from __future__ import annotations

import logging
from functools import lru_cache

import torch

from cann_ops_tilelang.config import get_num_ai_cores, require_ascend, should_print_kernel_source

from .lightning_indexer_kernel import (
    DEFAULT_BLOCK_N,
    DEFAULT_NUM_STAGES,
    LogitsKernelConfig,
    _check_tiling,
    _manual_l0_fits,
    get_lightning_indexer_clean_kernel,
    get_lightning_indexer_kernel,
)

_INDEX_DTYPE = torch.int32

logger = logging.getLogger(__name__)


def _ceil_div(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _validate_tensor(
    name: str,
    tensor: torch.Tensor,
    dtype: torch.dtype | None,
    ndim: int,
    shape: tuple[int, ...] | None = None,
) -> None:
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f'{name} must be a torch.Tensor, got {type(tensor).__name__}.')
    if dtype is not None and tensor.dtype != dtype:
        raise TypeError(f'{name} dtype must be {dtype}, got {tensor.dtype}.')
    if tensor.dim() != ndim:
        raise ValueError(f'{name} must be {ndim}-D, got shape {tuple(tensor.shape)}.')
    if shape is not None and tuple(tensor.shape) != shape:
        raise ValueError(f'{name} must have shape {shape}, got {tuple(tensor.shape)}.')
    if not tensor.is_contiguous():
        raise ValueError(f'{name} must be contiguous; materialize or reshape it upstream.')


def _validate_inputs_metadata(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor | None,
    cu_seqlen_ke: torch.Tensor | None,
) -> None:
    """Validate tensor metadata without touching the Ascend runtime.

    This check also runs in FakeTensorMode without access to a device.
    """
    for name, tensor in (
        ('q', q),
        ('k', k),
        ('k_scale', k_scale),
        ('weights', weights),
    ):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f'{name} must be a torch.Tensor, got {type(tensor).__name__}.')

    _validate_tensor('q', q, torch.float8_e4m3fn, 3)
    seq_len, num_heads, head_dim = q.shape
    if num_heads == 0 or head_dim == 0:
        raise ValueError(f'q shape {tuple(q.shape)} must have non-zero head and head-dim dimensions.')
    _validate_tensor('k', k, torch.float8_e4m3fn, 2)
    if k.shape[1] != head_dim:
        raise ValueError(f'k last dim must be D={head_dim}, got shape {tuple(k.shape)}.')
    kv_len = k.shape[0]
    _validate_tensor('k_scale', k_scale, torch.float32, 1, (kv_len,))
    _validate_tensor('weights', weights, torch.float32, 2, (seq_len, num_heads))
    if head_dim % 32:
        raise ValueError(f'D must be a multiple of 32, got {head_dim}.')

    if seq_len and kv_len:
        block_q = _choose_block_q(seq_len, num_heads)
        _check_tiling(
            seq_len,
            _ceil_div(kv_len, DEFAULT_BLOCK_N) * DEFAULT_BLOCK_N,
            num_heads,
            head_dim,
            block_q,
            DEFAULT_BLOCK_N,
        )

    if cu_seqlen_ks is not None:
        _validate_tensor('cu_seqlen_ks', cu_seqlen_ks, _INDEX_DTYPE, 1, (seq_len,))
    if cu_seqlen_ke is not None:
        _validate_tensor('cu_seqlen_ke', cu_seqlen_ke, _INDEX_DTYPE, 1, (seq_len,))


def _choose_kv_split(nq: int, skv_pad: int, block_n: int, num_blocks: int) -> int:
    """Use spare cube cores to split the KV scan of low-parallelism decode."""
    max_tiles = skv_pad // block_n
    if nq >= num_blocks:
        return 1
    return max(1, min(max_tiles, num_blocks // max(1, nq)))


def _choose_block_q(seq_len: int, num_heads: int) -> int:
    # Four queries per block amortize the per-block K-tile DMA; at S=128 that
    # still fills all cores (32 query tasks exactly). Small-head shapes halve
    # the score-tile UB footprint, so eight queries fit and cut K traffic
    # again. Larger heads and smaller decode batches stay at two.
    if num_heads <= 32 and seq_len >= 512:
        return 8
    if num_heads <= 64 and seq_len >= 128:
        return 4
    return 2


@lru_cache(maxsize=64)
def _compiled_kernels(config: LogitsKernelConfig):
    logits_kernel = get_lightning_indexer_kernel(config)
    clean_kernel = None
    if config.has_ks or config.has_ke:
        clean_kernel = get_lightning_indexer_clean_kernel(
            config.seq_len, config.kv_len, config.num_blocks, config.has_ks, config.has_ke
        )
    return logits_kernel, clean_kernel


@torch.library.custom_op('cann_ops_tilelang::lightning_indexer', mutates_args=())
def lightning_indexer(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor | None = None,
    cu_seqlen_ke: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute FP8 lightning-indexer logits on Ascend.

    All inputs must be contiguous ND tensors. The caller selects the device
    and supplies ND storage. FRACTAL_NZ inputs are unsupported.

    Args:
        q: ``[S, H, D]`` FP8 E4M3 queries.
        k: ``[SKV, D]`` FP8 E4M3 keys.
        k_scale: ``[SKV]`` float32 dequantization scale per KV token.
        weights: ``[S, H]`` float32 per-head weights. Must already include the
            query scale, ``softmax_scale`` and ``n_heads**-0.5``.
        cu_seqlen_ks: optional ``[S]`` int32 inclusive lower bound of each
            query's visible KV window. Defaults to 0. Values are clamped to
            ``[0, SKV]``.
        cu_seqlen_ke: optional ``[S]`` int32 exclusive upper bound. Defaults to
            ``SKV``. When both window tensors are omitted the kernel takes a
            full-window fast path (static pipeline for even KV splits, no mask
            pass), which is measurably faster than an explicit all-row window.

    Returns:
        ``[S, SKV]`` float32 logits, ``-inf`` outside each query window.

    With a compatible torch_npu, supports inference with
    ``torch.compile(..., backend='npugraph_ex', fullgraph=True, dynamic=False)``.
    The compiled path calls the ``cann_ops_tilelang::lightning_indexer`` custom
    operator, whose fake implementation only derives metadata. Shapes
    specialize at compilation; no autograd formula is registered.
    """
    require_ascend()
    _validate_inputs_metadata(q, k, k_scale, weights, cu_seqlen_ks, cu_seqlen_ke)
    seq_len = q.shape[0]
    kv_len = k.shape[0]
    if seq_len == 0 or kv_len == 0:
        return torch.empty((seq_len, kv_len), dtype=torch.float32, device=q.device)
    return _run_lightning_indexer(q, k, k_scale, weights, cu_seqlen_ks, cu_seqlen_ke)


@lightning_indexer.register_fake
def _lightning_indexer_fake(q, k, k_scale, weights, cu_seqlen_ks=None, cu_seqlen_ke=None):
    _validate_inputs_metadata(q, k, k_scale, weights, cu_seqlen_ks, cu_seqlen_ke)
    return torch.empty((q.shape[0], k.shape[0]), dtype=torch.float32, device=q.device)


def _build_config(
    q: torch.Tensor,
    k: torch.Tensor,
    has_ks: bool,
    has_ke: bool,
    cores: int,
) -> LogitsKernelConfig:
    """Keep the real query length and specialize on KV tile count."""
    seq_len, num_heads, head_dim = q.shape
    block_q = _choose_block_q(seq_len, num_heads)
    block_n = DEFAULT_BLOCK_N
    kv_len_pad = _ceil_div(k.shape[0], block_n) * block_n
    nq = _ceil_div(seq_len, block_q)
    kv_split = _choose_kv_split(nq, kv_len_pad, block_n, cores)
    split_vf = block_q >= 4 and (seq_len < 512 or num_heads <= 32)
    manual_l0 = block_q == 4 and not split_vf and _manual_l0_fits(block_q, block_n, num_heads, head_dim)
    return LogitsKernelConfig(
        seq_len=seq_len,
        kv_len=kv_len_pad,
        num_heads=num_heads,
        head_dim=head_dim,
        block_q=block_q,
        block_n=block_n,
        num_blocks=min(cores, nq * kv_split),
        num_stages=DEFAULT_NUM_STAGES,
        kv_split=kv_split,
        has_ks=has_ks,
        has_ke=has_ke,
        split_vf=split_vf,
        manual_l0=manual_l0,
    )


def _run_lightning_indexer(
    q: torch.Tensor,
    k: torch.Tensor,
    k_scale: torch.Tensor,
    weights: torch.Tensor,
    cu_seqlen_ks: torch.Tensor | None,
    cu_seqlen_ke: torch.Tensor | None,
) -> torch.Tensor:
    """Launch directly on the caller's tensors, allocating only the output."""
    config = _build_config(q, k, cu_seqlen_ks is not None, cu_seqlen_ke is not None, get_num_ai_cores())
    logits_kernel, clean_kernel = _compiled_kernels(config)
    if should_print_kernel_source():
        logger.info(logits_kernel.get_kernel_source())
        if clean_kernel is not None:
            logger.info(clean_kernel.get_kernel_source())

    logits = torch.empty((q.shape[0], k.shape[0]), dtype=torch.float32, device=q.device)
    q_flat = q.view(-1, config.head_dim)
    if clean_kernel is None:
        logits_kernel(q_flat, k, k_scale, weights, logits)
    else:
        # One-sided windows reuse the supplied bound for the unused argument.
        # Only the supplied bound is read by the specialized kernels.
        ks = cu_seqlen_ks if config.has_ks else cu_seqlen_ke
        ke = cu_seqlen_ke if config.has_ke else cu_seqlen_ks
        logits_kernel(q_flat, k, k_scale, weights, ks, ke, logits)
        clean_kernel(logits, ks, ke)
    return logits
