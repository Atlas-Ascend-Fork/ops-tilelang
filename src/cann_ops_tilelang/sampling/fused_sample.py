from __future__ import annotations

from typing import NamedTuple

import torch

from cann_ops_tilelang.config import (
    get_num_vector_cores,
    require_ascend,
    should_print_kernel_source,
)

from .fused_sample_kernel import (
    _fused_sample_tl_ascend,
    _fused_sample_tl_ascend_inrow,
)

MTP_SEED_OFFSET = 1000000007


class _FusedSampleArguments(NamedTuple):
    logits: torch.Tensor
    temperatures: torch.Tensor
    top_p: torch.Tensor | None = None
    tag: str = 'default'
    ftp: torch.Tensor | None = None
    max_seqlen_q: int | None = None
    sample_positions: torch.Tensor | None = None
    seq_seeds: torch.Tensor | None = None
    last_nextn_token_logprobs: torch.Tensor | None = None
    last_next_n_token_ids: torch.Tensor | None = None


class _FusedSampleLayout(NamedTuple):
    req_cnt: int
    num_blocks: int
    reject_steps: int


def _validate_fused_sample_inputs(args):
    if args.logits.ndim != 2 or args.logits.dtype != torch.float32:
        raise ValueError('logits must be a two-dimensional float32 tensor')
    if args.logits.stride(1) != 1:
        raise ValueError('the last dimension of logits must be contiguous')
    if args.logits.device.type != 'npu':
        raise ValueError('fused_sample only supports Ascend NPU tensors')

    req_cnt = args.ftp.shape[0] if args.ftp is not None else args.logits.shape[0]
    if args.temperatures.shape != (req_cnt,) or args.temperatures.dtype != torch.float32:
        raise ValueError('temperatures must be a float32 tensor with one value per request')
    if args.temperatures.stride(0) <= 0:
        raise ValueError('temperatures must have a positive stride')

    if args.top_p is not None:
        if args.top_p.shape != args.temperatures.shape or args.top_p.dtype != torch.float32:
            raise ValueError('top_p must match temperatures and use float32')
        if args.top_p.stride(0) <= 0:
            raise ValueError('top_p must have a positive stride')
    if args.ftp is not None:
        invalid_ftp = (
            args.ftp.shape != args.temperatures.shape or args.ftp.dtype != torch.int32 or not args.ftp.is_contiguous()
        )
        if invalid_ftp:
            raise ValueError('ftp must be a contiguous int32 tensor with one value per request')
    _validate_fused_sample_sampling(args)
    _validate_fused_sample_draft(args)
    tensors = (
        args.temperatures,
        args.top_p,
        args.ftp,
        args.sample_positions,
        args.seq_seeds,
        args.last_nextn_token_logprobs,
        args.last_next_n_token_ids,
    )
    if any(tensor is not None and tensor.device != args.logits.device for tensor in tensors):
        raise ValueError('all inputs must be on the same NPU device')


def _validate_fused_sample_sampling(args):
    if args.sample_positions is not None:
        if (
            args.sample_positions.shape != args.temperatures.shape
            or args.sample_positions.dtype != torch.int32
            or not args.sample_positions.is_contiguous()
        ):
            raise ValueError('sample_positions must be a contiguous int32 tensor with one value per request')
        if args.seq_seeds is None:
            raise ValueError('seq_seeds must be a contiguous uint64 tensor with one value per request')
        if (
            args.seq_seeds.shape != args.temperatures.shape
            or args.seq_seeds.dtype != torch.uint64
            or not args.seq_seeds.is_contiguous()
        ):
            raise ValueError('seq_seeds must be a contiguous uint64 tensor with one value per request')


def _validate_fused_sample_draft(args):
    if args.last_nextn_token_logprobs is not None:
        if args.last_nextn_token_logprobs.dtype != torch.float32 or args.last_nextn_token_logprobs.stride(-1) != 1:
            raise ValueError('last_nextn_token_logprobs must use float32 with a contiguous last dimension')
        if args.last_next_n_token_ids is None or (
            args.last_next_n_token_ids.dtype != torch.int32 or not args.last_next_n_token_ids.is_contiguous()
        ):
            raise ValueError('last_next_n_token_ids must be a contiguous int32 tensor')


def _validate_fused_sample_batch(args, return_batch_format):
    if return_batch_format:
        if isinstance(args.max_seqlen_q, bool) or not isinstance(args.max_seqlen_q, int) or args.max_seqlen_q <= 0:
            raise ValueError('max_seqlen_q must be a positive integer when ftp is provided')
        req_cnt = args.ftp.shape[0]
        if req_cnt <= 0:
            raise ValueError('ftp must contain at least one request')
        num_blocks = args.max_seqlen_q * req_cnt
        if args.logits.shape[0] > num_blocks:
            raise ValueError('the packed logits rows exceed max_seqlen_q * req_cnt')
    else:
        req_cnt = args.logits.shape[0]
        if req_cnt <= 0:
            raise ValueError('logits must contain at least one row')
        num_blocks = req_cnt

    return req_cnt, num_blocks


def _validate_fused_sample(args):
    _validate_fused_sample_inputs(args)
    return_batch_format = args.ftp is not None
    do_sample = args.sample_positions is not None
    do_reject_sampling = args.last_nextn_token_logprobs is not None
    vocab_size = args.logits.shape[1]
    if vocab_size <= 0:
        raise ValueError('vocab_size must be positive')

    req_cnt, num_blocks = _validate_fused_sample_batch(args, return_batch_format)

    reject_steps = 0
    if do_reject_sampling:
        if not return_batch_format:
            raise ValueError('reject sampling requires ftp')
        if not do_sample:
            raise ValueError('reject sampling requires sample_positions')
        if args.last_next_n_token_ids is None:
            raise ValueError('last_next_n_token_ids is required for reject sampling')
        reject_steps = args.max_seqlen_q - 1
        if args.last_nextn_token_logprobs.shape != (reject_steps, req_cnt, vocab_size):
            raise ValueError('last_nextn_token_logprobs has an invalid shape')
        if args.last_next_n_token_ids.shape != (reject_steps, req_cnt):
            raise ValueError('last_next_n_token_ids has an invalid shape')

    if do_sample and args.seq_seeds is None:
        raise ValueError('seq_seeds is required when sample_positions is provided')

    max_vocab_size = 262144 if do_reject_sampling else 524288
    if vocab_size > max_vocab_size:
        raise ValueError(f'vocab_size exceeds the supported limit {max_vocab_size} for this fused_sample path')

    return _FusedSampleLayout(req_cnt, num_blocks, reject_steps)


def _allocate_fused_sample_outputs(args, layout):
    num_blocks, req_cnt, reject_steps = layout.num_blocks, layout.req_cnt, layout.reject_steps
    vocab_size = args.logits.shape[1]
    do_sample = args.sample_positions is not None
    do_reject_sampling = args.last_nextn_token_logprobs is not None
    logprobs = torch.empty((num_blocks, vocab_size), dtype=args.logits.dtype, device=args.logits.device)
    sample_result = torch.empty((num_blocks,), dtype=torch.int32, device=args.logits.device) if do_sample else None
    accept_result_verify = (
        torch.empty((reject_steps, req_cnt), dtype=torch.bool, device=args.logits.device)
        if do_reject_sampling
        else None
    )
    sample_reject_cur = (
        torch.empty((reject_steps, req_cnt), dtype=torch.int32, device=args.logits.device)
        if do_reject_sampling
        else None
    )

    return logprobs, sample_result, accept_result_verify, sample_reject_cur


def _get_fused_sample_kernel(args, layout, num_cores):
    vocab_size = args.logits.shape[1]
    do_reject = args.last_nextn_token_logprobs is not None
    use_inrow = (
        vocab_size >= 65536
        and args.top_p is not None
        and args.ftp is not None
        and args.sample_positions is not None
        and 0 < args.logits.shape[0] <= num_cores
    )
    if not use_inrow:
        kernel = _fused_sample_tl_ascend(
            vocab_size,
            args.top_p is not None,
            args.ftp is not None,
            args.sample_positions is not None or do_reject,
            do_reject,
            num_cores=min(num_cores, max(layout.num_blocks, 1)),
        )
        return kernel, ()
    groups_per_row = num_cores // args.logits.shape[0]
    kernel = _fused_sample_tl_ascend_inrow(
        vocab_size,
        do_reject,
        groups_per_row,
        num_cores=args.logits.shape[0] * groups_per_row,
    )
    scratch = (
        torch.empty((args.logits.shape[0], groups_per_row, 8), dtype=torch.float32, device=args.logits.device),
        torch.empty((args.logits.shape[0], 2, groups_per_row * 3), dtype=torch.float32, device=args.logits.device),
        torch.empty((args.logits.shape[0], 8), dtype=torch.float32, device=args.logits.device),
        torch.empty((args.logits.shape[0], 8), dtype=torch.int32, device=args.logits.device),
    )
    return kernel, scratch


def _format_fused_sample_outputs(args, layout, outputs):
    logprobs, sample_result, accept_result_verify, sample_reject_cur = outputs
    if args.ftp is not None:
        logprobs = logprobs.view(args.max_seqlen_q, layout.req_cnt, args.logits.shape[1])
        if sample_result is not None:
            sample_result = sample_result.view(args.max_seqlen_q, layout.req_cnt)
    return logprobs, sample_result, accept_result_verify, sample_reject_cur


def _fused_sample_impl(args):
    require_ascend()
    layout = _validate_fused_sample(args)
    outputs = _allocate_fused_sample_outputs(args, layout)
    kernel, scratch = _get_fused_sample_kernel(args, layout, get_num_vector_cores())
    seed_offset = MTP_SEED_OFFSET * (0 if args.tag == 'default' else 1)
    kernel(
        args.logits,
        args.temperatures,
        args.top_p,
        args.ftp,
        args.sample_positions,
        args.seq_seeds,
        outputs[0],
        outputs[1],
        args.last_nextn_token_logprobs,
        args.last_next_n_token_ids,
        outputs[2],
        outputs[3],
        *scratch,
        seed_offset,
    )
    if should_print_kernel_source():
        print(kernel.get_kernel_source())
    return _format_fused_sample_outputs(args, layout, outputs)


@torch.library.custom_op(
    'cann_ops_tilelang::fused_sample',
    mutates_args=(),
    schema="(Tensor logits, Tensor temperatures, Tensor? top_p=None, str tag='default', "
    'Tensor? ftp=None, Scalar? max_seqlen_q=None, Tensor? sample_positions=None, Tensor? seq_seeds=None, '
    'Tensor? last_nextn_token_logprobs=None, Tensor? last_next_n_token_ids=None) '
    '-> (Tensor, Tensor?, Tensor?, Tensor?)',
)
def fused_sample(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_p: torch.Tensor | None = None,
    tag: str = 'default',
    ftp: torch.Tensor | None = None,
    max_seqlen_q: int | None = None,
    sample_positions: torch.Tensor | None = None,
    seq_seeds: torch.Tensor | None = None,
    last_nextn_token_logprobs: torch.Tensor | None = None,
    last_next_n_token_ids: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Apply temperature, optional top-p, log-softmax, and optional sampling."""
    return _fused_sample_impl(
        _FusedSampleArguments(
            logits,
            temperatures,
            top_p,
            tag,
            ftp,
            max_seqlen_q,
            sample_positions,
            seq_seeds,
            last_nextn_token_logprobs,
            last_next_n_token_ids,
        )
    )


@fused_sample.register_fake
def _fused_sample_fake(*values, **kwargs):
    args = _FusedSampleArguments(*values, **kwargs)
    layout = _validate_fused_sample(args)
    return _format_fused_sample_outputs(args, layout, _allocate_fused_sample_outputs(args, layout))
