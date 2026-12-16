"""Permute Megatron's two zigzag token shards to two chronological head shards."""

from itertools import pairwise

import torch
import torch.distributed as dist


def lengths_for(params, local_tokens, group):
    if params is None or params.qkv_format != "thd" or getattr(params, "cp_group", None) not in (None, group):
        raise ValueError("Expected packed THD attention in the fixed context group")
    lengths = getattr(params, "_diyrl_lengths", None)
    if lengths is None:
        offsets = params.cu_seqlens_q.tolist()
        lengths = tuple(b - a for a, b in pairwise(offsets))
        if (
            not lengths
            or offsets[0] != 0
            or any(n <= 0 or n % 4 for n in lengths)
            or not torch.equal(params.cu_seqlens_q, params.cu_seqlens_kv)
        ):
            raise ValueError("Expected matching Q/KV boundaries with four equal quarters per row")
        params._diyrl_lengths = lengths
    if sum(lengths) != 2 * local_tokens:
        raise ValueError("Packed boundaries do not match CP=2 input length")
    return lengths


def chronological(ranks, lengths):
    """Reassemble [0,3] and [1,2] *inside each row*, never across rows."""
    result = []
    for row in ranks.split([n // 2 for n in lengths], dim=1):
        a, d = row[0].chunk(2)
        b, c = row[1].chunk(2)
        result.extend((a, b, c, d))
    return torch.cat(result)


def zigzag(timeline, lengths, rank):
    return torch.cat([row.chunk(4)[i] for row in timeline.split(lengths) for i in (rank, 3 - rank)])


def _exchange(x, group):
    out = torch.empty_like(x)
    dist.all_to_all_single(out, x, group=group)
    return out


def _heads(x, lengths, group):
    n, width = x.shape
    if width % 2 or 2 * n != sum(lengths):
        raise ValueError("Expected an even channel count and one local half of each trajectory")
    send = x.view(n, 2, width // 2).transpose(0, 1).contiguous()
    return chronological(_exchange(send, group), lengths)


def _tokens(x, lengths, group):
    n, width = x.shape
    if n != sum(lengths):
        raise ValueError("Expected a complete timeline per head")
    parts = [[], []]
    for row in x.split(lengths):
        a, b, c, d = row.chunk(4)
        parts[0].extend((a, d))
        parts[1].extend((b, c))
    got = _exchange(torch.cat(parts[0] + parts[1]), group).view(2, n // 2, width)
    return got.transpose(0, 1).reshape(n // 2, 2 * width)


class _Permutation(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, to_heads, lengths, group):
        ctx.to_heads, ctx.lengths, ctx.group = to_heads, lengths, group
        return (_heads if to_heads else _tokens)(x, lengths, group)

    @staticmethod
    def backward(ctx, gradient):
        inverse = _tokens if ctx.to_heads else _heads
        return inverse(gradient, ctx.lengths, ctx.group), None, None, None


def heads(x, lengths, group):
    return _Permutation.apply(x, True, lengths, group)


def tokens(x, lengths, group):
    return _Permutation.apply(x, False, lengths, group)


class Gather(torch.autograd.Function):
    """Correctness control. Each peer's outputs contribute to both input gradients."""

    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        gathered = x.new_empty((2 * x.size(0), *x.shape[1:]))
        dist.all_gather_into_tensor(gathered, x.contiguous(), group=group)
        return gathered.view(2, *x.shape)

    @staticmethod
    def backward(ctx, gradient):
        result = gradient.new_empty(gradient.shape[1:])
        dist.reduce_scatter_tensor(result, gradient.flatten(0, 1).contiguous(), group=ctx.group)
        return result, None
