"""Exercise the real distributed adjoints without requiring CUDA or Megatron."""

import tempfile
import unittest
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from diyrl.long_context.layout import Gather, chronological, heads, lengths_for, tokens, zigzag


def _peer(rank, init):
    dist.init_process_group("gloo", init_method=init, rank=rank, world_size=2)
    try:
        group = dist.group.WORLD
        from diyrl.long_context.step import validated

        # Both ranks must fail together on different input digests, or on
        # one rank rejecting an invalid payload before collective training.
        for fail in (False, True):

            def build():
                if rank == 1 and fail:
                    raise ValueError("invalid sample")
                return "unused", f"digest-{rank}"

            try:
                validated(build, group)
            except RuntimeError as exc:
                assert "disagree" in str(exc)
            else:
                raise AssertionError("Ranks accepted incompatible updates")
        lengths = (8, 20, 4)
        timeline = torch.arange(32 * 8, dtype=torch.float32).view(32, 8)
        x = zigzag(timeline, lengths, rank).requires_grad_()
        y = heads(x, lengths, group)
        torch.testing.assert_close(y, timeline.chunk(2, dim=1)[rank])
        torch.testing.assert_close(tokens(y, lengths, group), x)
        (y.square().sum() * (rank + 1)).backward()
        torch.testing.assert_close(
            x.grad, torch.cat([p * 2 * (i + 1) for i, p in enumerate(x.chunk(2, 1))], 1)
        )
        for boundary in (2, 6):
            x.grad = None
            full = chronological(Gather.apply(x, group), lengths)
            torch.testing.assert_close(timeline, full)
            # Producer position belongs to the opposite rank from the consumer.
            consumer = int(boundary == 2)
            (full[boundary - 1].sum() * int(rank == consumer)).backward()
            expected = torch.zeros_like(timeline)
            expected[boundary - 1] = 1
            torch.testing.assert_close(x.grad, zigzag(expected, lengths, rank))
    finally:
        dist.destroy_process_group()


class LayoutTests(unittest.TestCase):
    @unittest.skipUnless(dist.is_gloo_available(), "Gloo is required")
    def test_permutation_and_gradient_from_other_rank(self):
        with tempfile.TemporaryDirectory() as root:
            mp.spawn(_peer, args=(f"file://{root}/rendezvous",), nprocs=2)

    def test_rejects_wrong_offsets(self):
        for q, kv in (([0, 3, 8], [0, 3, 8]), ([0, 8], [0, 4, 8]), ([0, 4], [0, 4])):
            params = SimpleNamespace(
                cu_seqlens_q=torch.tensor(q), cu_seqlens_kv=torch.tensor(kv), qkv_format="thd"
            )
            with self.assertRaises(ValueError):
                lengths_for(params, 4, None)
