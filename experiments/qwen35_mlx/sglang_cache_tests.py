"""Run with the patched Apple Silicon SGLang interpreter: python sglang_cache_tests.py."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mlx.core as mx
import torch
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.mlx.kv_cache.auxiliary_state import (
    MlxAuxiliaryStateComponent, MlxAuxiliaryStatePool,
)
from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner
from sglang.srt.hardware_backend.mlx.tp_worker import MlxTpModelWorker
from sglang.srt.mem_cache.base_prefix_cache import InsertParams


class CacheProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.prompt_only = patch.object(envs.SGLANG_MLX_HYBRID_PROMPT_ONLY, "get", return_value=True)
        self.prompt_only.start()
        self.addCleanup(self.prompt_only.stop)
        self.component = object.__new__(MlxAuxiliaryStateComponent)
        self.component.mamba_checkpoint_grid = 64
        self.kv = SimpleNamespace(
            mamba_ping_pong_track_buffer=torch.tensor([9]), mamba_last_track_seqlen=64,
            holds_mamba=True, mamba_pool_idx=torch.tensor(10),
        )
        self.req = SimpleNamespace(kv=self.kv, origin_input_ids=list(range(65)))

    def test_finished_prefill_retains_exact_boundary(self):
        params = InsertParams()
        result = self.component.prepare_for_caching_req(self.req, params, 79, True)
        self.assertEqual(result, 64)
        self.assertEqual(params.mamba_value.tolist(), [9])

    def test_missing_or_incompatible_snapshot_declines_both_state_families(self):
        for tracked, length in ((None, 80), (67, 80), (128, 160), (64, 60)):
            with self.subTest(tracked=tracked, length=length):
                self.kv.mamba_last_track_seqlen = tracked
                params = InsertParams()
                self.assertEqual(self.component.prepare_for_caching_req(self.req, params, length, True), 0)
                self.assertIsNone(params.mamba_value)

    def test_release_preserves_tracked_snapshot(self):
        worker = object.__new__(MlxTpModelWorker)
        worker._mlx_runner = Mock()
        self.req.rid = "private"
        self.req.owned_kv_len = lambda: 77
        worker.prepare_for_kv_cache_release(self.req)
        worker._mlx_runner.store_auxiliary_state_for_request.assert_not_called()
        worker._mlx_runner.release_request_row.assert_called_once_with("private", 77)
        self.assertEqual(self.kv.mamba_last_track_seqlen, 64)

    def test_snapshot_preserves_dtype_metadata_and_isolates_branches(self):
        pool = MlxAuxiliaryStatePool(4, "cpu")
        slot = pool.alloc(1)
        recurrent = mx.array([1.0001], dtype=mx.float32)
        conv = mx.array([0.75], dtype=mx.bfloat16)
        source = SimpleNamespace(state=[conv, recurrent], offset=64)
        pool.store_cache(slot[0], [source], [0])
        other = pool.fork_from(slot)
        dest = SimpleNamespace(state=[], offset=0)
        self.assertTrue(pool.restore_cache(other[0], [dest], [0]))
        dest.state[1][0] = 3.0
        dest.offset = 65
        pool.free(other)
        self.assertTrue(pool.restore_cache(slot[0], [dest], [0]))
        self.assertEqual([a.dtype for a in dest.state], [mx.bfloat16, mx.float32])
        self.assertEqual(dest.state[1].item(), recurrent.item())
        self.assertEqual(dest.offset, 64)
        sentinel = SimpleNamespace(state=[mx.array([-4.0])], offset=1)
        self.assertFalse(pool.restore_cache(slot[0], [sentinel, sentinel], [0, 1]))
        self.assertEqual(sentinel.state[0].item(), -4.0)
        self.assertEqual(sentinel.offset, 1)
        pool.clear()
        self.assertFalse(pool.restore_cache(slot[0], [dest], [0]))
        self.assertEqual(pool.available_size(), 4)

    def test_direct_private_prefill_without_scheduler_request(self):
        runner = object.__new__(MlxModelRunner)
        runner._canonical_step = 64
        runner.disable_radix_cache = True
        runner._acquire_cache = Mock(return_value=[])
        runner._forward_lazy_token = Mock(return_value=(mx.array([12]), None))
        pending = runner._canonical_prefill("id", [1, 2], [1, 2], [], [], 0, None, True, None, None)
        self.assertEqual(pending.lazy_token.item(), 12)

    def test_reference_rejects_false_hits_and_partial_scheduler_cuts(self):
        runner = object.__new__(MlxModelRunner)
        runner._canonical_step = 64
        runner._acquire_cache = Mock(return_value=[])
        runner._restore_auxiliary_state = Mock(return_value=False)
        for slots, new_tokens, final in (([1], [2], True), ([], [2], False), ([1]*64, [2], True)):
            with self.subTest(prefix=len(slots), final=final), self.assertRaises(RuntimeError):
                runner._canonical_prefill("id", new_tokens, [], slots, [], 0, self.req, final, None, None)


if __name__ == "__main__":
    unittest.main()
