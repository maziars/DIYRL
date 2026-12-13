"""Exercise the optional strict retraction replay after applying SGLang patches 01–05."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import mlx.core as mx
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner
from sglang.srt.managers.schedule_batch import Req


class RetractReplayTests(unittest.TestCase):
    def test_competing_longer_cache_entry_stops_at_original_prompt(self):
        req = SimpleNamespace(retraction_count=1, origin_input_ids=[1]*255, dllm_config=None,
                              return_logprob=True, logprob_start_len=-1, is_dllm=lambda: False)
        with (
            patch.object(envs.SGLANG_USE_MLX, "get", return_value=True),
            patch.object(envs.SGLANG_MLX_HYBRID_PREFILL_STEP, "get", return_value=64),
        ):
            with patch.object(envs.SGLANG_MLX_HYBRID_SINGLE_ROW_DECODE, "get", return_value=True):
                self.assertEqual(Req._compute_max_prefix_len(req, 270), 255)
            with patch.object(envs.SGLANG_MLX_HYBRID_SINGLE_ROW_DECODE, "get", return_value=False):
                self.assertEqual(Req._compute_max_prefix_len(req, 270), 269)

    def test_replay_consumes_emitted_ids_once_without_resampling(self):
        runner = object.__new__(MlxModelRunner)
        runner._canonical_step = 2
        runner._single_row_hybrid_decode = True
        runner.disable_radix_cache = True
        runner._req_pool_idx = {}
        runner._acquire_cache = Mock(return_value=[])
        runner._forward_lazy_token = Mock(return_value=(mx.array([0]), None))
        logits = mx.array([[0., -0.5]])
        runner._decode_with_hybrid_batching = Mock(return_value=logits)
        runner._select_tokens_with_logprobs = Mock(return_value=(mx.array([1]), None))
        req = SimpleNamespace(retraction_count=1, origin_input_ids=[10,20,30])
        ids = req.origin_input_ids + [41,42,43]
        pending = runner._canonical_prefill("rid", ids, ids, [], [], 9, req, True, None, None)
        self.assertEqual(pending.lazy_token.item(), 1)
        self.assertEqual([call.args[0].tolist()[0] for call in runner._forward_lazy_token.call_args_list],
                         [[10,20],[30]])
        self.assertTrue(all(not call.args[2] for call in runner._forward_lazy_token.call_args_list))
        self.assertEqual([call.args[1].item() for call in runner._decode_with_hybrid_batching.call_args_list],
                         [41,42,43])
        runner._select_tokens_with_logprobs.assert_called_once()
        self.assertNotIn("rid", runner._req_pool_idx)


if __name__ == "__main__":
    unittest.main()
