import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch

from diyrl.generation.hybrid_metrics import LogprobGaps, install, record_gaps, summarize


class HybridMetricsTest(unittest.TestCase):
    def test_logprob_gaps_group_masked_tokens_by_episode_and_engine(self):
        trace = LogprobGaps()
        trace.observe({
            "rollout_ids": [10, 12],
            "source_names": [{"diyrl_generation": {
                "episode_backend": "mixed", "spans": [[0, 1, "mac", 1], [2, 3, "cuda", 0]],
            }}, None],
            "loss_masks": [torch.tensor([1, 0, 1]), torch.tensor([0])],
            "rollout_log_probs": [torch.tensor([-2.0, 0.0, -4.0]), torch.tensor([0.0])],
        }, [torch.tensor([-1.0, -50.0, -2.0]), torch.tensor([-50.0])])

        metrics, episodes = summarize([trace.arrays()])
        self.assertEqual(metrics["overall"]["tokens"], 2)
        self.assertEqual(metrics["overall"]["mean_abs"], 1.5)
        self.assertEqual(metrics["episode/mixed"]["max_abs"], 2.0)
        self.assertEqual(metrics["episode/mac"]["tokens"], 0)
        self.assertEqual(metrics["token/mac/lag_1"]["p95_abs"], 1.0)
        self.assertEqual(metrics["token/cuda/lag_0"]["mean_abs"], 2.0)
        self.assertEqual(metrics["token/lag_1"]["fraction"], 0.5)
        self.assertEqual(metrics["token/cuda/lag_1"], {"tokens": 0})
        self.assertFalse(any(key.startswith("contrast/") for key in metrics))
        self.assertEqual(len(episodes), 1)
        self.assertEqual(episodes[0]["trajectory_id"], 10)
        self.assertEqual(episodes[0]["backend"], "mixed")
        self.assertEqual(episodes[0]["mac_tokens"], 1)
        self.assertEqual(episodes[0]["dgx_tokens"], 1)

    def test_combines_segments_before_computing_percentiles(self):
        rank_a, rank_b = LogprobGaps(), LogprobGaps()
        rank_a.observe({
            "rollout_ids": [10, 13, 18],
            "source_names": [{"diyrl_generation": {"episode_backend": backend, "spans": [[0, 1, "mac", 1]]}}
                             for backend in ("mixed", "mac", "mac")],
            "loss_masks": [torch.tensor([1]), torch.tensor([1]), torch.tensor([0])],
            "rollout_log_probs": [torch.tensor([-10.0])] * 3,
        }, [torch.tensor([-9.0]), torch.tensor([-7.0]), torch.tensor([-1.0])])
        rank_b.observe({
            "rollout_ids": [10],
            "source_names": [{"diyrl_generation": {"episode_backend": "mixed", "spans": [[0, 2, "cuda", 0]]}}],
            "loss_masks": [torch.tensor([1, 1])],
            "rollout_log_probs": [torch.tensor([-10.0, -10.0])],
        }, [torch.tensor([-8.0, -1.0])])

        metrics, episodes = summarize([rank_a.arrays(), rank_b.arrays()])
        mixed, mac, masked = episodes
        self.assertEqual(metrics["overall"]["tokens"], 4)
        self.assertEqual(mixed["tokens"], 3)
        self.assertEqual(mixed["mean_abs"], 4.0)
        self.assertAlmostEqual(mixed["p95_abs"], 8.3, places=6)
        self.assertEqual(mixed["lag_0_tokens"], 2)
        self.assertEqual(mac["mean_abs"], 3.0)
        self.assertEqual(masked["tokens"], 0)
        self.assertIsNone(masked.get("p95_abs"))

    def test_contrasts_hold_backend_or_policy_lag_fixed(self):
        ranks = [
            ({1: "mac", 2: "cuda"}, {
                (1, "mac", 0): np.array([1.0, 3.0]), (1, "mac", 1): np.array([0.0]),
                (2, "cuda", 0): np.array([6.0]), (2, "cuda", 1): np.array([5.0, 9.0, 13.0]),
            }),
            ({3: "mac"}, {(3, "mac", 1): np.array([0.0, 0.0])}),
        ]
        metrics, _ = summarize(ranks)

        self.assertAlmostEqual(metrics["token/lag_0"]["mean_abs"], 10 / 3)
        self.assertEqual(metrics["token/lag_1"]["mean_abs"], 4.5)
        self.assertEqual(metrics["token/mac/lag_1"]["tokens"], 3)
        self.assertEqual(metrics["contrast/dgx_minus_mac/lag_0"]["mean_abs_delta"], 4.0)
        self.assertEqual(metrics["contrast/dgx_minus_mac/lag_1"]["mean_abs_delta"], 9.0)
        self.assertEqual(metrics["contrast/lag_1_minus_lag_0/mac"]["mean_abs_delta"], -2.0)
        self.assertEqual(metrics["contrast/lag_1_minus_lag_0/dgx"]["mean_abs_delta"], 3.0)

    def test_loss_batch_fetches_the_native_trajectory_id_with_provenance(self):
        received = Mock()

        def get_batch(iterator, keys):
            received(iterator, keys)

        native = SimpleNamespace(
            model=SimpleNamespace(get_batch=get_batch), loss=SimpleNamespace(get_log_probs_and_entropy=Mock()),
        )
        with patch.dict(sys.modules, {"slime.backends.megatron_utils": native}):
            install()
            with record_gaps():
                native.model.get_batch(None, ["tokens", "advantages", "source_names"])
        received.assert_called_once_with(None, ["tokens", "advantages", "source_names", "rollout_ids"])
