from enum import Enum
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from diyrl.generation.hybrid_rollout import GENERATION, TARGET, _attach_provenance, _rollout_metrics, collect, convert
from diyrl.generation.scheduler import RolloutTarget


RUN = "1" * 32
TARGET_BATCH = RolloutTarget(run=RUN, rollout_id=62)
OLD = f"{RUN}-000061"
NEW = f"{RUN}-000062"


class Status(Enum):
    COMPLETED = "completed"
    TRUNCATED = "truncated"


def sample(**overrides):
    fields = dict(
        tokens=[10, 11, 12, 13, 14, 15], response_length=5, loss_mask=[1, 1, 0, 1, 1],
        rollout_log_probs=[-0.4, -0.2, 0, -0.3, -0.5], remove_sample=False,
        status=Status.COMPLETED, Status=Status,
        metadata={
            TARGET: TARGET_BATCH.model_dump(),
            "full_versions": ["input", OLD, OLD, "input", NEW, NEW],
            "proxy_extra_info": {"turn_ids": ["alf-step0", "alf-step1"], "output_token_count": 4},
        },
    )
    return SimpleNamespace(**(fields | overrides))


def native_turns():
    return [
        {"turn_id": "alf-step0", "backend": "mac", "worker_id": "studio", "version": OLD,
         "output_ids": [11, 12], "output_logprobs": [-0.4, -0.2], "prompt_tokens": 1, "cached_tokens": 0},
        {"turn_id": "alf-step1", "backend": "cuda", "worker_id": "spark-a", "version": NEW,
         "output_ids": [14, 15], "output_logprobs": [-0.3, -0.5], "prompt_tokens": 4, "cached_tokens": 2},
    ]


class HybridTrajectoryTest(unittest.TestCase):
    def test_rollout_actor_defines_its_own_wandb_axis(self):
        run = Mock()
        args = SimpleNamespace(use_wandb=True)
        output = SimpleNamespace(metrics={}, samples=[])
        with (
            patch.dict(sys.modules, {"wandb": SimpleNamespace(run=run)}),
            patch("diyrl.generation.hybrid_rollout.collect_leased", return_value=output),
        ):
            collect(args, 101, None)
            collect(args, 102, None)
        run.define_metric.assert_called_once_with("hybrid/*", step_metric="rollout/step")

    def test_moves_exclude_policy_changes_and_weight_hits_by_prompt_tokens(self):
        episode = sample()
        _attach_provenance([episode], TARGET_BATCH, native_turns())
        turns = episode.metadata["diyrl_generation_turns"]
        turns.extend([{**turns[-1], "worker_id": "spark-b", "turn_id": "second"},
                      {**turns[-1], "worker_id": "spark-b", "turn_id": "third"},
                      {**turns[-1], "worker_id": "spark-b", "turn_id": "fourth",
                       "prompt_tokens": 12, "cached_tokens": 10}])
        metrics = _rollout_metrics([[episode]])
        self.assertEqual(metrics["hybrid/routing/policy_change/calls"], 1)
        self.assertEqual(metrics["hybrid/routing/moved/calls"], 1)
        self.assertEqual(metrics["hybrid/routing/same_worker/fresh_tokens"], 4)
        self.assertEqual(metrics["hybrid/routing/same_worker/hit_rate"], .75)
        self.assertAlmostEqual(metrics["hybrid/routing/same_policy_move_rate"], 1 / 3)
        turns.insert(0, {**turns[0], "turn_id": "prefetch"})
        metrics = _rollout_metrics([[episode]])
        self.assertAlmostEqual(metrics["hybrid/routing/same_policy_move_rate"], 1 / 4)
        self.assertAlmostEqual(metrics["hybrid/routing/target/same_policy_move_rate"], 1 / 3)
        self.assertEqual(metrics["hybrid/routing/target/same_worker/fresh_tokens"], 4)
        self.assertEqual(_rollout_metrics([])["hybrid/routing/moved/calls"], 0)

    def test_exact_handoff_provenance_uses_response_offsets(self):
        episode = sample()
        _attach_provenance([episode], TARGET_BATCH, native_turns())
        expected = {"episode_backend": "mixed", "spans": [[0, 2, "mac", 1], [3, 5, "cuda", 0]]}
        self.assertEqual(episode.metadata[GENERATION], expected)
        with patch("diyrl.generation.hybrid_rollout._convert", return_value={}):
            self.assertEqual(convert(None, [episode])["source_names"], [{GENERATION: expected}])
        episode.metadata["diyrl_environment"] = {"placement": "remote", "acquire_seconds": 0.25, "native_seconds": 0.5}
        sibling = SimpleNamespace(metadata={"diyrl_environment": episode.metadata["diyrl_environment"]})
        metrics = _rollout_metrics([[episode, sibling]])
        self.assertEqual(metrics["hybrid/episodes/mixed"], 1)
        self.assertEqual(metrics["hybrid/worker/studio/episodes"], 1)
        self.assertEqual(metrics["hybrid/worker/spark-a/sampled_tokens"], 2)
        self.assertEqual(metrics["hybrid/worker/spark-a/cached_prompt_tokens"], 2)
        self.assertEqual(metrics["hybrid/worker/spark-a/cache_hit_rate"], 0.5)
        self.assertEqual(metrics["hybrid/environment/remote/episodes"], 1)
        self.assertEqual(metrics["hybrid/environment/remote/native_seconds_mean"], 0.5)

    def test_rejects_mismatching_token_ids_logprobs_and_lag(self):
        for field, replacement, error in [
            ("output_ids", [14, 20], "native ID"),
            ("output_logprobs", [-0.3, -0.2], "native ID"),
            ("version", f"{RUN}-000060", "allowed lag"),
        ]:
            with self.subTest(field=field):
                turns = native_turns()
                turns[-1][field] = replacement
                with self.assertRaisesRegex(ValueError, error):
                    _attach_provenance([sample()], TARGET_BATCH, turns)

    def test_trainer_cap_keeps_only_the_verified_sampled_prefix(self):
        episode = sample(tokens=[10, 11, 12, 13, 14], response_length=4, loss_mask=[1, 1, 0, 1],
                         rollout_log_probs=[-0.4, -0.2, 0, -0.3])
        episode.metadata["truncated"] = True
        episode.metadata["full_versions"].pop()
        _attach_provenance([episode], TARGET_BATCH, native_turns())
        self.assertEqual(episode.metadata[GENERATION]["spans"], [[0, 2, "mac", 1], [3, 4, "cuda", 0]])
