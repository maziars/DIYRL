import json
import os
from enum import Enum
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from diyrl.generation.rollout import POLICY, TARGET, collect, convert, convert_leased, generate
from diyrl.generation.config import synchronous_rollouts, uses_spark_disk_workers


RUN = "1" * 32
OLD = f"{RUN}-000001"
NEW = f"{RUN}-000002"


class GenerationRolloutTest(unittest.TestCase):
    def test_rollout_schedule_is_independent_of_legacy_transport_and_model(self):
        for env, expected in (({}, False), ({"DIYRL_GENERATION_MODE": "joint-sync"}, True),
                              ({"DIYRL_GENERATION_MODE": "joint-async"}, False),
                              ({"DIYRL_ROLLOUT_SCHEDULE": "sync"}, True),
                              ({"DIYRL_ROLLOUT_SCHEDULE": "async", "DIYRL_GENERATION_MODE": "joint-sync"}, False)):
            with self.subTest(env=env), patch.dict(os.environ, env, clear=True):
                self.assertIs(synchronous_rollouts(), expected)
        with patch.dict(os.environ, DIYRL_ROLLOUT_SCHEDULE="other"), self.assertRaises(ValueError):
            synchronous_rollouts()

    def test_explicit_adapter_overrides_inherited_disk_worker_map(self):
        endpoints = {"DIYRL_SPARK_DISK_WORKERS": '{"spark":"http://spark.test"}'}
        for adapter, expected in ((None, True), ("slime-ipc", False), ("disk-sidecar", True)):
            env = endpoints if adapter is None else endpoints | {"DIYRL_SPARK_ADAPTER": adapter}
            with self.subTest(adapter=adapter), patch.dict(os.environ, env, clear=True):
                self.assertIs(uses_spark_disk_workers(), expected)
        with patch.dict(os.environ, {"DIYRL_SPARK_ADAPTER": "unknown"}, clear=True), self.assertRaises(ValueError):
            uses_spark_disk_workers()

    def test_static_cp_preserves_exhausted_group_without_training_on_it(self):
        from diyrl.generation.rollout import _convert
        from diyrl.long_context.packing import Budgets

        status = SimpleNamespace(TRUNCATED="truncated")
        samples = [
            SimpleNamespace(
                index=i, group_index=i//2, rollout_id=i, tokens=[0] if i < 2 else [10, 11],
                remove_sample=i < 2, status="failed" if i < 2 else "completed", Status=status,
                response_length=int(i >= 2), loss_mask=[] if i < 2 else [1],
                rollout_log_probs=[] if i < 2 else [-0.1], reward=float(i == 2),
                metadata={"instance_id": str(i//2), "parent_traj_id": str(i)},
                train_metadata=None, teacher_log_probs=None, multimodal_train_inputs=None,
                rollout_routed_experts=None,
            ) for i in range(4)
        ]
        args = SimpleNamespace(diyrl_static_context=True, diyrl_budgets=Budgets(),
                               advantage_estimator="grpo", global_batch_size=4)
        with patch.dict(os.environ, DIYRL_MODEL="qwen3.5-4B"):
            data = _convert(args, samples)
            self.assertEqual(data["rollout_ids"], [0, 1, 2, 3])
            self.assertEqual(data["rewards"], [0, 0, .5, -.5])
            self.assertEqual(data["rollout_mask_sums"], [0, 0, .5, .5])
            self.assertEqual([sum(m) for m in data["loss_masks"]], [0, 0, 1, 1])
            self.assertEqual(data["rollout_log_probs"][0], [0.] * 254)
            self.assertEqual(samples[0].tokens, [0])
            samples[0].remove_sample = False
            with self.assertRaisesRegex(ValueError, "received 1"):
                _convert(args, samples)

    def test_policy_check_uses_only_loss_bearing_tokens(self):
        sample = SimpleNamespace(
            tokens=[10, 11, 12], response_length=2, loss_mask=[0, 1],
            rollout_log_probs=[0.0, -0.25], remove_sample=False,
            metadata={"full_versions": ["", "", "current"]},
        )
        with (
            tempfile.TemporaryDirectory() as output,
            patch("diyrl.generation.rollout.convert_samples_to_train_data") as convert_upstream,
        ):
            (Path(output) / "published-policy.json").write_text(json.dumps({"version": "current"}))
            with patch.dict(os.environ, LOG_DIR=output):
                convert(None, [sample])
                convert_upstream.assert_called_once_with(None, [sample])
                sample.metadata["full_versions"][-1] = "previous"
                with self.assertRaisesRegex(ValueError, "published policy"):
                    convert(None, [sample])
                sample.loss_mask = None
                with self.assertRaisesRegex(ValueError, "published policy"):
                    convert(None, [sample])

    def test_same_group_can_train_on_distinct_trajectory_policies(self):
        target = {"run": RUN, "rollout_id": 2}
        siblings = [
            SimpleNamespace(
                group_index=0, tokens=[10, 11], response_length=1, loss_mask=[1],
                rollout_log_probs=[-0.25], remove_sample=False,
                metadata={"full_versions": ["", version], TARGET: target, POLICY: version},
            )
            for version in (OLD, NEW)
        ]
        with (
            tempfile.TemporaryDirectory() as output,
            patch("diyrl.generation.rollout.convert_samples_to_train_data") as upstream,
            patch.dict(os.environ, LOG_DIR=output),
        ):
            (Path(output) / "published-policy.json").write_text(json.dumps({"version": NEW}))
            convert_leased(None, siblings)
            upstream.assert_called_once_with(None, siblings)
            siblings[0].metadata["full_versions"][-1] = NEW
            with self.assertRaisesRegex(ValueError, "published policy"):
                convert_leased(None, siblings)
            siblings[0].metadata["full_versions"][-1] = OLD
            siblings[0].metadata[TARGET] = {**target, "rollout_id": 3}
            with self.assertRaisesRegex(ValueError, "allowed lag"):
                convert_leased(None, siblings)

    def test_collector_adapts_sample_metadata_without_regrouping(self):
        groups = [[SimpleNamespace(metadata={})], [SimpleNamespace(metadata={})]]
        source = SimpleNamespace(get_samples=lambda count: groups)
        marker = object()

        def upstream(args, rollout_id, data_buffer, evaluation):
            self.assertEqual(rollout_id, 2)
            self.assertIs(data_buffer.get_samples(2), groups)
            self.assertTrue(all(group[0].metadata[TARGET] == {"run": RUN, "rollout_id": 2} for group in groups))
            return marker

        with (
            tempfile.TemporaryDirectory() as output,
            patch("dressage.rollout.sync_rollout.generate_rollout_sync", side_effect=upstream),
            patch.dict(os.environ, LOG_DIR=output),
        ):
            (Path(output) / "published-policy.json").write_text(json.dumps({"version": OLD}))
            self.assertIs(collect(None, 2, source), marker)

    def test_sync_collector_requires_exact_published_policy_and_tags_samples_with_zero_lag(self):
        group = [SimpleNamespace(metadata={})]
        source = SimpleNamespace(get_samples=lambda count: [group])
        def read(args, rollout_id, data_buffer, evaluation):
            return data_buffer.get_samples(1)
        with (
            patch.dict(os.environ, {"DIYRL_ROLLOUT_SCHEDULE": "sync"}, clear=True),
            patch("diyrl.generation.rollout._published_version", side_effect=[OLD, NEW]),
            patch("dressage.rollout.sync_rollout.generate_rollout_sync", side_effect=read),
        ):
            with self.assertRaisesRegex(ValueError, "exact rollout"):
                collect(None, 2, source)
            self.assertEqual(collect(None, 2, source), [group])
        self.assertEqual(group[0].metadata[TARGET], {"run": RUN, "rollout_id": 2, "max_lag": 0})


class LeasedEpisodeTest(unittest.IsolatedAsyncioTestCase):
    async def test_retry_and_release_after_episode_error(self):
        class Status(Enum):
            PENDING = "pending"
            ABORTED = "aborted"

        template = SimpleNamespace(
            metadata={TARGET: {"run": RUN, "rollout_id": 2}},
            session_id="original", status=Status.PENDING, Status=Status, remove_sample=False,
        )
        requests = []

        def respond(request):
            requests.append(request)
            if len(requests) in (1, 3):
                raise httpx.ReadTimeout("lost acknowledgement", request=request)
            if request.method == "PUT":
                return httpx.Response(200, json={"version": OLD})
            return httpx.Response(204)

        with tempfile.TemporaryDirectory() as output:
            token = Path(output) / "token"
            token.write_text("test-token")
            env = {
                "DIYRL_GENERATION_TOKEN_FILE": str(token), "DIYRL_GENERATION_WORKER": "http://worker",
                "DIYRL_GENERATION_ACTIVATION_TIMEOUT": "2", "DIYRL_ENVIRONMENT_ROOT": output,
            }
            http = httpx.AsyncClient(transport=httpx.MockTransport(respond))
            with (
                patch.dict(os.environ, env),
                patch("diyrl.generation.rollout.httpx.AsyncClient", return_value=http),
                patch("diyrl.environments.alfworld.generate", side_effect=RuntimeError("test failure")),
                self.assertLogs("diyrl.generation.rollout", level="ERROR"),
            ):
                result = await generate(None, template, {})
        self.assertEqual([request.method for request in requests], ["PUT", "PUT", "DELETE", "DELETE"])
        self.assertEqual(len({request.url for request in requests}), 1)
        self.assertEqual(result.status, Status.ABORTED)
        self.assertTrue(result.remove_sample)
        self.assertEqual(result.metadata["last_failed_session_id"], requests[0].url.path.rsplit("/", 1)[-1])
        self.assertEqual(template.status, Status.PENDING)
        self.assertEqual(template.session_id, "original")
