from contextlib import redirect_stderr
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import httpx

from diyrl.generation.config import synchronous_rollouts, uses_spark_disk_workers
from diyrl.generation.publish import verified_mac_status
from diyrl.profiles import PROFILES, QWEN3, QWEN35, QWEN35_4B
from diyrl.train import arguments, configure_worker_capacity, main, proxy_command, trainer_command, worker_environment


class ModelTopologyTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        data = root / "train.jsonl"
        data.write_text('{"prompt":"test"}\n')
        self.base = ["diyrl.train", "--hf-checkpoint", str(root), "--megatron-checkpoint", str(root),
                     "--output", str(root / "new"), "--prompt-data", str(data), "--environment-root", str(root),
                     "--generation-worker", "http://studio", "--generation-token-file", str(data),
                     "--node-ip", "192.0.2.1", "--trainer-nodes", "2", "--spark-generation-slots", "4"]
        self.workers = {"spark-a": "http://a", "spark-b": "http://b"}

    def parse(self, model, *extra):
        with patch.object(sys, "argv", [*self.base, "--model", model, *extra]):
            return arguments()

    def test_advertised_slots_reach_slimes_trajectory_semaphore(self):
        status = {"context_length": 262144, "weight_reload": "in_place", "slots": 3,
                  "trajectory_activation_timeout": 30, "trajectory_timeout": 120, "generation_timeout": 30}
        for mode, spark_slots, env_slots, expected in (
            ("sync", 0, None, 3), ("sync", 0, 2, 2), ("async", 0, 2, 2),
            ("sync", 4, None, 11), ("async", 4, 5, 5),
        ):
            args = self.parse(QWEN3, "--rollout-mode", mode, "--spark-generation-slots", str(spark_slots))
            transport = httpx.MockTransport(lambda _: httpx.Response(200, json=status))
            with (self.subTest(mode=mode, spark_slots=spark_slots, env_slots=env_slots),
                  patch("diyrl.train.check_environment_worker", return_value=env_slots),
                  patch("diyrl.generation.publish.worker_client", return_value=httpx.Client(
                      base_url="http://studio", transport=transport))):
                configure_worker_capacity(args)
                command = trainer_command(args)
                self.assertEqual(command[command.index("--sglang-server-concurrency") + 1], str(expected))

        argv = self.base[:self.base.index("--generation-worker")] + ["--node-ip", "192.0.2.1"]
        with patch.object(sys, "argv", argv), patch("diyrl.train.check_environment_worker", return_value=1):
            args = arguments()
            configure_worker_capacity(args)
            command = trainer_command(args)
            self.assertEqual(command[command.index("--sglang-server-concurrency") + 1], "1")

    def test_local_generation_on_one_or_two_sparks_independent_of_environment_placement(self):
        end = self.base.index("--generation-worker")
        data = self.base[self.base.index("--prompt-data") + 1]
        for nodes in (1, 2):
            for model in (QWEN3, QWEN35_4B):
                for remote_env in (False, True):
                    with self.subTest(nodes=nodes, model=model, remote_env=remote_env):
                        argv = [*self.base[:end], "--model", model, "--node-ip", "192.0.2.1",
                                "--trainer-nodes", str(nodes)]
                        if nodes == 1:
                            argv.extend(["--spark-generation-slots", "4"])
                        if model == QWEN35_4B:
                            origins = dict(list(self.workers.items())[:nodes])
                            argv.extend(["--spark-disk-workers", json.dumps(origins), "--generation-token-file", data])
                        if remote_env:
                            argv.extend(["--environment-worker", "http://env", "--environment-token-file", data])
                        with patch.object(sys, "argv", argv):
                            args = arguments()
                        self.assertIsNone(args.generation_worker)
                        self.assertFalse(args.async_rollout)
                        self.assertEqual(args.spark_generation_slots, 4)
                        command = trainer_command(args)
                        self.assertIn("diyrl.generation.trainer", command)
                        self.assertIn("diyrl.generation.hybrid_rollout.collect", command)
                        self.assertIn("--use-rollout-logprobs", command)
                        self.assertEqual(command[command.index("--rollout-num-gpus") + 1],
                                         "0" if model == QWEN35_4B else str(nodes))
                        args.mac_generation_slots, args.trajectory_slots = 0, nodes * 4
                        args.generation_request_timeout = args.generation_activation_timeout = args.trajectory_timeout = 1200
                        env = worker_environment(args)
                        self.assertEqual(env["DIYRL_GENERATION_WORKER"], "")
                        self.assertEqual(env["DIYRL_ROLLOUT_SCHEDULE"], "sync")
                        self.assertEqual(env["DIYRL_ENVIRONMENT_WORKER"], "http://env" if remote_env else "")
                        self.assertNotIn("--worker", proxy_command(args))

    def test_ipc_uses_a_temporary_head_only_token(self):
        argv = [*self.base[:self.base.index("--generation-worker")], "--node-ip", "192.0.2.1",
                "--model", QWEN3, "--trainer-nodes", "2"]
        token_paths = []
        def inspect(args):
            token_paths.append(args.generation_token_file)
            self.assertEqual(args.generation_token_file.stat().st_mode & 0o777, 0o600)
            self.assertGreater(len(args.generation_token_file.read_text()), 32)
            return 0
        with patch.object(sys, "argv", argv), patch("diyrl.train.run", side_effect=inspect):
            self.assertEqual(main(), 0)
        self.assertFalse(token_paths[0].exists())

    def test_one_spark_smoke_keeps_native_slime_and_async_requires_a_live_generator(self):
        argv = [*self.base[:self.base.index("--generation-worker")], "--node-ip", "192.0.2.1", "--model", QWEN35]
        with patch.object(sys, "argv", argv):
            args = arguments()
        self.assertEqual(args.spark_generation_slots, 0)
        self.assertIn("diyrl.gb10.proxy", proxy_command(args))
        self.assertNotIn("diyrl.generation.trainer", trainer_command(args))
        with patch.object(sys, "argv", [*argv, "--rollout-mode", "async"]), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            arguments()

    def test_normal_launcher_matrix_with_the_same_cluster_inventory(self):
        inventory = {"DIYRL_CLUSTER_SPARK_DISK_WORKERS": json.dumps(self.workers)}
        for model, adapter in ((QWEN3, "slime-ipc"), (QWEN35_4B, "disk-sidecar")):
            for mode in ("sync", "async"):
                with self.subTest(model=model, mode=mode), patch.dict(os.environ, inventory):
                    args = self.parse(model, "--rollout-mode", mode)
                    command = trainer_command(args)
                    self.assertEqual(args.spark_adapter, adapter)
                    self.assertEqual(args.async_rollout, mode == "async")
                    args.mac_worker_id = "studio.local"
                    args.mac_generation_slots, args.trajectory_slots = 16, 24
                    args.generation_request_timeout = args.generation_activation_timeout = args.trajectory_timeout = 1200
                    env = worker_environment(args)
                    self.assertEqual(env["DIYRL_ROLLOUT_SCHEDULE"], mode)
                    self.assertEqual(env["DIYRL_SPARK_ADAPTER"], adapter)
                    self.assertEqual(env["DIYRL_CHECKPOINT_CADENCE"], "completed-iteration")
                    self.assertEqual(args.spark_disk_workers, self.workers if adapter == "disk-sidecar" else None)
                    self.assertEqual(command[command.index("--rollout-num-gpus") + 1], "0" if args.spark_disk_workers else "2")
                    self.assertEqual(command[command.index("--data-source-path") + 1],
                                     "diyrl.environments.dataset.CheckpointedALFWorldDataSource")
                    self.assertEqual(command[command.index("--rollout-function-path") + 1],
                                     "diyrl.generation.hybrid_rollout.collect")
                    self.assertIn("--use-rollout-logprobs", command)
                    with patch.dict(os.environ, {**inventory, "DIYRL_GENERATION_MODE": "joint-sync",
                                                  "DIYRL_SPARK_DISK_WORKERS": "{}", **env}, clear=True):
                        self.assertEqual(synchronous_rollouts(), mode == "sync")
                        self.assertEqual(uses_spark_disk_workers(), adapter == "disk-sidecar")

    def test_unqualified_adapter_fails_and_old_async_flag_still_works(self):
        self.assertTrue(self.parse(QWEN3, "--async-rollout").async_rollout)
        with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit):
            self.parse(QWEN35_4B, "--spark-adapter", "slime-ipc")
        self.assertIn("disk-sidecar", error.getvalue())

    def test_mac_only_ignores_inherited_spark_ownership(self):
        args = self.parse(QWEN35_4B, "--spark-generation-slots", "0")
        args.mac_generation_slots = args.trajectory_slots = 16
        args.generation_request_timeout = args.trajectory_timeout = args.generation_activation_timeout = 1200
        effective = worker_environment(args)
        inherited = {"DIYRL_SPARK_ADAPTER": "disk-sidecar", "DIYRL_SPARK_GENERATION_SLOTS": "16",
                     "DIYRL_SPARK_DISK_WORKERS": json.dumps(self.workers)}
        with patch.dict(os.environ, {**inherited, **effective}, clear=True):
            self.assertFalse(uses_spark_disk_workers())
            self.assertEqual(os.environ["DIYRL_SPARK_GENERATION_SLOTS"], "0")

    def test_studio_only_uses_the_same_model_check_as_joint_generation(self):
        receipt = {"version": "v", "manifest_sha256": "abc", "child_pid": 12, "scheduler_pid": 13}
        status = {**receipt, "worker_id": "studio.local", "weight_reload": "in_place", "qwen35_prefill_block": 512,
                  "decode_width": 16}
        with httpx.Client(base_url="http://studio", transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json=status))) as client:
            for model in (QWEN3, QWEN35_4B):
                verified_mac_status(client, receipt, PROFILES[model].serving_check)
            status["qwen35_prefill_block"] = None
            with self.assertRaisesRegex(RuntimeError, "prefill"):
                verified_mac_status(client, receipt, PROFILES[QWEN35_4B].serving_check)
            verified_mac_status(client, receipt, PROFILES[QWEN3].serving_check)

    def test_only_slime_owned_spark_servers_install_the_dense_cuda_hook(self):
        from diyrl.gb10 import install

        for adapter, slots, expect in (("slime-ipc", "4", True), ("disk-sidecar", "4", False),
                                       ("slime-ipc", "0", False)):
            env = {"DIYRL_SPARK_GENERATION_SLOTS": slots, "DIYRL_SPARK_ADAPTER": adapter,
                   "DIYRL_SPARK_DISK_WORKERS": json.dumps(self.workers)}
            with (self.subTest(adapter=adapter, slots=slots), patch.dict(os.environ, env),
                  patch("diyrl.gb10.cuda_phaseswap.install_launcher") as hook,
                  patch("diyrl.gb10.chunked_logprob.install"), patch("diyrl.gb10.virtual_ref.install"),
                  patch("diyrl.gb10.resume_weight_fix.install")):
                install()
                self.assertEqual(hook.called, expect)
