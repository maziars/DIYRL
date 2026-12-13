import json
import sys
from contextlib import redirect_stderr
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from diyrl.profiles import QWEN35_4B
from diyrl.train import arguments, generation_request_timeout, proxy_command, trainer_command, worker_environment


class JointProfileTest(unittest.TestCase):
    def test_learner_placement_and_rollout_settings(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            prompt = root / "train.jsonl"
            prompt.touch()
            workers = {"spark-a": "http://spark-a:8900", "spark-b": "http://spark-b:8900"}
            argv = [
                "diyrl.train", "--model", QWEN35_4B, "--trainer-nodes", "2", "--hf-checkpoint", directory,
                "--megatron-checkpoint", directory, "--output", str(root / "new"), "--prompt-data", str(prompt),
                "--environment-root", directory, "--generation-worker", "http://studio:8910",
                "--generation-token-file", str(prompt), "--node-ip", "192.0.2.1", "--spark-generation-slots", "16",
                "--spark-disk-workers", json.dumps(workers), "--wandb-project", "test",
            ]
            with patch.object(sys, "argv", argv):
                args = arguments()
            self.assertIsNone(args.generation_request_timeout_floor)
            for invalid in ("0", "-1", "nan", "inf"):
                with (self.subTest(timeout=invalid), redirect_stderr(StringIO()),
                      patch.object(sys, "argv", [*argv, "--generation-request-timeout", invalid])):
                    with self.assertRaises(SystemExit):
                        arguments()
            ordinary = argv[:argv.index("--spark-generation-slots")] + argv[argv.index("--wandb-project"):]
            with (patch.object(sys, "argv", [*ordinary, "--generation-request-timeout", "1215"]),
                  redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit)):
                arguments()
            self.assertIn("--spark-generation-slots", error.getvalue())
            with patch.object(sys, "argv", [*argv, "--generation-request-timeout", "1215"]):
                args = arguments()
            command = trainer_command(args)
            args.mac_worker_id = "studio"
            args.trajectory_slots = 48
            args.mac_generation_slots = 16
            args.generation_activation_timeout = args.trajectory_timeout = 100
            args.generation_request_timeout = generation_request_timeout(600, args.generation_request_timeout_floor)
            proxy = proxy_command(args)
            self.assertEqual(float(proxy[proxy.index("--request-timeout") + 1]), 1215)
            environment = worker_environment(args)
            with patch.object(sys, "argv", [*argv, "--async-rollout", "--generation-request-timeout", "1215"]):
                async_args = arguments()
            self.assertTrue(async_args.async_rollout)
            self.assertEqual(trainer_command(async_args), command)
            for key in ("mac_worker_id", "mac_generation_slots", "trajectory_slots", "generation_activation_timeout",
                        "trajectory_timeout", "generation_request_timeout"):
                setattr(async_args, key, getattr(args, key))
            self.assertEqual(worker_environment(async_args), {**environment, "DIYRL_ROLLOUT_SCHEDULE": "async"})
            self.assertEqual(proxy_command(async_args), proxy)
        for flag, expected in {
            "--rollout-num-gpus": "0", "--actor-num-nodes": "2", "--rollout-batch-size": "16",
            "--n-samples-per-prompt": "8", "--rollout-max-response-len": "4096", "--max-tokens-per-gpu": "24576",
            "--sglang-context-length": "262144", "--save-interval": "10", "--attention-dropout": "0.0",
            "--data-source-path": "diyrl.environments.dataset.CheckpointedALFWorldDataSource",
            "--rollout-function-path": "diyrl.generation.hybrid_rollout.collect",
        }.items():
            self.assertEqual(command[command.index(flag) + 1], expected)
        self.assertIn("--use-rollout-logprobs", command)
        self.assertNotIn("--colocate", command)
        # The release trainer installs Megatron under /opt for non-root users.
        if find_spec("ray") and find_spec("megatron") and find_spec("megatron.training"):
            from diyrl.generation.trainer import validate_placement

            placement = SimpleNamespace(
                actor_num_nodes=int(command[command.index("--actor-num-nodes") + 1]), actor_num_gpus_per_node=1,
                rollout_num_gpus=int(command[command.index("--rollout-num-gpus") + 1]),
                colocate="--colocate" in command, offload_rollout="--offload-rollout" in command,
                offload_train=False, use_critic=False, use_fault_tolerance=False, release_train=False,
                rollout_global_dataset=True, rollout_function_path=command[command.index("--rollout-function-path") + 1],
            )
            validate_placement(placement, args.spark_generation_slots, disk_workers=True)
            placement.rollout_num_gpus = 2
            with self.assertRaises(ValueError):
                validate_placement(placement, args.spark_generation_slots, disk_workers=True)
        self.assertEqual(float(environment["DIYRL_PROXY_TIMEOUT"]), 1215 + 15 + 100)
        self.assertEqual(environment["DIYRL_ROLLOUT_SCHEDULE"], "sync")
        self.assertEqual(environment["DIYRL_SPARK_ADAPTER"], "disk-sidecar")
        self.assertEqual(json.loads(environment["DIYRL_SPARK_DISK_WORKERS"]), workers)
        self.assertEqual(environment["ALFWORLD_MAX_STEPS"], "30")


    def test_turn_timeout_floor_never_shortens_studio_deadline(self):
        self.assertEqual(generation_request_timeout(600, None), 615)
        self.assertEqual(generation_request_timeout(600, 30), 615)
        self.assertEqual(generation_request_timeout(1500, 1215), 1515)
        with self.assertRaises(ValueError):
            generation_request_timeout(float("nan"), 1215)


class NativeParserTest(unittest.IsolatedAsyncioTestCase):
    async def test_valid_incomplete_double_and_reasoning_match_v18_endpoints(self):
        try:
            pinned = version("sglang").split("+")[0] == "0.5.9"
        except PackageNotFoundError:
            pinned = False
        if not pinned:
            self.skipTest("native parser parity runs in the pinned Spark trainer image")
        from dressage.recipes.alfworld.tools import ALFWORLD_TOOL_SCHEMAS
        from pydantic import TypeAdapter
        from sglang.srt.entrypoints.http_server import parse_function_call_request, separate_reasoning_request
        from sglang.srt.managers.io_struct import ParseFunctionCallReq, SeparateReasoningReqInput
        from starlette.requests import Request
        from diyrl.gb10.proxy import LocalSGLangParsers

        parser = LocalSGLangParsers(None)
        request = Request({"type": "http", "method": "POST", "path": "/", "headers": []})
        start = "<tool_call>\n<function=env_step>\n<parameter=command>\nlook\n"
        valid = start + "</parameter>\n</function>\n</tool_call>"
        for text in (valid, start, valid + "\n" + valid, "plain text"):
            kwargs = dict(tool_call_parser="qwen3_coder", tools=ALFWORLD_TOOL_SCHEMAS)
            typed = TypeAdapter(ParseFunctionCallReq).validate_python({"text": text, **kwargs})
            reference = await parse_function_call_request(typed, request)
            actual = await parser.parse_function_call(text, **kwargs)
            self.assertEqual(actual, json.loads(reference.body))
            if text == valid or text == valid + "\n" + valid:
                self.assertEqual(len(actual["calls"]), 1 if text == valid else 2)
                self.assertTrue(all(call["name"] == "env_step" and json.loads(call["parameters"]) == {"command": "look"}
                                    for call in actual["calls"]))
        for text in ("<think>plan</think>\nvisible", "plan</think>\nvisible", "plain text"):
            reference = await separate_reasoning_request(SeparateReasoningReqInput(text=text, reasoning_parser="qwen3"), request)
            self.assertEqual(await parser.separate_reasoning(text, reasoning_parser="qwen3"), json.loads(reference.body))
