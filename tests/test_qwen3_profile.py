import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dressage.rollout.data_source import DressageDataSource, Sample

from diyrl.environments.alfworld import action_from_turn
from diyrl.environments.compact import convert
from diyrl.environments.dataset import CheckpointedALFWorldDataSource, ResumedALFWorldDataSource
from diyrl.profiles import QWEN3
from diyrl.train import arguments, trainer_command


class Qwen3ProfileTest(unittest.TestCase):
    def test_full_profile_and_compact_resume_configuration(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            prompts = root / "train.jsonl"
            prompts.write_text('{"prompt":"example"}\n')
            checkpoint = root / "checkpoint"
            checkpoint.mkdir()
            (checkpoint / "latest_checkpointed_iteration.txt").write_text("1\n")
            source = CheckpointedALFWorldDataSource(SimpleNamespace(
                save=checkpoint, prompt_data=prompts, rollout_shuffle=True, rollout_seed=42,
                rollout_batch_size=16, n_samples_per_prompt=8,
            ))
            source.get_samples(16)
            source.save(1)
            with patch.object(sys, "argv", [
                "diyrl.train", "--hf-checkpoint", directory, "--megatron-checkpoint", directory,
                "--prompt-data", str(prompts), "--output", str(root / "new"), "--environment-root", directory,
                "--generation-worker", "http://worker", "--generation-token-file", str(prompts),
                "--node-ip", "192.0.2.1", "--model", QWEN3, "--trainer-nodes", "2", "--async-rollout",
                "--wandb-project", "example", "--resume-from", str(checkpoint), "--last-iteration", "2",
            ]):
                command = trainer_command(arguments())
        for flag, expected in {
            "--actor-num-nodes": "2", "--sglang-context-length": "262144", "--global-batch-size": "128",
            "--rollout-batch-size": "16", "--n-samples-per-prompt": "8", "--rollout-max-response-len": "4096",
            "--save-interval": "10", "--max-tokens-per-gpu": "24576", "--wandb-project": "example",
            "--wandb-group": "new",
            "--rollout-function-path": "diyrl.generation.rollout.collect",
        }.items():
            self.assertEqual(command[command.index(flag) + 1], expected)
        self.assertIn("--use-rollout-logprobs", command)
        self.assertIn("--use-wandb", command)
        self.assertIn("--use-checkpoint-opt-param-scheduler", command)

    def test_strict_hermes_action_boundary(self):
        call = {"id": "t1", "function": {"name": "env_step", "arguments": '{"command":"look"}'}}
        response = {"choices": [{"message": {"tool_calls": [call]}}]}
        self.assertEqual(action_from_turn(response, "", strict=True), ("t1", "look", None))
        self.assertIsNone(action_from_turn(response, "</tool_call>", strict=True)[1])
        response["choices"][0]["message"]["tool_calls"].append(call)
        self.assertIsNone(action_from_turn(response, "", strict=True)[1])

    def test_compact_filter_keeps_zero_reward_in_grpo_group(self):
        samples = [
            SimpleNamespace(
                index=index, rollout_id=index, group_index=0, tokens=[20, 21], response_length=1,
                status=Sample.Status.COMPLETED, Status=Sample.Status, loss_mask=[1],
                reward=1.0, rollout_log_probs=[-0.25], remove_sample=False,
                rollout_routed_experts=None, train_metadata=None, multimodal_train_inputs=None, teacher_log_probs=None,
                metadata={"parent_traj_id": str(index), "instance_id": "one-prompt", "truncated": bool(index)},
            )
            for index in range(2)
        ]
        args = SimpleNamespace(
            advantage_estimator="grpo", global_batch_size=2, rollout_batch_size=1,
            n_samples_per_prompt=2, grpo_std_normalization=False,
        )
        data = convert(args, samples)
        self.assertEqual(data["raw_reward"], [1.0, 1.0])
        self.assertEqual(data["rewards"], [0.5, -0.5])
        self.assertEqual(data["loss_masks"], [[1], [0]])
        self.assertEqual(data["rollout_mask_sums"], [0.5, 0.5])
        self.assertEqual(samples[1].reward, 1.0)
        self.assertEqual(samples[1].loss_mask, [1])

    def test_resume_replays_shuffled_prompt_order_and_indices(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "train.jsonl"
            path.write_text("".join(json.dumps({"prompt": str(i)}) + "\n" for i in range(5)))
            args = SimpleNamespace(
                prompt_data=str(path), rollout_shuffle=True, rollout_seed=42,
                rollout_batch_size=3, n_samples_per_prompt=2,
            )
            uninterrupted = DressageDataSource(args)
            for _ in range(4):
                uninterrupted.get_samples(3)
            expected = uninterrupted.get_samples(3)
            with patch.dict(os.environ, DIYRL_RESUME_PROMPT_SHA256=hashlib.sha256(path.read_bytes()).hexdigest()):
                resumed = ResumedALFWorldDataSource(args)
                resumed.load(4)
                actual = resumed.get_samples(3)
        self.assertEqual(
            [(sample.prompt, sample.group_index, sample.index) for group in actual for sample in group],
            [(sample.prompt, sample.group_index, sample.index) for group in expected for sample in group],
        )
