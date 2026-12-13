import hashlib
import json
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from diyrl.profiles import QWEN3, QWEN35, QWEN35_4B
from diyrl.train import _validate_legacy_cursor, arguments, validate_outputs


class JointCheckpointOutputTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        prompt = root / "prompts.jsonl"
        prompt.write_text('{"prompt":"a"}\n\n{"prompt":"b"}\n')
        self.args = SimpleNamespace(output=root, last_iteration=2, prompts_per_update=2, samples_per_prompt=8,
                                    prompt_data=prompt, checkpoint_prompt_cursor=True,
                                    resume_prompt_sha256=None, fixed_batches=None)
        self.cursor = root / "train/diyrl-cursors/rollout-2.json"
        self.cursor.parent.mkdir(parents=True)
        (root / "train/latest_checkpointed_iteration.txt").write_text("2")
        policy = root / "policies/rollout-2"
        policy.mkdir(parents=True)
        (policy / "model.safetensors").touch()
        self.record = {"rollout_id": 2, "epoch": 1, "offset": 2, "group_index": 4, "sample_index": 32,
                       "source": {"prompt_sha256": hashlib.sha256(prompt.read_bytes()).hexdigest(), "dataset_size": 2,
                                  "shuffle": True, "seed": 42, "samples_per_prompt": 8, "prompts_per_update": 2}}

    def test_exact_epoch_boundary_and_valid_next_position(self):
        self.cursor.write_text(json.dumps(self.record))
        validate_outputs(self.args)
        self.args.prompts_per_update = 1
        self.args.prompt_data.write_text('{"prompt":"a"}\n{"prompt":"b"}\n{"prompt":"c"}\n')
        self.record["source"].update(prompt_sha256=hashlib.sha256(self.args.prompt_data.read_bytes()).hexdigest(),
                                     prompts_per_update=1, dataset_size=3)
        self.record.update(epoch=0, offset=2, group_index=2, sample_index=16)
        self.cursor.write_text(json.dumps(self.record))
        validate_outputs(self.args)

    def test_replay_requires_archived_fixed_group_source_and_matching_batch(self):
        import torch

        self.args.resume_from = self.args.output / "train"
        self.args.resume_prompt_sha256 = self.record["source"]["prompt_sha256"]
        target = self.args.resume_from / "iter_0000002" / "common.pt"
        target.parent.mkdir()
        old = SimpleNamespace(data_source_path="diyrl.environments.dataset.ResumedALFWorldDataSource",
                              rollout_function_path="diyrl.generation.rollout.collect", rollout_batch_size=2,
                              n_samples_per_prompt=8, rollout_seed=42, rollout_shuffle=True, rollout_global_dataset=True,
                              save_debug_rollout_data="/archive/rollouts/{rollout_id}.pt")
        torch.save({"iteration": 2, "args": old}, target)
        _validate_legacy_cursor(self.args, 2)
        self.args.samples_per_prompt = 4
        with self.assertRaisesRegex(RuntimeError, "batch|settings"):
            _validate_legacy_cursor(self.args, 2)
        self.args.samples_per_prompt = 8
        old.data_source_path = "diyrl.environments.dataset.CheckpointedALFWorldDataSource"
        torch.save({"iteration": 2, "args": old}, target)
        with self.assertRaisesRegex(RuntimeError, "requires its saved rollout cursor"):
            _validate_legacy_cursor(self.args, 2)
        old.data_source_path = "dressage.rollout.data_source.DressageDataSource"
        old.load = old.ref_load = "/models/initial"
        torch.save({"iteration": 2, "args": old}, target)
        _validate_legacy_cursor(self.args, 2)
        old.load = "/runs/previous/train"
        torch.save({"iteration": 2, "args": old}, target)
        with self.assertRaisesRegex(RuntimeError, "Cannot reconstruct an exact prompt cursor"):
            _validate_legacy_cursor(self.args, 2)

    def test_historical_fixed_batches_and_loaded_rollouts_cannot_replay_the_prompt_cursor(self):
        import torch

        self.args.resume_from = self.args.output / "train"
        self.args.resume_prompt_sha256 = self.record["source"]["prompt_sha256"]
        common = self.args.resume_from / "iter_0000002" / "common.pt"
        common.parent.mkdir()
        old = SimpleNamespace(data_source_path="dressage.rollout.data_source.DressageDataSource",
                              rollout_function_path="dressage.rollout.sync_rollout.generate_rollout_sync",
                              load="/reference", ref_load="/reference", rollout_batch_size=2, n_samples_per_prompt=8,
                              rollout_seed=42, rollout_shuffle=True, rollout_global_dataset=True)
        for saved_capture, loaded_data in ((None, None), ("/out/{rollout_id}.pt", "/replayed/{rollout_id}.pt")):
            with self.subTest(saved_capture=saved_capture, loaded_data=loaded_data):
                old.save_debug_rollout_data = saved_capture
                old.load_debug_rollout_data = loaded_data
                torch.save({"iteration": 2, "args": old}, common)
                with self.assertRaisesRegex(RuntimeError, "live rollout capture"):
                    _validate_legacy_cursor(self.args, 2)

    def test_live_solo_resume_cannot_discard_a_managed_cursor(self):
        root = self.args.output
        self.cursor.write_text(json.dumps(self.record))
        argv = ["diyrl.train", "--hf-checkpoint", str(root), "--megatron-checkpoint", str(root),
                "--model", QWEN3, "--node-ip", "127.0.0.1", "--environment-root", str(root),
                "--prompt-data", str(self.args.prompt_data), "--prompts-per-update", "2", "--samples-per-prompt", "8",
                "--resume-from", str(root / "train"), "--last-iteration", "3", "--output", str(root / "new")]
        with patch.object(sys, "argv", argv), redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            arguments()
        self.assertIn("--spark-generation-slots", err.getvalue())
        with patch.object(sys, "argv", [*argv, "--spark-generation-slots", "2"]):
            self.assertTrue(arguments().checkpoint_prompt_cursor)
        (root / "set_0.pt").touch()
        with patch.object(sys, "argv", [*argv, "--fixed-batches", str(root)]):
            self.assertFalse(arguments().checkpoint_prompt_cursor)

    def test_solo_4b_explicit_legacy_replay_also_checks_the_archived_settings(self):
        root = self.args.output
        old = root / "old-train"
        old.mkdir()
        (old / "latest_checkpointed_iteration.txt").write_text("2")
        argv = ["diyrl.train", "--hf-checkpoint", str(root), "--megatron-checkpoint", str(root),
                "--model", QWEN3, "--node-ip", "127.0.0.1", "--environment-root", str(root),
                "--prompt-data", str(self.args.prompt_data), "--last-iteration", "3", "--output", str(root / "new"),
                "--resume-from", str(old), "--resume-prompt-sha256", self.record["source"]["prompt_sha256"]]
        with patch.object(sys, "argv", argv), redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            arguments()
        self.assertIn("Cannot verify the historical rollout setup", err.getvalue())

    def test_raw_solo_live_4b_requires_a_cursor_or_verified_legacy_replay(self):
        import torch

        root = self.args.output
        old = root / "native-only"
        old.mkdir()
        (old / "latest_checkpointed_iteration.txt").write_text("2")
        argv = ["diyrl.train", "--hf-checkpoint", str(root), "--megatron-checkpoint", str(root),
                "--node-ip", "127.0.0.1", "--environment-root", str(root), "--prompt-data", str(self.args.prompt_data),
                "--prompts-per-update", "2", "--samples-per-prompt", "8", "--last-iteration", "3",
                "--output", str(root / "new"), "--resume-from", str(old)]
        for model in (QWEN3, QWEN35_4B):
            with self.subTest(model=model), patch.object(sys, "argv", [*argv, "--model", model]), \
                    redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
                arguments()
            self.assertIn("Restore diyrl-cursors/", err.getvalue())
            self.assertIn("--resume-prompt-sha256", err.getvalue())

        (root / "set_0.pt").touch()
        for options in (["--model", QWEN35], ["--model", QWEN3, "--fixed-batches", str(root)]):
            with self.subTest(options=options), patch.object(sys, "argv", [*argv, *options]):
                self.assertFalse(arguments().replay_legacy_cursor)

        common = old / "iter_0000002" / "common.pt"
        common.parent.mkdir()
        archived = SimpleNamespace(data_source_path="dressage.rollout.data_source.DressageDataSource",
                                   rollout_function_path="dressage.rollout.sync_rollout.generate_rollout_sync",
                                   load="/reference", ref_load="/reference", rollout_batch_size=2, n_samples_per_prompt=8,
                                   rollout_seed=42, rollout_shuffle=True, rollout_global_dataset=True,
                                   save_debug_rollout_data="/archive/rollouts/{rollout_id}.pt")
        torch.save({"iteration": 2, "args": archived}, common)
        with patch.object(sys, "argv", [*argv, "--model", QWEN3, "--resume-prompt-sha256",
                                        self.record["source"]["prompt_sha256"]]):
            self.assertTrue(arguments().replay_legacy_cursor)

    def test_missing_cursor_or_shifted_self_consistent_counters_fail(self):
        with self.assertRaisesRegex(RuntimeError, "readable"):
            validate_outputs(self.args)
        self.record.update(epoch=2, offset=2, group_index=6, sample_index=48)
        self.cursor.write_text(json.dumps(self.record))
        with self.assertRaisesRegex(RuntimeError, "next prompt"):
            validate_outputs(self.args)

    def test_changed_prompt_bytes_or_pinned_hash_fail(self):
        self.cursor.write_text(json.dumps(self.record))
        self.args.resume_prompt_sha256 = "0" * 64
        with self.assertRaisesRegex(RuntimeError, "prompt file"):
            validate_outputs(self.args)
        self.args.resume_prompt_sha256 = None
        self.args.prompt_data.write_bytes(self.args.prompt_data.read_bytes() + b"\n")
        with self.assertRaisesRegex(RuntimeError, "prompt file"):
            validate_outputs(self.args)
