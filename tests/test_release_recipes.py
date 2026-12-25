from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import hashlib
from importlib import import_module
import json
import os
from pathlib import Path
import shlex
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx

from diyrl.prepare_assets import MODELS, RECEIPT, tree_digest
from diyrl.profiles import PROFILES, QWEN3, QWEN35, QWEN35_4B
from diyrl.train import arguments, run, trainer_command
from recipes.alfworld import main


RECIPES = Path(__file__).resolve().parents[1] / "recipes"


class ReleaseRecipesTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.assets = self.root / "assets with spaces"
        for repo, *_ in MODELS.values():
            basename = repo.split("/")[-1]
            for rel in (basename, basename + "_torch_dist"):
                (self.assets / "models" / rel).mkdir(parents=True)
        data = self.assets / "alfworld"
        (data / "alfworld_data").mkdir(parents=True)
        (data / "train.jsonl").write_text('{"metadata":{"game_file":"portable/game.tw-pddl"}}\n')
        self.output = self.root / "results $name; literal"
        self.token = self.root / "token"
        self.token.write_text("must-remain-in-the-file")

    def inventory(self, template):
        text = (RECIPES / template).read_text()
        for token in ("diyrl-generation", "diyrl-environment"):
            text = text.replace("/run/secrets/" + token, str(self.token))
        inventory = self.root / template
        inventory.write_text(text)
        return inventory

    def render(self, inventory, *extra):
        output = StringIO()
        with redirect_stdout(output):
            main([str(inventory), "--assets", str(self.assets), "--output", str(self.output), *extra])
        return shlex.split(output.getvalue())

    def parsed(self, inventory, *extra):
        cmd = self.render(inventory, *extra)
        with patch.object(sys, "argv", cmd[2:]):
            return arguments()

    def test_static_cp_is_opt_in_for_all_two_spark_placements(self):
        for inventory, generation in (("two-sparks.toml","spark"),("two-sparks-mac.toml","mac"),
                                      ("two-sparks-mac.toml","both")):
            args = self.parsed(self.inventory(inventory), "--model", QWEN35_4B, "--smoke", "--generation",
                               generation, "--context-parallel-size", "2", "--resident-tokens-per-gpu", "78208",
                               "--pg-reducer", "my_project.loss.reduce")
            self.assertEqual(args.entropy_coef, 0.0)
            cmd = trainer_command(args)
            for key,value in (("--context-parallel-size","2"),("--spec","diyrl.long_context.spec"),
                              ("--max-tokens-per-gpu","78208"),("--log-probs-chunk-size","128"),
                              ("--custom-pg-loss-reducer-function-path","my_project.loss.reduce")):
                self.assertEqual(cmd[cmd.index(key)+1],value)
            self.assertNotIn("--ref-load",cmd)
            self.assertNotIn("--use-kl-loss",cmd)
            self.assertIn("--use-rollout-logprobs",cmd)

    def test_all_generators_in_each_inventory_participate_by_default(self):
        for nodes, stem in ((1, "one-spark"), (2, "two-sparks")):
            for mac in (False, True):
                filename = stem + ("-mac.toml" if mac else ".toml")
                inventory = self.inventory(filename)
                for model in (QWEN3, QWEN35_4B):
                    with self.subTest(inventory=filename, model=model):
                        args = self.parsed(inventory, "--model", model)
                        self.assertEqual(args.trainer_nodes, nodes)
                        self.assertEqual(args.spark_generation_slots, 4)
                        self.assertEqual(args.generation_worker, "http://192.0.2.20:8910" if mac else None)
                        self.assertEqual(args.rollout_mode, "async" if mac else "sync")
                        self.assertEqual(args.async_rollout, mac)
                        self.assertIsNone(args.environment_worker)
                        self.assertIsNone(args.environment_token_file)
                        if model == QWEN35_4B:
                            self.assertEqual(len(args.spark_disk_workers), nodes)
                        else:
                            self.assertIsNone(args.spark_disk_workers)
                            self.assertEqual(bool(args.generation_token_file), mac)

    def test_inventory_defaults_follow_the_selected_generator_override(self):
        inventory = self.inventory("two-sparks-mac.toml")
        for options, gen_slots, mac, mode, env in (
            (("--generation", "spark", "--environments", "mac"), 4, False, "sync", True),
            (("--generation", "mac"), 0, True, "async", False),
            (("--rollout-mode", "sync"), 4, True, "sync", False),
        ):
            with self.subTest(options=options):
                args = self.parsed(inventory, *options)
                self.assertEqual((args.spark_generation_slots, bool(args.generation_worker), args.rollout_mode,
                                  bool(args.environment_worker)), (gen_slots, mac, mode, env))
        inventory.write_text("\n".join(line for line in inventory.read_text().splitlines()
                                      if not line.startswith("generation_worker =")))
        env_only = self.parsed(inventory, "--environments", "mac")
        self.assertEqual((env_only.spark_generation_slots, env_only.generation_worker, env_only.rollout_mode),
                         (4, None, "sync"))
        self.assertEqual(env_only.environment_worker, "http://192.0.2.20:8900")

    def test_unavailable_configured_mac_fails_before_the_learner_launches(self):
        args = self.parsed(self.inventory("one-spark-mac.toml"))
        def offline(request):
            self.assertEqual(str(request.url), "http://192.0.2.20:8910/status")
            raise httpx.ConnectError("configured Mac offline", request=request)
        client = httpx.Client(base_url=args.generation_worker, transport=httpx.MockTransport(offline))
        with patch("diyrl.generation.publish.worker_client", return_value=client) as connect:
            with self.assertRaisesRegex(httpx.ConnectError, "configured Mac offline"):
                run(args)
        connect.assert_called_once_with(args.generation_worker, self.token.resolve())
        self.assertFalse(self.output.exists())

    def test_diagnostic_explains_automatic_joint_generation_and_accepts_the_one_spark_override(self):
        inventory = self.inventory("one-spark-mac.toml")
        with redirect_stderr(StringIO()) as error, self.assertRaises(SystemExit):
            self.render(inventory, "--model", QWEN35)
        self.assertIn("--generation spark", error.getvalue())
        self.assertIn("4B", error.getvalue())
        args = self.parsed(inventory, "--model", QWEN35, "--generation", "spark")
        self.assertEqual((args.generation_worker, args.trainer_nodes, args.spark_generation_slots, args.rollout_mode),
                         (None, 1, 0, "sync"))

    def test_all_4b_placements_render_commands_accepted_by_the_real_launcher(self):
        for nodes, filename in ((1, "one-spark-mac.toml"), (2, "two-sparks-mac.toml")):
            inventory = self.inventory(filename)
            for model in (QWEN3, QWEN35_4B):
                for gen in ("spark", "mac", "both"):
                    for env in ("spark", "mac"):
                        schedules = ("sync",) if gen == "spark" else ("sync", "async")
                        for mode in schedules:
                            with self.subTest(nodes=nodes, model=model, generation=gen, environments=env, mode=mode):
                                cmd = self.render(inventory, "--model", model, "--generation", gen,
                                                  "--environments", env, "--rollout-mode", mode)
                                self.assertEqual(cmd[:3], [sys.executable, "-m", "diyrl.train"])
                                self.assertNotIn(self.token.read_text(), shlex.join(cmd))
                                with patch.object(sys, "argv", cmd[2:]):
                                    args = arguments()
                                self.assertEqual(args.trainer_nodes, nodes)
                                self.assertEqual(args.rollout_mode, mode)
                                self.assertTrue(args.checkpoint_prompt_cursor)
                                self.assertEqual(bool(args.generation_worker), gen in ("mac", "both"))
                                self.assertEqual(bool(args.environment_worker), env == "mac")
                                self.assertEqual(args.spark_generation_slots, 0 if gen == "mac" else 4)
                                disk = model == QWEN35_4B and gen != "mac"
                                self.assertEqual(bool(args.spark_disk_workers), disk)
                                self.assertEqual(bool(args.generation_token_file), disk or gen != "spark")
                                self.assertEqual(args.context_length, 36864 if disk and gen == "spark" else PROFILES[model].context_length)
                                self.assertEqual(args.prompts_per_update, PROFILES[model].prompts_per_update)
                                self.assertEqual(args.environment_root, self.assets.resolve() / "alfworld/alfworld_data")
                                self.assertEqual(args.output, self.output.resolve())

    def test_one_spark_native_smoke_and_opt_in_launch_use_the_same_argument_vector(self):
        inventory = self.inventory("one-spark.toml")
        with patch("recipes.alfworld.os.execv") as launch:
            cmd = self.render(inventory, "--model", QWEN35)
            launch.assert_not_called()
            self.assertEqual(cmd, self.render(inventory, "--model", QWEN35, "--run"))
            launch.assert_called_once_with(cmd[0], cmd)
        with patch.object(sys, "argv", cmd[2:]):
            args = arguments()
        self.assertEqual((args.trainer_nodes, args.spark_generation_slots, args.generation_worker), (1, 0, None))
        self.assertFalse(args.checkpoint_prompt_cursor)
        self.assertEqual((args.prompts_per_update, args.samples_per_prompt, args.env_steps), (1, 2, 4))

    def test_resume_across_generator_placements_continues_the_shuffled_prompts(self):
        inventory = self.inventory("two-sparks-mac.toml")
        prompt = self.assets / "alfworld/train.jsonl"
        prompt.write_text("".join(json.dumps({"prompt": str(i)}) + "\n" for i in range(5)))
        previous = None
        uninterrupted = None
        for iteration, (generation, mode) in enumerate((
            ("spark", "sync"), ("mac", "async"), ("both", "sync"), ("mac", "sync"),
        ), start=1):
            with self.subTest(generation=generation, mode=mode):
                out = self.root / f"run-{iteration}"
                resume = ["--resume-from", str(previous)] if previous else []
                cmd = self.render(inventory, "--smoke", "--generation", generation, "--rollout-mode", mode,
                                  "--last-iteration", str(iteration), "--output", str(out), *resume)
                with patch.object(sys, "argv", cmd[2:]):
                    args = arguments()
                native = trainer_command(args)
                module, name = native[native.index("--data-source-path") + 1].rsplit(".", 1)
                source_type = getattr(import_module(module), name)
                inputs = SimpleNamespace(prompt_data=prompt, rollout_shuffle=True, rollout_seed=42,
                                         rollout_batch_size=2, n_samples_per_prompt=2, save=out / "train", load=previous)
                source = source_type(inputs)
                if previous:
                    with patch.dict(os.environ, DIYRL_RESUMING="1"):
                        source.load(iteration - 1)
                else:
                    uninterrupted = source_type(inputs)
                signatures = [[(s.prompt, s.group_index, s.index) for group in ds.get_samples(2) for s in group]
                              for ds in (source, uninterrupted)]
                self.assertEqual(signatures[0], signatures[1])
                source.save(iteration)
                previous = inputs.save
                (previous / "latest_checkpointed_iteration.txt").write_text(str(iteration))

    def test_mac_only_legacy_cursor_requires_an_explicit_original_prompt_hash(self):
        import torch

        inventory = self.inventory("two-sparks-mac.toml")
        checkpoint = self.root / "legacy"
        native = checkpoint / "iter_0000001"
        native.mkdir(parents=True)
        (checkpoint / "latest_checkpointed_iteration.txt").write_text("1\n")
        old = SimpleNamespace(data_source_path="dressage.rollout.data_source.DressageDataSource",
                              rollout_function_path="dressage.rollout.sync_rollout.generate_rollout_sync",
                              load="/initial", ref_load="/initial", rollout_batch_size=2, n_samples_per_prompt=2,
                              rollout_seed=42, rollout_shuffle=True, rollout_global_dataset=True,
                              save_debug_rollout_data="/old/rollouts/{rollout_id}.pt")
        torch.save({"iteration": 1, "args": old}, native / "common.pt")
        options = ["--generation", "mac", "--smoke", "--resume-from", str(checkpoint), "--last-iteration", "2"]
        missing = self.render(inventory, *options)
        with patch.object(sys, "argv", missing[2:]), redirect_stderr(StringIO()) as err, self.assertRaises(SystemExit):
            arguments()
        self.assertIn("--resume-prompt-sha256", err.getvalue())
        digest = hashlib.sha256((self.assets / "alfworld/train.jsonl").read_bytes()).hexdigest()
        cmd = self.render(inventory, *options, "--resume-prompt-sha256", digest)
        with patch.object(sys, "argv", cmd[2:]):
            args = arguments()
        self.assertTrue(args.replay_legacy_cursor)

    def test_short_4b_recipe_preserves_the_same_training_settings_across_placements(self):
        inventory = self.inventory("two-sparks-mac.toml")
        for model in (QWEN3, QWEN35_4B):
            for placement in ("spark", "mac", "both"):
                with self.subTest(model=model, placement=placement):
                    cmd = self.render(inventory, "--model", model, "--generation", placement, "--smoke",
                                      "--last-iteration", "2")
                    self.assertEqual(cmd.count("--context-length"), 1)
                    with patch.object(sys, "argv", cmd[2:]):
                        args = arguments()
                    self.assertEqual((args.prompts_per_update, args.samples_per_prompt, args.env_steps,
                                      args.rollout_response_tokens, args.context_length, args.entropy_coef,
                                      args.save_interval), (2, 2, 4, 256, 8192, 0.01, 2))

    def test_external_hf_uses_the_corresponding_conversion_under_the_asset_root(self):
        inventory = self.inventory("two-sparks-mac.toml")
        custom = self.root / "my BF16 weights"
        custom.mkdir()
        (custom / "model.safetensors").write_bytes(b"custom weights")
        native = self.assets / "models/Qwen3.5-4B_torch_dist"
        (native / RECEIPT).write_text(json.dumps({"source": {"hf_tree_sha256": tree_digest(custom)}}))
        for generation in ("spark", "both"):
            with self.subTest(generation=generation), patch("recipes.alfworld.os.execv") as launch:
                cmd = self.render(inventory, "--model", QWEN35_4B, "--generation", generation,
                                  "--hf-checkpoint", str(custom), "--run")
                launch.assert_called_once_with(cmd[0], cmd)
                with patch.object(sys, "argv", cmd[2:]):
                    parsed = arguments()
                self.assertEqual(parsed.hf_checkpoint, custom.resolve())
                self.assertEqual(parsed.megatron_checkpoint, native.resolve())
        # The standard HF directory exists too, but its bytes were not converted.
        with patch("recipes.alfworld.os.execv") as launch, redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            self.render(inventory, "--model", QWEN35_4B, "--run")
        launch.assert_not_called()

    def test_invalid_placement_and_credential_urls_fail_before_print_or_launch(self):
        inventory = self.inventory("one-spark.toml")
        for extra in (("--rollout-mode", "async"), ("--generation", "both"), ("--environments", "mac"),
                      ("--model", QWEN35_4B, "--spark-generation-slots", "33")):
            with self.subTest(extra=extra), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.render(inventory, *extra)
        inventory = self.inventory("two-sparks-mac.toml")
        inventory.write_text(inventory.read_text().replace("http://192.0.2.20:8910", "http://user:secret@host:8910"))
        with patch("recipes.alfworld.os.execv") as launch, redirect_stderr(StringIO()) as error:
            with self.assertRaises(SystemExit):
                self.render(inventory, "--generation", "mac", "--run")
            launch.assert_not_called()
        self.assertNotIn("user:secret", error.getvalue())

    def test_nas_wrapper_checkpoint_root_is_resolved_in_the_trainer_process(self):
        output = StringIO()
        with patch.dict(os.environ, {"CHECKPOINT_ROOT": str(self.root / "staging")}), redirect_stdout(output):
            main([str(self.inventory("one-spark.toml")), "--model", QWEN35, "--print-command"])
        cmd = shlex.split(output.getvalue())
        self.assertEqual(cmd[cmd.index("--output") + 1], str(self.root / "staging/diyrl"))

    def test_cp1_pack_budget_is_independent_of_segment_length(self):
        from diyrl.train import configure_worker_capacity, worker_environment

        for layout in ("one-spark.toml", "two-sparks.toml"):
            inventory = self.inventory(layout)
            stock = self.parsed(inventory)
            self.assertIsNone(stock.dp_limits)
            default = trainer_command(stock)
            self.assertEqual(default[default.index("--max-tokens-per-gpu") + 1], "24576")
            args = self.parsed(inventory, "--resident-tokens-per-gpu", "32768", "--offload-timeline-reads")
            cmd = trainer_command(args)
            self.assertEqual(cmd[cmd.index("--max-tokens-per-gpu") + 1], "32768")
            self.assertTrue(args.offload_timeline_reads)
            configure_worker_capacity(args)
            env = worker_environment(args)
            self.assertEqual(env["DIYRL_SEGMENT_LIMIT"], "24576")
            self.assertEqual(env["DIYRL_OVERLENGTH"], "mask")
            self.assertEqual(args.context_length, stock.context_length)
            args = self.parsed(inventory, "--evicted-tokens-per-gpu", "66560",
                               "--max-training-sequence-length", "66000")
            self.assertEqual(args.dp_limits.pack_limit, 24576)
            self.assertEqual(args.dp_limits.maximum, 66560)
            self.assertEqual(args.overlength_policy, "reject")

    def test_reference_free_and_default_kl_are_independent_of_skip_and_placement(self):
        from diyrl.train import configure_worker_capacity, worker_environment

        for name in ("one-spark.toml", "two-sparks.toml"):
            inventory = self.inventory(name)
            for skip in ([], ["--skip-zero-gradient"]):
                stock = self.parsed(inventory, *skip)
                cmd = trainer_command(stock)
                self.assertIn("--ref-load", cmd)
                self.assertEqual(cmd[cmd.index("--kl-loss-coef") + 1], "0.001")
                args = self.parsed(inventory, *skip, "--kl-loss-coef", "0",
                                   "--pg-aggregation", "fixed", "--pg-divisor", "102400")
                configure_worker_capacity(args)
                cmd = trainer_command(args)
                env = worker_environment(args)
                self.assertNotIn("--ref-load", cmd)
                self.assertNotIn("--use-kl-loss", cmd)
                self.assertEqual(cmd[cmd.index("--kl-loss-coef") + 1], "0")
                self.assertIn("--rollout-data-postprocess-path", cmd)
                self.assertEqual(env["DIYRL_PG_AGGREGATION"], "fixed")
                self.assertEqual(env["DIYRL_SKIP_ZERO"], str(int(bool(skip))))
            smoke = self.parsed(inventory, "--smoke", "--skip-zero-gradient", "--kl-loss-coef", "0")
            self.assertEqual(smoke.entropy_coef, 0.01)
            smoke = self.parsed(inventory, "--smoke", "--skip-zero-gradient", "--kl-loss-coef", "0", "--entropy-coef", "0")
            self.assertEqual(smoke.entropy_coef, 0.)

    def test_frozen_reduction_cli_and_invalid_combinations(self):
        from diyrl.train import configure_worker_capacity, worker_environment

        inventory = self.inventory("two-sparks.toml")
        base = ["--model", QWEN35_4B, "--context-parallel-size", "2"]
        args = self.parsed(inventory, *base, "--skip-zero-gradient", "--pg-aggregation", "fixed", "--pg-divisor", "8192")
        configure_worker_capacity(args)
        env = worker_environment(args)
        self.assertEqual(env["DIYRL_SKIP_ZERO"], "1")
        self.assertEqual(env["DIYRL_PG_AGGREGATION"], "fixed")
        self.assertEqual(float(env["DIYRL_PG_DIVISOR"]), 8192.)
        for extra in (["--kl-loss-coef", "-1"], [*base, "--pg-aggregation", "fixed"],
                      [*base, "--pg-divisor", "32"], [*base, "--pg-aggregation", "token", "--pg-reducer", "x.y"],
                      ["--resident-tokens-per-gpu", "126"]):
            with self.subTest(extra=extra), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                self.render(inventory, *extra)


if __name__ == "__main__":
    unittest.main()
