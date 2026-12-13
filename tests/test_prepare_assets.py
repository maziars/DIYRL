import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

from diyrl import prepare_assets as assets


class PrepareAssetsTest(unittest.TestCase):
    def test_interrupted_conversion_and_verified_reuse(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "release"

            def interrupted(stage):
                (stage / "shard").write_text("incomplete")
                raise RuntimeError("interrupted")

            with self.assertRaises(RuntimeError):
                assets.prepare_directory(target, "source", interrupted)
            self.assertFalse(target.exists())

            def build(stage):
                (stage / ".metadata").write_text("complete")
                return {"shards": 1}

            receipt = assets.prepare_directory(target, "source", build)
            never_build = Mock(side_effect=AssertionError)
            self.assertEqual(assets.prepare_directory(target, "source", never_build), receipt)
            with self.assertRaisesRegex(ValueError, "identity differs"):
                assets.prepare_directory(target, "changed source", never_build)
            (target / ".metadata").write_text("changed")
            with self.assertRaisesRegex(ValueError, "identity differs"):
                assets.prepare_directory(target, "source", never_build)

    def test_local_hf_is_read_only_and_checks_architecture_and_shards(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "existing"
            model.mkdir()
            for name in ("tokenizer.json", "tokenizer_config.json"):
                (model / name).write_text("{}")
            (model / "config.json").write_text(json.dumps({"dtype": "bfloat16", "text_config": {
                "model_type": "qwen3_5_text", "hidden_size": 1024, "num_hidden_layers": 24}}))
            (model / "model.safetensors.index.json").write_text('{"weight_map":{"layer":"weights.safetensors"}}')
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                assets.validate_hf(model, assets.QWEN35)
            (model / "weights.safetensors").write_bytes(b"weights")
            with self.assertRaisesRegex(ValueError, "architecture"):
                assets.validate_hf(model, assets.QWEN3)
            output = io.StringIO()
            with redirect_stdout(output):
                assets.main(["--assets", str(root / "out"), "--only", "hf", "--hf-checkpoint", str(model)])
            self.assertEqual(json.loads(output.getvalue())["hf"]["path"], str(model.resolve()))
            self.assertFalse((model / assets.RECEIPT).exists())
            self.assertFalse((root / "out/models").exists())

    def test_dressage_prompts_are_portable_and_preserve_task_semantics(self):
        with tempfile.TemporaryDirectory(prefix="clean-install-") as tmp:
            root = Path(tmp).resolve()
            archive = root / "fixture.zip"
            game = "json_2.1.1/train/heat-Test/trial/game.tw-pddl"
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr(game, "game")
                bundle.writestr(game.replace("game.tw-pddl", "traj_data.json"),
                                json.dumps({"turk_annotations": {"anns": [{"task_desc": "heat an object"}]}}))
            url = root.as_uri()
            with patch.object(assets, "ALFWORLD_RELEASES", url), \
                    patch.object(assets, "ARCHIVES", {archive.name: assets.sha256(archive)}), \
                    patch.object(assets, "SPLITS", {"train": 1}):
                dest = root / "out"
                dest.mkdir()
                result = assets.prepare_fixtures(dest)
            row = json.loads((dest / "train.jsonl").read_text())
            self.assertEqual(row["prompt"], "heat an object")
            self.assertEqual(row["metadata"]["game_file"], "examples/data/alfworld/alfworld_data/" + game)
            self.assertEqual(row["metadata"]["task_type"], "heat")
            self.assertEqual(result["prompts"]["train.jsonl"]["sha256"], assets.sha256(dest / "train.jsonl"))
