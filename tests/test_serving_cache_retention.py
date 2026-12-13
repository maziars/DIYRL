import tempfile
import unittest
from pathlib import Path

from diyrl.generation.protocol import checkpoint_manifest
from diyrl.generation.worker import CheckpointCache


class ServingCacheRetentionTest(unittest.TestCase):
    def test_completed_files_only_and_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source"
            source.mkdir()
            for name in ("model.safetensors", "config.json", "tokenizer.json"):
                (source / name).write_text(name)
            cache = CheckpointCache(root / "cache", keep_activated=2)
            versions = ["f" * 32 + f"-{i:06d}" for i in range(6)]
            manifests = [checkpoint_manifest(source, v, 256) for v in versions]

            def stage(i):
                manifest = manifests[i]
                cache.begin(manifest)
                for filename in cache.missing(manifest):
                    (cache.root / manifest.version / filename).write_bytes((source / filename).read_bytes())

            # An operator-provided directory is never claimed by retention.
            (cache.root / versions[0]).mkdir()
            for i in range(5):
                stage(i)
            (cache.root / versions[1] / "notes").write_text("keep")
            for v in versions[:3]:
                cache.retention.activated(v)
            cache = CheckpointCache(cache.root, keep_activated=2)
            with cache.retention.in_use(versions[1]):
                cache.retention.activated(versions[3])
                self.assertEqual(cache.missing(manifests[1]), [])
            cache.begin(manifests[2])  # A publisher has restaged this older policy.
            cache.retention.activated(versions[4])
            self.assertCountEqual(cache.missing(manifests[1]), manifests[1].files)
            self.assertEqual(cache.manifest(versions[1]), manifests[1])
            self.assertTrue((cache.root / versions[1] / "notes").is_file())
            for i in (0, 2, 3, 4):
                self.assertEqual(cache.missing(manifests[i]), [])
            stage(5)  # Never activated, still safe across additional successful publications.
            cache.retention.activated(versions[4])
            self.assertEqual(cache.missing(manifests[5]), [])

    def test_retention_is_opt_in_and_keeps_a_predecessor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIsNone(CheckpointCache(root).retention.keep)
            with self.assertRaises(ValueError):
                CheckpointCache(root, keep_activated=1)


if __name__ == "__main__":
    unittest.main()
