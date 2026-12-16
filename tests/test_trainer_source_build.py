"""Inspect the native and trainer targets that Docker Buildx resolves."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "release/runtime"


class TrainerSourceBuildTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("docker") or not shutil.which("git"):
            raise unittest.SkipTest("Requires Git and the Docker Buildx CLI.")
        buildx = subprocess.run(["docker", "buildx", "version"], capture_output=True)
        slime = ROOT / "upstream/slime"
        if buildx.returncode or not (slime / ".git").exists() or not (ROOT / ".git").exists():
            raise unittest.SkipTest("Requires Buildx and a Git checkout with Slime initialized.")

    def plan(self, script, directory):
        env = dict(os.environ, TMPDIR=directory, TRAINER_IMAGE="diyrl-test:trainer",
                   DIYRL_SOURCE_URL="https://example.org/DIYRL")
        result = subprocess.run(
            [str(RUNTIME / script), "--print"], cwd=directory, env=env,
            capture_output=True, text=True, check=True,
        )
        return json.loads(result.stdout)["target"]

    def test_trainer_consumes_native_build_directly(self):
        with tempfile.TemporaryDirectory(prefix="build with spaces ") as temp:
            targets = self.plan("build-trainer.sh", temp)
            self.assertFalse(Path(targets["native"]["context"]).exists())
        self.assertEqual(set(targets), {"native", "trainer"})
        self.assertNotIn("tags", targets["native"])
        self.assertEqual(targets["trainer"]["contexts"], {"native": "target:native"})
        self.assertEqual(targets["trainer"]["args"]["SLIME_IMAGE"], "native")
        self.assertEqual(targets["trainer"]["args"]["DIYRL_SOURCE_URL"], "https://example.org/DIYRL")
        self.assertEqual(targets["trainer"]["tags"], ["diyrl-test:trainer"])
        self.assertEqual(targets["trainer"]["output"], [{"type": "docker"}])
        for target in targets.values():
            self.assertEqual(target["platforms"], ["linux/arm64"])

    def test_standalone_native_entry_keeps_its_local_tag(self):
        with tempfile.TemporaryDirectory() as temp:
            targets = self.plan("build-native.sh", temp)
        self.assertEqual(set(targets), {"native"})
        self.assertEqual(targets["native"]["tags"], ["diyrl-slime-gb10:fb42ae45"])
        self.assertEqual(targets["native"]["output"], [{"type": "docker"}])
