"""Interfaces that must continue to work when an upstream pin changes."""

import ast
import hashlib
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SLIME = ROOT / "upstream/slime"


class SlimeBoundary(unittest.TestCase):
    def test_upstream_pins_and_disposable_build(self):
        self.assertIn("https://github.com/THUDM/slime.git", (ROOT / ".gitmodules").read_text())
        bake = (ROOT / "release/runtime/docker-bake.hcl").read_text()
        self.assertIn('MEGATRON_COMMIT = "1dcf0dafa884ad52ffb243625717a3471643e087"', bake)
        patch = ROOT / "release/runtime/native-sources.patch"
        self.assertNotIn("diff --git a/slime/", patch.read_text())
        if (SLIME / ".git").exists():
            subprocess.run(["git", "apply", "--check", str(patch)], cwd=SLIME, check=True)

    def test_production_hook_is_pinned_to_mounted_actor(self):
        actor = SLIME / "slime/backends/megatron_utils/actor.py"
        if not actor.exists():
            self.skipTest("Slime is not initialized")
        self.assertIn(hashlib.sha256(actor.read_bytes()).hexdigest(), (ROOT / "diyrl/gb10/actor.py").read_text())
        tree = ast.parse((SLIME / "slime/ray/placement_group.py").read_text())
        factory = next(f for f in tree.body if getattr(f, "name", "") == "create_training_models")
        self.assertIn("actor_cls", [p.arg for p in factory.args.args])
        self.assertNotIn("phaseswap_evict", (SLIME / "slime/ray/actor_group.py").read_text())
