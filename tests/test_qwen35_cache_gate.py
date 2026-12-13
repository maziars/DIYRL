import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


EXPERIMENT = Path(__file__).resolve().parents[1] / "experiments" / "qwen35_mlx"


def synthetic_capture():
    targets = [264, 5572, 26748, 220]

    def scores(count, width, cached):
        return {
            "cached": cached,
            "ids": [264] * count,
            "logprobs": [-1.0] * count,
            "requested": [{str(token): -1.0 for token in targets} for _ in range(count)],
            "top5": [[264, 5572, 26748, 220, 93] for _ in range(count)],
            "decode_widths": [width] * (count - 1),
        }

    cells = []
    for mode, count in (("greedy", 4), ("scores", 1)):
        for width in (1, 4):
            for depth in (0, 63, 64, 65, 127, 128, 129, 255, 256):
                cells.append({
                    "length": 257, "mode": mode, "width": width, "depth": depth,
                    "prompt_sha256": "a" * 64, "cold": scores(count, width, 0),
                    "test": scores(count, width, depth // 64 * 64),
                })
    return {
        "backend": "synthetic", "source_sha256": "b" * 64, "version": "test",
        "settings": {}, "targets": targets, "cells": cells,
        "checkpoint_files": {name: "c" * 64 for name in
                             ("config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors")},
    }


class CacheGateTests(unittest.TestCase):
    def test_capture_rejects_partial_width_and_nonfinite_scores(self):
        report = synthetic_capture()
        target = next(r["test"] for r in report["cells"] if r["width"] == 4 and r["mode"] == "greedy")
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp, "capture.json")

            def check():
                capture.write_text(json.dumps(report))
                return subprocess.run([sys.executable, str(EXPERIMENT / "prefix_gate.py"), str(capture), "--grid", "64",
                                       "--lengths", "257", "--widths", "1", "4"], capture_output=True, text=True)

            self.assertEqual(check().returncode, 0)
            target["decode_widths"] = [4, 1, 4]
            failed = check()
            self.assertEqual(failed.returncode, 1)
            self.assertFalse(json.loads(failed.stdout)["engine"]["passed"])
            target["decode_widths"] = [4, 4, 4]
            target["requested"][0]["26748"] = float("nan")
            self.assertNotEqual(check().returncode, 0)

    def test_throughput_floor_requires_measured_diversity(self):
        with tempfile.TemporaryDirectory() as tmp:
            capture = Path(tmp, "unverified.json")
            capture.write_text(json.dumps({
                "group_sizes": [8], "prompt_lengths": [256], "turns": 3, "tokens_per_turn": 8,
            }))
            result = subprocess.run([sys.executable, str(EXPERIMENT / "compare_serving_speed.py"),
                                     str(capture), str(capture), "--min-fraction-of-control", ".5"],
                                    capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("verified input hashes", result.stderr)
