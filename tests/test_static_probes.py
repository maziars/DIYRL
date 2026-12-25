"""Control the hardware comparison script with small, deterministic fixtures."""

import unittest

import torch

from experiments.static_context.compare_sparse import norm_change, validate_fixture
from experiments.static_context.compare_updates import check_gradients, compare


class ResumeControls(unittest.TestCase):
    def test_absolute_checkpoint_needs_no_nas_environment(self):
        from pathlib import Path
        from unittest.mock import patch

        from experiments.static_context.verify_update import resume_path

        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(resume_path("/shared/run/train"), Path("/shared/run/train"))
            self.assertIsNone(resume_path(None))
        with patch.dict("os.environ", ARTIFACT_ROOT="/artifacts"):
            self.assertEqual(resume_path("test-run"), Path("/artifacts/projects/diyrl/runs/test-run/checkpoints/diyrl/train"))
            with self.assertRaises(ValueError):
                resume_path("../somewhere")


class GradientControls(unittest.TestCase):
    def test_scale_error_survives_perfect_cosine(self):
        ref = {"coverage": torch.ones(3), "grad": torch.tensor([1.0, 2.0, 3.0])}
        wrong = compare(ref, ref, "half-denominator")
        self.assertAlmostEqual(wrong["grad"]["cosine"], 1.0)
        self.assertAlmostEqual(wrong["grad"]["relative_l2"], 0.5)
        with self.assertRaisesRegex(ValueError, "Gradient"):
            check_gradients(wrong)
        doubled = {**ref, "grad": 2 * ref["grad"]}
        check_gradients(compare(ref, doubled, "half-denominator"))
        with self.assertRaisesRegex(ValueError, "Gradient"):
            check_gradients(compare(ref, doubled, "matched"))

    def test_full_gradient_length_is_checked_independently_of_cosine(self):
        self.assertEqual(norm_change(2.0, 1.0), dict(ratio=0.5, signed_delta=-1., relative_error=0.5))
        self.assertIsNone(norm_change(0., 0., max_relative_error=0.)["ratio"])
        for a, b in ((1., 2.), (1., 0.), (0., 1.), (-1., -1.), (float("nan"), 1.), (1., float("inf"))):
            with self.subTest(norms=(a, b)), self.assertRaises(ValueError):
                norm_change(a, b, max_relative_error=0.02)
        self.assertAlmostEqual(norm_change(1., 1.01, max_relative_error=0.02)["ratio"], 1.01)

    def test_fixture_checks_absolute_scale_and_scheduler_progress(self):
        validate_fixture(2, 14, 0.)
        validate_fixture(3, 21, 0.25)
        for step, samples, norm in ((1, 2, 5.), (1, 7, 0.), (2, 14, 1e-10), (3, 15, 0.25)):
            with self.assertRaises(ValueError):
                validate_fixture(step, samples, norm)

    def test_changed_score_ownership_rejected(self):
        a = {"coverage": torch.tensor([0, 1, 1])}
        with self.assertRaisesRegex(ValueError, "ownership"):
            compare(a, {"coverage": torch.tensor([1, 1, 0])}, "matched")


class CapacityFixtures(unittest.TestCase):
    def test_only_selected_row_gets_masked_positions(self):
        from experiments.static_context.benchmark import example

        rows = {n: {"input_ids": list(range(n)), "labels": [-100, *range(1, n)]} for n in (3, 5)}
        case = {"mode": "sft", "lengths": [3, 5], "masked_tail": 4}
        with self.assertRaisesRegex(ValueError, "tail_row"):
            example(rows, case, 0)
        case["tail_row"] = 1
        self.assertEqual(example(rows, case, 0), rows[3])
        self.assertEqual(example(rows, case, 1)["labels"], rows[5]["labels"] + [-100] * 4)
        case.update(mode="rl", lengths=[5, 3], tail_row=0, dense=True)
        self.assertEqual(example(rows, case, 0)["loss_mask"], [1, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual(len(example(rows, case, 1)["input_ids"]), 3)


class GateLaunchTests(unittest.TestCase):
    def test_one_existing_choice_and_cleanup_on_failure(self):
        from types import SimpleNamespace

        from diyrl.long_context.gate_norm import _select, fixed_gates

        choices = [
            SimpleNamespace(kwargs={"BT": tile}, num_warps=warps) for tile in (16, 32) for warps in (4, 16)
        ]
        kernel = SimpleNamespace(fn=SimpleNamespace(configs=choices))
        with self.assertRaisesRegex(RuntimeError, "gated norm launch"):
            _select(kernel, 8)
        with self.assertRaisesRegex(ValueError, "abort"), fixed_gates([_select(kernel, 16)]):
            self.assertEqual(kernel.fn.configs, [choices[1]])
            raise ValueError("abort")
        self.assertIs(kernel.fn.configs, choices)

    def test_unaudited_source_is_rejected(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        from diyrl.long_context.gate_norm import bindings

        module = SimpleNamespace(fused_norm_gate=SimpleNamespace(__file__=__file__))
        with (
            patch.dict(sys.modules, {"fla.modules": module}),
            self.assertRaisesRegex(RuntimeError, "Unsupported FLA"),
        ):
            bindings()
