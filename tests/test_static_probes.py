"""Control the hardware comparison script with small, deterministic fixtures."""

import unittest

import torch

from experiments.static_context.compare_updates import check_gradients, compare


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

    def test_changed_score_ownership_rejected(self):
        a = {"coverage": torch.tensor([0, 1, 1])}
        with self.assertRaisesRegex(ValueError, "ownership"):
            compare(a, {"coverage": torch.tensor([1, 1, 0])}, "matched")
