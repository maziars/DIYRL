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
