"""CPU oracles for the loss of a complete update after dropping zero terms."""

import unittest

import torch

from diyrl.long_context.reductions import prepare_update, reduce_pack


class SparseReductionTests(unittest.TestCase):
    def test_documented_values_include_skipped_rollouts_and_sibling_segments(self):
        # Rollout 47 spans two segments. Its second segment contributes zero
        # to the numerator but three targets to its normalization.
        ids = [91, 47, 309, 47]
        counts = [2, 2, 3, 3]
        cases = [
            ({}, 1.0),
            (dict(reduction="fixed", divisor=8), 0.375),
            (dict(reduction="token"), 0.9),
            (dict(reduction="weighted", weights={91: 2, 47: 1, 309: 1}), 1.25),
        ]
        for options, expected in cases:
            with self.subTest(options=options):
                coefficients = prepare_update(ids, counts, **options)
                self.assertIsInstance(coefficients, tuple)
                self.assertEqual(len(coefficients), 4)
                self.assertEqual(coefficients[1], coefficients[3])
                actual = reduce_pack(
                    coefficients, [1, 0],
                    [torch.tensor([2., 3.]), torch.tensor([1., 100., 3.])],
                    [torch.tensor([1, 1]), torch.tensor([1, 0, 1])],
                )
                self.assertAlmostEqual(actual.item() / 3, expected, places=6)

    def test_repacked_two_rank_losses_and_gradients_against_dense_formula(self):
        # Four logical rollouts, six segments. Row 2 has zero advantage,
        # row 3 is masked and row 4 is a zero sibling of a retained row.
        ids = [31, 7, 103, 5, 7, 31]
        masks = [
            torch.tensor(values, dtype=torch.bool)
            for values in ([1, 0, 1], [1, 1], [1, 1, 1], [0], [1, 1], [1, 0])
        ]
        counts = [int(mask.sum()) for mask in masks]
        x = torch.linspace(-0.4, 0.4, sum(map(len, masks)), requires_grad=True)
        advantage = torch.tensor([1., 5., -2., -0.2, 0.7, 0., 0., 0., 3., 0., 0., 1e-7, 0.])
        # Zero terms have zero derivative, including through a detached
        # importance weight. A masked nonzero loss must be ignored.
        losses = (x * advantage * x.detach().exp().clamp(max=1.2)).split(list(map(len, masks)))
        # Build the reference directly from original target positions.
        a = losses[0][0] + losses[0][2] + losses[5][0]
        b = losses[1].sum() + losses[4].sum()
        c = losses[2].sum()
        cases = [
            (dict(reduction="rollout"), (a / 3 + b / 4 + c / 3) / 4),
            (dict(reduction="fixed", divisor=11), (a + b + c) / 44),
            (dict(reduction="token"), (a + b + c) / 10),
            (dict(reduction="weighted", weights={31: 2, 7: 1, 103: 4, 5: 3}),
             (2 * a / 3 + b / 4 + 4 * c / 3) / 10),
        ]
        for options, reference in cases:
            expected_grad, = torch.autograd.grad(reference, x, retain_graph=True)
            coefficients = prepare_update(ids, counts, **options)
            for packs in ([[0, 1, 2, 3, 4, 5]], [[2, 5], [1, 3], [4, 0]], [[5, 1], [0]]):
                with self.subTest(options=options, packs=packs):
                    partials = []
                    for indices in packs:
                        for rank in (0, 1):
                            partials.append(reduce_pack(
                                coefficients, indices,
                                [losses[i][rank::2] for i in indices],
                                [masks[i][rank::2] for i in indices],
                            ))
                    # Slime divides once by the full rollout count. CP
                    # partitions the numerator, never the denominator.
                    actual = sum(partials) / 4
                    gradient, = torch.autograd.grad(actual, x, retain_graph=True)
                    torch.testing.assert_close(actual, reference, atol=1e-7, rtol=1e-6)
                    torch.testing.assert_close(gradient, expected_grad, atol=1e-10, rtol=1e-6)
                    self.assertNotEqual(gradient[-2].item(), 0)

    def test_coefficients_can_exceed_one_when_most_rollouts_are_masked(self):
        for options in (dict(reduction="token"), dict(reduction="weighted", weights={9: 1, 4: 0, 7: 0})):
            with self.subTest(options=options):
                coeff = prepare_update([9, 4, 7], [1, 0, 0], **options)
                value = reduce_pack(coeff, [0], [torch.tensor([2.])], [torch.tensor([1])])
                self.assertEqual(value.item() / 3, 2.)

    def test_fixed_normalization_after_keeping_twelve_of_sixty_four(self):
        coeff = prepare_update(list(range(64)), [1] * 64, reduction="fixed", divisor=8)
        chosen = list(range(2, 62, 5))
        x = torch.ones(12, requires_grad=True)
        value = reduce_pack(coeff, chosen, list(x.split(1)), [torch.ones(1)] * 12) / 64
        value.backward()
        self.assertEqual(value.item(), 12 / (64 * 8))
        torch.testing.assert_close(x.grad, torch.full_like(x, 1 / (64 * 8)))

    def test_empty_local_shard_preserves_backward_edge(self):
        coeff = prepare_update([11], [5], reduction="token")
        for size in (0, 3):
            with self.subTest(size=size):
                losses = torch.ones(size, requires_grad=True)
                value = reduce_pack(coeff, [0], [losses], [torch.zeros(size, dtype=torch.int32)])
                value.backward()
                self.assertEqual(value.item(), 0)
                torch.testing.assert_close(losses.grad, torch.zeros_like(losses))

    def test_reject_invalid_or_undefined_normalization(self):
        for count, options in (
            (0, dict(reduction="token")),
            (-1, dict(reduction="rollout")),
            (1, dict(reduction="fixed", divisor=0)),
            (1, dict(reduction="fixed", divisor=float("inf"))),
            (1, dict(reduction="weighted", weights={11: 0})),
            (1, dict(reduction="weighted", weights={11: float("nan")})),
            (1, dict(reduction="weighted", weights={11: -1})),
            (1, dict(reduction="unknown")),
        ):
            with self.subTest(count=count, options=options), self.assertRaises(ValueError):
                prepare_update([11], [count], **options)


class ScheduleTests(unittest.TestCase):
    def test_failed_loss_guard_and_diagnostics(self):
        from types import SimpleNamespace
        from diyrl.long_context.sparse import _supported, scored_metrics

        args = dict(context_parallel_size=2, tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
                    use_rollout_logprobs=True, loss_type="custom_loss", advantage_estimator="grpo",
                    rollout_top_p=1., rollout_temperature=1.)
        self.assertTrue(_supported(SimpleNamespace(**args)))
        for key in ("entropy_coef", "kl_coef", "kl_loss_coef", "use_kl_loss", "use_critic", "use_opd",
                    "enable_mtp_training", "attention_dropout", "recompute_loss_function", "use_opsm", "use_tis"):
            self.assertFalse(_supported(SimpleNamespace(**args, **{key: True})))
        metrics = {"loss": 0.5, "pg_loss": 0.5, "tis": 0.25, "custom": 5.}
        self.assertEqual(scored_metrics(metrics, {"packing/diagnostic_mass": [2.]}, 8),
                         {"loss": 0.5, "pg_loss": 0.5, "scored/tis": 1.})
        self.assertEqual(scored_metrics(metrics, {"packing/diagnostic_mass": [0.]}, 8),
                         {"loss": 0.5, "pg_loss": 0.5})

    def test_unknown_or_nonadditive_reducer_cannot_silently_replace_the_loss(self):
        from diyrl.long_context.reductions import prepare_update

        for args in (dict(reduction="fixed", divisor=1e-70), dict(reduction="fixed", divisor=1e80),
                     dict(reduction="rollout", weights={0: 1}), dict(reduction="weighted", weights={0: 1}, divisor=2)):
            with self.assertRaises(ValueError):
                prepare_update([0], [1], **args)


class ScheduleIntegrationTests(unittest.TestCase):
    @staticmethod
    def data():
        from types import SimpleNamespace

        rows = dict(
            rollout_ids=[11, 2, 11, 41], total_lengths=[256] * 4, response_lengths=[2, 2, 1, 0],
            loss_masks=[torch.tensor([1, 1]), torch.tensor([1, 0]), torch.tensor([1]), torch.tensor([], dtype=torch.int)],
            tokens=[torch.arange(256)] * 4, rollout_mask_sums=[3., 1., 3., 0.],
            rewards=[1., 0., 1., 0.], global_batch_sizes=[3], num_microbatches=[2],
            micro_batch_indices=[[0, 2], [1, 3]], source_names=[None] * 4,
            advantages=[torch.tensor([1., 0.]), torch.tensor([-1., 0.]), torch.zeros(1), torch.empty(0)],
            rollout_log_probs=[torch.zeros(n) for n in (2, 2, 1, 0)],
        )
        return rows, SimpleNamespace(plan=lambda lengths, ids, size, cp_size: [list(range(len(lengths)))])

    def run_schedule(self, rows, limits, *, add_remote=False):
        from types import SimpleNamespace
        from unittest.mock import patch
        from diyrl.long_context.sparse import schedule
        from diyrl.long_context.reductions import Reduction

        def combine(selected, **kwargs):
            if add_remote:
                selected[2, 0] = 1

        modules = {
            "slime.utils.distributed_utils": SimpleNamespace(get_gloo_group=lambda: None),
            "slime.backends.megatron_utils.cp_utils": SimpleNamespace(
                slice_log_prob_with_cp=lambda mask, n, r: mask
            ),
        }
        with patch.dict("sys.modules", modules), patch("diyrl.long_context.step._agree"), \
                patch("torch.distributed.all_reduce", side_effect=combine):
            return schedule(rows, limits, 3, skip=True, reduction=Reduction("token"))

    def test_postprocess_keeps_original_denominators_and_captured_lists(self):
        rows, limits = self.data()
        packs, counts = rows["micro_batch_indices"], rows["num_microbatches"]
        metrics = self.run_schedule(rows, limits)
        self.assertEqual(packs, [[1, 0]])  # Negative advantage with zero reward is active.
        self.assertEqual(counts, [1])
        self.assertEqual(rows["global_batch_sizes"], [3])
        self.assertEqual(rows["diyrl_coefficients"], (0.75,) * 4)
        self.assertEqual(rows["rollout_mask_sums"], [3., 1., 3., 0.])
        self.assertEqual(metrics["collected_targets"], 4)
        self.assertEqual(metrics["scored_targets"], 3)
        self.assertEqual(metrics["fully_masked"], 1)

    def test_distant_cp_target_keeps_whole_segment(self):
        rows, limits = self.data()
        self.run_schedule(rows, limits, add_remote=True)
        self.assertEqual(rows["micro_batch_indices"], [[1, 0, 2]])

    def test_invalid_denom_or_advantage_leaves_schedule_untouched(self):
        for field in ("rollout_mask_sums", "advantages"):
            rows, limits = self.data()
            rows[field][0] = float("nan") if field == "rollout_mask_sums" else torch.tensor([float("nan"), 1.])
            with self.assertRaises(ValueError):
                self.run_schedule(rows, limits)
            self.assertEqual(rows["micro_batch_indices"], [[0, 2], [1, 3]])

    def test_undeclared_reducer_stays_dense_and_external_loss_requires_affirmation(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from diyrl.long_context import sparse

        rows, limits = self.data()
        args = SimpleNamespace(
            context_parallel_size=2, tensor_model_parallel_size=1, pipeline_model_parallel_size=1,
            use_rollout_logprobs=True, loss_type="custom_loss", advantage_estimator="grpo", rollout_top_p=1.,
            rollout_temperature=1., diyrl_pg_contract=None, diyrl_skip_zero=True, diyrl_aggregation="native",
            global_batch_size=3, diyrl_budgets=limits, custom_loss_function_path=sparse.POLICY,
            custom_pg_loss_reducer_function_path="customer.reduce",
        )
        mpu = SimpleNamespace(get_context_parallel_world_size=lambda: 2,
                              get_data_parallel_world_size=lambda **kw: 1)
        declaration = [None]
        modules = {
            "megatron.core": SimpleNamespace(mpu=mpu),
            "slime.utils.distributed_utils": SimpleNamespace(get_gloo_group=lambda: None),
            "slime.utils.misc": SimpleNamespace(load_function=lambda _: lambda *a: declaration[0]),
            "slime.utils.timer": SimpleNamespace(Timer=SimpleNamespace),
        }
        with patch.dict("sys.modules", modules), patch("diyrl.long_context.step._agree"), \
                patch.object(sparse, "schedule") as plan:
            with self.assertLogs(sparse.logger.name, "WARNING"):
                sparse.online_update(args, rows, 1)
            plan.assert_not_called()
            self.assertEqual(rows["micro_batch_indices"], [[0, 2], [1, 3]])
            args.custom_loss_function_path = "customer.external_loss"
            args.diyrl_pg_contract = "customer.declare"
            with self.assertRaises(ValueError):
                sparse.online_update(args, rows, 1)
            declaration[0] = sparse.Reduction("fixed", divisor=8.)
            with self.assertRaises(ValueError):
                sparse.online_update(args, rows, 1)
            declaration[0] = sparse.Reduction("native")
            sparse.online_update(args, rows, 1)
            plan.assert_called_once_with(rows, limits, 3, skip=True, reduction=declaration[0], update_id=1)
