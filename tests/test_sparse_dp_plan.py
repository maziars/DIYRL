"""CPU checks of CP=1 transport membership, learner work and full-update weights."""

from collections import Counter
from datetime import timedelta
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist

from diyrl.gb10.dp_packing import Limits
from diyrl.long_context.dp_schedule import attach, check_local, plan
from diyrl.long_context.reductions import Reduction


SLIME = Path(__file__).resolve().parents[1] / "upstream/slime"
LIMITS = Limits(24_576, 32_768, "auto")


def update(ids, lengths, values, masks=None):
    masks = masks if masks is not None else [[1, 0, 1] for _ in ids]
    totals = Counter()
    for rid, mask in zip(ids, masks, strict=True):
        totals[rid] += sum(mask)
    return dict(
        rollout_ids=ids, total_lengths=lengths, rewards=values,
        loss_masks=masks, response_lengths=list(map(len, masks)),
        rollout_mask_sums=[totals[rid] for rid in ids],
    )


def local_rows(data, indices):
    rows = {key: [values[i] for i in indices] for key, values in data.items()}
    rows["loss_masks"] = [torch.tensor(m, dtype=torch.int32) for m in rows["loss_masks"]]
    rows["rollout_mask_sums"] = torch.tensor(rows["rollout_mask_sums"], dtype=torch.float32)
    return rows


def _rank_check(rank, url, data, tickets):
    """One stale or changed assignment must stop both learners before model collectives."""
    from diyrl.long_context.dp_schedule import learner_update

    args = SimpleNamespace(diyrl_dp_dispatch=True, diyrl_aggregation="native", diyrl_divisor=None,
                           diyrl_skip_zero=True, global_batch_size=2, diyrl_pg_contract=None,
                           custom_loss_function_path="client.loss", custom_pg_loss_reducer_function_path=None)
    mocks = {
        "slime.utils.distributed_utils": SimpleNamespace(get_gloo_group=lambda: dist.group.WORLD),
        "slime.utils.timer": SimpleNamespace(Timer=SimpleNamespace),
        "slime.backends.megatron_utils.cp_utils": SimpleNamespace(slice_log_prob_with_cp=lambda x, n, r: x),
        "megatron.core": SimpleNamespace(mpu=SimpleNamespace(get_data_parallel_rank=lambda **_: rank)),
    }
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=2, timeout=timedelta(seconds=30))
    try:
        with patch.dict(sys.modules, mocks):
            ticket = tickets[rank]
            for failure in ("different-advantage", "wrong-update", "different-divisor", None):
                fields = local_rows(data, ticket.indices)
                fields.update(diyrl_dispatch=ticket, micro_batch_indices=[list(p) for p in ticket.packs],
                              num_microbatches=[1], global_batch_sizes=[2], rollout_log_probs=[torch.zeros(3)])
                fields["advantages"] = [torch.full((3,), fields["rewards"][0])]
                if failure == "different-advantage" and rank == 1:
                    fields["advantages"][0].fill_(1.)
                args.diyrl_pg_contract = "client.contract"
                local = None if failure == "different-divisor" and rank == 1 else Reduction(final_at_conversion=True)
                try:
                    with patch("diyrl.long_context.sparse.declaration", return_value=(local, "")):
                        learner_update(args, fields, 14 if failure == "wrong-update" and rank == 1 else 13)
                except RuntimeError as exc:
                    if not failure or "disagree" not in str(exc):
                        raise
                else:
                    if failure or fields["packing/scored_segments"] != [1]:
                        raise AssertionError("Learner accepted an invalid plan or lost a contributing segment")
    finally:
        dist.destroy_process_group()


class SparseDPPlanTests(unittest.TestCase):
    @unittest.skipUnless(dist.is_gloo_available(), "Gloo is required")
    def test_both_learners_reject_a_single_rank_disagreement(self):
        data = update([31, 32], [512, 512], [1., 0.])
        data["rollout_log_probs"] = [[0.] * 3] * 2
        tickets = self.schedule(data, update_id=13)
        with tempfile.TemporaryDirectory() as root:
            torch.multiprocessing.spawn(_rank_check, args=(f"file://{root}/sync", data, tickets), nprocs=2)

    def setUp(self):
        self.enterContext(patch.object(sys, "path", [str(SLIME), *sys.path]))

    def schedule(self, data, *, dp=2, skip=True, limits=LIMITS, **kwargs):
        args = SimpleNamespace(
            global_batch_size=len(set(data["rollout_ids"])),
            use_dynamic_batch_size=True, max_tokens_per_gpu=limits.pack_limit,
            balance_data=True, balance_by_flops=False, hidden_size=2560,
            num_attention_heads=16, num_query_groups=4, kv_channels=256,
            vocab_size=248320, ffn_hidden_size=9216, num_layers=32, num_experts=None,
        )
        return plan(args, data, dp, limits, skip=skip, **kwargs)

    def check_assignment(self, data, tickets, expected, *, skip=True, flags=None):
        n = len(data["rollout_ids"])
        size = len(set(data["rollout_ids"]))
        self.assertCountEqual([i for t in tickets for i in t.indices], range(n))
        self.assertEqual(len({len(t.packs) for t in tickets}), 1)
        self.assertEqual(len({t.fingerprint for t in tickets}), 1)
        seen = []
        for ticket in tickets:
            self.assertTrue(ticket.indices)
            self.assertTrue(ticket.packs)
            self.assertEqual(ticket.metrics, tickets[0].metrics)
            rows = local_rows(data, ticket.indices)
            actual = ([(any(m) and v != 0, v != 0) for m, v in zip(rows["loss_masks"], rows["rewards"], strict=True)]
                      if flags is None else [flags[i] for i in ticket.indices])
            check_local(ticket, rows, actual, skip=skip)
            # The upstream iterator captured these exact references before the hook.
            packs, counts = [[-1]], [-1]
            rows.update(micro_batch_indices=packs, num_microbatches=counts, global_batch_sizes=[size])
            attach(ticket, rows)
            self.assertIs(rows["micro_batch_indices"], packs)
            self.assertIs(rows["num_microbatches"], counts)
            self.assertEqual(rows["global_batch_sizes"], [size])
            self.assertEqual(counts, [len(ticket.packs)])
            self.assertEqual(packs, list(map(list, ticket.packs)))
            self.assertEqual(rows.get("diyrl_coefficients"), ticket.weights)
            self.assertEqual(rows["packing/collected_rollouts"], [size])
            self.assertEqual(rows["packing/scored_segments"], [len(expected)])
            for batch in packs:
                for j in batch:
                    self.assertIn(j, range(len(ticket.indices)))
                    seen.append(ticket.indices[j])
        self.assertCountEqual(seen, expected)

    def test_rloo_keeps_negative_attempts_and_full_group_denominators(self):
        # One positive attempt, two failures and a masked failure. The latter
        # still contributes to the other three leave-one-out baselines.
        rewards = [0, 1, 0, 0]
        adv = [r - (sum(rewards) - r) / 3 for r in rewards]
        data = update(
            [91, 7, 404, 7, 11, 44, 67, 12, 71],
            [800, 4500, 700, 4000, 2000, 1200, 4400, 6000, 200],
            [adv[0], adv[1], adv[2], adv[1], adv[3], 0, 0, 0, 0],
            [[1, 0, 1], [1, 1], [0, 0], [1, 0], [1], [0], [1], [1], [1]],
        )
        sparse = self.schedule(data)
        self.check_assignment(data, sparse, [0, 1, 3, 4])
        stats = sparse[0].metrics
        self.assertEqual((stats["collected_rollouts"], stats["scored_rollouts"]), (8, 3))
        self.assertEqual((stats["collected_targets"], stats["scored_targets"]), (9, 6))
        self.assertEqual((stats["zero_advantage"], stats["fully_masked"], stats["both_zero_and_masked"]), (4, 2, 1))
        self.assertAlmostEqual(stats["diagnostic_mass"], 3)
        self.check_assignment(data, self.schedule(data, skip=False), range(9), skip=False)

    def test_weights_use_global_rows_even_when_a_sibling_segment_is_skipped(self):
        data = update([91, 47, 309, 47], [15000, 15000, 200, 300], [1., -1., 0., 0.],
                      [[1, 1], [1, 1], [1, 1, 1], [1, 1, 1]])
        # Deliberately different prompt-level diagnostic denominators.
        data["rollout_mask_sums"] = [4., 8., 4., 8.]
        for reduction, expected in (
            (Reduction("rollout"), [1/2, 1/5, 1/3, 1/5]),
            (Reduction("fixed", divisor=8), [1/8] * 4),
            (Reduction("token"), [3/10] * 4),
            (Reduction("weighted", weights={91: 2, 47: 1, 309: 1}), [3/4, 3/20, 1/4, 3/20]),
        ):
            with self.subTest(reduction=reduction):
                tickets = self.schedule(data, reduction=reduction)
                self.check_assignment(data, tickets, [0, 1])
                for ticket in tickets:
                    for i, weight in zip(ticket.indices, ticket.weights, strict=True):
                        self.assertAlmostEqual(weight, expected[i])
                    self.assertAlmostEqual(ticket.metrics["diagnostic_mass"], 0.75)

    def test_uneven_row_counts_share_one_step_and_preserve_packed_work(self):
        data = update([9, 1, 5, 6, 4, 7], [24_576, 519, 719, 200, 900, 50], [1, -1, 1, 1, -1, 0])
        tickets = self.schedule(data)
        self.check_assignment(data, tickets, range(5))
        self.assertCountEqual([len(batch) for t in tickets for batch in t.packs], [1, 4])
        for ticket in tickets:
            for batch in ticket.packs:
                total = sum(data["total_lengths"][ticket.indices[j]] for j in batch)
                self.assertLessEqual((total + 127) // 128 * 128, LIMITS.resident)

    def test_three_indivisible_active_packs_align_with_one_padding_slot(self):
        data = update([1, 2, 3, 4], [20000] * 4, [1., -1., 1., 0.])
        tickets = self.schedule(data)
        self.check_assignment(data, tickets, [0, 1, 2])
        self.assertCountEqual([len(batch) for t in tickets for batch in t.packs], [1, 1, 1, 0])

    def test_one_or_zero_survivors_keep_every_original_receipt(self):
        for values, masks, kept in (
            ([0., -1e-8, 0., 0.], [[1]] * 4, [1]),
            ([0.] * 4, [[1]] * 4, []),
            ([1., 1., -1., -1.], [[0]] * 4, []),
        ):
            with self.subTest(values=values, masks=masks):
                data = update([66, 9, 4, 71], [1000, 1500, 150, 107], values, masks)
                tickets = self.schedule(data, reduction=Reduction("fixed", divisor=8))
                self.check_assignment(data, tickets, kept)
                self.assertEqual(sum(t.packs == ((),) for t in tickets), 2 - len(kept))
                self.assertEqual(tickets[0].metrics["padding_only"], int(not kept))

    def test_local_actor_preserves_partition_order_and_uses_final_token_flags(self):
        data = update([91, 3, 44, 3], [500, 700, 650, 900], [0., 1., 0., 1.])
        flags = [(True, True), (False, True), (False, False), (True, True)]
        tickets = self.schedule(data, dp=1, local_flags=flags, reduction=Reduction("rollout"))
        self.assertEqual(tickets[0].indices, tuple(range(4)))
        self.check_assignment(data, tickets, [0, 3], flags=flags)
        self.assertEqual(tickets[0].weights, (0.5, 0.25, 0.5, 0.25))

    def test_reject_different_final_eligibility_and_same_count_mask_edits(self):
        data = update([31, 10, 43, 40], [700] * 4, [1., -1., 1., 0.])
        tickets = self.schedule(data, update_id=7)
        ticket = tickets[0]
        rows = local_rows(data, ticket.indices)
        flags = [(v != 0, v != 0) for v in rows["rewards"]]
        check_local(ticket, rows, flags, skip=True)
        with self.assertRaises(ValueError):
            check_local(ticket, rows, [(False, False)] * len(flags), skip=True)
        rows["loss_masks"][0] = torch.tensor([0, 1, 1])
        with self.assertRaises(ValueError):
            check_local(ticket, rows, flags, skip=True)
        self.assertNotEqual(ticket.fingerprint, self.schedule(data, update_id=8)[0].fingerprint)
        data["loss_masks"][ticket.indices[0]] = [0, 1, 1]
        self.assertNotEqual(ticket.fingerprint, self.schedule(data, update_id=7)[0].fingerprint)

    def test_validate_inputs_even_for_zero_contributions(self):
        valid = update([1, 2, 3, 4], [512] * 4, [1., -1., 0., 0.])
        for bad in (
            dict(rewards=[1., -1., 0., float("nan")]),
            dict(rollout_mask_sums=[1., 1., 0., -1.]),
            dict(loss_masks=[[1, 0, 1]] * 3 + [[2, 0, 0]]),
            dict(response_lengths=[3, 3, 3, 1]),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.schedule({**valid, **bad})

    def test_tampered_payload_or_reduction_is_rejected(self):
        from dataclasses import replace

        data = update([3, 7, 5, 10], [512] * 4, [1., -1., 0., 0.])
        data.update(tokens=[[i] * 512 for i in range(4)], rollout_log_probs=[[-2.] * 3] * 4)
        ticket = self.schedule(data, reduction=Reduction("token"))[0]
        rows = local_rows(data, ticket.indices)
        flags = [(v != 0, v != 0) for v in rows["rewards"]]
        check_local(ticket, rows, flags, skip=True)
        with self.assertRaises(ValueError):
            check_local(replace(ticket, weights=tuple(0. for _ in ticket.indices)), rows, flags, skip=True)
        rows["tokens"][0] = [123] * 512
        with self.assertRaises(ValueError):
            check_local(ticket, rows, flags, skip=True)

    def test_global_executed_lengths_include_rank_padding(self):
        data = update([1, 2], [129, 444], [0., -1.])
        first, second = self.schedule(data)
        self.assertEqual(first.executed_lengths, second.executed_lengths)
        self.assertEqual(sum(first.executed_lengths), 512 + 128)
        self.assertEqual(first.metrics["real_positions"], 444)
        self.assertEqual(first.metrics["processed_positions"], 640)

    def test_early_eligibility_requires_final_scalars(self):
        from diyrl.long_context.sparse import POLICY, declaration

        args = SimpleNamespace(rollout_temperature=1, rollout_top_p=1, tensor_model_parallel_size=1,
                               pipeline_model_parallel_size=1, use_rollout_logprobs=True, loss_type="custom_loss",
                               advantage_estimator="grpo", custom_loss_function_path=POLICY,
                               custom_pg_loss_reducer_function_path=None, diyrl_aggregation="native",
                               diyrl_divisor=None, diyrl_pg_contract="", normalize_advantages=False,
                               custom_advantage_function_path=None)
        data = {"rollout_log_probs": [[-2.]]}
        contract = [Reduction("native")]
        misc = SimpleNamespace(load_function=lambda name: lambda *_: contract[0])
        with patch.dict(sys.modules, {"slime.utils.misc": misc}):
            self.assertIsNotNone(declaration(args, data, early=True)[0])
            args.normalize_advantages = True
            self.assertIsNone(declaration(args, data, early=True)[0])
            args.normalize_advantages = False
            args.custom_loss_function_path = "client.checked_loss"
            args.diyrl_pg_contract = "client.declare"
            self.assertIsNone(declaration(args, data, early=True)[0])
            contract[0] = Reduction("native", final_at_conversion=True)
            self.assertIsNotNone(declaration(args, data, early=True)[0])

    def test_learner_fails_closed_on_missing_misrouted_and_stale_dispatch(self):
        from diyrl.long_context.dp_schedule import learner_update

        data = update([31, 32], [512, 512], [1., 0.])
        ticket, other = self.schedule(data, update_id=123)
        args = SimpleNamespace(diyrl_dp_dispatch=True, diyrl_aggregation="native", diyrl_divisor=None,
                               diyrl_skip_zero=True, global_batch_size=2, diyrl_pg_contract=None,
                               custom_loss_function_path="client.loss", custom_pg_loss_reducer_function_path=None)
        mock = {
            "slime.utils.distributed_utils": SimpleNamespace(get_gloo_group=lambda: None),
            "slime.utils.timer": SimpleNamespace(Timer=SimpleNamespace),
            "megatron.core": SimpleNamespace(mpu=SimpleNamespace(get_data_parallel_rank=lambda **_: 0)),
        }
        with patch.dict(sys.modules, mock), patch("diyrl.long_context.step._agree"), \
                patch("diyrl.long_context.sparse._local", return_value=([], torch.tensor([[1, 1]]))):
            with self.assertRaisesRegex(ValueError, "Missing DP"):
                learner_update(args, {}, 123)
            for target, step in ((ticket, 124), (other, 123)):
                fields = local_rows(data, target.indices)
                fields.update(diyrl_dispatch=target, micro_batch_indices=[list(p) for p in target.packs],
                              num_microbatches=[1], global_batch_sizes=[2])
                with self.assertRaisesRegex(ValueError, "stale"):
                    learner_update(args, fields, step)
