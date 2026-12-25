"""Check CP=1 pack sizing and DP coordination with the pinned CPU scheduler."""

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from diyrl.gb10.dp_packing import coordinated_plan, local_plan, validate_segments


SLIME = Path(__file__).resolve().parents[1] / "upstream/slime"
RESIDENT = 24_576
EVICTED = 32_768


def plan(lengths, packs, policy="auto"):
    return local_plan(lengths, packs, resident=RESIDENT, evicted=EVICTED, policy=policy)


def schedule(lengths, rollout_ids, dp, budget):
    with patch.object(sys, "path", [str(SLIME), *sys.path]):
        from slime.utils.dp_schedule import build_dp_schedule

    args = SimpleNamespace(
        use_dynamic_batch_size=True, max_tokens_per_gpu=budget, balance_data=True,
        balance_by_flops=False, hidden_size=2560, num_attention_heads=16, num_query_groups=4,
        kv_channels=256, vocab_size=248320, ffn_hidden_size=9216, num_layers=32, num_experts=None,
    )
    topology = dict(dp_size=dp, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1)
    return build_dp_schedule(
        args, topology, lengths, global_batch_size=len(set(rollout_ids)), rollout_indices=rollout_ids,
    )


class CP1BudgetsTest(unittest.TestCase):
    def test_segment_cap_is_independent_of_resident_capacity(self):
        validate_segments([24_575, 24_576], RESIDENT)
        for length in (0, 24_577):
            with self.subTest(length=length), self.assertRaises(ValueError):
                validate_segments([32, length], RESIDENT)
        validate_segments([24_577], EVICTED)
        self.assertEqual(plan([24_577], [[0]]), [(True, 24_704)])

    def test_only_the_pack_tail_is_padded(self):
        # Padding the two segments individually would incorrectly force a spill.
        self.assertEqual(plan([12_289, 12_287], [[0, 1]]), [(False, RESIDENT)])
        self.assertEqual(plan([127, 2, 384], [[0, 1], [2]]), [(False, 256), (False, 384)])

    def test_unaligned_limits_are_rejected_before_scheduling(self):
        for resident, evicted in ((RESIDENT - 1, EVICTED), (RESIDENT, EVICTED + 1)):
            with self.subTest(resident=resident, evicted=evicted), self.assertRaises(ValueError):
                local_plan([256], [[0]], resident=resident, evicted=evicted, policy="auto")

    def test_oversized_slime_singletons_are_checked_against_actual_capacity(self):
        for length, policy in ((RESIDENT + 1, "never"), (EVICTED + 1, "auto"), (EVICTED + 1, "always")):
            with self.subTest(length=length, policy=policy):
                # Slime accepts this row as a singleton even though it exceeds its cap.
                _, packs, _, _ = schedule([length], [101], 1, RESIDENT)
                self.assertEqual(packs, [[[0]]])
                with self.assertRaises(ValueError):
                    plan([length], packs[0], policy)
        self.assertEqual(plan([RESIDENT], [[0]], "never"), [(False, RESIDENT)])
        self.assertEqual(plan([EVICTED], [[0]]), [(True, EVICTED)])
        self.assertEqual(plan([32], [[0]], "always"), [(True, 128)])

    def test_two_segments_of_one_rollout_split_before_eviction(self):
        lengths = [16_384, 16_384]
        parts, packs, counts, sizes = schedule(lengths, [89, 89], 1, RESIDENT)
        self.assertEqual((parts, counts, sizes), ([[0, 1]], [2], [1]))
        self.assertEqual(plan(lengths, packs[0]), [(False, 16_384), (False, 16_384)])
        _, wider_packs, wider_counts, wider_sizes = schedule(lengths, [89, 89], 1, EVICTED)
        self.assertEqual((wider_counts, wider_sizes), ([1], [1]))
        self.assertEqual(plan(lengths, wider_packs[0], "always"), [(True, EVICTED)])

    def test_different_dp_partitions_agree_on_the_first_required_eviction(self):
        lengths = [9_000, 16_384, 24_577, 15_500, 2_000, 16_384, 5_000]
        ids = [3, 8, 4, 7, 2, 8, 90]
        parts, packs, counts, sizes = schedule(lengths, ids, 2, RESIDENT)
        self.assertEqual(sizes, [6])
        self.assertEqual([len(rank) for rank in packs], counts * 2)
        seen, plans = [], []
        for part, rank_packs in zip(parts, packs, strict=True):
            seen.extend(part[j] for pack in rank_packs for j in pack)
            plans.append(plan([lengths[i] for i in part], rank_packs))
        self.assertCountEqual(seen, range(len(lengths)))
        self.assertNotEqual(len(parts[0]), len(parts[1]))
        spill_index = next(
            i for i, positions in enumerate(zip(*plans, strict=True))
            if any(n > RESIDENT for _, n in positions)
        )
        expected = [i >= spill_index for i in range(counts[0])]
        self.assertEqual(coordinated_plan(plans), expected)
        self.assertEqual(coordinated_plan(plans[::-1]), expected)

    def test_one_spill_is_sticky_until_the_optimizer_step(self):
        first = [(False, 128), (True, EVICTED), (False, 128)]
        second = [(False, 256), (False, 128), (False, 512)]
        self.assertEqual(coordinated_plan([first]), [False, True, True])
        self.assertEqual(coordinated_plan([second]), [False, False, False])
        self.assertEqual(coordinated_plan([second, first]), [False, True, True])
        with self.assertRaises((ValueError, RuntimeError)):
            coordinated_plan([first, second[:-1]])


class SegmentPolicyTest(unittest.IsolatedAsyncioTestCase):
    async def test_reject_keeps_original_and_mask_preserves_group(self):
        from dressage.rollout.artifacts.samples import write_sample_from_segment
        from diyrl.environments import alfworld, compact
        from diyrl.gb10.dp_packing import Limits

        segment = dict(tokens=[7] * 7, full_loss_mask=[0, 0, 1, 1, 1, 1, 1], full_logprobs=[-0.5] * 7)
        args = SimpleNamespace(context_parallel_size=1, max_tokens_per_gpu=128, diyrl_dp_limits=Limits(128, 256, "auto"),
                               diyrl_segment_limit=6, diyrl_overlength="reject")

        async def build(options, sample, params, evaluation=False):
            return write_sample_from_segment(sample, args=options, segment=segment, all_segments=[segment],
                                             session_id="a", instance_id="b", agent_response="")

        def sample():
            return SimpleNamespace(metadata={}, remove_sample=False, reward=1.0)

        def convert(options, rows):
            return dict(raw_reward=[r.reward for r in rows], processed=[(r.loss_mask, r.reward) for r in rows])

        with patch.object(alfworld, "_generate", build):
            intact = await alfworld.generate(args, sample(), {})
            self.assertEqual(len(intact.tokens), 7)
            with self.assertRaisesRegex(ValueError, "No truncation"):
                compact.filter_for_training(convert, args, [intact])
            args.diyrl_overlength = "mask"
            clipped = await alfworld.generate(args, sample(), {})
            self.assertEqual(len(clipped.tokens), 6)
            self.assertEqual(args.max_tokens_per_gpu, 128)
            self.assertTrue(clipped.metadata["truncated"])
            other = sample()
            other.tokens, other.loss_mask = [2, 4], [1]
            data = compact.filter_for_training(convert, args, [clipped, other])
            self.assertEqual(data["processed"], [([0] * 4, 0.), ([1], 1.)])
            self.assertEqual(data["raw_reward"], [1., 1.])
            self.assertEqual(clipped.reward, 1.)


class DPPreflightTests(unittest.TestCase):
    def test_rank_disagreement_and_failed_optimizer_stop_before_scoring(self):
        from diyrl.gb10.dp_packing import Limits, preflight

        args = SimpleNamespace(context_parallel_size=1, tensor_model_parallel_size=1,
                               pipeline_model_parallel_size=1, data_pad_size_multiplier=128,
                               use_distributed_optimizer=True, overlap_param_gather=False,
                               overlap_grad_reduce=False, global_batch_size=2)
        rows = dict(micro_batch_indices=[[0]], total_lengths=[128], num_microbatches=[1], global_batch_sizes=[2])
        swap = SimpleNamespace(resident=True, evicted=False)
        limits = Limits(128, 256, "auto")

        def gather(reports, report, group):
            reports[0] = report
            if report[0]:
                reports[1] = report
            else:
                identity = list(report[1])
                identity[3] = not identity[3]
                reports[1] = (None, tuple(identity), report[2])

        with patch("torch.distributed.get_world_size", return_value=2), \
                patch("torch.distributed.all_gather_object", side_effect=gather):
            with self.assertRaisesRegex(RuntimeError, "DP ranks disagree"):
                preflight(args, rows, limits, swap, None, reference=True)
            with self.assertRaisesRegex(ValueError, "logical update size"):
                preflight(args, {**rows, "global_batch_sizes": [1]}, limits, swap, None)
            swap.resident = False
            with self.assertRaisesRegex(ValueError, "Invalid optimizer"):
                preflight(args, rows, limits, swap, None)
