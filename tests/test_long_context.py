"""CPU checks against the pinned schedule and native CP mask slicer."""

import importlib.util
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from diyrl.gb10 import chunked_logprob
from diyrl.generation.hybrid_metrics import LogprobGaps, summarize
from diyrl.long_context.data import prepare
from diyrl.long_context.layout import zigzag
from diyrl.long_context.loss import score
from diyrl.long_context.online import align
from diyrl.long_context.packing import Budgets
from diyrl.long_context.step import Window

SLIME = Path(__file__).resolve().parents[1] / "upstream/slime"


class ScheduleTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(sys, "path", [str(SLIME), *sys.path]))

    def test_resident_first_even_when_one_big_pack_would_fit_evicted(self):
        limits = Budgets()
        lengths = [97499, 29002, 29511]
        self.assertEqual(limits.plan(lengths, [1, 2, 3], 3), [[0, 1], [2]])
        self.assertEqual(Budgets(78208).plan(lengths, [1, 2, 3], 3), [[0, 1, 2]])
        self.assertFalse(limits.requires_eviction([131072]))
        self.assertTrue(limits.requires_eviction([131073]))
        self.assertTrue(limits.requires_eviction([262144]))
        with self.assertRaises(ValueError):
            limits.plan([262145], [0], 1)
        with self.assertRaises(ValueError):
            Budgets(policy="never").plan([131073], [0], 1)
        with self.assertRaises(ValueError):
            Budgets(evicted=130999).plan([261998], [0], 1)

    def test_budget_after_padding_and_segment_membership(self):
        plan = Budgets(256).plan([257, 250, 249], [42, 44, 42], 2)
        self.assertEqual(plan, [[0], [2, 1]])
        with self.assertRaises(ValueError):
            Budgets().plan([260, 250, 249], [42, 44, 42], 1)
        with self.assertRaises(ValueError):
            Budgets().plan([260, 250, 249], [42, 44, 43], 2)

    def test_converter_does_not_mutate_trajectories(self):
        args = SimpleNamespace(diyrl_budgets=Budgets(), global_batch_size=1)
        fields = dict(
            tokens=[[3, 4, 5, 6]],
            response_lengths=[2],
            loss_masks=[[1, 0]],
            rollout_ids=[42],
            rollout_log_probs=[[-2.0, float("nan")]],
            rollout_mask_sums=[1],
        )
        padded = align(args, fields)
        self.assertEqual(len(fields["tokens"][0]), 4)
        self.assertEqual(padded["response_lengths"], [254])
        self.assertEqual(padded["rollout_log_probs"][0], [-2.0] + [0.0] * 253)
        self.assertEqual(padded["loss_masks"][0], [1] + [0] * 253)
        self.assertEqual(padded["rollout_mask_sums"], [1])

    def set_rank(self, rank):
        mpu = SimpleNamespace(
            get_context_parallel_rank=lambda: rank, get_context_parallel_world_size=lambda: 2
        )
        name = "slime.backends.megatron_utils.cp_utils"
        spec = importlib.util.spec_from_file_location(
            name, SLIME / "slime/backends/megatron_utils/cp_utils.py"
        )
        module = importlib.util.module_from_spec(spec)
        self.enterContext(patch.dict(sys.modules, {"megatron.core": SimpleNamespace(mpu=mpu), name: module}))
        spec.loader.exec_module(module)
        return module

    def test_target_shift_against_dense_oracle_and_gap_provenance(self):
        torch.manual_seed(13)
        hidden = torch.randn(256, 8, requires_grad=True)
        weight = torch.randn(17, 8, requires_grad=True)
        ids = torch.randint(0, 17, (217,))
        offsets = [63, 64, 65, 127, 128, 191, 192, 193]
        mask = torch.zeros(len(ids) - 1, dtype=torch.int32)
        mask[offsets] = 1
        row = dict(
            input_ids=ids,
            loss_mask=mask,
            rollout_log_probs=[-2.0] * len(mask),
            advantages=0.7,
            source_name={
                "diyrl_generation": {
                    "episode_backend": "mixed",
                    "spans": [(0, 128, "mac", 0), (128, len(mask), "cuda", 1)],
                }
            },
        )
        gold = (hidden[offsets] @ weight.T).log_softmax(-1).gather(1, ids[1:][offsets, None]).flatten()
        ref_grads = torch.autograd.grad(gold.sum(), (hidden, weight))
        ranks = []
        for rank in (0, 1):
            cp = self.set_rank(rank)
            batch, _ = prepare([row], "rl", Budgets(), device="cpu")
            batch["unconcat_tokens"] = batch["tokens"]
            full = torch.nn.functional.pad(mask, (0, 256 - len(mask)))
            batch["full_loss_masks"] = zigzag(full, [256], rank)[None]
            with patch.dict(chunked_logprob._STASH, weight=weight):
                scores = score(batch, zigzag(hidden, [256], rank)[None], entropy=True)
            gaps = LogprobGaps()
            gaps.observe(batch, scores["log_probs"])
            ranks.append(gaps.arrays())
            scores["log_probs"][0].sum().backward()
            reducer = cp.get_sum_of_sample_mean(
                [256], [255], batch["loss_masks"], calculate_per_token_loss=True
            )
            self.assertAlmostEqual(
                float(reducer(batch["advantages"][0])), 0.7 * int(batch["full_loss_masks"].sum()), places=5
            )
        for ref, actual in zip(ref_grads, (hidden.grad, weight.grad), strict=True):
            torch.testing.assert_close(actual, ref, atol=2e-6, rtol=2e-6)
        metrics, episodes = summarize(ranks)
        self.assertEqual(metrics["overall"]["tokens"], len(offsets))
        self.assertAlmostEqual(
            metrics["overall"]["mean_abs"], float((gold.detach() + 2).abs().mean()), places=5
        )
        self.assertEqual([episodes[0][k] for k in ("mac_tokens", "dgx_tokens")], [4, 4])

    def test_segment_ids_cannot_collide_with_implicit_ones(self):
        self.set_rank(0)
        base = dict(input_ids=[2, 3], labels=[-100, 3])
        for ids in ((1, None), (True, 1), (False, "foo")):
            with self.assertRaisesRegex(ValueError, "rollout_id"):
                prepare([dict(base, rollout_id=i) for i in ids], "sft", Budgets(), device="cpu")
        with self.assertRaisesRegex(ValueError, "rollout_id"):
            prepare([dict(base, rollout_id=1), base], "sft", Budgets(), device="cpu")

    def test_empty_rank_and_distinct_sft_labels(self):
        self.set_rank(1)
        batch, _ = prepare(
            [dict(input_ids=[2, 3, 4], labels=[-100, 1, -100])], "sft", Budgets(), device="cpu"
        )
        self.assertEqual(batch["targets"][0][0].item(), 1)
        batch["unconcat_tokens"] = batch["tokens"]
        batch["full_loss_masks"] = torch.zeros((1, 128))
        x = torch.randn(1, 128, 4, requires_grad=True)
        w = torch.randn(5, 4, requires_grad=True)
        with patch.dict(chunked_logprob._STASH, weight=w):
            score(batch, x)["log_probs"][0].sum().backward()
        self.assertEqual(x.grad.count_nonzero().item() + w.grad.count_nonzero().item(), 0)


class WindowTests(unittest.TestCase):
    @patch("diyrl.long_context.step._agree")
    def test_generation_spill_and_both_accumulation_orders(self, agree):
        class Swap:
            def __init__(self, resident):
                self.resident, self.evicted = resident, not resident

            def evict(self, optimizer):
                self.resident, self.evicted = False, True
                return {}

            def reload(self):
                self.resident, self.evicted = True, False
                return {"verified": True}

        for resident in (True, False):
            for order in ([True, False], [False, True], [True, True]):
                events = []
                window = Window(Swap(resident), None, None, lambda name, **kw: events.append(name))
                for item in order:
                    window.before(item)
                window.finish()
                self.assertEqual(events, (["evict"] if resident else []) + ["reload"])
                self.assertTrue(window.swap.resident)
                with self.assertRaises(RuntimeError):
                    window.finish()


class InputContract(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.enterContext(patch.object(sys, "path", [str(SLIME), str(SLIME.parent / "dressage"), *sys.path]))

    async def test_dressage_preserves_an_oversized_singleton(self):
        from dressage.rollout.artifacts.samples import write_sample_from_segment
        from diyrl.environments import alfworld

        n = 131073
        segment = {"tokens": [4] * n, "full_logprobs": [-1.0] * n, "full_loss_mask": [0] * (n - 1) + [1]}

        async def build(args, sample, params, evaluation=False):
            return write_sample_from_segment(
                sample,
                args=args,
                segment=segment,
                all_segments=[segment],
                session_id="test",
                instance_id="one",
                agent_response="",
            )

        args = SimpleNamespace(diyrl_static_context=True, max_tokens_per_gpu=65536, context_parallel_size=2)
        with patch.object(alfworld, "_generate", build):
            sample = await alfworld.generate(args, SimpleNamespace(metadata={}), {})
        self.assertEqual(len(sample.tokens), n)
        self.assertEqual(sample.loss_mask, [1])
        self.assertNotIn("truncated", sample.metadata)
        self.assertEqual(args.max_tokens_per_gpu, 65536)

    def test_cp1_control_respects_the_local_limit(self):
        limits = Budgets(256, 512)
        self.assertEqual(limits.plan([168, 131], [1, 2], 2, 1), [[0], [1]])
        self.assertEqual(limits.plan([168, 131], [1, 2], 2, 2), [[0, 1]])
        self.assertTrue(limits.requires_eviction([258], 1))
        with self.assertRaises(ValueError):
            limits.plan([513], [2], 1, 1)

    def test_cursor_rejects_modified_or_reordered_prefix(self):
        from tempfile import TemporaryDirectory
        from diyrl.long_context.program import program, save_cursor, verify

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "rows.jsonl"
            a, b = '{"objective":"sft","rows":[]}', '{"objective":"rl","rows":[]}'
            path.write_text(a + "\n" + b + "\n")
            digest, _ = next(program(path))
            save_cursor(tmp, 1, digest)
            self.assertEqual(verify(path, 1, tmp)[0], 2)
            path.write_text(b + "\n" + a + "\n")
            with self.assertRaisesRegex(ValueError, "prefix"):
                verify(path, 1, tmp)
