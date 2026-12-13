import importlib.util
import unittest

from experiments.qwen35_mlx.native_probe import chunks, compare, fork_state, verify_canonical


class NativeProbeTests(unittest.TestCase):
    def test_canonical_grid(self):
        self.assertEqual(chunks(511, 256), [256, 255])
        self.assertEqual(chunks(512, 256), [256, 256])
        self.assertEqual(chunks(513, 256), [256, 256, 1])
        self.assertEqual(chunks(0, 256), [])
        for length, step in ((-1, 1), (1, 0)):
            with self.assertRaises(ValueError):
                chunks(length, step)

    def test_acceptance_requires_proven_reuse_and_numerical_agreement(self):
        row = {"case": "aligned-prefill", "reused_tokens": 0, "nan": 0, "inf": 0,
               "greedy_sequence_agrees": True, "abs_nats": {"max": 0., "p99": 0.}}
        cases = [{"history_tokens": 8, "comparisons": [row]}]
        with self.assertRaisesRegex(ValueError, "No eligible"):
            verify_canonical(cases)
        row["reused_tokens"] = 4
        verify_canonical(cases)
        row["abs_nats"]["p99"] = .0001
        with self.assertRaisesRegex(ValueError, "regression"):
            verify_canonical(cases)

    @unittest.skipUnless(importlib.util.find_spec("numpy"), "requires NumPy")
    def test_metrics_pair_the_exact_token_and_report_nonfinite(self):
        import numpy as np

        a, b = [[1, 2], [1, 2]], [[0, 2], [0, 2]]
        r = compare(a, b, [1, 0])
        self.assertEqual(r["top1_agreement"], 1)
        self.assertAlmostEqual(r["selected_reference"][0] - r["selected_reference"][1], 1)
        self.assertAlmostEqual(r["max_abs_logit"], 1)
        self.assertGreater(r["mean_kl_reference_to_candidate"], 0)
        self.assertEqual(compare([[np.inf, 1]], [[1, 0]], [1])["inf"], 1)
        self.assertEqual(compare(a, a, [1, 0])["abs_nats"]["max"], 0)
        with self.assertRaises(ValueError):
            compare(a, b, [1])

    @unittest.skipUnless(importlib.util.find_spec("mlx_lm"), "requires Apple Silicon with mlx-lm")
    def test_paired_snapshot_isolation_and_dtype(self):
        import mlx.core as mx
        from mlx_lm.models.cache import ArraysCache, KVCache

        recurrent, kv = ArraysCache(2), KVCache()
        recurrent[0] = mx.ones((1, 3, 16), mx.bfloat16)
        recurrent[1] = mx.ones((1, 2, 16, 16), mx.float32)
        t = mx.ones((1, 2, 32, 16), mx.bfloat16)
        kv.update_and_fetch(t, t)
        aux_copy, kv_copy = fork_state([recurrent, kv])
        kv_copy.trim(1)
        kv_copy.update_and_fetch(t[:, :, :1] * 2, t[:, :, :1] * 3)
        aux_copy[0][:] = 0
        aux_copy[1][:] = 0
        self.assertEqual(kv.offset, 32)
        self.assertEqual(kv.keys_and_values()[0][0, 0, -1, 0].item(), 1)
        self.assertEqual(recurrent[0].min().item(), 1)
        self.assertEqual(recurrent[1].min().item(), 1)
        self.assertEqual(aux_copy[1].dtype, mx.float32)
        self.assertEqual(kv_copy.keys.dtype, mx.bfloat16)
