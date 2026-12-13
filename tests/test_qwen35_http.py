import unittest

from experiments.qwen35_mlx.http_probe import key, paired_metrics, parse_rows


class HttpProbeTests(unittest.TestCase):
    def test_identity_includes_order_of_prefix_and_token(self):
        self.assertNotEqual(key([1, 2]), key([2, 1]))
        a = [{"prefix_sha256": key([3]), "token": 4, "logprob": -1.}]
        for change in ({"token": 5}, {"prefix_sha256": key([3, 4])}):
            with self.assertRaises(ValueError):
                paired_metrics(a, [{**a[0], **change}])

    def test_ref_over_behavior_ppo_bounds(self):
        a = [{"prefix_sha256": key([i]), "token": 14, "logprob": -.5} for i in [1,2]]
        b = [dict(r) for r in a]
        b[1]["logprob"] = -1.5
        metrics = paired_metrics(a, b)
        self.assertEqual(metrics["signed_reference_minus_candidate"], .5)
        self.assertEqual(metrics["outside_diyrl_ppo_bounds"], .5)
        self.assertEqual(metrics["abs"]["p99"], 1)
        self.assertEqual(metrics["sequence_log_ratio"], 1)
        self.assertLess(metrics["ess_fraction"], 1.)

    def test_rejects_missing_duplicated_and_nonfinite_scores(self):
        for values in ([], [[-1,2],[-2,2]], [[float("nan"),2]], [[float("inf"),2]], [[-2,1]]):
            with self.assertRaises(ValueError):
                parse_rows(values,[2])
