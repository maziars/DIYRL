"""Check the narrow Ray manager binding against the exact Slime pin."""

import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from diyrl.gb10.compat import SLIME
from diyrl.gb10.sparse_manager import _manager_source, manager


class ManagerTests(unittest.TestCase):
    def test_pinned_source_and_mismatch(self):
        source = SLIME / "slime/ray/rollout.py"
        code = _manager_source(source)
        self.assertEqual(code.count("diyrl_dispatch"), 1)
        self.assertEqual(code.count("dispatch(self.args,"), 1)
        self.assertIn("_tensorize_rollout_data_for_training(rollout_data)", code)
        with TemporaryDirectory() as tmp:
            changed = Path(tmp) / "rollout.py"
            changed.write_bytes(source.read_bytes() + b"\n")
            with self.assertRaisesRegex(RuntimeError, "Review"):
                _manager_source(changed)

    @unittest.skipUnless(importlib.util.find_spec("ray") and importlib.util.find_spec("sglang"),
                         "Requires the pinned Slime and Ray runtime")
    def test_serialized_manager_preserves_transport_and_full_batch_size(self):
        import ray
        from diyrl.gb10.dp_packing import Limits
        from diyrl.long_context.sparse import POLICY

        args = SimpleNamespace(
            use_rollout_logprobs=True, rollout_temperature=1., rollout_top_p=1., tensor_model_parallel_size=1,
            pipeline_model_parallel_size=1, context_parallel_size=1, loss_type="custom_loss",
            custom_loss_function_path=POLICY, custom_pg_loss_reducer_function_path=None,
            use_dynamic_batch_size=True, max_tokens_per_gpu=4096, balance_data=True, balance_by_flops=False,
            hidden_size=2560, num_attention_heads=16, num_query_groups=4, kv_channels=256,
            vocab_size=248320, ffn_hidden_size=9216, num_layers=32, num_experts=None, global_batch_size=4,
            normalize_advantages=False, custom_advantage_function_path=None, diyrl_pg_contract="",
            diyrl_aggregation="fixed", diyrl_divisor=102400., diyrl_dp_limits=Limits(4096, 8192, "auto"),
            diyrl_skip_zero=True, advantage_estimator="grpo",
        )
        raw = manager().__ray_metadata__.modified_class
        cls = ray.cloudpickle.loads(ray.cloudpickle.dumps(raw))
        obj = SimpleNamespace(args=args, train_parallel_config=dict(
            dp_size=2, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1), rollout_id=17)
        data = dict(tokens=[[12]*512]*4, response_lengths=[4]*4, rollout_log_probs=[[-.01]*4]*4,
                    loss_masks=[[1]*4]*4, rollout_ids=[1,2,3,4], rollout_mask_sums=[4]*4, rewards=[0,0,1,0])
        with patch.object(ray, "put", lambda value: value):
            ranks = [b.inner for b in cls._split_train_data_by_dp(obj, data)]
        self.assertCountEqual([i for d in ranks for i in d["partition"]], range(4))
        self.assertEqual([d["global_batch_sizes"] for d in ranks], [[4], [4]])
        self.assertEqual([d["num_microbatches"] for d in ranks], [[1], [1]])
        self.assertEqual([d["diyrl_dispatch"].rank for d in ranks], [0, 1])
        self.assertEqual(sum(len(d["micro_batch_indices"][0]) for d in ranks), 1)
