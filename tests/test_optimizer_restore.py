from types import SimpleNamespace
import unittest

import torch

from diyrl.gb10 import optimizer_restore


class CopyingAdam(torch.optim.Optimizer):
    """Model the pinned TE loader's extra copy using small CPU tensors."""

    def __init__(self, parameter):
        super().__init__([parameter], {"lr": 0.01, "step": 0})
        self.master_weights = self.capturable = self.use_decoupled_grad = False
        self.store_param_remainders = False
        self.exp_avg_dtype = self.exp_avg_sq_dtype = torch.float32
        self.name_to_dtype_map = {"exp_avg": torch.float32, "exp_avg_sq": torch.float32}
        self.stock_loads = 0

    def load_state_dict(self, state_dict):
        self.stock_loads += 1
        super().load_state_dict(state_dict)
        for param, moments in self.state.items():
            self.state[param] = {name: value.clone() for name, value in moments.items()}


class DistributedAdam:
    def __init__(self, param):
        self.optimizer = CopyingAdam(param)
        self.config = SimpleNamespace(use_precision_aware_optimizer=False)
        self.ddp_config = SimpleNamespace(use_megatron_fsdp=False)
        self.sources = []

    def sharded_state_dict(self, model, *, is_loading, metadata):
        self.load_state_dict(model)

    def load_state_dict(self, checkpoint):
        param = self.optimizer.param_groups[0]["params"][0]
        state = self.optimizer.state_dict()
        # Megatron allocates private placeholders or retrieves the live state,
        # then copies checkpoint data into those buffers in a separate step.
        state_dict_state = state["state"] or {
            0: {key: torch.empty_like(param) for key in ("exp_avg", "exp_avg_sq")}
        }
        state_dict_param_groups = [{**state["param_groups"][0], "step": checkpoint["step"]}]
        self.sources.append(state_dict_state[0].copy())
        self.optimizer.load_state_dict({"state": state_dict_state, "param_groups": state_dict_param_groups})
        for name, value in checkpoint["moments"].items():
            self.optimizer.state[param][name].copy_(value)


def checkpoint(param):
    return {"step": 9, "moments": {"exp_avg": torch.full_like(param, 2), "exp_avg_sq": torch.full_like(param, 5)}}


class OptimizerRestoreTests(unittest.TestCase):
    def exercise(self, *, sharding="dp_reshardable", add_hook=False, abort=False):
        param = torch.nn.Parameter(torch.ones(6))
        part = DistributedAdam(param)
        source = checkpoint(param)
        seen = []
        if add_hook:
            part.optimizer.register_load_state_dict_post_hook(lambda opt: seen.append(opt))

        def native_load(model, optimizer, scheduler, ctx, skip):
            optimizer.sharded_state_dict(model, is_loading=True, metadata={"distrib_optim_sharding_type": sharding})
            if abort:
                raise LookupError("restore interrupted")
            optimizer.load_state_dict(model)
            return 9, 0

        module = SimpleNamespace(load_checkpoint=native_load)
        optimizer_restore._install_for_load(module, DistributedAdam, CopyingAdam)
        if abort:
            with self.assertRaisesRegex(LookupError, "restore interrupted"):
                module.load_checkpoint(source, part, None, {}, False)
        else:
            self.assertEqual(module.load_checkpoint(source, part, None, {}, False), (9, 0))
        self.assertNotIn("load_state_dict", vars(part.optimizer))
        self.assertNotIn("sharded_state_dict", vars(part))
        return param, part, source, seen

    def test_internal_restore_reuses_storage_and_keeps_checkpoint_independent(self):
        param, part, source, _ = self.exercise()
        self.assertEqual(part.optimizer.stock_loads, 0)
        self.assertEqual(part.optimizer.param_groups[0]["step"], 9)
        for name, value in part.optimizer.state[param].items():
            self.assertTrue(torch.equal(value, source["moments"][name]))
            self.assertNotEqual(value.data_ptr(), source["moments"][name].data_ptr())
            self.assertEqual([row[name].data_ptr() for row in part.sources], [value.data_ptr()] * 2)

    def test_other_sharding_and_user_hooks_keep_stock_load_behavior(self):
        for config in ({"sharding": "fully_reshardable"}, {"add_hook": True}):
            with self.subTest(config=config):
                param, part, _, seen = self.exercise(**config)
                self.assertEqual(part.optimizer.stock_loads, 2)
                value = part.optimizer.state[param]["exp_avg"]
                self.assertNotEqual(value.data_ptr(), part.sources[-1]["exp_avg"].data_ptr())
                if config.get("add_hook"):
                    self.assertEqual(seen, [part.optimizer] * 2)

    def test_direct_load_after_failure_keeps_external_state_independent(self):
        param, part, source, _ = self.exercise(abort=True)
        saved = {"state": {0: source["moments"]}, "param_groups": [{"params": [0], "step": 3, "lr": 0.02}]}
        part.optimizer.load_state_dict(saved)
        part.optimizer.state[param]["exp_avg"].zero_()
        self.assertTrue(torch.equal(source["moments"]["exp_avg"], torch.full_like(param, 2)))
        self.assertEqual(part.optimizer.param_groups[0]["step"], 3)
        self.assertEqual(part.optimizer.stock_loads, 1)

    def test_caller_supplied_state_still_copies_inside_resume(self):
        param = torch.nn.Parameter(torch.ones(6))
        part = DistributedAdam(param)
        source = checkpoint(param)

        def native_load(model, optimizer, scheduler, ctx, skip):
            optimizer.sharded_state_dict(model, is_loading=True, metadata={"distrib_optim_sharding_type": "dp_reshardable"})
            optimizer.optimizer.load_state_dict({"state": {0: source["moments"]}, "param_groups": [{"params": [0]}]})

        module = SimpleNamespace(load_checkpoint=native_load)
        optimizer_restore._install_for_load(module, DistributedAdam, CopyingAdam)
        module.load_checkpoint(source, part, None, {}, False)
        self.assertEqual(part.optimizer.stock_loads, 1)
        self.assertNotEqual(part.optimizer.state[param]["exp_avg"].data_ptr(), source["moments"]["exp_avg"].data_ptr())

    def test_alternate_or_shared_moment_storage_falls_back(self):
        param = torch.nn.Parameter(torch.ones(6))
        inner = CopyingAdam(param)
        good = checkpoint(param)["moments"]
        saved = {"state": {0: good}, "param_groups": inner.state_dict()["param_groups"]}
        self.assertEqual(optimizer_restore._can_reuse(inner, saved), param.nbytes * 2)
        invalid_states = (
            good["exp_avg"].half(), torch.empty(7)[:6], torch.empty(7)[1:], torch.empty(6).reshape(2, 3),
            good["exp_avg_sq"], param.detach(), torch.frombuffer(bytearray(24), dtype=torch.float32),
        )
        for invalid in invalid_states:
            with self.subTest(dtype=invalid.dtype, shape=invalid.shape):
                saved["state"][0] = {**good, "exp_avg": invalid}
                self.assertEqual(optimizer_restore._can_reuse(inner, saved), 0)

    def test_ordinary_fresh_start_and_other_optimizer_precisions_use_existing_path(self):
        self.assertIsNone(optimizer_restore.configure(SimpleNamespace(use_checkpoint_opt_param_scheduler=False)))
        param = torch.nn.Parameter(torch.ones(6))
        for attribute, value in (("capturable", True), ("use_decoupled_grad", True),
                                 ("store_param_remainders", True), ("exp_avg_sq_dtype", torch.bfloat16)):
            with self.subTest(attribute=attribute):
                opt = CopyingAdam(param)
                setattr(opt, attribute, value)
                saved = {"state": {0: checkpoint(param)["moments"]}, "param_groups": opt.state_dict()["param_groups"]}
                self.assertEqual(optimizer_restore._can_reuse(opt, saved), 0)

    def test_changed_or_absent_implementation_uses_stock_loader(self):
        self.assertFalse(optimizer_restore._matches_source_pins(DistributedAdam, CopyingAdam))
        incomplete = SimpleNamespace(load_state_dict=CopyingAdam.load_state_dict, set_scaled_state=object())
        self.assertFalse(optimizer_restore._matches_source_pins(DistributedAdam, incomplete))
