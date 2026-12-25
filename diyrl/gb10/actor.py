"""The DIYRL actor for the pinned Slime Megatron backend."""

import logging
import os
from pathlib import Path
from types import SimpleNamespace

import torch
from slime.backends.megatron_utils import actor as upstream

from . import compat
from .masters import materialize
from .virtual_ref import ActorBackup

logger = logging.getLogger(__name__)


class SparkActor(upstream.MegatronTrainRayActor):
    def init(self, args, role, with_ref=False, with_opd_teacher=False):
        # The pinned actor constructs its backuper inline, before loading the
        # reference. Scope the factory to that call in this single-actor worker.
        if getattr(args, "diyrl_dp_limits", None):
            compat.check_learner()
        compat.check(compat.ACTOR, upstream)
        compat.check("slime/utils/tensor_backper.py")
        if role != "actor" or args.offload_train or args.keep_old_actor or with_opd_teacher:
            raise ValueError("DIYRL requires a resident actor with no teacher or old-actor copy")
        logger.info("Using pinned Slime actor %s at %s", compat.SOURCE[compat.ACTOR], upstream.__file__)

        def create(source_getter, single_tag):
            if single_tag is not None:
                raise RuntimeError("Slime requested a different actor backup layout")
            return ActorBackup(source_getter, self.restore_masters)

        original = upstream.TensorBackuper
        upstream.TensorBackuper = SimpleNamespace(create=create)
        try:
            start = super().init(args, role, with_ref, with_opd_teacher)
        finally:
            upstream.TensorBackuper = original
        if not isinstance(self.weights_backuper, ActorBackup):
            raise TypeError("Slime did not construct the DIYRL actor backup")
        # A reference load or a resumed optimizer can leave stale BF16 weights
        # in the live model. Materialize before *any* policy publication.
        if getattr(args, "diyrl_static_context", False):
            from .chunked_logprob import _install_passthrough
            from .optimizer_swap import OptimizerSwap
            from diyrl.generation.hybrid_metrics import install

            install()
            _install_passthrough(self.model, required=True)
            self.phase_swap = OptimizerSwap(Path(os.environ["LOG_DIR"]) / "phase-swap" / f"rank-{args.rank}")
        elif getattr(args, "diyrl_dp_limits", None):
            from .optimizer_swap import OptimizerSwap

            self.phase_swap = OptimizerSwap(Path(os.environ["LOG_DIR"]) / "phase-swap" / f"rank-{args.rank}")
        self.restore_masters()
        self._active_model_tag = "actor"
        self.weights_backuper.backup("actor")
        return start

    @torch.no_grad()
    def restore_masters(self):
        swap = getattr(self, "phase_swap", None)
        if swap is not None and not swap.resident:
            raise RuntimeError("Cannot read evicted or failed optimizer masters")
        materialize(self.model, self.optimizer)

    def _switch_model(self, target_tag):
        if self._active_model_tag != target_tag:
            if getattr(self.args, "diyrl_dp_limits", None) and getattr(self, "phase_swap", None) and self.phase_swap.evicted:
                from slime.utils.distributed_utils import get_gloo_group
                from diyrl.long_context.step import validated

                # A bad local snapshot must stop both ranks before either
                # enters a reference or training forward.
                switch = super()._switch_model
                validated(lambda: (switch(target_tag), target_tag), get_gloo_group())
            else:
                super()._switch_model(target_tag)

    def train_actor(self, rollout_id, rollout_data, external_data=None):
        if getattr(self.args, "diyrl_static_context", False):
            from diyrl.long_context.online import training_window

            with training_window(self):
                return super().train_actor(rollout_id, rollout_data, external_data)
        if getattr(self.args, "diyrl_dp_limits", None):
            from .dp_packing import training_window

            with training_window(self, rollout_data, rollout_id):
                return super().train_actor(rollout_id, rollout_data, external_data)
        if not os.environ.get("DIYRL_FIXED_BATCHES"):
            return super().train_actor(rollout_id, rollout_data, external_data)
        from .replay import capture_step

        with capture_step(self, rollout_id):
            return super().train_actor(rollout_id, rollout_data, external_data)
