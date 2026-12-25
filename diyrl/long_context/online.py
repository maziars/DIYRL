"""Configure the online learner and finish scheduling after Slime computes advantages."""

import logging
import math
import os
from contextlib import contextmanager
from functools import partial

from diyrl.gb10 import compat

from .packing import Budgets, padded

logger = logging.getLogger(__name__)


def configure(args):
    args.diyrl_pg_contract = os.environ.get("DIYRL_PG_CONTRACT")
    args.diyrl_skip_zero = os.environ.get("DIYRL_SKIP_ZERO") == "1"
    args.diyrl_aggregation = os.environ.get("DIYRL_PG_AGGREGATION", "native")
    args.diyrl_divisor = float(os.environ["DIYRL_PG_DIVISOR"]) if os.environ.get("DIYRL_PG_DIVISOR") else None
    if args.context_parallel_size != 2:
        if "DIYRL_DP_LIMITS" in os.environ:
            import json
            from diyrl.gb10.dp_packing import Limits

            args.diyrl_dp_limits = Limits(**json.loads(os.environ["DIYRL_DP_LIMITS"]))
            args.diyrl_segment_limit = int(os.environ["DIYRL_SEGMENT_LIMIT"])
            args.diyrl_overlength = os.environ["DIYRL_OVERLENGTH"]
            if args.diyrl_dp_limits.pack_limit != args.max_tokens_per_gpu:
                raise ValueError("Inconsistent CP=1 scheduling limits")
        requested = args.diyrl_skip_zero or args.diyrl_aggregation != "native" or bool(args.diyrl_pg_contract)
        args.diyrl_plan_rl = args.diyrl_dp_dispatch = False
        if requested:
            from .sparse import _supported

            if not _supported(args):
                if args.diyrl_aggregation != "native" or args.diyrl_pg_contract:
                    raise ValueError("Incompatible loss or scoring pass for explicit policy reduction")
                logger.warning("Keeping dense training: KL, entropy, another loss term or scoring pass is active")
                args.diyrl_skip_zero = False
            else:
                if not getattr(args, "diyrl_dp_limits", None):
                    raise ValueError("CP=1 sparse scheduling requires explicit resolved DP limits")
                args.diyrl_plan_rl = True
                args.diyrl_dp_dispatch = args.actor_num_nodes > 1
        return
    if not (
        args.use_rollout_logprobs
        and args.use_dynamic_batch_size
        and args.loss_type == "custom_loss"
        and (args.custom_loss_function_path == "diyrl.generation.hybrid_metrics.policy_loss" or args.diyrl_pg_contract)
        and not (
            args.kl_coef
            or args.use_kl_loss
            or args.kl_loss_coef
            or args.entropy_coef
            or args.get_mismatch_metrics
            or args.use_tis
            or args.use_opsm
            or args.recompute_loss_function
        )
    ):
        raise ValueError("CP=2 needs reference-free GRPO, behavior scores and the static-context loss")
    args.diyrl_static_context = True
    args.diyrl_gdn = os.environ["DIYRL_GDN"]
    args.diyrl_budgets = Budgets(
        int(os.environ["DIYRL_RESIDENT_TOKENS"]),
        int(os.environ["DIYRL_EVICTED_TOKENS"]),
        os.environ["DIYRL_OPTIMIZER_EVICTION"],
    )
    if args.diyrl_budgets.pack_limit != args.max_tokens_per_gpu:
        raise ValueError("Inconsistent Slime and DIYRL token budgets")


def align(args, data):
    """Pad after compact filtering and reward normalization, before Slime computes its DP schedule."""
    lengths = list(map(len, data["tokens"]))
    args.diyrl_budgets.plan(lengths, data["rollout_ids"], args.global_batch_size)
    if "rollout_log_probs" not in data or data.get("multimodal_train_inputs"):
        raise ValueError("Static-context rollouts need text tokens and aligned behavior scores")
    result = dict(data)
    for key in ("tokens", "response_lengths", "loss_masks", "rollout_log_probs"):
        result[key] = []
    for tokens, response, mask, old in zip(
        data["tokens"], data["response_lengths"], data["loss_masks"], data["rollout_log_probs"], strict=True
    ):
        if not (0 <= response < len(tokens) and response == len(mask) == len(old)):
            raise ValueError("Misaligned rollout scores or loss mask")
        if any(m not in (0, 1) or (m and not math.isfinite(p)) for p, m in zip(old, mask, strict=True)):
            raise ValueError("Invalid rollout mask or nonfinite supervised behavior score")
        pad = padded(len(tokens)) - len(tokens)
        result["tokens"].append([*tokens, *([0] * pad)])
        result["response_lengths"].append(response + pad)
        result["loss_masks"].append([*mask, *([0] * pad)])
        result["rollout_log_probs"].append(
            [*(p if m else 0.0 for p, m in zip(old, mask, strict=True)), *([0.0] * pad)]
        )
    logger.info("CP update: positions=%s padding=%s", sum(lengths), sum(padded(n) - n for n in lengths))
    return result


@contextmanager
def training_window(actor):
    from slime.backends.megatron_utils import model

    from .step import train_step

    def log(event, **stats):
        if event in ("forward", "evict", "reload"):
            logger.info("CP %s %s", event, stats)

    original = model.train_one_step
    model.train_one_step = partial(
        train_step, native=original, swap=actor.phase_swap, budgets=actor.args.diyrl_budgets, notify=log
    )
    try:
        yield
    finally:
        model.train_one_step = original


def skip_disabled_kl(args, rollout_id, rollout_data):
    """Slime averages this unsharded placeholder even on a rank with zero local targets."""
    if args.kl_coef or args.use_kl_loss:
        raise RuntimeError("Expected reference-free static training")
    rollout_data.pop("kl", None)
    if (getattr(args, "diyrl_skip_zero", False) or getattr(args, "diyrl_aggregation", "native") != "native"
            or getattr(args, "diyrl_pg_contract", None)):
        from .sparse import online_update

        online_update(args, rollout_data, rollout_id)


def init(args):
    """Apply the same GB10 ceiling as prepared training after Ray selects a device."""
    import torch

    from diyrl.gb10 import streaming_save

    compat.check_learner()
    total = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1, 94 * 2**30 / total))
    streaming_save.configure(args)
