"""Select whole independent RL segments after computing the dense objective."""

import hashlib
import logging
import math

import torch
import torch.distributed as dist

from .packing import ALIGNMENT
from .reductions import Reduction, prepare_update
from .step import validated

logger = logging.getLogger(__name__)
POLICY = "diyrl.generation.hybrid_metrics.policy_loss"


def _supported(args):
    if (args.tensor_model_parallel_size != 1
            or args.pipeline_model_parallel_size != 1 or not args.use_rollout_logprobs
            or args.rollout_top_p != 1 or args.rollout_temperature != 1
            or args.loss_type != "custom_loss" or args.advantage_estimator != "grpo"):
        return False
    return not any(getattr(args, key, False) for key in (
        "use_kl_loss", "kl_coef", "kl_loss_coef", "entropy_coef", "ref_load", "use_opd", "use_critic",
        "enable_mtp_training", "use_routing_replay", "use_rollout_routing_replay", "use_opsm",
        "get_mismatch_metrics", "use_tis", "calculate_per_token_loss", "allgather_cp", "recompute_loss_function",
        "attention_dropout", "hidden_dropout",
    ))


def _record_coverage(data):
    """Keep unscored episodes in the rollout table with no invented scores."""
    from diyrl.generation.hybrid_metrics import _trace

    trace = _trace.get()
    if trace is None or "source_names" not in data:
        return
    for rid, metadata in zip(data["rollout_ids"], data["source_names"], strict=True):
        if isinstance(metadata, dict) and "diyrl_generation" in metadata:
            backend = metadata["diyrl_generation"]["episode_backend"]
            if trace.backends.setdefault(rid, backend) != backend:
                raise ValueError("Conflicting backend metadata for one trajectory")


def _validate(data, size):
    ids = data["rollout_ids"]
    packs = data["micro_batch_indices"]
    if (len(set(ids)) != size or data.get("global_batch_sizes", [size]) != [size]
            or data.get("num_microbatches", [len(packs)]) != [len(packs)]
            or sorted(i for pack in packs for i in pack) != list(range(len(ids)))):
        raise ValueError("Require one complete optimizer update and a bijective original schedule")
    for value in data.get("rewards", ()):
        if not math.isfinite(value):
            raise ValueError("Nonfinite reward")


def _local(data, cp_size=2):
    from slime.backends.megatron_utils.cp_utils import slice_log_prob_with_cp

    counts, selected, checks = [], [], []
    for n, r, mask, adv, scores in zip(
        data["total_lengths"], data["response_lengths"], data["loss_masks"], data["advantages"],
        data["rollout_log_probs"], strict=True,
    ):
        if (cp_size > 1 and n % ALIGNMENT) or not 0 <= r < n or mask.shape != (r,):
            raise ValueError("Misaligned static RL segment")
        owned = slice_log_prob_with_cp(mask, n, r)
        if adv.shape != owned.shape or scores.shape != owned.shape:
            raise ValueError("Incorrect CP ownership for sampled scores or advantages")
        counts.append(mask.sum())
        selected.append(torch.stack(((owned.bool() & adv.ne(0)).any(), adv.ne(0).any())))
        checks.append(torch.isfinite(adv).all() & torch.isfinite(scores).all() & ((mask == 0) | (mask == 1)).all())
    if len(counts) != len(data["rollout_ids"]) or not torch.stack(checks).all().item():
        raise ValueError("Invalid masks, scores or final advantages")
    return torch.stack(counts).tolist(), torch.stack(selected).int().cpu()


def schedule(data, budgets, size, *, skip, reduction=Reduction(), update_id=None):
    """Agree on frozen weights and full-row eligibility before changing either iterator."""
    from slime.utils.distributed_utils import get_gloo_group

    group = get_gloo_group()

    def prepare():
        _validate(data, size)
        _record_coverage(data)
        counts, selected = _local(data)
        # Both ranks receive full tokens and masks. The behavior scores and
        # final advantages, in contrast, are sharded by shifted target index.
        digest = hashlib.sha256()
        for name in ("tokens", "loss_masks"):
            digest.update(torch.cat(data[name]).contiguous().cpu().numpy().tobytes())
        denoms = data["rollout_mask_sums"]
        denoms = denoms.tolist() if isinstance(denoms, torch.Tensor) else list(map(float, denoms))
        rewards = list(map(float, data.get("rewards", ())))
        if (len(denoms) != len(counts) or any(not math.isfinite(v) or v < 0 for v in denoms)
                or rewards and len(rewards) != len(counts)):
            raise ValueError("Invalid original rollout denominators or rewards")
        weights = None
        if reduction.mode == "native" and (reduction.divisor is not None or reduction.weights is not None):
            raise ValueError("Native normalization does not accept frozen weights")
        if reduction.mode != "native":
            weights = prepare_update(data["rollout_ids"], counts, reduction=reduction.mode,
                                     divisor=reduction.divisor, weights=reduction.weights)
        return (counts, selected, weights, denoms), (
            update_id, digest.digest(), denoms, rewards,
            size, data["rollout_ids"], data["total_lengths"], data["response_lengths"], counts,
            data["micro_batch_indices"], weights, skip, budgets,
        )

    counts, selected, weights, denoms = validated(prepare, group)
    dist.all_reduce(selected, op=dist.ReduceOp.MAX, group=group)
    ids, lengths = data["rollout_ids"], data["total_lengths"]
    selected, nonzero = selected.unbind(1)
    keep = selected.nonzero().flatten().tolist() if skip else list(range(len(ids)))
    original = data["micro_batch_indices"]

    def repack():
        if not keep:
            packs = [[]]
        elif len(keep) == len(ids):
            packs = list(original)
        else:
            # The original Slime partition is already in pack order. Recover
            # logical rollout order before first fit, keeping sibling order.
            keep.sort(key=lambda i: (type(ids[i]).__name__, ids[i]))
            subset = [ids[i] for i in keep]
            relative = budgets.plan([lengths[i] for i in keep], subset, len(set(subset)), cp_size=2)
            packs = [[keep[j] for j in p] for p in relative]
        if sorted(i for p in packs for i in p) != sorted(keep):
            raise RuntimeError("Sparse schedule lost or duplicated an active segment")
        return packs, packs

    packs = validated(repack, group)
    active = set(ids[i] for i in keep)
    eligible = {rid for rid, count in zip(ids, counts, strict=True) if count}
    nonzero_ids = {ids[i] for i in nonzero.nonzero().flatten().tolist()}
    metrics = dict(
        collected_rollouts=size, scored_rollouts=len(active), collected_segments=len(ids),
        scored_segments=len(keep), collected_targets=sum(counts), scored_targets=sum(counts[i] for i in keep),
        fully_masked=size - len(eligible), zero_advantage=size - len(nonzero_ids),
        both_zero_and_masked=size - len(eligible | nonzero_ids), zero_segments=len(ids) - int(selected.sum()),
        original_packs=len(original), scheduled_packs=len(packs), collected_positions=sum(lengths),
        processed_positions=sum(lengths[i] for i in keep) or ALIGNMENT, padding_only=int(not keep),
    )
    if skip:
        metrics["diagnostic_mass"] = sum(counts[i] / max(float(denoms[i]), 1.) for i in keep)
    # The upstream actor and DataIterator have already captured these lists.
    original[:] = packs
    if "num_microbatches" in data:
        data["num_microbatches"][:] = [len(packs)]
    if weights is not None:
        data["diyrl_coefficients"] = weights
    data.update({f"packing/{key}": [value] for key, value in metrics.items()})
    return metrics


def padding_iterator(device, *, cp_size=2):
    """Keep Megatron's collectives and real Adam/scheduler step when every gradient is zero."""
    from slime.backends.megatron_utils.cp_utils import slice_log_prob_with_cp
    from slime.backends.megatron_utils.data import DataIterator

    n = ALIGNMENT if cp_size > 1 else 128
    r = n - 1
    zero = slice_log_prob_with_cp(torch.zeros(r, device=device), n, r)
    rows = dict(tokens=[torch.zeros(n, dtype=torch.long, device=device)], total_lengths=[n],
                response_lengths=[r], rollout_ids=[-1], source_names=[None],
                loss_masks=[torch.zeros(r, dtype=torch.int, device=device)],
                rollout_mask_sums=torch.zeros(1, device=device), advantages=[zero], returns=[zero],
                rollout_log_probs=[zero])
    return DataIterator(rows, [[0]])


def declaration(args, data, *, early=False):
    """Separate the objective contract from how ranks divide a batch."""
    from slime.utils.misc import load_function

    contract = args.diyrl_pg_contract
    external = args.custom_loss_function_path != POLICY or bool(args.custom_pg_loss_reducer_function_path)
    reason = ""
    reduction = None
    if (not _supported(args) or data.get("log_probs") or not data.get("rollout_log_probs")
            or len(data.get("num_microbatches", [1])) != 1):
        reason = "unsupported objective or scoring pass"
    elif contract:
        reduction = load_function(contract)(args, data)
        if reduction is None:
            reason = "caller declined"
        elif not isinstance(reduction, Reduction):
            raise ValueError("Policy contract must return a Reduction or None")
    elif external:
        reason = "custom loss or reducer has no declaration"
    else:
        reduction = Reduction(args.diyrl_aggregation, args.diyrl_divisor)
    if reduction is not None:
        if not isinstance(reduction, Reduction) or (external and reduction.mode != "native"):
            raise ValueError("External losses and custom PG reducers must declare native scaling")
    elif args.diyrl_aggregation != "native" or args.custom_loss_function_path != POLICY:
        raise ValueError("An external loss must affirm the requested scoring and normalization contract")
    if early and reduction is not None and (
        args.normalize_advantages or args.custom_advantage_function_path or (contract and not reduction.final_at_conversion)
    ):
        if reduction.mode != "native":
            raise ValueError("An early DP reduction needs complete, final normalization metadata")
        return None, "final advantages are only known on the learner"
    return reduction, reason


def online_update(args, data, rollout_id):
    """Run inside Slime's post-advantage hook, before the first learner step."""
    from megatron.core import mpu
    from slime.utils.distributed_utils import get_gloo_group

    if args.context_parallel_size == 1:
        from .dp_schedule import learner_update

        return learner_update(args, data, rollout_id)

    def declare():
        if (mpu.get_data_parallel_world_size(with_context_parallel=False) != 1
                or mpu.get_context_parallel_world_size() != 2):
            raise ValueError("Expected the static two-rank CP group")
        reduction, reason = declaration(args, data)
        return (reduction, reason), (reduction, reason, args.diyrl_skip_zero, args.diyrl_pg_contract,
                                    args.custom_loss_function_path, args.custom_pg_loss_reducer_function_path)

    reduction, reason = validated(declare, get_gloo_group())
    if reduction is None:
        logger.warning("Keeping the complete learner schedule: %s", reason)
        return
    metrics = schedule(data, args.diyrl_budgets, args.global_batch_size,
                       skip=args.diyrl_skip_zero, reduction=reduction, update_id=rollout_id)
    from slime.utils.timer import Timer

    Timer().seq_lens = [data["total_lengths"][i] for p in data["micro_batch_indices"] for i in p] or [ALIGNMENT]
    logger.info("Static CP execution: %s", metrics)


def scored_metrics(metrics, rows, logical_size):
    """The pinned Slime diagnostic reducer uses original rollout_mask_sums even with a custom PG loss."""
    if "packing/diagnostic_mass" not in rows:
        return metrics
    mass, = rows["packing/diagnostic_mass"]
    result = {k: v for k, v in metrics.items() if k in ("loss", "pg_loss")}
    if mass:
        for key, value in metrics.items():
            if key in {"entropy_loss", "pg_clipfrac", "ppo_kl", "train_rollout_logprob_abs_diff",
                       "tis", "tis_clipfrac", "tis_abs", "ois"}:
                result["scored/" + key] = value * logical_size / mass
    return result
