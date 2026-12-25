"""One logical RL update, partitioned by the cost of its contributing segments."""

from dataclasses import dataclass
from hashlib import sha256
import math

import torch
import torch.distributed as dist

from diyrl.gb10.dp_packing import local_plan
from .reductions import Reduction, prepare_update


@dataclass(frozen=True)
class RankPlan:
    """Only CPU metadata crosses Ray. Indices in packs address the local partition."""
    rank: int
    update_id: int | None
    indices: tuple[int, ...]
    packs: tuple[tuple[int, ...], ...]
    weights: tuple[float, ...] | None
    metrics: dict
    executed_lengths: tuple[int, ...]
    fingerprint: str
    partition_digest: str
    receipt: str


def _digest(ids, lengths, masks, denoms, values, *, data, indices):
    """Check replicated metadata at dispatch and arrival, including mask positions."""
    digest = sha256()
    for rid, n, mask, denom, value in zip(ids, lengths, masks, denoms, values, strict=True):
        digest.update(repr((rid, n, len(mask), float(denom), float(value))).encode())
        digest.update(torch.as_tensor(mask, dtype=torch.uint8, device="cpu").numpy().tobytes())
    for key, dtype in (("tokens", torch.int64), ("rollout_log_probs", torch.float32)):
        if key in data:
            for i in indices:
                row = torch.as_tensor(data[key][i], device="cpu", dtype=dtype).contiguous()
                digest.update(row.numpy().tobytes())
    return digest.hexdigest()


def _receipt(rank, update_id, indices, packs, weights, metrics, executed, fingerprint, digest):
    return sha256(repr((rank, update_id, indices, packs, weights, metrics, executed, fingerprint, digest)).encode()).hexdigest()


def _floats(values):
    return values.tolist() if isinstance(values, torch.Tensor) else list(map(float, values))


def plan(args, data, dp, limits, *, skip, reduction=Reduction(), local_flags=None, update_id=None):
    """Build a complete assignment once. Never substitute the temporary size in Slime's loss."""
    from slime.utils.dp_schedule import build_dp_schedule

    ids = list(data["rollout_ids"])
    lengths = list(data["total_lengths"])
    masks = data["loss_masks"]
    denoms = _floats(torch.as_tensor(data["rollout_mask_sums"], dtype=torch.float32))
    size = args.global_batch_size
    if dp not in (1, 2) or not ids or len(set(ids)) != size or len(ids) < dp:
        raise ValueError("Expected a complete update with at least one original segment per DP rank")
    if any(not math.isfinite(d) or d < 0 for d in denoms):
        raise ValueError("Invalid original rollout denominators")
    counts = []
    for n, r, m in zip(lengths, data["response_lengths"], masks, strict=True):
        mask = torch.as_tensor(m)
        if not 0 <= r < n or mask.shape != (r,) or not ((mask == 0) | (mask == 1)).all():
            raise ValueError("Invalid response mask or length in DP update")
        counts.append(int(mask.sum()))
    # The early path is restricted to the pinned scalar GRPO broadcast.
    # In the local path the actor supplies final, possibly token-varying decisions.
    values = torch.as_tensor(data.get("rewards", [0.] * len(ids)), dtype=torch.float32).tolist()
    if any(not math.isfinite(v) for v in values):
        raise ValueError("Invalid processed reward")
    if local_flags is None:
        if "rewards" not in data:
            raise ValueError("Early placement requires final scalar advantages")
        flags = [(count > 0 and a != 0, a != 0) for count, a in zip(counts, values, strict=True)]
    else:
        flags = local_flags
    if not len(ids) == len(flags) == len(counts) == len(denoms) == len(values):
        raise ValueError("Mismatched DP metadata")
    if reduction.mode == "native":
        if reduction.divisor is not None or reduction.weights is not None:
            raise ValueError("Native normalization takes no weights or divisor")
        weights = None
    else:
        weights = prepare_update(ids, counts, reduction=reduction.mode,
                                 divisor=reduction.divisor, weights=reduction.weights)

    def pack(indices):
        # An idle rank still runs one masked synchronization block.
        if len(indices) < dp or not indices:
            return [[[indices[r]]] if r < len(indices) else [[]] for r in range(dp)]
        subset = [ids[i] for i in indices]
        # An odd number of indivisible singleton bins cannot be split to
        # equalize DP counts. Reserve one masked scheduling slot instead.
        lens = [lengths[i] for i in indices]
        extra = dp == 2 and len(lens) % 2 and sum(sorted(lens)[:2]) > limits.pack_limit
        if extra:
            from slime.utils.dp_schedule import _calculate_workloads
            from slime.utils.seqlen_balancing import get_seqlen_balanced_partitions

            costs = _calculate_workloads([*lens, 128], args)
            ranks = get_seqlen_balanced_partitions(costs, dp, equal_size=True)
            return [[[indices[j]] if j < len(indices) else [] for j in rank] for rank in ranks]
        parts, packs, _, sizes = build_dp_schedule(
            args, dict(dp_size=dp, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1),
            lens, global_batch_size=len(set(subset)), rollout_indices=subset,
        )
        if sizes != [len(set(subset))]:
            raise RuntimeError("Slime changed optimizer-update membership")
        return [[[indices[part[j]] for j in batch] for batch in rank_packs]
                for part, rank_packs in zip(parts, packs, strict=True)]

    dense = pack(list(range(len(ids))))
    kept = [i for i, (contributes, _) in enumerate(flags) if contributes or not skip]
    work = dense if len(kept) == len(ids) else pack(kept)
    if (len({len(p) for p in work}) != 1
            or sorted(i for rank in work for batch in rank for i in batch) != kept):
        raise RuntimeError("Active DP schedule duplicated or lost segments or has unequal counts")
    partitions = [[i for batch in rank for i in batch] for rank in work]
    # Keep every original row for validation, logging and reward statistics.
    # Give inactive rows to empty ranks first, then distribute the rest by size.
    assigned = set(kept)
    loads = [sum(lengths[i] for i in part) for part in partitions]
    for i in sorted(set(range(len(ids))) - assigned, key=lambda i: -lengths[i]):
        r = loads.index(min(loads))
        partitions[r].append(i)
        loads[r] += lengths[i]
    if dp == 1:
        partitions = [list(range(len(ids)))]
    if sorted(i for part in partitions for i in part) != list(range(len(ids))):
        raise RuntimeError("DP transport partition is not bijective")
    active_ids = {ids[i] for i in kept}
    enabled = {rid for rid, count in zip(ids, counts, strict=True) if count}
    nonzero = {rid for rid, (_, nz) in zip(ids, flags, strict=True) if nz}
    executed = []
    for batches in work:
        for batch in batches:
            real = [lengths[i] for i in batch]
            executed.extend(real)
            padding = (-sum(real)) % 128 if real else 128
            if padding:
                executed.append(padding)
    metrics = dict(
        collected_rollouts=size, scored_rollouts=len(active_ids), collected_segments=len(ids),
        scored_segments=len(kept), collected_targets=sum(counts), scored_targets=sum(counts[i] for i in kept),
        fully_masked=size-len(enabled), zero_advantage=size-len(nonzero),
        both_zero_and_masked=size-len(enabled | nonzero), zero_segments=sum(not f[0] for f in flags),
        original_packs=sum(map(len, dense)), scheduled_packs=sum(map(len, work)),
        collected_positions=sum(lengths), processed_positions=sum(executed),
        real_positions=sum(lengths[i] for i in kept),
        padding_only=int(not kept), padding_ranks=sum(any(not batch for batch in p) for p in work),
    )
    if skip:
        metrics["diagnostic_mass"] = sum(counts[i] / max(1., denoms[i]) for i in kept)
    identity = _digest(ids, lengths, masks, denoms, values, data=data, indices=range(len(ids)))
    signature = sha256(repr((identity, update_id, dp, limits, work, partitions, weights, metrics, skip)).encode()).hexdigest()
    plans = []
    for rank, (part, batches) in enumerate(zip(partitions, work, strict=True)):
        mapping = {i: j for j, i in enumerate(part)}
        packs = tuple(tuple(mapping[i] for i in batch) for batch in batches)
        local_plan([lengths[i] for i in part], [p for p in packs if p], **vars(limits))
        digest = _digest(*([v[i] for i in part] for v in (ids, lengths, masks, denoms, values)),
                         data=data, indices=part)
        local_weights = None if weights is None else tuple(weights[i] for i in part)
        fields = rank, update_id, tuple(part), packs, local_weights, metrics, tuple(executed), signature, digest
        plans.append(RankPlan(*fields, _receipt(*fields)))
    return plans


def check_local(ticket, data, flags, *, skip):
    """Compare the predicted assignment to *actual* post-advantage tensors."""
    n = len(data["rollout_ids"])
    if not n == len(ticket.indices) == len(flags):
        raise ValueError("Wrong local partition size")
    values = torch.as_tensor(data.get("rewards", [0.] * n), dtype=torch.float32).tolist()
    digest = _digest(data["rollout_ids"], data["total_lengths"], data["loss_masks"],
                     data["rollout_mask_sums"], values, data=data, indices=range(n))
    if ticket.weights is not None and (len(ticket.weights) != n or any(
        not math.isfinite(v) or v < 0 for v in ticket.weights
    )):
        raise ValueError("Invalid local reduction weights")
    if digest != ticket.partition_digest or ticket.receipt != _receipt(
        ticket.rank, ticket.update_id, ticket.indices, ticket.packs, ticket.weights, ticket.metrics,
        ticket.executed_lengths, ticket.fingerprint, digest,
    ):
        raise ValueError("DP partition or schedule changed after dispatch")
    expected = [i for i, (keep, _) in enumerate(flags) if keep or not skip]
    if sorted(i for p in ticket.packs for i in p) != expected:
        raise ValueError("Dispatched segments disagree with final learner advantages")


def attach(ticket, data):
    """Preserve the scheduler lists already captured by the upstream actor."""
    data["micro_batch_indices"][:] = [list(batch) for batch in ticket.packs]
    data["num_microbatches"][:] = [len(ticket.packs)]
    if ticket.weights is not None:
        data["diyrl_coefficients"] = ticket.weights
    data.update({f"packing/{key}": [value] for key, value in ticket.metrics.items()})


def dispatch(args, topology, data, update_id):
    """Choose DP ownership before Ray transport, keeping every row for final validation."""
    from slime.utils.dp_schedule import build_dp_schedule
    from .sparse import declaration

    dp = topology["dp_size"]
    if dp != 2 or topology["cp_size"] != 1 or topology.get("vpp_size", 1) != 1:
        raise ValueError("Unexpected DP dispatch topology")
    reduction, reason = declaration(args, data, early=True)
    if reduction is None:
        import logging

        logging.getLogger(__name__).info("Keeping the dense DP partition: %s", reason)
        schedule = build_dp_schedule(args, topology, data["total_lengths"],
                                     global_batch_size=args.global_batch_size, rollout_indices=data["rollout_ids"])
        return schedule, [None] * dp
    plans = plan(args, data, dp, args.diyrl_dp_limits, skip=args.diyrl_skip_zero,
                 reduction=reduction, update_id=update_id)
    # Ray ships numeric metadata separately from the execution packs. The hook
    # rechecks advantages on the learners before allowing any partial coverage.
    return ([list(p.indices) for p in plans], [[list(b) for b in p.packs] for p in plans],
            [len(plans[0].packs)], [args.global_batch_size]), plans


def learner_update(args, data, update_id):
    from slime.utils.distributed_utils import get_gloo_group
    from slime.utils.timer import Timer
    from megatron.core import mpu
    from .sparse import _local, _record_coverage, declaration
    from .step import validated

    def prepare():
        if args.diyrl_dp_dispatch:
            if "diyrl_dispatch" not in data:
                raise ValueError("Missing DP scheduling receipt")
            ticket = data.pop("diyrl_dispatch")
            # A custom native reducer can rely on process-local configuration.
            # Reconfirm that contract on *each* learner. Weighted built-ins
            # already carry frozen coefficients from the complete update.
            if args.diyrl_pg_contract and (ticket is None or ticket.weights is None):
                local, _ = declaration(args, data, early=True)
                if (ticket is None) != (local is None) or (local is not None and local.mode != "native"):
                    raise ValueError("Learner disagrees with the collector's policy reduction contract")
            if ticket is None:
                if args.diyrl_aggregation != "native":
                    raise ValueError("Missing frozen DP reduction")
                return None, ("dense", update_id)
            if (tuple(map(tuple, data["micro_batch_indices"])) != ticket.packs
                    or data["num_microbatches"] != [len(ticket.packs)]
                    or data["global_batch_sizes"] != [args.global_batch_size]):
                raise ValueError("Slime schedule differs from the dispatch receipt")
        else:
            reduction, reason = declaration(args, data)
            if reduction is None:
                return None, ("dense", update_id, reason)
        _record_coverage(data)
        _, flags = _local(data, cp_size=1)
        if not args.diyrl_dp_dispatch:
            ticket, = plan(args, data, 1, args.diyrl_dp_limits, skip=args.diyrl_skip_zero,
                           reduction=reduction, local_flags=flags.tolist(), update_id=update_id)
        if ticket.rank != mpu.get_data_parallel_rank(with_context_parallel=False) or ticket.update_id != update_id:
            raise ValueError("Misrouted or stale DP plan")
        check_local(ticket, data, flags.tolist(), skip=args.diyrl_skip_zero)
        return ticket, ("planned", update_id, ticket.fingerprint)

    def checked():
        ticket, identity = prepare()
        return ticket, (identity, args.diyrl_skip_zero, args.diyrl_aggregation, args.diyrl_divisor,
                        args.diyrl_pg_contract, args.custom_loss_function_path, args.custom_pg_loss_reducer_function_path)

    ticket = validated(checked, get_gloo_group())
    if ticket is not None:
        import logging

        logging.getLogger(__name__).info("DP execution for update %s rank %s: %s", update_id, ticket.rank, ticket.metrics)
        attach(ticket, data)
        Timer().seq_lens = list(ticket.executed_lengths)


def prepared_step(learner, fields, size, limits, reduction, skip, notify):
    """Partition replicated, validated CPU inputs before moving the local rows to CUDA."""
    from copy import copy

    from slime.backends.megatron_utils import model
    from slime.backends.megatron_utils.data import get_data_iterator
    from slime.utils.distributed_utils import get_gloo_group

    from diyrl.gb10.dp_packing import train_step
    from .sparse import _local
    from .step import Window, validated

    group = get_gloo_group()
    args = copy(learner.args)
    args.global_batch_size = size
    args.max_tokens_per_gpu = limits.pack_limit
    args.use_dynamic_batch_size = args.balance_data = True
    args.balance_by_flops = False
    args.diyrl_dp_limits = limits

    def build():
        _, flags = _local(fields, cp_size=1)
        plans = plan(args, fields, dist.get_world_size(group), limits, skip=skip,
                     reduction=reduction, local_flags=flags.tolist(), update_id=learner.iteration)
        ticket = plans[dist.get_rank(group)]
        data = {name: [values[i] for i in ticket.indices] for name, values in fields.items()
                if name != "micro_batch_indices"}
        check_local(ticket, data, [flags[i].tolist() for i in ticket.indices], skip=skip)
        data.update(micro_batch_indices=[], num_microbatches=[], global_batch_sizes=[size])
        attach(ticket, data)
        for name in ("tokens", "loss_masks", "advantages", "rollout_log_probs", "rollout_mask_sums"):
            data[name] = [v.cuda() for v in data[name]]
        return (data, ticket), ticket.fingerprint

    data, ticket = validated(build, group)
    window = Window(learner.swap, learner.optimizer, group, notify)
    config = model.get_model_config(learner.models[0])
    config.grad_scale_func = learner.optimizer.scale_loss
    config.timers = None
    try:
        metrics, norm = train_step(args, learner.iteration, 0, get_data_iterator(data), learner.models,
                                   learner.optimizer, learner.scheduler, len(ticket.packs), size,
                                   native=model.train_one_step, plans=None, window=window)
    except BaseException:
        learner.swap.abort()
        raise
    return metrics, norm, ticket
