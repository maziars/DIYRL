"""Validate Slime's CP=1 packs and coordinate Adam residency across DP ranks."""

from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
import logging
import math

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Limits:
    resident: int
    evicted: int
    policy: str

    def __post_init__(self):
        if (self.policy not in ("auto", "always", "never") or not 0 < self.resident <= self.evicted
                or self.resident % 128 or self.evicted % 128):
            raise ValueError("CP=1 budgets must be positive multiples of 128 with resident <= evicted")

    @property
    def pack_limit(self):
        return self.evicted if self.policy == "always" else self.resident

    @property
    def maximum(self):
        return self.resident if self.policy == "never" else self.evicted


def validate_segments(lengths, limit):
    for length in lengths:
        if not 0 < length <= limit:
            raise ValueError(f"Training segment has {length} positions, expected 1..{limit}. No truncation applied.")


def local_plan(lengths, packs, *, resident, evicted, policy):
    limits = Limits(resident, evicted, policy)
    validate_segments(lengths, limits.maximum)
    result = []
    for pack in packs:
        if not pack or any(not 0 <= i < len(lengths) for i in pack):
            raise ValueError("Invalid local microbatch indices")
        # Slime pads just the last dimension of the concatenated THD stream.
        positions = (sum(lengths[i] for i in pack) + 127) // 128 * 128
        if positions > limits.maximum:
            raise ValueError(f"CP=1 pack needs {positions} padded positions, maximum is {limits.maximum}")
        result.append((policy == "always" or positions > resident, positions))
    return result


def coordinated_plan(plans):
    if not plans or not all(plans):
        raise ValueError("Empty DP training schedule")
    spill = False
    result = []
    for entries in zip(*plans, strict=True):
        spill = spill or any(evict for evict, _ in entries)
        result.append(spill)
    return result


def preflight(args, data, limits, swap, group, *, reference=False, execution=False):
    """No participant may enter reference scoring while a peer rejects its partition."""
    import torch.distributed as dist

    try:
        if (args.context_parallel_size != 1 or args.tensor_model_parallel_size != 1
                or args.pipeline_model_parallel_size != 1 or args.data_pad_size_multiplier != 128
                or not args.use_distributed_optimizer or args.overlap_param_gather
                or args.overlap_grad_reduce or len(data["num_microbatches"]) != 1):
            raise ValueError("DP packing needs one CP=TP=PP=1 update without communication overlap")
        if swap.resident == swap.evicted or data["global_batch_sizes"] != [args.global_batch_size]:
            raise ValueError("Invalid optimizer state or logical update size")
        packs = data["micro_batch_indices"]
        lengths = data["total_lengths"]
        indices = [i for pack in packs for i in pack]
        if (len(set(indices)) != len(indices) or data["num_microbatches"] != [len(packs)]
                or (not execution and sorted(indices) != list(range(len(lengths))))):
            raise ValueError("Incomplete or duplicated local partition")
        if execution:
            # Empty packs are synchronization slots in an already verified plan.
            packs = [p or [len(lengths)] for p in packs]
            lengths = [*lengths, 128]
        plan = local_plan(lengths, packs, **vars(limits))
        report = (None, (limits, swap.resident, swap.evicted, reference, data["global_batch_sizes"]), plan)
    except Exception as exc:
        report = (str(exc), None, None)
    reports = [None] * dist.get_world_size(group)
    dist.all_gather_object(reports, report, group=group)
    for error, identity, _ in reports:
        if error is not None:
            raise ValueError(f"DP packing preflight failed: {error}")
    if any(r[1] != report[1] for r in reports):
        raise RuntimeError("DP ranks disagree on optimizer residency, budgets or logical batch sizes")
    flags = coordinated_plan([r[2] for r in reports])
    return [(flag, n) for flag, (_, n) in zip(flags, plan, strict=True)]


class _Batches:
    def __init__(self, iterator, plans, window):
        self.iterator, self.plans, self.window = iterator, iter(plans), window

    def get_next(self, keys):
        spill, positions = next(self.plans)
        self.window.before(spill)
        self.window.notify("forward", positions=positions, resident=self.window.swap.resident)
        iterator = self.iterator
        if not iterator.micro_batch_indices[iterator.offset]:
            from diyrl.long_context.sparse import padding_iterator

            iterator.offset += 1
            iterator = padding_iterator(iterator.rollout_data["tokens"][0].device, cp_size=1)
        batch = iterator.get_next([*keys, "diyrl_coefficients"])
        batch["diyrl_notify"] = self.window.notify
        return batch


def train_step(args, rollout_id, step_id, data_iterator, model, optimizer, opt_param_scheduler,
               num_microbatches, step_global_batch_size, *, native, plans, window, **kwargs):
    from slime.backends.megatron_utils import model as backend

    if step_id != 0 or len(data_iterator) != 1:
        raise RuntimeError("DP schedule changed after preflight")
    rows = data_iterator[0].rollout_data
    if plans is None:
        # The rollout hook has now checked final advantages on every rank.
        # No preliminary scoring pass is allowed in this window.
        plans = preflight(args, rows, args.diyrl_dp_limits, window.swap, window.group,
                          execution="packing/collected_rollouts" in rows)
        if window.swap.evicted and not any(flag for flag, _ in plans):
            window._transfer("reload")
    if len(plans) != num_microbatches:
        raise RuntimeError("DP schedule length changed")
    config = backend.get_model_config(model[0])
    original = config.finalize_model_grads_func

    def finalize(*a, **kw):
        window.notify("sync")
        (original or backend.finalize_model_grads)(*a, **kw)
        window.notify("reduced")
        window.finish()
        window.notify("optimizer")

    config.finalize_model_grads_func = finalize
    try:
        result = native(args, rollout_id, step_id, [_Batches(data_iterator[0], plans, window)], model,
                        optimizer, opt_param_scheduler, num_microbatches, step_global_batch_size, **kwargs)
        if not window.finished or not window.swap.resident or not math.isfinite(float(result[1])):
            raise RuntimeError("DP training did not finalize gradients and restore Adam")
        if "packing/diagnostic_mass" in rows:
            from diyrl.long_context.sparse import scored_metrics

            return scored_metrics(result[0], rows, step_global_batch_size), result[1]
        return result
    finally:
        config.finalize_model_grads_func = original


@contextmanager
def training_window(actor, data, rollout_id):
    from slime.backends.megatron_utils import model
    from slime.utils.distributed_utils import get_gloo_group
    from diyrl.long_context.step import Window, validated

    limits = actor.args.diyrl_dp_limits
    group = get_gloo_group()
    reference = "ref" in actor.weights_backuper.backup_tags
    deferred = getattr(actor.args, "diyrl_plan_rl", False)
    validated(lambda: (None, (rollout_id, deferred, reference, actor.phase_swap.resident,
                              actor.phase_swap.evicted, data["global_batch_sizes"], limits)), group)
    if deferred and reference:
        raise RuntimeError("Sparse DP cannot defer validation across reference scoring")
    plans = None if deferred else preflight(actor.args, data, limits, actor.phase_swap, group, reference=reference)
    logger.info("DP training packs (spill, padded positions): %s", plans)
    window = Window(actor.phase_swap, actor.optimizer, group,
                    lambda event, **info: logger.info("DP training %s %s", event, info))
    native = model.train_one_step
    try:
        if plans is not None and not any(flag for flag, _ in plans) and window.swap.evicted:
            window._transfer("reload")
        if reference and any(flag for flag, _ in plans):
            # Reference scoring runs first. Keep a verified BF16 actor snapshot
            # while masters are unavailable so one spill covers both passes.
            window.before(True)
            validated(lambda: (actor.weights_backuper.stage_actor(window.swap.directory), True), group)
        model.train_one_step = partial(train_step, native=native, plans=plans, window=window)
        yield
    except BaseException:
        window.swap.abort()
        raise
    finally:
        model.train_one_step = native
        actor.weights_backuper.discard_staged_actor()
