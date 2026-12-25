"""Static CP accumulation using the pinned Slime/Megatron optimizer step."""

import math

import torch
import torch.distributed as dist

from . import gate_norm


def _agree(value, group):
    reports = [None] * dist.get_world_size(group)
    dist.all_gather_object(reports, value, group=group)
    if any(r != reports[0] for r in reports[1:]):
        raise RuntimeError(f"CP ranks disagree on update or optimizer transfer: {reports}")


def validated(build, group):
    """All ranks either accept the same preflight result or leave before any GPU collective."""
    try:
        value, fingerprint = build()
    except Exception as error:
        _agree(("failed", type(error).__name__, str(error)), group)
        raise
    _agree(("ready", fingerprint), group)
    return value


class Window:
    """One forward/backward window. A generation spill can span the entire window."""

    def __init__(self, swap, optimizer, group, notify):
        self.swap, self.optimizer, self.group, self.notify = swap, optimizer, group, notify
        self.finished = False

    def _transfer(self, operation):
        def transfer():
            result = self.swap.evict(self.optimizer) if operation == "evict" else self.swap.reload()
            if operation == "reload" and result.get("verified") is not True:
                raise RuntimeError("Optimizer restore did not verify the local shard")
            # Shards may have different byte counts. Require the same operation
            # and success on every rank, even when only one disk failed.
            return result, operation

        try:
            result = validated(transfer, self.group)
        except BaseException:
            self.swap.abort()
            raise
        self.notify(operation, **result)

    def before(self, evict):
        if self.finished or not (self.swap.evicted or self.swap.resident):
            raise RuntimeError("Invalid or failed optimizer window")
        if evict and self.swap.resident:
            self._transfer("evict")

    def finish(self):
        if self.finished:
            raise RuntimeError("Gradient finalization ran twice")
        if self.swap.evicted:
            # Release cached activation blocks before restoring the Adam shards.
            torch.cuda.empty_cache()
            self._transfer("reload")
        if not self.swap.resident:
            raise RuntimeError("Cannot step with an unavailable optimizer")
        self.finished = True


class Batches:
    def __init__(self, iterator, plans, window, scale):
        self.iterator, self.plans, self.window, self.scale = iterator, iter(plans), window, scale

    def get_next(self, keys):
        evict, positions = next(self.plans)
        self.window.notify("prepare", evict=evict)
        self.window.before(evict)
        batch = self.iterator.get_next([*keys, "targets", "diyrl_coefficients"])
        batch["token_scale"] = self.scale
        batch["diyrl_notify"] = self.window.notify
        self.window.notify("forward", positions=positions, resident=self.window.swap.resident)
        return batch


def train_step(
    args,
    rollout_id,
    step_id,
    data_iterator,
    model,
    optimizer,
    opt_param_scheduler,
    num_microbatches,
    step_global_batch_size,
    microbatch_pbar=None,
    *,
    swap,
    budgets,
    notify=lambda *_a, **_k: None,
    native=None,
):
    from slime.backends.megatron_utils import model as backend
    from slime.utils.distributed_utils import get_gloo_group

    if (
        args.overlap_grad_reduce
        or args.overlap_param_gather
        or args.calculate_per_token_loss
        or args.allgather_cp
        or args.recompute_loss_function
        or args.data_pad_size_multiplier != 128
        or args.kl_coef
        or args.kl_loss_coef
        or args.use_kl_loss
        or args.ref_load
        or args.entropy_coef
        or args.ddp_average_in_collective
        or not args.use_distributed_optimizer
        or not args.accumulate_allreduce_grads_in_fp32
        or args.context_parallel_size not in (1, 2)
    ):
        raise ValueError(
            "Incompatible static-context optimizer, overlap, normalization or reference settings"
        )
    (iterator,) = data_iterator
    (chunk,) = model
    rows = iterator.rollout_data
    logical_rows = rows
    if rows.get("packing/padding_only") == [1]:
        from .sparse import padding_iterator

        if num_microbatches != 1 or iterator.micro_batch_indices != [[]]:
            raise ValueError("Unexpected empty optimizer schedule")
        iterator = padding_iterator(rows["tokens"][0].device)
        rows = iterator.rollout_data
    packs = iterator.micro_batch_indices[iterator.offset : iterator.offset + num_microbatches]
    plans = []
    for pack in packs:
        lengths = [rows["total_lengths"][i] for i in pack]
        if any(n % 256 for n in lengths):
            raise ValueError("Unaligned input bypassed the static context packer")
        plans.append(
            (
                budgets.requires_eviction(lengths, args.context_parallel_size),
                sum(lengths) // args.context_parallel_size,
            )
        )
    if len(packs) != num_microbatches or not packs:
        raise ValueError("Incomplete optimizer schedule")
    group = get_gloo_group()
    signature = [
        (i, rows["rollout_ids"][i], rows["total_lengths"][i], rows["response_lengths"][i])
        for pack in packs
        for i in pack
    ]
    _agree(
        (
            rollout_id,
            step_id,
            signature,
            plans,
            budgets,
            step_global_batch_size,
            args.custom_loss_function_path,
            args.custom_pg_loss_reducer_function_path,
            args.diyrl_gdn,
            swap.resident,
            swap.evicted,
        ),
        group,
    )
    # Check both installed FLA implementations before any optimizer transfer.
    launches = ()
    if args.context_parallel_size == 2:
        launches = validated(lambda: (gate_norm.bindings(), "gated-rmsnorm"), group)
    window = Window(swap, optimizer, group, notify)
    if budgets.policy == "never" and swap.evicted:
        window._transfer("reload")
    scale = None
    if rows.get("targets") is not None:
        count = sum(rows["loss_masks"][i].sum() for pack in packs for i in pack)
        if not count:
            raise ValueError("No supervised tokens in this optimizer update")
        scale = step_global_batch_size / count
    config = backend.get_model_config(chunk)
    original = config.finalize_model_grads_func
    config.grad_scale_func = optimizer.scale_loss
    config.timers = None

    def finalize(*a, **kw):
        notify("sync")
        backend.finalize_model_grads(*a, **kw)
        notify("reduced")
        window.finish()
        notify("optimizer")

    config.finalize_model_grads_func = finalize
    try:
        with gate_norm.fixed_gates(launches):
            result = (native or backend.train_one_step)(
                args,
                rollout_id,
                step_id,
                [Batches(iterator, plans, window, scale)],
                model,
                optimizer,
                opt_param_scheduler,
                num_microbatches,
                step_global_batch_size,
                microbatch_pbar,
            )
    except BaseException:
        swap.abort()
        raise
    finally:
        config.finalize_model_grads_func = original
    if not window.finished or not math.isfinite(float(result[1])):
        raise RuntimeError("CP step failed, discard process state and resume from a durable checkpoint")
    notify("complete")
    if "packing/diagnostic_mass" in logical_rows:
        from .sparse import scored_metrics

        return scored_metrics(result[0], logical_rows, step_global_batch_size), result[1]
    return result
