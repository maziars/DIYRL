"""Standalone, single-stage Megatron trainer for prepared updates."""

import hashlib
import json
import os
import sys
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from diyrl.gb10 import chunked_logprob, compat
from diyrl.gb10.checkpoint import preflight
from diyrl.gb10.masters import materialize
from diyrl.gb10.optimizer_swap import OptimizerSwap
from diyrl.generation import hybrid_metrics
from diyrl.profiles import QWEN35_4B, slime_model_arguments

from .data import prepare
from .options import model_args
from .packing import Budgets
from .step import train_step, validated


def initialize(
    hf, release, output, *, updates, resume=None, gdn="heads", lr=1e-6, reducer=None, memory_gib=94, cp_size=None
):
    from slime.backends.megatron_utils import model
    from slime.backends.megatron_utils.arguments import (
        megatron_parse_args,
        validate_args,
    )
    from slime.backends.megatron_utils.initialize import init
    from slime.utils.arguments import get_slime_extra_args_provider
    from slime.utils.distributed_utils import init_gloo_group

    compat.check_learner()
    world = int(os.environ["WORLD_SIZE"])
    if cp_size is None:
        cp_size = world
    if cp_size not in (1, world):
        raise ValueError("Expected CP=1 or CP=world size")
    if world not in (1, 2) or updates <= 0 or not 0 < memory_gib or not lr > 0:
        raise ValueError("Expected one or two ranks and positive updates, memory and learning rate")
    device = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(device)
    total = torch.cuda.get_device_properties(device).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1, memory_gib * 2**30 / total), device)
    dist.init_process_group("nccl", device_id=torch.device("cuda", device), timeout=timedelta(minutes=30))
    group = init_gloo_group()

    def check_inputs():
        identity = preflight(resume or release, Path(output) / "train", resume=resume is not None)
        return None, (identity, world, updates, gdn, lr, reducer, cp_size)

    validated(check_inputs, group)
    root = Path(__file__).resolve().parents[2] / "upstream/slime"
    flags = model_args(slime_model_arguments(root, QWEN35_4B))
    flags += """--actor-num-gpus-per-node 1 --num-gpus-per-node 1 --micro-batch-size 1
        --global-batch-size 1 --seq-length 262144 --max-tokens-per-gpu 131072
        --log-probs-max-tokens-per-gpu 131072 --attention-backend flash --attention-dropout 0
        --hidden-dropout 0 --attention-softmax-in-fp32 --recompute-granularity full
        --recompute-method uniform --recompute-num-layers 1 --rollout-batch-size 1
        --rollout-temperature 1 --rollout-top-p 1 --log-probs-chunk-size 128
        --seed 1234 --accumulate-allreduce-grads-in-fp32 --advantage-estimator grpo
        --entropy-coef 0 --kl-coef 0 --kl-loss-coef 0 --eps-clip 0.2 --eps-clip-high 0.28
        --loss-type custom_loss --custom-loss-function-path diyrl.long_context.loss.sft
        --custom-megatron-init-path diyrl.gb10.streaming_save.configure
        --use-rollout-logprobs --lr-decay-style constant --save-interval 1""".split()
    flags += [
        "--hf-checkpoint",
        str(hf),
        "--load",
        str(resume or release),
        "--save",
        str(Path(output) / "train"),
        "--actor-num-nodes",
        str(world),
        "--context-parallel-size",
        str(cp_size),
        "--train-iters",
        str(updates),
        "--num-rollout",
        str(updates),
        "--lr",
        str(lr),
    ]
    if cp_size != world:
        flags[flags.index("--global-batch-size") + 1] = str(world)
        flags[flags.index("--rollout-batch-size") + 1] = str(world)
    if resume is None:
        flags += ["--no-load-optim", "--no-load-rng", "--finetune"]
    else:
        if not (Path(resume) / "latest_checkpointed_iteration.txt").is_file():
            raise ValueError("Resume requires a completed Megatron checkpoint tree")
        flags += ["--use-checkpoint-opt-param-scheduler"]
    original = sys.argv
    try:
        sys.argv = [original[0], *flags]
        args = megatron_parse_args(get_slime_extra_args_provider())
    finally:
        sys.argv = original
    args.rank = dist.get_rank()
    validate_args(args)
    args.use_rollout_entropy = False
    args.diyrl_gdn = gdn
    args.diyrl_static_context = True
    args.custom_pg_loss_reducer_function_path = reducer
    if args.ref_load or args.kl_coef or args.kl_loss_coef or args.use_kl_loss:
        raise ValueError("Static training requires reference-free objectives")
    init(args)
    hybrid_metrics.install()
    models, optimizer, scheduler, iteration = model.initialize_model_and_optimizer(args)
    chunked_logprob._install_passthrough(models, required=True)
    if resume is not None:
        materialize(models, optimizer)
    if resume is not None and iteration != int(
        (Path(resume) / "latest_checkpointed_iteration.txt").read_text()
    ):
        raise RuntimeError("The restored iteration does not match the checkpoint tracker")
    return Trainer(args, models, optimizer, scheduler, iteration, output)


class Trainer:
    def __init__(self, args, models, optimizer, scheduler, iteration, output):
        self.args, self.models, self.optimizer, self.scheduler = args, models, optimizer, scheduler
        self.iteration = iteration
        self.swap = OptimizerSwap(Path(output) / "phase-swap" / f"rank-{args.rank}")
        self.healthy = True

    def update(self, rows, objective, budgets=Budgets(), *, notify=lambda *_a, **_k: None,
               skip_zero=False, reduction="native", divisor=None, weights=None):
        from slime.backends.megatron_utils.data import get_data_iterator

        if not self.healthy:
            raise RuntimeError("Previous update failed. Resume from a completed checkpoint.")
        from slime.utils.distributed_utils import get_gloo_group

        cp = self.args.context_parallel_size
        use_dp = cp == 1 and objective == "rl" and (
            dist.get_world_size() > 1 or skip_zero or reduction != "native"
        )

        def prepare_update():
            if not use_dp and cp != dist.get_world_size():
                raise ValueError("Prepared data parallelism currently requires RL")
            if reduction == "native" and (divisor is not None or weights is not None):
                raise ValueError("Native loss does not accept a divisor or weights")
            result = prepare(rows, objective, budgets, cp_size=cp,
                             device="cpu" if use_dp else "cuda", dp_packing=use_dp)
            # Include full, unsharded behavior scores and target masks. A
            # schedule alone cannot detect two files with equal row lengths.
            payload = json.dumps(rows, sort_keys=True, separators=(",", ":"), default=lambda v: v.tolist())
            return result, (self.iteration, objective, budgets, hashlib.sha256(payload.encode()).hexdigest(),
                            skip_zero, reduction, divisor, weights)

        fields, size = validated(prepare_update, get_gloo_group())
        packing = None
        if use_dp:
            from diyrl.gb10.dp_packing import Limits
            from .dp_schedule import prepared_step
            from .reductions import Reduction

            if self.args.custom_pg_loss_reducer_function_path and (skip_zero or reduction != "native"):
                raise ValueError("A custom prepared reducer requires dense native aggregation")
            self.args.custom_loss_function_path = "diyrl.generation.hybrid_metrics.policy_loss"
            self.healthy = False
            self.models[0].train()
            metrics, norm, ticket = prepared_step(
                self, fields, size, Limits(**vars(budgets)), Reduction(reduction, divisor, weights), skip_zero, notify
            )
            self.healthy = True
            self.iteration += 1
            return dict(iteration=self.iteration, grad_norm=float(norm), metrics=metrics,
                        packs=ticket.packs, partition=ticket.indices, packing=ticket.metrics,
                        lengths=fields["total_lengths"])
        if skip_zero or reduction != "native":
            from .reductions import Reduction
            from .sparse import schedule

            if objective != "rl" or self.args.context_parallel_size != 2 or self.args.custom_pg_loss_reducer_function_path:
                raise ValueError("Frozen reductions require CP=2 RL without an additional custom reducer")
            packing = schedule(fields, budgets, size, skip=skip_zero, reduction=Reduction(reduction, divisor, weights))
        self.args.custom_loss_function_path = (
            "diyrl.long_context.loss.sft"
            if objective == "sft"
            else "diyrl.generation.hybrid_metrics.policy_loss"
        )
        self.healthy = False
        self.models[0].train()
        metrics, grad_norm = train_step(
            self.args,
            self.iteration,
            0,
            get_data_iterator(fields),
            self.models,
            self.optimizer,
            self.scheduler,
            len(fields["micro_batch_indices"]),
            size,
            swap=self.swap,
            budgets=budgets,
            notify=notify,
        )
        self.healthy = True
        self.iteration += 1
        return dict(
            iteration=self.iteration,
            grad_norm=float(grad_norm),
            metrics=metrics,
            packs=fields["micro_batch_indices"],
            packing=packing,
            padded_lengths=fields["total_lengths"],
        )

    def save(self):
        from slime.backends.megatron_utils.model import save

        if not self.healthy or not self.swap.resident:
            raise RuntimeError("Cannot checkpoint incomplete optimizer state")
        save(self.iteration, self.models, self.optimizer, self.scheduler)
