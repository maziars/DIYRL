"""Fixed Qwen3.5-4B CP=1 replay. Run separately for each rank count and budget."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic

import torch
import torch.distributed as dist

from diyrl.gb10.dp_packing import Limits, preflight, train_step
from diyrl.long_context.data import prepare
from diyrl.long_context.packing import Budgets
from diyrl.long_context.step import Window
from diyrl.long_context.trainer import initialize
from verify_update import example, parameter_sample


def run(opts):
    from slime.backends.megatron_utils import model
    from slime.backends.megatron_utils.data import get_data_iterator
    from slime.utils.dp_schedule import build_dp_schedule
    from slime.utils.distributed_utils import get_gloo_group

    output = Path(os.environ["CHECKPOINT_ROOT"]) / "diyrl"
    log = Path(os.environ["RUN_RANK_DIR"])
    learner = initialize("/model", "/release", output, updates=opts.steps, cp_size=1)
    rank, world = dist.get_rank(), dist.get_world_size()
    args = learner.args
    from diyrl.gb10 import chunked_logprob

    os.environ["CHUNKED_LOGPROB_CHUNK_SIZE"] = "1024"
    chunked_logprob._patch_loss_calc()
    args.diyrl_static_context = False
    args.log_probs_chunk_size = 1024
    args.use_dynamic_batch_size = args.balance_data = True
    args.balance_by_flops = False
    args.custom_loss_function_path = "diyrl.generation.hybrid_metrics.policy_loss"
    limits = Limits(opts.budget, opts.evicted or opts.budget, opts.policy)
    args.max_tokens_per_gpu = limits.pack_limit
    config = model.get_model_config(learner.models[0])
    config.grad_scale_func = learner.optimizer.scale_loss
    config.timers = None
    rows = [example(n, "rl", i, isolate=False, perturb=False, one_shard=False)
            for i, n in enumerate(opts.lengths)]
    # Prepare full logical masks before partitioning. All ranks see identical input.
    full, size = prepare(rows, "rl", Budgets(131072, 131072), cp_size=1)
    args.global_batch_size = size
    # Only the combined pack tail is padded in the CP=1 online path.
    for i, row in enumerate(rows):
        n, r = len(row["input_ids"]), len(row["loss_mask"])
        full["total_lengths"][i], full["response_lengths"][i] = n, r
        full["tokens"][i] = full["tokens"][i][:n]
        for key in ("loss_masks", "rollout_log_probs", "advantages"):
            full[key][i] = full[key][i][:r]
    parts, packs, counts, sizes = build_dp_schedule(
        args, dict(dp_size=world, cp_size=1, vpp_size=1, microbatch_group_size_per_vp_stage=1),
        full["total_lengths"], global_batch_size=size, rollout_indices=full["rollout_ids"])
    assert sorted(i for part in parts for i in part) == list(range(len(rows))) and sizes == [size]
    data = {k: [v[i] for i in parts[rank]] for k, v in full.items() if k != "micro_batch_indices"}
    del full
    data.update(micro_batch_indices=packs[rank], num_microbatches=counts, global_batch_sizes=sizes)
    for step in range(1, opts.steps + 1):
        snapshot = {"before": parameter_sample(learner, "param")}
        events = []

        def trace(event, **fields):
            torch.cuda.synchronize()
            events.append({"event": event, "s": monotonic() - start, **fields})
            if event == "reduced":
                snapshot["grad"] = parameter_sample(learner, "grad")

        torch.cuda.reset_peak_memory_stats()
        dist.barrier()
        start = monotonic()
        plans = preflight(args, data, limits, learner.swap, get_gloo_group())
        window = Window(learner.swap, learner.optimizer, get_gloo_group(), trace)
        metrics, norm = train_step(args, step, 0, get_data_iterator(data), learner.models, learner.optimizer,
                                   learner.scheduler, counts[0], size, native=model.train_one_step,
                                   plans=plans, window=window)
        torch.cuda.synchronize()
        duration = monotonic() - start
        for kind in ("param", "exp_avg", "exp_avg_sq"):
            snapshot[kind] = parameter_sample(learner, kind)
        snapshot["delta"] = snapshot["param"] - snapshot["before"]
        assert snapshot["grad"].norm() > 0 and snapshot["delta"].norm() > 0
        if rank == 0:
            torch.save(snapshot, log / f"step-{step}.pt")
        stats = dict(step=step, seconds=duration, peak_gib=torch.cuda.max_memory_allocated()/2**30,
                     reserved_gib=torch.cuda.max_memory_reserved()/2**30, events=events,
                     result=dict(metrics=metrics, grad_norm=float(norm)), samples=learner.scheduler.num_steps,
                     plan=plans, partition=parts[rank])
        print("RESULT", json.dumps(stats), flush=True)
        (log / f"step-{step}.json").write_text(json.dumps(stats))
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budget", type=int, default=24576)
    parser.add_argument("--evicted", type=int)
    parser.add_argument("--policy", choices=["auto", "never", "always"], default="auto")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--lengths", nargs="+", type=int, default=[7920 - i * 15 for i in range(8)])
    run(parser.parse_args())
