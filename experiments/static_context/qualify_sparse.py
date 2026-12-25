"""Compare short, repeatable dense and zero-skipping CP=2 RL updates on the same BF16 release."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic

import torch
import torch.distributed as dist

from diyrl.long_context.packing import Budgets
from diyrl.long_context.trainer import initialize
from verify_update import example, parameter_sample


def batch(step):
    rows = []
    for i, rid in enumerate((3, 5, 14, 15, 17, 19, 20, 3)):
        row = example(2011 - 17 * i, "rl", i, isolate=False, perturb=False, one_shard=False)
        row["rollout_id"] = rid
        row["advantages"] = 0.0 if step == 2 else {0: 1.0, 5: -0.5}.get(i, 0.0)
        rows.append(row)
    return rows


def run(args):
    output = Path(os.environ["CHECKPOINT_ROOT"]) / "diyrl"
    log = Path(os.environ["RUN_RANK_DIR"])
    trainer = initialize("/model", "/release", output, updates=3, resume=args.resume)
    assert dist.get_world_size() == 2
    for step in range(trainer.iteration + 1, args.stop + 1):
        snapshot = {"before": parameter_sample(trainer, "param")}
        events = []

        def trace(event, **fields):
            torch.cuda.synchronize()
            events.append({"event": event, "s": monotonic() - start, **fields})
            if event == "reduced":
                snapshot["grad"] = parameter_sample(trainer, "grad")

        data = batch(step)
        opts = {}
        if args.skip or args.reduction != "native":
            weights = {r["rollout_id"]: i + 1 for i, r in enumerate(data)} if args.reduction == "weighted" else None
            opts.update(skip_zero=args.skip, reduction=args.reduction, divisor=args.divisor, weights=weights)
        torch.cuda.reset_peak_memory_stats()
        dist.barrier()
        start = monotonic()
        result = trainer.update(data, "rl", Budgets(resident=2048, policy=args.eviction), notify=trace, **opts)
        torch.cuda.synchronize()
        duration = monotonic() - start
        for kind in ("param", "exp_avg", "exp_avg_sq"):
            snapshot[kind] = parameter_sample(trainer, kind)
        snapshot["delta"] = snapshot["param"] - snapshot["before"]
        assert bool(snapshot["grad"].norm()) == (step != 2) and snapshot["delta"].norm() > 0
        if not dist.get_rank():
            torch.save(snapshot, log / f"step-{step}.pt")
        stats = dict(step=step, seconds=duration, peak_gib=torch.cuda.max_memory_allocated()/2**30,
                     reserved_gib=torch.cuda.max_memory_reserved()/2**30, events=events, result=result,
                     samples=trainer.scheduler.num_steps)
        print("RESULT", json.dumps(stats), flush=True)
        (log / f"step-{step}.json").write_text(json.dumps(stats))
        if args.save == step:
            trainer.save()
    dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip", action="store_true")
    parser.add_argument("--reduction", default="native")
    parser.add_argument("--divisor", type=float)
    parser.add_argument("--eviction", default="never", choices=("auto", "never", "always"))
    parser.add_argument("--resume")
    parser.add_argument("--stop", type=int, default=3)
    parser.add_argument("--save", type=int)
    run(parser.parse_args())
