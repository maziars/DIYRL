"""Compare short, repeatable dense and zero-skipping RL updates on the same BF16 release."""

import argparse
import json
import os
from pathlib import Path
from time import monotonic

import torch
import torch.distributed as dist

from diyrl.long_context.packing import Budgets
from diyrl.long_context.trainer import initialize
from compare_sparse import validate_fixture
from verify_update import example, parameter_sample


def batch(step, *, one_active=False):
    rows = []
    for i, rid in enumerate((3, 5, 14, 15, 17, 19, 20, 3)):
        row = example(2011 - 17 * i, "rl", i, isolate=False, perturb=False, one_shard=False)
        row["rollout_id"] = rid
        row["advantages"] = 0.0 if step == 2 else {0: 1.0, 5: -0.5}.get(i, 0.0)
        if one_active and i != 0:
            row["advantages"] = 0.0
        rows.append(row)
    return rows


def run(args):
    output = Path(os.environ["CHECKPOINT_ROOT"]) / "diyrl"
    log = Path(os.environ["RUN_RANK_DIR"])
    trainer = initialize("/model", "/release", output, updates=3, resume=args.resume, cp_size=args.cp_size)
    assert dist.get_world_size() in (1, 2)
    budgets = Budgets(resident=args.resident, evicted=args.evicted, policy=args.eviction)
    for step in range(trainer.iteration + 1, args.stop + 1):
        snapshot = {"before": parameter_sample(trainer, "param")}
        events = []

        def trace(event, **fields):
            torch.cuda.synchronize()
            events.append({"event": event, "s": monotonic() - start, **fields})
            if event == "reduced":
                snapshot["grad"] = parameter_sample(trainer, "grad")

        data = batch(step, one_active=step in args.one_active)
        opts = {}
        if args.skip or args.reduction != "native":
            weights = {r["rollout_id"]: i + 1 for i, r in enumerate(data)} if args.reduction == "weighted" else None
            opts.update(skip_zero=args.skip, reduction=args.reduction, divisor=args.divisor, weights=weights)
        torch.cuda.reset_peak_memory_stats()
        dist.barrier()
        start = monotonic()
        result = trainer.update(data, "rl", budgets, notify=trace, **opts)
        torch.cuda.synchronize()
        duration = monotonic() - start
        for kind in ("param", "exp_avg", "exp_avg_sq"):
            snapshot[kind] = parameter_sample(trainer, kind)
        snapshot["delta"] = snapshot["param"] - snapshot["before"]
        validate_fixture(step, trainer.scheduler.num_steps, result["grad_norm"])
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
    parser.add_argument("--cp-size", type=int, choices=(1, 2))
    parser.add_argument("--one-active", nargs="*", type=int, choices=(1, 3), default=None,
                        help="Use one contributing row on the specified updates (default when passed alone: 3)")
    parser.add_argument("--skip", action="store_true")
    parser.add_argument("--reduction", default="native")
    parser.add_argument("--divisor", type=float)
    parser.add_argument("--resident", type=int, default=2048)
    parser.add_argument("--evicted", type=int, default=Budgets.evicted)
    parser.add_argument("--eviction", default="never", choices=("auto", "never", "always"))
    parser.add_argument("--resume")
    parser.add_argument("--stop", type=int, default=3)
    parser.add_argument("--save", type=int)
    args = parser.parse_args()
    args.one_active = {3} if args.one_active == [] else set(args.one_active or ())
    run(args)
