"""Time disposable SFT and RL optimizer updates, including optimizer transfers.

A plan selects rows from a masked SFT corpus by exact length. RL here is a
capacity test using artificial scores. Never use these updates for training.
"""

import argparse
import gc
import json
import os
import threading
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch
import torch.distributed as dist

from diyrl.generation.hybrid_metrics import record_gaps
from diyrl.long_context.packing import Budgets
from diyrl.long_context.trainer import initialize


def fixed_sum(lengths, responses, masks, per_token):
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean

    if per_token:
        raise ValueError("Expected rollout-level outer reduction")
    masked = get_sum_of_sample_mean(lengths, responses, masks, calculate_per_token_loss=True)
    return lambda scores: masked(scores) / 262144


def example(corpus, case, i):
    n = case["lengths"][i]
    sample = corpus[n]
    tail = case.get("masked_tail", 0)
    target = case.get("tail_row", 0 if len(case["lengths"]) == 1 else None)
    if tail and (tail < 0 or target not in range(len(case["lengths"]))):
        raise ValueError("Use a nonnegative masked tail and select its zero-based tail_row in a pack")
    extra = tail if i == target else 0
    ids = sample["input_ids"] + [0] * extra
    labels = sample["labels"] + [-100] * extra
    if case["mode"] == "sft":
        return {"input_ids": ids, "labels": labels}
    mask = [int(y != -100) for y in labels[1:]]
    if case.get("dense"):
        mask = [int(j < n - 1 and j % 4 == 0) for j in range(len(mask))]
    return {
        "input_ids": ids,
        "loss_mask": mask,
        "rollout_log_probs": [-1.5] * len(mask),
        "advantages": 1.0 if not i else -1.0 / (len(case["lengths"]) - 1),
        "source_name": {
            "diyrl_generation": {"episode_backend": "cuda", "spans": [(0, len(mask), "cuda", 0)]}
        },
    }


def available():
    with open("/proc/meminfo") as info:
        return int(next(line.split()[1] for line in info if line.startswith("MemAvailable:"))) / 2**20


def memory():
    cuda = torch.cuda
    with open("/proc/vmstat") as stats:
        writes = int(next(line.split()[1] for line in stats if line.startswith("pswpout ")))
    return {
        "peak": cuda.max_memory_allocated() / 2**30,
        "res": cuda.max_memory_reserved() / 2**30,
        "available": available(),
        "pswpout": writes,
        "retries": cuda.memory_stats()["num_alloc_retries"],
    }


def measure(learner, case, rows):
    limits = Budgets(case.get("budget", 65536), 131072, case.get("policy", "auto"))
    trace = case["mode"] == "rl"
    if case.get("tidy"):
        gc.collect()
        torch.cuda.empty_cache()
    samples = [available()]
    stop = threading.Event()

    def watch():
        while not stop.wait(0.5):
            samples.append(available())

    marks = []

    def observe(event, **details):
        torch.cuda.synchronize()
        marks.append(dict(event=event, elapsed=perf_counter() - start, **details))

    monitor = threading.Thread(target=watch, daemon=True)
    monitor.start()
    try:
        dist.barrier()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        with record_gaps() if trace else nullcontext() as gaps:
            result = learner.update(rows, case["mode"], limits, notify=observe)
        if trace:
            count = sum(len(v) for v in gaps.arrays()[1].values())
            local = torch.tensor(count, device="cuda")
            dist.all_reduce(local)
            if int(local) != sum(sum(row["loss_mask"]) for row in rows):
                raise RuntimeError("Hybrid telemetry disagrees with the number of actor tokens")
        elapsed = perf_counter() - start
    finally:
        stop.set()
        monitor.join()
    active = sum(sum(row["loss_mask"]) if trace else sum(t != -100 for t in row["labels"]) for row in rows)
    return dict(
        event="step",
        rank=dist.get_rank(),
        case=case,
        elapsed=elapsed,
        marks=marks,
        minimum=min(*samples, available()),
        mem=memory(),
        active=active,
        **result,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/model")
    parser.add_argument("--release", default="/release")
    parser.add_argument("--plan", type=Path, default=Path("/plan.json"))
    parser.add_argument("--input", type=Path, default=Path("/input.jsonl"))
    args = parser.parse_args()
    cases = json.loads(args.plan.read_text())["cases"]
    lengths = {n for case in cases for n in case["lengths"]}
    corpus = {}
    with args.input.open() as source:
        for line in source:
            item = json.loads(line)
            n = len(item["input_ids"])
            if n in lengths:
                corpus.setdefault(n, item)
    if missing := lengths - corpus.keys():
        raise ValueError(f"No exact input for lengths {sorted(missing)}")
    root = Path(os.environ["CHECKPOINT_ROOT"]) / "diyrl"
    path = Path(os.environ["RUN_RANK_DIR"]) / "memory.jsonl"
    learner = initialize(args.model, args.release, root, updates=len(cases), reducer="__main__.fixed_sum")
    try:
        with path.open("x") as out:
            for case in cases:
                rows = [example(corpus, case, i) for i in range(len(case["lengths"]))]
                result = measure(learner, case, rows)
                print(json.dumps(result, allow_nan=False), file=out, flush=True)
                print(json.dumps(result, allow_nan=False), flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
