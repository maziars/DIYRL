"""Compare sparse qualification artifacts to both BF16 control executions."""

import argparse
import json
from pathlib import Path

import torch

from compare_updates import difference


def compare(paths, step):
    rows = [json.loads((p / f"step-{step}.json").read_text()) for p in paths]
    checks = [torch.load(p / f"step-{step}.pt", map_location="cpu", weights_only=True) for p in paths]
    if len(set(r["samples"] for r in rows)) != 1:
        raise ValueError("Optimizer schedules disagree")
    print(json.dumps(dict(step=step, seconds=[r["seconds"] for r in rows],
                          loss=[r["result"]["metrics"]["loss"] for r in rows],
                          norms=[r["result"]["grad_norm"] for r in rows],
                          forwards=[sum(e["event"] == "forward" for e in r["events"]) for r in rows],
                          samples=rows[0]["samples"])))
    for key in ("grad", "delta", "exp_avg", "exp_avg_sq", "param"):
        details = [difference(checks[0][key], x[key]) for x in checks[1:]]
        print(key, [(d["relative_l2"], d["cosine"], d["max_abs"]) for d in details])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories", nargs="+", type=Path)
    p.add_argument("--steps", type=int, nargs="+", default=[1, 2, 3])
    args = p.parse_args()
    for step in args.steps:
        compare(args.directories, step)
