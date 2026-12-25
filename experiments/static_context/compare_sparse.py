"""Compare sparse qualification artifacts to both BF16 control executions."""

import argparse
import json
import math
from pathlib import Path

import torch

if __package__:
    from .compare_updates import difference
else:
    from compare_updates import difference


def norm_change(reference, candidate, *, max_relative_error=None):
    """Megatron reports the global pre-clip L2 norm independently of the sampled coordinates."""
    if any(not math.isfinite(value) or value < 0 for value in (reference, candidate)):
        raise ValueError("Expected finite, nonnegative gradient norms")
    if (reference == 0) != (candidate == 0):
        raise ValueError("A zero and nonzero gradient cannot be equivalent")
    ratio = candidate / reference if reference else None
    error = None if ratio is None else abs(ratio - 1)
    if max_relative_error is not None:
        if not math.isfinite(max_relative_error) or max_relative_error < 0:
            raise ValueError("Expected a finite nonnegative norm tolerance")
        if error is not None and error > max_relative_error:
            raise ValueError(f"Pre-clip norm ratio {ratio} exceeds relative tolerance {max_relative_error}")
    return dict(ratio=ratio, signed_delta=candidate - reference, relative_error=error)


def validate_fixture(step, samples, norm):
    """Check the expected logical progress even when two executions share the same error."""
    if samples != 7 * step:
        raise ValueError(f"Expected {7 * step} logical rollouts at step {step}, got {samples}")
    if not math.isfinite(norm) or norm < 0 or (norm == 0) != (step == 2):
        raise ValueError(f"Unexpected full gradient norm {norm} at step {step}")


def compare(paths, step, *, verify_adam=False, max_norm_relative_error=None):
    rows = [json.loads((p / f"step-{step}.json").read_text()) for p in paths]
    checks = [torch.load(p / f"step-{step}.pt", map_location="cpu", weights_only=True) for p in paths]
    for row in rows:
        validate_fixture(step, row["samples"], row["result"]["grad_norm"])
    if step == 1 and any(not torch.equal(checks[0]["before"], x["before"]) for x in checks[1:]):
        raise ValueError("Different starting FP32 master weights in the sample")
    norms = [r["result"]["grad_norm"] for r in rows]
    changes = [norm_change(norms[0], g, max_relative_error=max_norm_relative_error) for g in norms[1:]]
    print(json.dumps(dict(step=step, seconds=[r["seconds"] for r in rows],
                          loss=[r["result"]["metrics"]["loss"] for r in rows],
                          norms=norms, norm_changes=changes,
                          forwards=[sum(e["event"] == "forward" for e in r["events"]) for r in rows],
                          samples=rows[0]["samples"])))
    if verify_adam and step in (1, 2):
        from verify_adam import check

        for path, sample, row in zip(paths, checks, rows, strict=True):
            previous = None
            if step == 2:
                previous = torch.load(path / "step-1.pt", map_location="cpu", weights_only=True)
            errors = check(sample, row["result"]["grad_norm"], previous)
            print("Adam relative L2", {name: stats["relative_l2"] for name, stats in errors.items()})
    for key in ("before", "grad", "delta", "exp_avg", "exp_avg_sq", "param"):
        details = [difference(checks[0][key], x[key]) for x in checks[1:]]
        print(key, [(d["relative_l2"], d["cosine"], d["max_abs"]) for d in details])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directories", nargs="+", type=Path)
    p.add_argument("--steps", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--max-norm-relative-error", type=float,
                   help="Fail if the full pre-clipping gradient length changes beyond this fraction")
    p.add_argument("--verify-adam", action="store_true",
                   help="Check Adam moments and parameter deltas on the first two default optimizer steps")
    args = p.parse_args()
    for step in args.steps:
        compare(args.directories, step, verify_adam=args.verify_adam,
                max_norm_relative_error=args.max_norm_relative_error)
