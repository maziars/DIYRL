"""Replay a qualification step on CPU, separating Adam errors from BF16 gradient noise."""

import argparse
import json
from pathlib import Path

import torch

from compare_updates import difference


def check(samples, grad_norm, previous=None):
    """Oracle for the first two steps of verify_update.py with its fixed optimizer flags."""
    before = samples["before"]
    grad = samples["grad"] * min(1.0, 1.0 / (grad_norm + 1.0e-6))
    if previous is None:
        step = 1
        first = second = torch.zeros_like(grad)
    else:
        step = 2
        if not torch.equal(previous["param"], before):
            raise ValueError("FP32 master weights differ from the supplied previous step")
        first, second = previous["exp_avg"], previous["exp_avg_sq"]
    first = 0.9 * first + 0.1 * grad
    second = 0.999 * second + 0.001 * grad.square()
    # At lr=1e-6 the AdamW decay multiplier (1 - 1e-6 * 0.01) rounds to one
    # in FP32. Allow rounding of bias correction and the fused CUDA update.
    expected = before - (1e-6 / (1 - 0.9**step)) * first / ((second / (1 - 0.999**step)).sqrt() + 1e-8)
    errors = {
        "first": difference(first, samples["exp_avg"]),
        "second": difference(second, samples["exp_avg_sq"]),
        "change": difference(expected - before, samples["delta"]),
        "after": difference(expected, samples["param"]),
    }
    for key, limit in (("first", 1e-5), ("second", 5e-5), ("change", 0.002)):
        relative = errors[key]["relative_l2"]
        if relative is None or relative > limit:
            raise ValueError(f"Unexpected {key} at step {step}: {errors[key]}")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path, help="Rank-zero update-1.pt or update-2.pt")
    parser.add_argument("--previous", type=Path, help="Matching update-1.pt, required for the second step")
    args = parser.parse_args()
    index = 2 if args.previous else 1
    if args.sample.name != f"update-{index}.pt":
        parser.error("Pass --previous for update-2.pt only")
    with args.sample.with_name("checks.jsonl").open() as source:
        record = next(item for item in map(json.loads, source) if item["iteration"] == index)
    samples = torch.load(args.sample, map_location="cpu", weights_only=True)
    previous = torch.load(args.previous, map_location="cpu", weights_only=True) if args.previous else None
    print(json.dumps(check(samples, record["grad_norm"], previous), indent=2))


if __name__ == "__main__":
    main()
