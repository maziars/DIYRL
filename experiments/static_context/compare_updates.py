"""Compare two trusted, synthetic verify_update.py artifacts by parameter/sequence coordinates."""

import argparse
import json
from pathlib import Path

import torch


def difference(reference, actual):
    a, b = reference.double().flatten(), actual.double().flatten()
    if a.shape != b.shape or not (a.isfinite().all() and b.isfinite().all()):
        raise ValueError("Incompatible shapes or nonfinite values")
    error = b - a
    return {
        "elements": a.numel(),
        "different": int(error.count_nonzero()),
        "max_abs": error.abs().max().item(),
        "mean_abs": error.abs().mean().item(),
        "relative_l2": float(error.norm() / a.norm()) if a.norm() else None,
        "cosine": float(torch.dot(a, b) / (a.norm() * b.norm())) if a.norm() and b.norm() else None,
    }


def compare(ref, other, case):
    if ref.keys() != other.keys():
        raise ValueError("The result sets contain different measurements")
    if not torch.equal(ref["coverage"], other["coverage"]):
        raise ValueError("CP score ownership or mask alignment changed")
    report = {}
    for key in ref:
        x, y = ref[key], other[key]
        if case == "isolation" and key in ("lp", "input_grad", "layer_input"):
            x, y = x[256:], y[256:]
        if case == "half-denominator" and key in ("grad", "input_grad"):
            x = 2 * x
        report[key] = difference(x, y)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument(
        "--case", choices=("matched", "isolation", "half-denominator", "resume"), default="matched"
    )
    args = parser.parse_args()
    result = compare(
        *(torch.load(p, map_location="cpu", weights_only=True) for p in (args.reference, args.candidate)),
        args.case,
    )
    print(json.dumps(result, indent=2))
    if args.case == "resume" and (result["live_before"]["different"] or result["before"]["different"]):
        raise SystemExit("Resumed policy or FP32 masters differ before the next forward")
    if args.case == "isolation" and (result["lp"]["different"] or result["layer_input"]["different"]):
        raise SystemExit("Perturbing a masked neighbor changed a packed example")
    if result["grad"]["cosine"] is None or result["grad"]["cosine"] < 0.99:
        raise SystemExit("Gradient comparison failed. Inspect the BF16 controls.")


if __name__ == "__main__":
    main()
