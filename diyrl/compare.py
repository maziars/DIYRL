"""Compare trusted Slime fingerprints and saved HF policy tensors."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

from safetensors import safe_open
import torch


def fingerprints(reference_path: Path, candidate_path: Path) -> dict:
    reference = torch.load(reference_path, map_location="cpu", weights_only=True)
    candidate = torch.load(candidate_path, map_location="cpu", weights_only=True)
    if (reference["step"], reference["dp_size"], reference["rank"]) != (
        candidate["step"], candidate["dp_size"], candidate["rank"]
    ):
        raise ValueError("Fingerprints must describe the same step and rank layout")
    reference_metrics = {**reference["loss"], "grad_norm": reference["grad_norm"]}
    candidate_metrics = {**candidate["loss"], "grad_norm": candidate["grad_norm"]}
    losses_match = reference_metrics.keys() == candidate_metrics.keys() and all(
        value == candidate_metrics[key] and math.isfinite(value)
        for key, value in reference_metrics.items()
    )
    reference_params = {key: value["sha1"] for key, value in reference["per_param"].items()}
    candidate_params = {key: value["sha1"] for key, value in candidate["per_param"].items()}
    params_match = (
        reference["n_params"] == candidate["n_params"]
        and reference["global_param_sq"] == candidate["global_param_sq"]
        and bool(reference_params) and reference_params == candidate_params
    )
    return {
        "step": reference["step"], "reference": reference_metrics, "candidate": candidate_metrics,
        "metrics_match": losses_match, "parameter_fingerprints_match": params_match,
        "parameters_checked": len(reference_params),
    }


def weights(checkpoint: Path) -> dict[str, tuple]:
    tensors = {}
    for shard in sorted(checkpoint.glob("*.safetensors")):
        with safe_open(shard, framework="pt", device="cpu") as model:
            for key in model.keys():
                if key in tensors:
                    raise ValueError(f"Duplicate tensor {key} in {checkpoint}")
                tensor = model.get_tensor(key)
                data = tensor.contiguous().reshape(-1).view(torch.uint8).numpy()
                tensors[key] = (str(tensor.dtype), tuple(tensor.shape), sha256(data).hexdigest())
    if not tensors:
        raise ValueError(f"No safetensors weights in {checkpoint}")
    return tensors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-steps", nargs="+", required=True, type=Path)
    parser.add_argument("--candidate-steps", nargs="+", required=True, type=Path)
    parser.add_argument("--reference-policies", nargs="+", required=True, type=Path)
    parser.add_argument("--candidate-policies", nargs="+", required=True, type=Path)
    args = parser.parse_args()
    if len(args.reference_steps) != len(args.candidate_steps):
        parser.error("Provide corresponding reference and candidate fingerprints")
    if len(args.reference_policies) != len(args.candidate_policies):
        parser.error("Provide corresponding reference and candidate policy directories")

    steps = [fingerprints(left, right) for left, right in zip(args.reference_steps, args.candidate_steps)]
    policies = []
    for reference, candidate in zip(args.reference_policies, args.candidate_policies):
        left, right = weights(reference), weights(candidate)
        mismatches = sorted(key for key in left.keys() | right.keys() if left.get(key) != right.get(key))
        policies.append({
            "reference": str(reference), "candidate": str(candidate),
            "tensors": len(left), "different_tensors": mismatches,
        })
    matched = all(step["metrics_match"] and step["parameter_fingerprints_match"] for step in steps)
    matched = matched and all(not policy["different_tensors"] for policy in policies)
    print(json.dumps({"matched": matched, "steps": steps, "policies": policies}, indent=2))
    return 0 if matched else 1


if __name__ == "__main__":
    sys.exit(main())
