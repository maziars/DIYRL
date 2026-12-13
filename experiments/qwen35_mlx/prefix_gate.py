"""Check paired cache trials; compare independent engines on identical cold token histories."""

import argparse
import json
from math import ceil, isfinite
import re
from pathlib import Path
from statistics import fmean

from prefix_matrix import CASES, TARGETS, compare


def check_scores(result, mode):
    count = 4 if mode == "greedy" else 1
    if any(len(result[k]) != count for k in ("ids", "logprobs", "requested", "top5")):
        raise ValueError("Incomplete scored output")
    expected = {str(k) for k in TARGETS}
    for token, lp, row, top in zip(result["ids"], result["logprobs"], result["requested"], result["top5"], strict=True):
        if (type(token) is not int or set(row) != expected or len(set(top)) != 5
                or not all(isfinite(v) and v <= .0001 for v in (lp, *row.values()))):
            raise ValueError("Invalid sampled ID or requested next-token scores")


def check_identity(files):
    if (not files or not {"config.json", "tokenizer.json", "tokenizer_config.json"} <= files.keys()
            or not any(name.endswith(".safetensors") for name in files)
            or any(not re.fullmatch("[0-9a-f]{64}", value) for value in files.values())):
        raise ValueError("Missing or invalid checkpoint file digests")
    return files


def gate(files, grid, lengths, widths, require_trace, max_gap, p99_gap, sidecar=None):
    cells = {}
    identity = None
    for filename in files:
        report = json.loads(filename.read_text())
        artifact = report.get("checkpoint_files")
        if artifact is not None and sidecar is not None and artifact != sidecar:
            raise ValueError("Recorded and supplied checkpoint digests disagree")
        fingerprint = check_identity(artifact or sidecar)
        trial_identity = (report["backend"], report["source_sha256"], report["version"], fingerprint, report["settings"])
        if identity is None:
            identity = trial_identity
        if trial_identity != identity:
            raise ValueError("Input files span different engines, checkpoints or input data")
        if report.get("targets") != TARGETS:
            raise ValueError("The report did not request the expected token scores")
        for row in report["cells"]:
            k = row["length"], row["mode"], row["width"], row["depth"]
            if k in cells:
                raise ValueError(f"Duplicate trial {k}")
            cells[k] = row

    if not cells:
        raise ValueError("No scored trials")
    failures, differences = [], []
    hits = witnessed = greedy_equal = greedy_trials = 0
    top1_equal = top5_equal = top_trials = 0
    for length in lengths:
        for mode in ("greedy", "scores"):
            anchor = cells.get((length, mode, 1, 0))
            if anchor is None:
                failures.append(f"Missing single cold reference at {length}/{mode}")
                continue
            for width in widths:
                for depth in (0, *CASES[length]):
                    label = (length, mode, width, depth)
                    row = cells.get(label)
                    if row is None:
                        failures.append(f"Missing trial {label}")
                        continue
                    ref, cold, warm = anchor["cold"], row["cold"], row["test"]
                    for scored in (ref, cold, warm):
                        check_scores(scored, mode)
                    expected = depth // grid * grid
                    if cold["cached"] or warm["cached"] != expected or row["prompt_sha256"] != anchor["prompt_sha256"]:
                        failures.append(f"Wrong history or cache depth in {label}")
                        continue
                    hits += int(expected > 0)
                    for pos, (a, b, c) in enumerate(zip(ref["top5"], cold["top5"], warm["top5"], strict=True)):
                        top_trials += 1
                        top1_equal += int(a[0] == b[0] == c[0])
                        top5_equal += int(set(a) == set(b) == set(c))
                        if not ref["ids"][pos] == cold["ids"][pos] == warm["ids"][pos]:
                            break
                    if mode == "greedy":
                        if all(r["decode_widths"] == [width] * (len(r["ids"]) - 1) for r in (cold, warm)):
                            witnessed += int(width > 1)
                        elif require_trace:
                            failures.append(f"Requested width not present on every scored decode tick in {label}")
                        greedy_trials += 1
                        greedy_equal += int(ref["ids"] == cold["ids"] == warm["ids"])
                        if ref["ids"] != cold["ids"] or cold["ids"] != warm["ids"]:
                            failures.append(f"Different greedy IDs in {label}")
                    comparisons = [(cold, warm), (ref, warm)]
                    if not depth and width != 1:
                        comparisons.append((ref, cold))
                    for left, right in comparisons:
                        if any(len(x["requested"]) != len(x["ids"]) for x in (left, right)):
                            raise ValueError(f"Unaligned requested scores in {label}")
                        for i, (a, b) in enumerate(zip(left["ids"], right["ids"], strict=True)):
                            lp, rp = left["requested"][i], right["requested"][i]
                            if set(lp) != set(rp):
                                raise ValueError(f"Different requested IDs in {label}")
                            gaps = [abs(lp[t] - rp[t]) for t in lp]
                            if a == b:
                                gaps.append(abs(left["logprobs"][i] - right["logprobs"][i]))
                            differences.extend(gaps)
                            if a != b:
                                break
    ordered = sorted(differences)
    p99 = ordered[ceil(.99 * len(ordered)) - 1] if ordered else None
    maximum = max(ordered) if ordered else None
    if not hits or maximum is None or maximum > max_gap or p99 > p99_gap:
        failures.append("Positive-hit coverage or logprob tolerance was not met")
    return {"backend": identity[0], "checkpoint_files": identity[3], "grid": grid, "checked_lengths": lengths, "offered_widths": widths,
            "positive_hit_trials": hits, "witnessed_multirow_greedy_trials": witnessed,
            "top1_equal": top1_equal, "top5_set_equal": top5_equal, "matched_next_token_histories": top_trials,
            "identical_greedy_trials": greedy_equal, "greedy_trials": greedy_trials,
            "paired_observations": len(ordered), "mean_abs": fmean(ordered) if ordered else None,
            "p99_abs": p99, "max_abs": maximum, "passed": not failures, "failures": failures}, cells


def cross_engine(left, right, lengths):
    comparisons = []
    for length in lengths:
        for mode in ("greedy", "scores"):
            k = length, mode, 1, 0
            if k not in left or k not in right:
                continue
            a, b = left[k], right[k]
            if a["prompt_sha256"] != b["prompt_sha256"]:
                raise ValueError("Cross-engine reference histories differ")
            comparisons.append({"length": length, "mode": mode, **compare(a["cold"], b["cold"], mode == "greedy")})
    return comparisons


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+")
    p.add_argument("--other", type=Path, nargs="+")
    p.add_argument("--grid", type=int, required=True)
    p.add_argument("--other-grid", type=int)
    p.add_argument("--max-gap", type=float, default=.001)
    p.add_argument("--p99-gap", type=float, default=.0001)
    p.add_argument("--lengths", type=int, choices=CASES, nargs="+", default=list(CASES))
    p.add_argument("--widths", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--require-trace", action=argparse.BooleanOptionalAction, default=True,
                   help="Require the requested number of live rows on every decoded token after prefill")
    p.add_argument("--checkpoint-files", type=Path, help="Independently hashed file map for a legacy capture")
    p.add_argument("--other-checkpoint-files", type=Path)
    args = p.parse_args()
    if args.grid < 1 or args.other and (args.other_grid is None or args.other_grid < 1):
        p.error("Specify a positive grid for each engine")
    options = (args.lengths, args.widths, args.require_trace, args.max_gap, args.p99_gap)
    a, left = gate(args.files, args.grid, *options, json.loads(args.checkpoint_files.read_text()) if args.checkpoint_files else None)
    result = {"engine": a}
    success = a["passed"]
    if args.other:
        b, right = gate(args.other, args.other_grid, *options, json.loads(args.other_checkpoint_files.read_text()) if args.other_checkpoint_files else None)
        if a["checkpoint_files"] != b["checkpoint_files"]:
            raise ValueError("Cross-engine checkpoint files differ")
        result.update(other_engine=b, cold_cross_engine=cross_engine(left, right, args.lengths))
        success = success and b["passed"]
    print(json.dumps(result, indent=2, allow_nan=False))
    raise SystemExit(0 if success else 1)
