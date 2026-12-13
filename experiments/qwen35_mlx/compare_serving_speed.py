"""Compare two matched, three-turn prompt-group timings and optionally enforce a throughput floor."""

import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median


def compare(control, candidate, enforce=False):
    for key in ("group_sizes", "prompt_lengths", "turns", "tokens_per_turn"):
        if control[key] != candidate[key]:
            raise ValueError(f"Different workloads: {key}")
    if enforce and any(not r.get("prompt_sha256") for r in (control, candidate)):
        raise ValueError("A throughput floor requires verified input hashes for both captures")
    if all(r.get("prompt_sha256") for r in (control, candidate)) and control["prompt_sha256"] != candidate["prompt_sha256"]:
        raise ValueError("Different prompt token hashes")
    outputs = sum(control["group_sizes"]) * control["turns"] * control["tokens_per_turn"]
    summary = {}
    for primed in (False, True):
        arms = []
        for report in (control, candidate):
            repetitions = [r for r in report["trials"] if not r["jit_warmup"] and r["primed"] == primed]
            if not repetitions:
                raise ValueError("Missing measured repetitions")
            if enforce and len(repetitions) < 2:
                raise ValueError("At least two repetitions per timing condition are required for the throughput floor")
            rows = sum(report["group_sizes"])
            for rep in repetitions:
                if len(rep["turns"]) != report["turns"] or not isfinite(rep["seconds"]) or rep["seconds"] <= 0:
                    raise ValueError("Incomplete or invalid timed trajectory group")
                for idx, turn in enumerate(rep["turns"]):
                    if (len(turn["hit_lengths"]) != rows or len(turn["prompt_lengths"]) != rows
                            or any(not 0 <= h <= n for h, n in zip(turn["hit_lengths"], turn["prompt_lengths"]))):
                        raise ValueError("Incomplete per-request timing or invalid reported cache hit")
                    if enforce and (len(set(turn.get("sampling_seeds", []))) != rows or
                                    len(turn.get("unique_completions", [])) != len(report["group_sizes"])
                                    or (idx == 0 and min(turn["unique_completions"]) < 2)):
                        raise ValueError("A throughput floor requires distinct seeds and observed group diversity")
            times = [r["seconds"] for r in repetitions]
            generated = sum(control["group_sizes"]) * control["turns"]
            missed = [sum(p - h for turn in r["turns"] for p, h in
                          zip(turn["prompt_lengths"], turn["hit_lengths"], strict=True)) for r in repetitions]
            arms.append({"repetitions": len(times), "median_wall_s": median(times),
                         "output_tokens_per_s": outputs / median(times),
                         "completed_turns_per_hour": generated * 3600 / median(times),
                         "uncached_prompt_tokens": median(missed)})
        stock, trial = arms
        summary["primed" if primed else "cold_first_turn"] = {
            "control": stock, "candidate": trial,
            "fraction_of_control": trial["output_tokens_per_s"] / stock["output_tokens_per_s"],
        }
    return {"group_sizes": control["group_sizes"], "prompt_lengths": control["prompt_lengths"], "turns": control["turns"],
            "output_tokens_per_turn": control["tokens_per_turn"], "timings": summary}


def compare_refill(control, candidate):
    for field in ("slots", "group_sizes", "prompts", "output_lengths", "observation_sha256", "turns_per_slot_lane"):
        if control[field] != candidate[field]:
            raise ValueError(f"Different refill workload: {field}")
    if control.get("prime_passes", 1) != candidate.get("prime_passes", 1):
        raise ValueError("Different pre-timing prime passes")
    timings = {}
    for primed in (False, True):
        arms = []
        for report in (control, candidate):
            trials = [t for t in report["trials"] if not t["warmup"] and t["primed"] == primed]
            if len(trials) < 2:
                raise ValueError("At least two measured refill trials per arm are required")
            live_requests = []
            private_hits = []
            for trial in trials:
                episodes = trial["episodes"]
                turns = [turn for ep in episodes for turn in ep["turns"]]
                if not isfinite(trial["seconds"]) or trial["seconds"] <= 0:
                    raise ValueError("Invalid wall time")
                if (len(episodes), len(turns), sum(t["output_tokens"] for t in turns)) != (32, 96, 8096):
                    raise ValueError("Incomplete measured refill records")
                if len({t["seed"] for t in turns}) != len(turns):
                    raise ValueError("Repeated seed in a measured refill trial")
                if (trial["completed_trajectories"], trial["completed_turns"], trial["output_tokens"]) != (32, 96, 8096):
                    raise ValueError("Incomplete refill workload")
                if trial["refills_before_last_initial_trajectory_finished"] < 1 or min(trial["unique_first75_per_group"]) < 2:
                    raise ValueError("The run did not demonstrate slot refill and sampled diversity")
                if primed:
                    if len(trial["prime_proofs"]) != 4 or any(
                        p["verified_hit_tokens"] <= p["max_shared_with_other_groups"] for p in trial["prime_proofs"]
                    ):
                        raise ValueError("Missing verified private prefix hit")
                    private_hits.append([sum(h > p["max_shared_with_other_groups"] for h in hits)
                                         for hits, p in zip(trial["first_turn_hits_by_group"], trial["prime_proofs"], strict=True)])
                live = sum(step["completed_s"] - step["submitted_s"]
                           for ep in trial["episodes"] for step in ep["turns"]) / trial["seconds"]
                live_requests.append(live)
            wall = median(t["seconds"] for t in trials)
            arms.append({"repetitions": len(trials), "median_wall_s": wall,
                         "output_tokens_per_s": 8096 / wall, "completed_trajectories_per_hour": 32 * 3600 / wall,
                         "completed_turns_per_hour": 96 * 3600 / wall, "mean_in_flight_requests": median(live_requests),
                         "native_hit_fraction": median(t["hit_fraction"] for t in trials),
                         "primed_first_turn_private_hits_per_group": private_hits,
                         "uncached_prompt_tokens": median(t["uncached_tokens"] for t in trials),
                         "early_refills": [t["refills_before_last_initial_trajectory_finished"] for t in trials]})
        baseline, optimized = arms
        timings["primed" if primed else "empty_at_start"] = {
            "control": baseline, "candidate": optimized,
            "fraction_of_control": optimized["output_tokens_per_s"] / baseline["output_tokens_per_s"]}
    return {"group_sizes": control["group_sizes"], "timings": timings}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--min-fraction-of-control", type=float,
                        help="Exit unsuccessfully when either workload falls below your chosen minimum")
    args = parser.parse_args()
    if args.min_fraction_of_control is not None and (not isfinite(args.min_fraction_of_control) or args.min_fraction_of_control <= 0):
        parser.error("The minimum fraction must be positive")
    baseline = json.loads(args.control.read_text())
    optimized = json.loads(args.candidate.read_text())
    if "turns_per_slot_lane" in baseline:
        result = compare_refill(baseline, optimized)
    else:
        result = compare(baseline, optimized, enforce=args.min_fraction_of_control is not None)
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.min_fraction_of_control is not None:
        raise SystemExit(int(any(r["fraction_of_control"] < args.min_fraction_of_control for r in result["timings"].values())))
