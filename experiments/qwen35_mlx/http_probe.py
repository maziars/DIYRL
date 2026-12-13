"""Measure native SGLang responses on a dedicated, disposable server (flushes its cache)."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean, median
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen


# Numeric Qwen3.5 tokenizer IDs for an appended observation, encoded without special tokens.
# "\nBrowser observation: the page is ready.\n"
OBSERVATION = [198, 17344, 21254, 25, 279, 2081, 369, 5354, 13, 198]


def read_prefix_ids(path):
    ids = json.loads(path.read_text())
    if not isinstance(ids, list) or not ids or any(type(token) is not int or token < 0 for token in ids):
        raise ValueError("Expected a nonempty JSON array of nonnegative token IDs")
    return ids


def http(url, route, payload=None, *, post=False):
    body = json.dumps(payload).encode() if payload is not None else None
    req = Request(url.rstrip("/") + route, data=body, headers={"Content-Type": "application/json"},
                  method="POST" if post or body is not None else "GET")
    with urlopen(req, timeout=300) as response:
        data = response.read()
        return json.loads(data) if "json" in response.headers.get_content_type() else data.decode()


def parse_rows(rows, expected_ids=None):
    values = {}
    for value, token, *_ in rows:
        if type(token) is not int or token in values or not math.isfinite(value) or value > 1e-4:
            raise ValueError(f"Invalid token score {token}, {value}")
        values[token] = value
    if expected_ids is not None and set(values) != set(expected_ids):
        raise ValueError("Native output scores cover different IDs than requested")
    return values


def generate(url, ids, count=1, *, temperature=0., target=None, rid=None, **params):
    payload = {
        "input_ids": ids, "return_logprob": True, "logprob_start_len": -1,
        "top_logprobs_num": 5, "return_text_in_logprobs": False,
        "sampling_params": {"temperature": temperature, "top_p": 1., "top_k": -1,
                            "max_new_tokens": count, "ignore_eos": True, **params},
    }
    if target is not None:
        payload["token_ids_logprob"] = [target]
    if rid is not None:
        payload["rid"] = rid
    start = time.perf_counter()
    reply = http(url, "/generate", payload)
    seconds = time.perf_counter() - start
    meta, tokens = reply["meta_info"], reply["output_ids"]
    scores = meta["output_token_logprobs"]
    if meta["prompt_tokens"] != len(ids) or len(tokens) != count or len(scores) != count:
        raise ValueError("Unexpected native prompt, output or score length")
    for token, row in zip(tokens, scores, strict=True):
        parse_rows([row], [token])
    top = meta["output_top_logprobs"]
    if len(top) != count or any(len(parse_rows(step)) != 5 for step in top):
        raise ValueError("Incomplete top-5 scores")
    selected = None
    if target is not None:
        requested = meta["output_token_ids_logprobs"]
        if len(requested) != count:
            raise ValueError("Incomplete queried-ID scores")
        selected = parse_rows(requested[0], [target])[target]
        if target == tokens[0] and selected != scores[0][0]:
            raise ValueError("Queried and sampled scores disagree in the same forward")
    cached = meta["cached_tokens"]
    if not 0 <= cached <= len(ids):
        raise ValueError("Invalid native cache hit length")
    return {"ids": tokens, "logprobs": [r[0] for r in scores], "top5": top,
            "selected": selected, "cached": cached, "seconds": seconds,
            "weight_version": meta.get("weight_version"), "prompt_length": len(ids)}


def distribution(values):
    ordered = sorted(values)
    if not ordered:
        raise ValueError("No paired observations")
    def quantile(q):
        return ordered[math.ceil(q * len(ordered)) - 1]
    return {"mean": fmean(ordered), "median": median(ordered), "p95": quantile(.95),
            "p99": quantile(.99), "max": ordered[-1], "min": ordered[0]}


def paired_metrics(reference, candidate):
    # Both rows must identify the same conditional event, including preceding generated tokens.
    if not reference or len(reference) != len(candidate):
        raise ValueError("Empty or unmatched observation counts")
    delta = []
    for a, b in zip(reference, candidate, strict=True):
        if (a["prefix_sha256"], a["token"]) != (b["prefix_sha256"], b["token"]):
            raise ValueError("Different token histories or selected IDs")
        gap = a["logprob"] - b["logprob"]
        if not math.isfinite(gap):
            raise ValueError("Nonfinite paired score")
        delta.append(gap)
    # Ratios are reference/candidate. These are diagnostic unless the candidate sampled the path.
    ratios = [math.exp(d) for d in delta]
    return {"n": len(delta), "abs": distribution([abs(d) for d in delta]),
            "signed_reference_minus_candidate": fmean(delta), "rmse": math.sqrt(fmean(d*d for d in delta)),
            "reference_over_candidate": distribution(ratios),
            "ess_fraction": fmean(ratios)**2 / fmean(r*r for r in ratios),
            "outside_diyrl_ppo_bounds": fmean(r < .8 or r > 1.28 for r in ratios),
            "sequence_log_ratio": sum(delta)}


def key(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def run_case(url, length, out_len, modes, prefix_ids, fixture=None, observation=OBSERVATION):
    def flush():
        # v0.5.9 returns 400 if a previous finished request is still retiring.
        deadline = time.monotonic() + 30
        while True:
            try:
                http(url, "/flush_cache?timeout=15", post=True)
                return
            except HTTPError as exc:
                if exc.code != 400 or time.monotonic() >= deadline:
                    raise
                time.sleep(.2)
    prompt = (prefix_ids * math.ceil(length / len(prefix_ids)))[:length]
    flush()
    producer = generate(url, prompt, out_len + 1)
    if producer["cached"] != 0:
        raise ValueError("Producer expected an empty cache")
    if fixture and prompt != fixture["prompt_ids"]:
        raise ValueError("Source fixture prompt mismatch")
    action = (fixture.get("action_ids", fixture["producer"]["ids"][:-1]) if fixture else producer["ids"][:-1])
    shared = prompt + action
    consumer = shared + observation
    branch_at = max(1, len(prompt) // 2)
    # Use the exact same consumer in every condition; vary only what existed before admission.
    def request(mode, prefix, count, **params):
        flush()
        if mode == "concurrent":
            with ThreadPoolExecutor(2) as pool:
                pending = pool.submit(generate, url, prompt, out_len + 1)
                row = generate(url, prefix, count, **params)
                other = pending.result()
                return row, other["ids"][:-1] == action
        if mode == "decode":
            other = generate(url, prompt, out_len + 1)
            if other["ids"][:-1] != action:
                return generate(url, prefix, count, **params), False
        elif mode == "prefill":
            generate(url, shared, 1)
        elif mode == "branch":
            generate(url, prompt[:branch_at] + [101 if prompt[branch_at] != 101 else 102], 1)
        elif mode != "cold":
            raise ValueError(mode)
        return generate(url, prefix, count, **params), True

    if fixture and consumer != fixture["consumer_ids"]:
        raise ValueError("Source fixture has different consumer history")
    reference = fixture["reference_rollout"] if fixture else request("cold", consumer, out_len, temperature=1.)[0]
    if len(reference["ids"]) != out_len:
        raise ValueError("Use the same output length as the saved fixture")
    if reference["cached"] != 0:
        raise ValueError("Cold sampled trajectory hit a prefix")
    reference_greedy, _ = request("cold", consumer, out_len)
    result = {"prompt_ids": prompt, "producer": producer, "action_ids": action, "consumer_ids": consumer,
              "reference_rollout": reference, "reference_greedy": reference_greedy, "conditions": {}}
    for mode in modes:
        greedy, producer_equal = request(mode, consumer, out_len)
        rows = []
        for i, token in enumerate(reference["ids"]):
            ids = consumer + reference["ids"][:i]
            scored, equal = request(mode, ids, 1, temperature=1., target=token)
            if scored["weight_version"] != producer["weight_version"]:
                raise ValueError("Policy changed during fixture")
            producer_equal &= equal
            rows.append({"token": token, "prefix_sha256": key(ids), "logprob": scored["selected"],
                         "top5": scored["top5"][0], "cached": scored["cached"], "seconds": scored["seconds"]})
        ref_rows = [{"token": token, "prefix_sha256": key(consumer + reference["ids"][:i]), "logprob": lp}
                    for i, (token, lp) in enumerate(zip(reference["ids"], reference["logprobs"], strict=True))]
        if mode == "cold":
            cold_pairs = []
            for i, row in enumerate(rows):
                prefix = consumer + reference["ids"][:i]
                repeat, _ = request("cold", prefix, 1, temperature=1., target=row["token"])
                if repeat["cached"] or repeat["weight_version"] != producer["weight_version"]:
                    raise ValueError("Expected independent cold repeat on same policy")
                cold_pairs.append({**row, "logprob": repeat["selected"], "top5": repeat["top5"][0]})
        else:
            cold_pairs = result["conditions"]["cold"]["rows"]
        hits = [r["cached"] for r in rows] + [greedy["cached"]]
        if mode == "cold" and any(hits):
            raise ValueError("Cold scoring hit a prefix after flush")
        if mode == "prefill" and any(h > len(shared) for h in hits):
            raise ValueError("Hit beyond prefilled prefix")
        if mode == "branch" and any(h > branch_at for h in hits):
            raise ValueError("Hit beyond divergent branch")
        if mode == "decode" and producer_equal and any(h > len(shared) for h in hits):
            # A chance match between the producer's final prediction and first observation token.
            raise ValueError("Uncontrolled overlap with observation")
        evidence = {"cold": "empty", "prefill": "prefill_hit" if min(hits) > 0 else "no_hit",
                    "branch": "branch_hit" if min(hits) > 0 else "no_hit",
                    "decode": "decode_hit" if min(hits) > length else
                              ("prefill_fallback" if min(hits) > 0 and max(hits) <= length else "inspect_hits"),
                    "concurrent": "concurrent_submissions_only"}[mode]
        if mode == "decode" and not producer_equal:
            evidence = "producer_did_not_reproduce_fixture"
        matched_top = [set(parse_rows(row["top5"])) == set(parse_rows(cold["top5"]))
                       for row, cold in zip(rows, cold_pairs, strict=True)]
        top1 = [max(parse_rows(row["top5"]), key=parse_rows(row["top5"]).get) ==
                max(parse_rows(cold["top5"]), key=parse_rows(cold["top5"]).get)
                for row, cold in zip(rows, cold_pairs, strict=True)]
        result["conditions"][mode] = {"provenance": evidence, "rows": rows, "greedy": greedy,
            "producer_ids_repeat": producer_equal, "greedy_sequence_equal": greedy["ids"] == reference_greedy["ids"],
            "same_history_top1_fraction": fmean(top1), "same_history_top5_set_fraction": fmean(matched_top),
            "cold_vs_test_scored_from_prompt": paired_metrics(cold_pairs, rows),
            "scored_from_prompt_vs_source_rollout": paired_metrics(rows, ref_rows),
            "source_rollout": "external_frozen_fixture" if fixture else "this_server"}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Dedicated test server; cache is flushed repeatedly")
    parser.add_argument("--lengths", type=int, nargs="+", default=[255])
    parser.add_argument("--tokens", type=int, default=4)
    parser.add_argument("--fixture", type=Path, help="Replay exact consumer and sampled IDs from a previous report")
    parser.add_argument("--prefix-ids", type=Path, required=True, help="JSON array of prompt token IDs")
    parser.add_argument("--modes", nargs="+", choices=["cold", "decode", "prefill", "concurrent", "branch"],
                        default=["cold", "prefill", "decode", "branch", "concurrent"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.lengths) < 2 or args.tokens < 1:
        parser.error("Use at least two prompt tokens and one output token")
    prefix_ids = read_prefix_ids(args.prefix_ids)
    info = http(args.url, "/server_info")
    # Whitelist metadata before writing. Some releases include launch credentials in server_info.
    config = {k: info[k] for k in (
        "model_path", "revision", "weight_version", "version", "dtype", "kv_cache_dtype", "page_size",
        "max_total_tokens", "chunked_prefill_size", "disable_overlap_schedule", "enable_mixed_chunk",
        "mamba_cache_chunk_size", "mamba_ssm_dtype", "disable_radix_cache", "mlx_enable_sampling",
    ) if k in info}
    result = {"server": config, "cases": []}
    modes = list(dict.fromkeys(["cold", *args.modes]))
    fixtures = {len(c["prompt_ids"]): c for c in json.loads(args.fixture.read_text())["cases"]} if args.fixture else {}
    for length in args.lengths:
        result["cases"].append(run_case(args.url, length, args.tokens, modes, prefix_ids,
                                        fixtures[length] if args.fixture else None))
        args.output.write_text(json.dumps(result, allow_nan=False) + "\n")
        print(f"{length} tokens: " + ", ".join(m + "=" + row["provenance"]
              for m, row in result["cases"][-1]["conditions"].items()), flush=True)


if __name__ == "__main__":
    main()
