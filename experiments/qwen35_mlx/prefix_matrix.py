"""Measure native cold/warm scores and greedy paths on a dedicated SGLang server."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import time
from urllib.error import HTTPError
import uuid

from http_probe import generate, http, key, parse_rows, read_prefix_ids


# (consumer length, number of IDs supplied to a one-token prefill producer)
CASES = {
    257: (63, 64, 65, 127, 128, 129, 255, 256),
    2049: (256, 1023, 1024, 1025, 2048),
    8193: (2048, 4095, 4096, 4097, 8192),
    12225: (4096, 8192, 12223, 12224),
    16385: (8192, 16384),
    32769: (16384, 32768),
}
TARGETS = [264, 5572, 26748, 220]


def checkpoint_files(path):
    names = ["config.json", "tokenizer.json", "tokenizer_config.json"]
    index = path / "model.safetensors.index.json"
    if index.is_file():
        names.append(index.name)
        shards = set(json.loads(index.read_text())["weight_map"].values())
    else:
        shards = {"model.safetensors"}
    if not shards or any(Path(n).name != n or not n.endswith(".safetensors") for n in shards):
        raise ValueError("Invalid safetensors shard list")
    result = {}
    for name in sorted(set(names) | shards):
        with (path / name).open("rb") as f:
            result[name] = hashlib.file_digest(f, "sha256").hexdigest()
    return result


def flush(url):
    for attempt in range(100):
        try:
            http(url, "/flush_cache?timeout=30", post=True)
            return
        except HTTPError as error:
            if error.code != 400 or attempt == 99:
                raise
            time.sleep(.2)


def measure(url, prompt, width, mode, version, log):
    # Place peers on separate radix branches with short, unequal lengths.
    inputs = [prompt] + [[17000 + n, *prompt[1:29 + n]] for n in range(1, width)]
    rid = "diyrl-batch-matrix-" + uuid.uuid4().hex
    rids = [f"{rid}-{i}" for i in range(width)]
    count = 4 if mode == "greedy" else 1
    payload = {
        "input_ids": inputs if width > 1 else prompt, "rid": rids if width > 1 else rids[0],
        "return_logprob": True, "top_logprobs_num": 5, "logprob_start_len": -1,
        "token_ids_logprob": TARGETS,
        "sampling_params": {"temperature": 0. if mode == "greedy" else 1., "top_p": 1.,
                            "top_k": -1, "max_new_tokens": count, "ignore_eos": True},
    }
    with log.open("r") if log else open("/dev/null") as trace:
        trace.seek(0, 2)
        start = time.perf_counter()
        response = http(url, "/generate", payload)
        seconds = time.perf_counter() - start
        ticks = [int(w) for w, ids in re.findall(r"DIYRL_DECODE width=(\d+) rids=([^\n]*)", trace.read())
                 if rids[0] in ids.strip().split(",")]
    responses = response if isinstance(response, list) else [response]
    replies = {r["meta_info"]["id"]: r for r in responses}
    if set(replies) != set(rids) or len(responses) != width:
        raise ValueError("Native response IDs differ from submitted requests")
    for i, r in enumerate(rids):
        m = replies[r]["meta_info"]
        if (m["prompt_tokens"] != len(inputs[i]) or m["weight_version"] != version
                or i > 0 and m["cached_tokens"] != 0):
            raise ValueError("Unexpected prompt, policy or peer prefix hit")
    target = replies[rids[0]]
    meta = target["meta_info"]
    ids = target["output_ids"]
    scores = meta["output_token_logprobs"]
    if len(ids) != count or [row[1] for row in scores] != ids or not all(math.isfinite(row[0]) for row in scores):
        raise ValueError("Incomplete native sampled-token scores")
    requested = [parse_rows(row, TARGETS) for row in meta["output_token_ids_logprobs"]]
    tops = [parse_rows(row) for row in meta["output_top_logprobs"]]
    if len(requested) != count or len(tops) != count or any(len(t) != 5 for t in tops):
        raise ValueError("Incomplete native next-token distribution")
    for (value, token, *_), queried, top in zip(scores, requested, tops, strict=True):
        if (token in queried and value != queried[token]) or (token in top and value != top[token]):
            raise ValueError("Native sampled-token score disagrees with same-forward queried or top-k score")
    return {"cached": meta["cached_tokens"], "seconds": seconds, "ids": ids, "logprobs": [row[0] for row in scores],
            "requested": [{str(k): v for k, v in row.items()} for row in requested],
            "top5": [sorted(row, key=row.get, reverse=True) for row in tops], "decode_widths": ticks}


def compare(a, b, greedy):
    # Stop after the first different output ID; subsequent input histories differ.
    gaps = []
    for i, (x, y) in enumerate(zip(a["ids"], b["ids"], strict=True)):
        gaps.extend(abs(a["requested"][i][str(t)] - b["requested"][i][str(t)]) for t in TARGETS)
        if x == y:
            gaps.append(abs(a["logprobs"][i] - b["logprobs"][i]))
        if x != y:
            break
    return {"scores": len(gaps), "max_abs": max(gaps), "mean_abs": sum(gaps) / len(gaps),
            "top1_equal_first": a["top5"][0][0] == b["top5"][0][0],
            "top5_set_equal_first": set(a["top5"][0]) == set(b["top5"][0]),
            "greedy_ids_equal": a["ids"] == b["ids"] if greedy else None}


def run(args):
    source = read_prefix_ids(args.prefix_ids)
    info = http(args.url, "/model_info")
    version = info["weight_version"]
    generate(args.url, [42, 93, 101])
    settings = http(args.url, "/server_info")
    if settings.get("disable_radix_cache") is not False:
        raise ValueError("A dedicated server with radix caching enabled is required")
    result = {"model_path": info["model_path"], "version": version, "backend": args.backend,
              "source_sha256": key(source), "targets": TARGETS, "settings": {k: settings.get(k) for k in
                   ("version", "dtype", "chunked_prefill_size", "page_size", "disable_radix_cache", "max_running_requests",
                    "enable_deterministic_inference", "attention_backend", "cuda_graph_bs", "mamba_scheduler_strategy",
                    "mamba_radix_cache_strategy", "disable_overlap_schedule", "enable_mixed_chunk", "enable_dynamic_chunking")},
              "cells": []}
    states = settings.get("internal_states", [])
    if len(states) == 1 and "diyrl_mlx" in states[0]:
        native = states[0]["diyrl_mlx"]
        result["settings"]["mlx_cache_profile"] = {k: native.get(k) for k in ("prefill_block", "decode_width")}
    if args.hash_local_checkpoint:
        result["checkpoint_files"] = checkpoint_files(Path(info["model_path"]))
    for length in args.lengths:
        prompt = (source * math.ceil(length / len(source)))[:length]
        depths = CASES[length] if args.depths is None else [d for d in args.depths if 0 < d < length]
        for mode in args.modes:
            for width in sorted(set(args.widths) | {1}):
                def arm(depth):
                    flush(args.url)
                    if depth:
                        primed = generate(args.url, prompt[:depth], 1)
                        if primed["cached"] or primed["weight_version"] != version:
                            raise ValueError("Invalid prefill producer")
                    data = measure(args.url, prompt, width, mode, version, args.server_log)
                    if not 0 <= data["cached"] <= depth:
                        raise ValueError(f"Unexpected prefix hit {data['cached']} at supplied depth {depth}")
                    return data
                cold = arm(0)
                if width == 1:
                    single = cold
                for depth in (0, *depths):
                    warm = arm(depth)
                    cell = {"length": length, "prompt_sha256": key(prompt), "depth": depth,
                            "width": width, "mode": mode, "cold": cold, "test": warm,
                            "same_width": compare(cold, warm, mode == "greedy"),
                            "from_single_cold": compare(single, warm, mode == "greedy")}
                    result["cells"].append(cell)
                tmp = args.output.with_suffix(".pending")
                tmp.write_text(json.dumps(result, allow_nan=False) + "\n")
                tmp.replace(args.output)
                print(length, mode, width, len(result["cells"]), flush=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--url", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--backend", required=True)
    p.add_argument("--prefix-ids", type=Path, required=True, help="JSON array of prompt token IDs")
    p.add_argument("--hash-local-checkpoint", action="store_true",
                   help="Hash the loaded directory when running this probe on the serving host")
    p.add_argument("--server-log", type=Path, help="Optional server log with request-ID decode-width instrumentation")
    p.add_argument("--widths", type=int, nargs="+", default=[1, 4, 16])
    p.add_argument("--lengths", type=int, choices=CASES, nargs="+", default=list(CASES))
    p.add_argument("--depths", type=int, nargs="+", help="Override prefill lengths, in tokens")
    p.add_argument("--modes", choices=("greedy", "scores"), nargs="+", default=["greedy", "scores"])
    args = p.parse_args()
    if min(args.widths) < 1:
        p.error("Widths must be positive")
    run(args)
