"""Score the same recorded TITO prefixes and sampled IDs on CUDA and MLX."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean

import httpx

from .protocol import validate_generation
from .publish import worker_client


def gap(left: list[float], right: list[float]) -> dict:
    distances = sorted(abs(a - b) for a, b in zip(left, right, strict=True))
    return {
        "count": len(distances), "mean_abs": fmean(distances),
        "p95_abs": distances[math.ceil(0.95 * len(distances)) - 1], "max_abs": distances[-1],
    }


def selected_score(client, url, payload, token, version):
    response = client.post(url, json=payload)
    data = response.raise_for_status().json()
    validate_generation(data, len(payload["input_ids"]), version)
    entry, = data["meta_info"]["output_token_ids_logprobs"][0]
    if entry[1] != token or not math.isfinite(entry[0]):
        raise ValueError("The selected logprob does not match the requested token ID")
    return entry[0]


def replay(args: argparse.Namespace) -> dict:
    raw = args.capture.read_bytes()
    calls = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if args.capture_version:
        calls = [
            call for call in calls if str(call["response"]["meta_info"]["weight_version"]) == args.capture_version
        ]
    versions = {str(call["response"]["meta_info"]["weight_version"]) for call in calls}
    if len(versions) != 1:
        raise ValueError("Replay requires native requests from a single policy")
    rows = []
    with (
        httpx.Client(base_url=args.cuda, timeout=120, trust_env=False) as cuda,
        worker_client(args.worker, args.token_file) as mac,
    ):
        for turn, call in enumerate(calls):
            request, reply = call["request"], call["response"]
            validate_generation(reply, len(request["input_ids"]))
            ids = reply["output_ids"]
            offsets = range(len(ids))
            if args.per_turn and len(ids) > args.per_turn:
                offsets = [round(i * (len(ids) - 1) / (args.per_turn - 1)) for i in range(args.per_turn)]
            for offset in offsets:
                token = ids[offset]
                payload = {
                    "input_ids": request["input_ids"] + ids[:offset],
                    "sampling_params": {**request["sampling_params"], "max_new_tokens": 1},
                    "return_logprob": True, "return_text_in_logprobs": False, "logprob_start_len": -1,
                    "token_ids_logprob": [token],
                }
                c = selected_score(cuda, "/generate", payload, token, args.cuda_version)
                m = selected_score(mac, f"/policies/{args.mac_version}/generate", payload, token, args.mac_version)
                rows.append({
                    "turn": turn, "offset": offset, "token_id": token, "cuda": c, "mac": m,
                    "capture": reply["meta_info"]["output_token_logprobs"][offset][0],
                })
    cuda = [row["cuda"] for row in rows]
    mac = [row["mac"] for row in rows]
    captured = [row["capture"] for row in rows]
    return {
        "capture_sha256": hashlib.sha256(raw).hexdigest(), "capture_version": versions.pop(),
        "cuda_version": args.cuda_version, "mac_version": args.mac_version,
        "mac_vs_cuda": gap(mac, cuda), "cuda_vs_capture": gap(cuda, captured),
        "mac_vs_capture": gap(mac, captured), "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--capture-version", help="Select one policy from a multi-iteration capture")
    parser.add_argument("--cuda", required=True)
    parser.add_argument("--cuda-version", required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--mac-version", required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--per-turn", type=int, help="Evenly spaced positions per turn. Defaults to all.")
    args = parser.parse_args()
    if args.per_turn is not None and args.per_turn < 2:
        parser.error("--per-turn must be at least two")
    print(json.dumps(replay(args), indent=2))


if __name__ == "__main__":
    main()
