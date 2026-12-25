"""Isolate width overhead when long histories limit how many requests can run."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from time import monotonic
from uuid import uuid4

from diyrl.generation import worker
from diyrl.generation.mlx_capacity import private_tokens
from diyrl.generation.mlx_reload import PLUGIN_NAME
from lease_refresh import emit, stage


async def trial(args, width):
    cache = worker.CheckpointCache(args.cache)
    version = uuid4().hex + "-000001"
    native = worker.MacSGLang(cache, Path(sys.executable), width, 67584, 300, qwen35_prefill_block=512)
    log = Path(os.environ["RUN_RANK_DIR"]) / f"long-{width}.log"
    manifest = await asyncio.to_thread(stage, cache, args.source, version, native.context_length, log)
    signatures = []
    try:
        await native.activate(manifest)
        emit("ready", width=width, profile=native.native_profile)
        for boundary in (65024, 65536):
            (await native.http.post(native.url + "/flush_cache?timeout=30")).raise_for_status()
            prefix = [16, 17, 18, 19] * (boundary // 4)
            reserved = private_tokens(boundary + 1 + args.output)
            allowed = min(width, native.capacity.private // reserved)
            peak = 0
            dispatch = native._dispatch

            async def observed(ver, payload):
                nonlocal peak
                peak = max(peak, len(native.admission._active))
                return await dispatch(ver, payload)

            async def branch(last):
                data = await native.generate(version, dict(input_ids=prefix + [last], rid=uuid4().hex,
                    sampling_params=dict(temperature=0, max_new_tokens=args.output, ignore_eos=True)))
                meta = data["meta_info"]
                if len(data["output_ids"]) != args.output or meta["weight_version"] != version:
                    raise ValueError("Missing score or incorrect policy")
                return meta["cached_tokens"], data["output_ids"], [p[0] for p in meta["output_token_logprobs"]]

            cold = await branch(234)
            assert cold[0] == 0
            warm = await branch(234)
            assert warm[0] == boundary and warm[1:] == cold[1:]
            native._dispatch = observed
            for cycle in range(args.cycles):
                start = monotonic()
                rows = await asyncio.gather(*(branch(234 + i) for i in range(args.requests)))
                seconds = monotonic() - start
                if any(row[0] != boundary for row in rows) or rows[0][1:] != cold[1:]:
                    raise ValueError("Wrong cache hit or sampled scores under concurrent load")
                if peak > allowed or native.admission._active or native.admission.unconfirmed:
                    raise ValueError("MLX request reservation mismatch")
                signatures.append(rows)
                info = (await native.http.get(native.url + "/server_info")).raise_for_status().json()
                stats = info["internal_states"][0][PLUGIN_NAME]
                emit("trial", width=width, cycle=cycle, input=boundary+1, output=args.output, reserved=reserved,
                     permitted=allowed, active=peak, peak_gib=round(stats["peak_bytes"]/2**30, 2),
                     seconds=seconds, tokens_s=args.requests*args.output/seconds)
            native._dispatch = dispatch
    finally:
        await native.close()
    return signatures


async def run(args):
    data = {}
    for width in args.widths:
        data[width] = await trial(args, width)
        (Path(os.environ["EVAL_ROOT"]) / f"long-{width}.json").write_text(json.dumps(data[width]))
        if data[width] != data[args.widths[0]]:
            raise ValueError(f"Cross-width mismatch against {args.widths[0]} for {width}")
    emit("passed", widths=args.widths, exact=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--widths", nargs="+", type=int, choices=(32, 48, 64), default=[32, 48, 64])
    parser.add_argument("--requests", type=int, default=32)
    parser.add_argument("--output", type=int, default=48)
    parser.add_argument("--cycles", type=int, default=2)
    asyncio.run(run(parser.parse_args()))
