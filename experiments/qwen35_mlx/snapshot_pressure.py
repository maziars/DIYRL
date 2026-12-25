"""Fill the native Qwen3.5 snapshot pool with independent, reusable prompt prefixes."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys

from fastapi import HTTPException
from time import monotonic
from uuid import uuid4

from diyrl.generation.mlx_reload import PLUGIN_NAME
from diyrl.generation.worker import CheckpointCache, MacSGLang
from lease_refresh import emit, stage


async def trial(args, capacity, reclaim):
    os.environ["DIYRL_MLX_SNAPSHOT_RECLAIM"] = str(int(reclaim))
    cache = CheckpointCache(args.cache)
    version = uuid4().hex + "-000001"
    worker = MacSGLang(cache, Path(sys.executable), args.slots, 67584, 300, qwen35_prefill_block=512,
                       recurrent_slots=capacity)
    native = Path(os.environ["RUN_RANK_DIR"]) / f"native-{capacity}-{int(reclaim)}.log"
    manifest = await asyncio.to_thread(stage, cache, args.source, version, worker.context_length, native)

    async def status():
        response = await worker.http.get(worker.url + "/server_info")
        return response.raise_for_status().json()["internal_states"][0][PLUGIN_NAME]

    async def request(n, length=513):
        ids = [5000 + n] + ([16, 17, 18, 19] * ((length + 3) // 4))[:length-1]
        result = await worker.generate(version, dict(input_ids=ids, rid=uuid4().hex,
                                       sampling_params=dict(max_new_tokens=4, temperature=0, ignore_eos=True)))
        meta = result["meta_info"]
        return result["output_ids"], [r[0] for r in meta["output_token_logprobs"]], meta.get("cached_tokens", 0)

    try:
        await worker.activate(manifest)
        initial = await status()
        emit("initial", capacity=capacity, reclaim=reclaim, state=initial)
        assert initial["snapshots"]["capacity"] == capacity
        count = args.count
        start = monotonic()
        results = []
        for base in range(0, count, args.slots):
            results += await asyncio.gather(*(request(i) for i in range(base, min(base + args.slots, count))))
        elapsed = monotonic() - start
        full = await status()
        emit("pressure", seconds=elapsed, requests=count, state=full)
        warm_start = monotonic()
        warm = await asyncio.gather(*(request(i) for i in range(count-args.slots, count)))
        warm_seconds = monotonic() - warm_start
        selected = results[-args.slots:]
        assert all(a[:2] == b[:2] for a, b in zip(selected, warm, strict=True))
        hits = sum(b[2] >= 512 for b in warm)
        long_cold = await request(count, args.length)
        long_warm = await request(count, args.length)
        assert long_cold[:2] == long_warm[:2]
        end = await status()
        emit("result", capacity=capacity, reclaim=reclaim, hits=hits, compared=len(warm),
             long_tokens=args.length, long_hit=long_warm[2], cold_s=elapsed, warm_s=warm_seconds,
             state=end, exact=True)
        if reclaim:
            assert hits == len(warm) and long_warm[2] >= args.length-512
            assert end["snapshots"]["reclaimed"] and not end["snapshots"]["skipped"]
        if args.cancel:
            # Branch from recent real cache hits while competing requests
            # allocate new checkpoints. Abort by RID and wait for native idle.
            ids = [uuid4().hex for _ in range(args.slots)]
            async def branch(i):
                prefix = count - args.slots + i
                tokens = [5000 + prefix] + [16, 17, 18, 19] * 128 + [250 + i] * 513
                try:
                    await worker.generate(version, dict(input_ids=tokens, rid=ids[i], sampling_params=dict(
                        max_new_tokens=256, temperature=0, ignore_eos=True)))
                    return "finished"
                except HTTPException as error:
                    if i >= 4 or error.status_code != 502:
                        raise
                    return "aborted"

            tasks = [asyncio.create_task(branch(i)) for i in range(args.slots)]
            try:
                async with asyncio.timeout(30):
                    while (await status())["live_requests"] < 4:
                        await asyncio.sleep(0.05)
                    await asyncio.gather(*(worker.abort(version, {"rid": rid}) for rid in ids[:4]))
                outcomes = await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
            drained = await status()
            emit("cancel", aborted=outcomes.count("aborted"), state=drained)
            assert outcomes.count("aborted") == 4 and not drained["live_requests"]
            assert not worker.in_flight and not worker.admission.unconfirmed
            next_version = version[:-1] + "2"
            fresh = await asyncio.to_thread(stage, cache, args.source, next_version, worker.context_length, native)
            await worker.activate(fresh)
            version = next_version
            new = await request(count - 1)
            assert new[:2] == results[-1][:2] and new[2] == 0
            assert (await status())["pid"] == initial["pid"]
            emit("cancel_and_refresh_passed", version=version)
    finally:
        await worker.close()


async def run(args):
    for cap in args.capacities:
        for mode in args.modes:
            await trial(args, cap, bool(mode))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--slots", type=int, default=32)
    parser.add_argument("--capacities", nargs="+", type=int, default=[128, 256])
    parser.add_argument("--modes", type=int, nargs="+", choices=(0, 1), default=[0, 1])
    parser.add_argument("--cancel", action="store_true")
    parser.add_argument("--count", type=int, default=320)
    parser.add_argument("--length", type=int, default=66000)
    asyncio.run(run(parser.parse_args()))
