"""Replay concurrent, synthetic Dressage timeline reads in fresh CPU processes."""

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
from time import monotonic
from types import SimpleNamespace

from diyrl.gb10.timeline import proxy_env, verify_import


async def trial(args):
    import httpx
    from dressage.proxy.server import create_app
    from dressage.proxy.trajectory_store import TrajectorySegment, TrajectoryStore

    verify_import()
    store = TrajectoryStore()

    def segment(key, turn, length):
        return TrajectorySegment(
            uid=f"{key}-{turn}", trajectory_id=key, instance_id=key, turn_id=str(turn),
            segment_index=turn, segment_count=args.turns, messages=[], tools=None,
            tokens=[41] * length, full_logprobs=[0.] * (length - 1) + [-0.75],
            full_loss_mask=[0] * (length - 1) + [1], full_versions=["-1"] * (length - 1) + ["7"],
            aligned_response_length=1, timestamp=float(turn),
            extra_info={"segment_view": "timeline", "token_build_mode": "tito"},
        )

    for i in range(args.turns):
        store.write(segment("episode", i, (i + 1) * args.tokens // args.turns))
    app = create_app(trajectory_store=store, sglang_client=SimpleNamespace(),
                     sglang_router_url="http://unused.test", token_build_mode="snapshot",
                     tokenizer=SimpleNamespace(chat_template="", apply_chat_template=lambda *a, **k: [1]))
    delays, writes = [], []
    done = asyncio.Event()

    async def heartbeat():
        while not done.is_set():
            start = monotonic()
            await asyncio.sleep(0.02)
            delays.append(monotonic() - start - 0.02)
            start = monotonic()
            store.write(segment("other", 0, 64))
            store.pop_trajectory("other")
            writes.append(monotonic() - start)

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        async def read():
            result = await client.post("/trajectory/read", json={
                "trajectory_id": "episode", "instance_id": "episode", "segment_view": "timeline", "drain": False,
            })
            content = result.raise_for_status().content
            return len(content), hashlib.sha256(content).hexdigest()

        ticker = asyncio.create_task(heartbeat())
        await asyncio.sleep(0)
        start = monotonic()
        try:
            responses = await asyncio.gather(*(read() for _ in range(args.readers)))
        finally:
            done.set()
            await ticker
        elapsed = monotonic() - start
    if len(set(responses)) != 1 or store.stats()["total_items"] != args.turns:
        raise RuntimeError("Concurrent reads changed the stored data or disagreed")
    # getrusage reports bytes on macOS and KiB on Linux.
    peak_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        peak_rss //= 1024
    print(json.dumps(dict(bytes=responses[0][0], digest=responses[0][1], seconds=elapsed,
                          max_loop_lag_s=max(delays), max_write_s=max(writes), unrelated_writes=len(writes),
                          max_rss_kib=peak_rss)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--turns", type=int, default=57)
    parser.add_argument("--tokens", type=int, default=65535)
    parser.add_argument("--readers", type=int, default=2)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if args.child:
        asyncio.run(trial(args))
        return
    source = Path(__file__).resolve().parents[1] / "upstream/dressage"
    results = []
    for enabled in (False, True):
        with proxy_env(dict(os.environ), source, enabled) as env:
            raw = subprocess.check_output([sys.executable, *sys.argv, "--child"], env=env, text=True)
        row = json.loads(raw.splitlines()[-1])
        results.append(row)
        print(json.dumps(dict(offload=enabled, **row)), flush=True)
    if results[0]["digest"] != results[1]["digest"]:
        raise ValueError("Patched response bytes differ from original")


if __name__ == "__main__":
    main()
