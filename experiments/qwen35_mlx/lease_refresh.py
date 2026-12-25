"""Loopback fault injection with a real Studio worker and two local HF exports."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import secrets
import socket
import sys
from time import monotonic
from uuid import uuid4

from fastapi import HTTPException
import httpx
import uvicorn

from diyrl.generation.hybrid_pool import DrainRequest, HybridRouterClient, WorkerReady
from diyrl.generation.protocol import checkpoint_manifest
from diyrl.generation.scheduler import RolloutTarget
from diyrl.generation.qwen35_serving import verify_serving_profile
from diyrl.generation.worker import CheckpointCache, MacSGLang, create_app


def emit(event, **fields):
    print(json.dumps({"event": event, **fields}), flush=True)


def stage(cache, source, version, context, log):
    """Use links on a single local volume. Do not change the supplied model files."""
    manifest = checkpoint_manifest(source, version, context)
    cache.begin(manifest)
    for name in manifest.files:
        os.link(source / name, cache.root / version / name)
    (cache.root / version / ".sglang.log").symlink_to(log)
    return manifest


async def run(args):
    cache = CheckpointCache(args.cache)
    run_id, token = uuid4().hex, secrets.token_hex(32)
    context = 67584
    worker = MacSGLang(cache, Path(sys.executable), args.slots, context, 240, qwen35_prefill_block=512)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    url = f"http://127.0.0.1:{sock.getsockname()[1]}"
    server = uvicorn.Server(uvicorn.Config(create_app(worker, token), access_log=False, log_level="warning"))
    serving = asyncio.create_task(server.serve(sockets=[sock]))
    pool = HybridRouterClient(url, token, request_timeout=180)
    http = pool.worker_api.http
    actual_delete = http.delete
    native = []
    original = worker._dispatch

    async def observe(version, payload):
        native.append((version, payload["rid"]))
        return await original(version, payload)

    worker._dispatch = observe
    prompt = [16, 17, 18, 19] * 2048 + [20]
    identities, scores = [], []
    try:
        async with asyncio.timeout(10):
            while not server.started:
                if serving.done():
                    await serving
                    raise RuntimeError("worker failed to start")
                await asyncio.sleep(0.05)
        for iteration, source in enumerate((args.first, args.second, args.first)):
            version = f"{run_id}-{iteration:06d}"
            manifest = await asyncio.to_thread(stage, cache, source, version, context,
                                               Path(os.environ["RUN_RANK_DIR"]) / "native.log")
            receipt = (await http.post(f"{url}/policies/{version}/activate", timeout=300)).raise_for_status().json()
            status = (await http.get(url + "/status")).raise_for_status().json()
            verify_serving_profile("mlx", "studio", status)
            identities.append((receipt["child_pid"], receipt["scheduler_pid"]))
            assert len(set(identities)) == 1 and receipt["version"] == version
            emit("activated", version=version, identity=identities[-1], profile=worker.native_profile,
                 mode=receipt["load_mode"], load_seconds=receipt["load_seconds"])
            pool.open_worker("studio", WorkerReady(backend="mac", url=url, slots=args.slots,
                                                   version=version, native_version=version))
            session = f"test-{iteration}"
            pool.register(session, RolloutTarget(run=run_id, rollout_id=iteration, max_lag=0))
            async def turn(index):
                reply = await pool.generate(prompt, {"max_new_tokens": 4, "temperature": 0, "ignore_eos": True},
                                            request_id=f"turn-{iteration}-{index}", routing_key=session,
                                            logprob_start_len=-1)
                assert reply.weight_version == version and len(reply.output_ids) == 4
                return reply.output_ids, reply.output_token_logprobs, reply.meta_info.get("cached_tokens", 0)

            ids, logprobs, cached = await turn(0)
            assert cached == 0, "A new policy must not inherit a cached prompt"
            scores.append((ids, logprobs))
            mode = ("before_delete", "lost_ack", "unreachable")[iteration]
            attempts = []

            async def faulty(path, **kwargs):
                attempts.append(path)
                if mode == "unreachable":
                    raise httpx.ConnectError("injected offline")
                if mode == "lost_ack":
                    await actual_delete(path, **kwargs)
                raise httpx.RemoteProtocolError("injected disconnect")

            http.delete = faulty
            started = monotonic()
            if iteration == 1:
                # Release and reacquire the same logical session at this policy.
                await pool._start_release(session, pool.episodes[session])
                http.delete = actual_delete
                again = await turn(1)
                assert again[:2] == scores[-1] and again[2] > 0
                (await actual_delete(attempts[0])).raise_for_status()
                assert worker.trajectories.occupied == 1
                emit("reacquired", cached=again[2])
            elif iteration == 0:
                await pool.drop(session, finish=True)
            else:
                pool.retry_http.delete = faulty
            try:
                await pool.drain(DrainRequest(backend="mac", timeout=20))
                assert iteration < 2
            except HTTPException as exc:
                assert iteration == 2 and exc.status_code == 503 and "ConnectError" in exc.detail
                assert worker.active.version == version and worker.trajectories.occupied == 1
            http.delete = actual_delete
            metrics = pool.status()["lease_cleanup"]
            if iteration < 2:
                assert not worker.trajectories.occupied and not pool.workers["studio"].reserved
                assert metrics["recovered"] == iteration + 1
            else:
                assert metrics["unresolved"] == 1 and len(attempts) == 3
                (await actual_delete(attempts[0])).raise_for_status()
            emit("drain", mode=mode, elapsed_s=monotonic() - started, metrics=metrics,
                 worker_leases=worker.trajectories.occupied, sampled=len(native))
            if iteration == 1:
                await pool.drop(session, finish=True)
        assert len(native) == len(set(native)) == 4
        assert scores[0] == scores[2] and scores[0] != scores[1]
        emit("passed", generations=len(native), refreshes=2, distinct_policies=True, restored_scores_exact=True)
    finally:
        await pool.close()
        server.should_exit = True
        await serving


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--slots", type=int, default=32)
    parser.add_argument("--cache", type=Path, required=True)
    asyncio.run(run(parser.parse_args()))
