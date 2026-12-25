"""Fault-inject a depleted auxiliary pool and forced scheduler retractions on a disposable worker."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import shutil
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4

from diyrl.generation.mlx_reload import PLUGIN_NAME
from diyrl.generation.worker import CheckpointCache, MacSGLang
from lease_refresh import emit, stage


# Instrument only the child's disposable DIYRL package. Keep the live radix
# lock acquired by matching the parent prefix. Temporarily reserve remaining
# free IDs so the real allocator sees zero free and zero evictable entries.
_PROBE = '''
_native_track = track
_injected = False
def track(original, runner, req, cache, track_len):
    global _injected
    if _injected or track_len != 1024:
        return _native_track(original, runner, req, cache, track_len)
    pool = runner._get_auxiliary_state_pool()
    state = stats(pool, set())
    if state["evictable"] or not state["protected"] or not state["free"]:
        raise RuntimeError(f"Expected just the protected parent: {state}")
    _injected = True
    reserved = pool.alloc(pool.available_size())
    try:
        return _native_track(original, runner, req, cache, track_len)
    finally:
        pool.free(reserved)
'''


async def trial(args, force):
    cache = CheckpointCache(args.cache)
    version = uuid4().hex + "-000001"
    log = Path(os.environ["RUN_RANK_DIR"]) / f"retract-{int(force)}.log"
    worker = MacSGLang(cache, Path(sys.executable), 32, 8192, 120, qwen35_prefill_block=512)
    manifest = await asyncio.to_thread(stage, cache, args.source, version, worker.context_length, log)
    os.environ.update(SGLANG_TEST_RETRACT="1" if force else "0", SGLANG_TEST_RETRACT_INTERVAL="19",
                      SGLANG_TEST_RETRACT_NO_PREFILL_BS="128")

    async def sample(ids, count):
        data = await worker.generate(version, dict(input_ids=ids, rid=uuid4().hex,
                                    sampling_params=dict(temperature=0, max_new_tokens=count, ignore_eos=True)))
        meta = data["meta_info"]
        if len(data["output_ids"]) != count or meta["weight_version"] != version:
            raise RuntimeError("Unverified native generation")
        return data["output_ids"], [r[0] for r in meta["output_token_logprobs"]], meta["cached_tokens"]

    async def state():
        info = (await worker.http.get(worker.url + "/server_info")).raise_for_status().json()
        return info["internal_states"][0][PLUGIN_NAME]

    try:
        await worker.activate(manifest)
        prefix = [16, 17, 18, 19] * 256
        await sample(prefix[:513], 2)
        longer = prefix + [20]
        first = await sample(longer, 2)
        second = await sample(longer, 2)
        third = await sample(longer, 2)
        report = await state()
        emit("no_victim", forced=force, snapshots=report["snapshots"], hits=[first[2], second[2], third[2]])
        assert first[:2] == second[:2] == third[:2]
        assert [first[2], second[2], third[2]] == [512, 512, 1024]
        assert report["snapshots"]["skipped"] == 1 and report["snapshots"]["last_evictable"] == 0
        assert report["snapshots"]["last_protected"] > 0
        # Different branches share only the first 512 positions. Keep one
        # deterministic reference per full history instead of comparing by rank.
        results = await asyncio.gather(*(sample(prefix[:512] + [100 + i] * 17, 48) for i in range(16)))
        final = await state()
        retractions = sum(map(int, re.findall(r"Testing retraction. #retracted_reqs: (\d+)", log.read_text())))
        emit("retractions", forced=force, count=retractions, live=final["live_requests"],
             snapshots=final["snapshots"])
        assert bool(retractions) == force and final["live_requests"] == 0
        return [r[:2] for r in results]
    finally:
        await worker.close()


async def main(args):
    with TemporaryDirectory() as tmp:
        package = Path(tmp) / "diyrl"
        shutil.copytree(Path(__file__).resolve().parents[2] / "diyrl", package,
                        ignore=shutil.ignore_patterns("__pycache__"))
        with (package / "generation/mlx_snapshots.py").open("a") as stream:
            stream.write(_PROBE)
        os.environ["PYTHONPATH"] = tmp + os.pathsep + os.environ.get("PYTHONPATH", "")
        control = await trial(args, False)
        forced = await trial(args, True)
        (Path(os.environ["EVAL_ROOT"]) / "retraction.json").write_text(json.dumps([control, forced]))
        if forced != control:
            raise ValueError("Native IDs or logprobs changed on retraction")
        emit("passed", branches=len(control), exact=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    asyncio.run(main(parser.parse_args()))
