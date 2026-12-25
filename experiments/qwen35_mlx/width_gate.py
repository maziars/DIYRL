"""Research-only decode widths. The production launcher keeps its validated slot cap."""

import argparse
import asyncio
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch
from uuid import uuid4

from diyrl.generation import qwen35_serving, worker
from diyrl.generation.mlx_capacity import private_tokens
from lease_refresh import emit, stage


async def trial(args, width):
    cache = worker.CheckpointCache(args.cache)
    context = 67584
    native = worker.MacSGLang(cache, Path(sys.executable), width, context, 360, qwen35_prefill_block=512)
    version = uuid4().hex + "-000001"
    log = Path(os.environ["RUN_RANK_DIR"]) / f"width-{width}.log"
    manifest = await asyncio.to_thread(stage, cache, args.source, version, context, log)
    results = []

    async def sample(length):
        ids = ([23, 19, 255, 651] * ((length + 3) // 4))[:length]
        result = await native.generate(version, dict(input_ids=ids, rid=uuid4().hex, sampling_params=dict(
            temperature=0, max_new_tokens=4, ignore_eos=True)))
        info = result["meta_info"]
        return result["output_ids"], [r[0] for r in info["output_token_logprobs"]], info["cached_tokens"]

    try:
        await native.activate(manifest)
        emit("ready", width=width, profile=native.native_profile)
        for length in args.lengths:
            (await native.http.post(native.url + "/flush_cache?timeout=30")).raise_for_status()
            cold = await sample(length)
            expected = (length - 1) // 512 * 512
            if length % 512 == 0:
                # An exact block ends at the prompt's last token. SGLang
                # needs that token for logits and MLX saves only the latest
                # boundary. Explicitly publish the previous boundary first.
                repeat = await sample(length)
                if repeat[:2] != cold[:2]:
                    raise ValueError("Exact-block repeat changed native scores")
                emit("exact_repeat", positions=length, cached=repeat[2])
                (await native.http.post(native.url + "/flush_cache?timeout=30")).raise_for_status()
                await sample(expected + 1)
            warm = await sample(length)
            if cold[2] or warm[2] != expected or cold[:2] != warm[:2]:
                raise ValueError(f"Cold and warm disagreement at {length} positions, width {width}: {cold} {warm}")
            results.append(cold[:2])
            emit("checked", width=width, positions=length, cache_hit=warm[2], private=private_tokens(length + 4))
        return results
    finally:
        await native.close()


async def run(args):
    with ExitStack() as stack:
        for module in (worker, qwen35_serving):
            stack.enter_context(patch.object(module, "mlx_decode_width", lambda slots: slots))
        rows = [await trial(args, width) for width in (32, 64)]
    (Path(os.environ["EVAL_ROOT"]) / "width-scores.json").write_text(json.dumps(rows))
    if rows[0] != rows[1]:
        raise ValueError("Cross-width greedy IDs or scores changed")
    emit("passed", widths=[32, 64], lengths=args.lengths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--lengths", nargs="+", type=int, default=[513, 12225, 65531, 65532, 65533, 65535, 65536, 65537, 66000])
    asyncio.run(run(parser.parse_args()))
