"""Check private-cache cleanup and shared prefix reuse on a dedicated Qwen3.5 MLX server."""

import argparse
import json
from uuid import uuid4

from http_probe import generate, http
from prefix_matrix import flush


def check(url):
    flush(url)
    hits, live = [], []
    prefix = [16, 17] * 260
    for i in range(13):
        result = generate(url, prefix + [i + 1], 1, rid=uuid4().hex)
        hits.append(result["cached"])
        state, = http(url, "/server_info")["internal_states"]
        plugin = state["diyrl_mlx"]
        if not plugin["reclaim"] or plugin["prefill_block"] != 512:
            raise RuntimeError("Expected the patched 512-token MLX profile")
        live.append(plugin["live_requests"])
    if any(live) or hits != [0] + [512] * 12:
        raise RuntimeError(f"Unexpected private caches {live} or prefix hits {hits}")
    return {"live_after_reply": live, "cached_tokens": hits}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True, help="Native test server URL. Its cache will be flushed.")
    print(json.dumps(check(parser.parse_args().url)))
