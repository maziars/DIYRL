# Evaluate a frozen policy on six unseen ALFWorld games

This recipe plays one episode from each ALFWorld task family through the pinned Dressage TITO agent and local TextWorld. It uses the six historical validation tasks in their original order, with greedy generation, up to eight actions, a 512-token limit per response and a 4,096-token context. An answer that ends at the context or response limit can be a valid truncated episode. The environment's `won` flag determines success.

The manifest identifies six games from ALFWorld’s unseen validation split. At evaluation time, Dressage reads the ALFRED goal annotation from each game’s `traj_data.json` in your prepared ALFWorld dataset. The evaluator checks the game files and the SHA-256 of the six ordered prompts and their metadata against the historical evaluation. [Game manifest](../recipes/fixtures/alfworld-six.jsonl) · [ALFWorld data format](https://github.com/alfworld/alfworld/blob/0.4.2/alfworld/data/README.md) · [ALFRED](https://github.com/askforalfred/alfred)

## Run the evaluation

Prepare the ALFWorld assets under `/assets`. The example runs in an idle Spark’s ARM64 trainer container, with a frozen 0.8B checkpoint, one standalone SGLang process and one Dressage proxy. It starts from the checkout with the pinned submodules present. Under `rl-run`, start the container with `nas-docker run --user 1000:1000 -e HOME=/tmp`. The result and native request log go to the run’s evaluation and rank-log directories. For local storage, mount a writable `/results`. [Prepare the games](assets.md) · [Trainer image](../release/runtime/README.md)

Run these settings in each of the three terminals in that container. Use the full training export (for example `policies/rollout-2`) as `HF_CHECKPOINT` when evaluating trained weights. Give each export a distinct version and use a fresh output filename for every evaluation.

```bash
export PYTHONPATH="$PWD:$PWD/upstream/dressage:$PWD/upstream/slime${PYTHONPATH:+:$PYTHONPATH}"
export HF_CHECKPOINT=/assets/models/Qwen3.5-0.8B
export POLICY_VERSION=qwen35-08b-initial
export NATIVE_LOG="${RUN_RANK_DIR:-/results}/$POLICY_VERSION-native.jsonl"
```

In the first terminal, start native CUDA SGLang and wait until it reports ready. The worker loads the checkpoint once. Keep it running through the six games.

```bash
python3 -m sglang.launch_server --model-path "$HF_CHECKPOINT" --weight-version "$POLICY_VERSION" \
  --host 127.0.0.1 --port 18664 --dtype bfloat16 --attention-backend triton \
  --context-length 4096 --mem-fraction-static 0.55 --max-mamba-cache-size 400
```

In the second terminal, read the model identity and start the proxy. With local parsers, its `--router-url` can point directly to the single native worker. The proxy records the original sampled tokens and scheduler metadata for each turn. A direct worker can return HTTP 404 to Dressage’s optional `/workers` probe. The evaluator checks the expected policy on the actual generation responses.

```bash
curl -fsS http://127.0.0.1:18664/model_info | python3 -c \
  'import json, os, sys; from pathlib import Path
info = json.load(sys.stdin)
assert info["weight_version"] == os.environ["POLICY_VERSION"]
assert Path(info["model_path"]).resolve() == Path(os.environ["HF_CHECKPOINT"]).resolve()'
python3 -m diyrl.gb10.proxy --router-url http://127.0.0.1:18664 \
  --checkpoint "$HF_CHECKPOINT" --model qwen3.5-0.8B \
  --local-parsers --context-length 4096 --port 18665 --capture-native "$NATIVE_LOG"
```

In the third terminal, run the evaluator. It submits one game at a time and checks that every scored turn appears once in the native log under the requested version. Each matched native response must contain aligned sampled IDs and logprobs and report zero scheduler retractions. If the guarded CUDA server discarded a retracted attempt and returned a clean retry, the audit counts that turn separately.

```bash
python3 -m recipes.evaluate_alfworld \
  --proxy http://127.0.0.1:18665 --policy-version "$POLICY_VERSION" \
  --model qwen3.5-0.8B --backend cuda \
  --environment-root /assets/alfworld/alfworld_data --native-capture "$NATIVE_LOG" \
  --output "${EVAL_ROOT:-/results}/$POLICY_VERSION-six.json"
```

The evaluator also accepts a fixed-policy MLX-backed Dressage proxy with ordinary unleased sessions. Select `--backend mlx` and omit `--native-capture` for runtimes that do not expose CUDA’s retraction counter. The result records the operator’s backend label and whether the native capture was audited. For an authenticated proxy, pass `--proxy-token-file`. [Mac worker and policy publication](training-reference.md#run-generation-on-a-mac-studio) · [Evaluator source](../recipes/evaluate_alfworld.py)

A successful check publishes one JSON with the wins, task IDs, executed steps, invalid actions, completion status and fixture digests. The eight-turn limit counts invalid actions. A generated answer that reaches its token limit may end on the first turn, even with zero executed actions. A native abort, wrong policy, missing scored turn during a capture audit, or failed environment makes the evaluation exit before publishing that result. When the evaluator exits, stop the two dedicated servers with Ctrl-C in their terminals to release the Spark.
