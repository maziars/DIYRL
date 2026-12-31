# Training reference

## Start a two-Spark Ray cluster

Use the same DIYRL checkout, trainer image, and container paths on both Sparks. Start the Ray head on the Spark with the lower IPv4 address. Replace the example addresses in each container. The head address must match `head_ip` in your inventory. To use a dedicated interconnect, set `NCCL_SOCKET_IFNAME`, `GLOO_SOCKET_IFNAME`, and `TP_SOCKET_IFNAME` to its interface name when launching the trainer.

```bash
# Inside the head container
SPARK_HEAD_IP=192.0.2.10
ray start --head --node-ip-address="$SPARK_HEAD_IP" --port=24331 \
  --dashboard-host=127.0.0.1 --dashboard-port=24332 --dashboard-agent-listen-port=24333 \
  --num-gpus=1 --disable-usage-stats
export RAY_ADDRESS="$SPARK_HEAD_IP:24331"
```

```bash
# Inside the second Spark's container
SPARK_HEAD_IP=192.0.2.10
SECOND_SPARK_IP=192.0.2.11
ray start --address="$SPARK_HEAD_IP:24331" --node-ip-address="$SECOND_SPARK_IP" \
  --dashboard-agent-listen-port=24333 --num-gpus=1
```

## Dynamic packing on one or two Sparks

The online 4B recipes already pack multiple trajectories into each local microbatch at CP=1. Slime packs up to 24,576 tokens per GPU and balances the packs across data-parallel ranks. A logged microbatch size of one describes the packed tensor. The global batch still counts logical rollouts. See the [CP=1 packing analysis and benchmark plan](../experiments/static_context/cp1-packing.md) for larger budgets and long trajectories.

## Restore a complete optimizer checkpoint

On separate Spark disks, Megatron writes optimizer shards on both ranks. Assemble or mount the full checkpoint tree at the same `--resume-from` path on both Sparks. Keep `metadata.json`, `.metadata`, `common.pt`, and all `.distcp` shards for the chosen iteration. DIYRL checks the format marker, optimizer metadata, and shard coverage on each rank before training. For the 4B recipes, keep the checkpoint’s `diyrl-cursors/` directory and the original prompt file, batch size, order and seed. For a historical checkpoint without a cursor, `--resume-prompt-sha256` verifies the original prompt file when the saved run settings permit exact replay. The trainer restores the saved optimizer schedule and its progress when `--last-iteration` extends the run. Pass `--expected-initial-policy` with the matching archived HF export to verify every tensor before serving the first rollout. The resume uses a new output directory. Each retained 4B serving export uses about 8 GB. Allow separate space for native optimizer checkpoints and the Studio's configured policy cache.

On GB10, the pinned Megatron and Transformer Engine loaders can briefly allocate two copies of both FP32 Adam moment tensors. On one Spark with Qwen3-4B, the extra pair occupies 29.97 GiB. DIYRL reuses Megatron's own destination buffers during compatible native `dp_reshardable` loads. The learner logs `[CKPT-UNIFIED-RESTORE]` and the bytes reused. Other optimizer types, precision settings, user hooks and unrecognized loader versions use their installed restore path. This compatibility hook ships with the mounted checkout. [GB10 restore implementation](../diyrl/gb10/optimizer_restore.py) · [Clean install and resume check](qualification.md#clean-install-and-optimizer-resume)

## Run ALFWorld environments on a Mac

In all starter inventories TextWorld runs on the rollout host. To move it to a Mac, start the worker below, set `environment_worker` and `environment_token_file`, and pass `--environments mac` to the recipe. The worker's `--slots` sets the number of simultaneous episodes the Mac can hold. Each slot holds one isolated process. If a lease is lost, Dressage retries the prompt group with fresh episodes. [Advanced placement overrides](../recipes/README.md#advanced-placement-overrides)

On the Mac, clone DIYRL and run from its root. Set `ALFWORLD_DATA` to a copy of the Spark's ALFWorld 2.1.1 fixtures and sidecar files, `MAC_TAILSCALE_IP` to the Mac's private address, and `WORKER_TOKEN_FILE` to an owner-readable file containing a random shared token. Install the native worker dependencies in a Python 3.12 environment. The worker can run from this checkout without initializing the trainer submodules.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python \
  'fastapi==0.165.0' 'uvicorn==0.55.0' 'httpx==0.29.0' 'pydantic==2.14.4' \
  'textworld[pddl]==1.7.0' 'fast-downward-textworld==20.6.4'
uv pip install --python .venv/bin/python --no-deps 'alfworld==0.4.2'

caffeinate -i .venv/bin/python -m diyrl.environments.worker \
  --dataset-root "$ALFWORLD_DATA" --token-file "$WORKER_TOKEN_FILE" \
  --host "$MAC_TAILSCALE_IP" --port 8900 --slots 2
```

Keep the dataset unchanged while the worker is running. The worker checks a native reset at startup and verifies the fixture digest for every lease. The `caffeinate` command keeps the worker available during idle periods on a Mac laptop.

## Run generation on a Mac Studio

For a 4B starter, configure `generation_worker` and `generation_token_file` in your Mac inventory. The Mac joins the Sparks for generation. Environment placement is independent. [Mac worker settings for both 4B models](../recipes/README.md#configure-the-workers-your-layout-uses)

On the Studio, install the pinned Apple Silicon runtime from the DIYRL checkout. Its installer supplies SGLang, the compatible MLX and OpenAI SDK packages, and the DIYRL reload plugin. Use this interpreter for both Qwen3 and Qwen3.5. The 4B hybrid model has additional serving flags. Set `STUDIO_IP` to the private address reachable from the Spark, `POLICY_CACHE` to a dedicated writable directory, and `GENERATION_TOKEN_FILE` to an owner-readable file containing a random shared token. One trainer uses a generation worker at a time. [Pinned Apple Silicon installation](../experiments/qwen35_mlx/serving-runtime/README.md#native-mac-studio-worker)

For a new worker, create the token once on the Mac. The subshell refuses to overwrite an existing file. Copy the file over SSH to the Ray head, keep its permissions at `600`, and set `HOST_GENERATION_TOKEN` to that copy’s path before starting the trainer container. [Trainer token mounts](../recipes/README.md#prepare-the-trainers)

```bash
mkdir -p "$HOME/.config/diyrl"
(
  set -C
  umask 077
  openssl rand -hex 32 > "$HOME/.config/diyrl/generation.token"
)
```

```bash
# Replace the example address and point to your shared generation token.
STUDIO_IP=${STUDIO_IP:-192.0.2.20}
GENERATION_TOKEN_FILE=${GENERATION_TOKEN_FILE:-"$HOME/.config/diyrl/generation.token"}
POLICY_CACHE=${POLICY_CACHE:-"$HOME/diyrl-data/policy-cache"}
runtime="$HOME/diyrl-runtimes/sglang-mlx"
bash experiments/qwen35_mlx/serving-runtime/install-mac.sh "$runtime"
export MLX_PYTHON="$runtime/sglang-mlx/bin/python"

# Worker for the short Qwen3-4B starter
caffeinate -i "$MLX_PYTHON" -m diyrl.generation.worker --sglang-python "$MLX_PYTHON" \
  --checkpoint-cache "$POLICY_CACHE" --token-file "$GENERATION_TOKEN_FILE" \
  --host "$STUDIO_IP" --port 8910 --enable-prefix-cache \
  --slots 2 --context-length 8192 --max-total-tokens 16384
```

For the short Qwen3.5-4B recipe, add `--qwen35-prefill-block 512` to the same worker command.

To switch from the smoke to the full Qwen3-4B run, wait for the smoke job to finish. Press Ctrl-C in its Mac worker terminal, then start the full-context worker there before launching the trainer. SGLang can refresh weights in place throughout a run with a fixed context, model configuration and tokenizer.

```bash
caffeinate -i "$MLX_PYTHON" -m diyrl.generation.worker --sglang-python "$MLX_PYTHON" \
  --checkpoint-cache "$POLICY_CACHE" --token-file "$GENERATION_TOKEN_FILE" \
  --host "$STUDIO_IP" --port 8910 --enable-prefix-cache \
  --slots 16 --context-length 262144 --max-total-tokens 393216
```

For Qwen3.5-4B on a 256 GiB Studio, replace the final line with `--slots 32 --context-length 262144 --qwen35-prefill-block 512 --max-total-tokens auto`. Use 16 slots for lighter workloads and smaller Macs. On the 256 GiB Studio, `--slots 48` and `--slots 64` opt into wider, automatically admitted batches. [When more slots help](v0.3.0-results.md#experimental-studio-width) Automatic mode budgets both shared prefixes and private requests. Long turns can queue even while some slots are free. [Sizing and limits](../experiments/qwen35_mlx/serving.md#automatic-studio-cache-sizing) [Model-specific worker settings](../recipes/README.md#configure-the-workers-your-layout-uses)

### Log Mac GPU and unified memory

With `--wandb-project` and an updated DIYRL generation worker, the trainer records the Mac's system metrics in the same W&B run every five seconds. Look for `mac/system/*` and use `mac/system/unix_seconds` for the sample time. Memory pressure levels are `1` for normal, `2` for warning, and `4` for critical. The trainer uses the existing worker token to read the samples.

For a local JSONL capture, run the sampler on the Mac in a separate terminal while the generation worker is up.

```bash
"$MLX_PYTHON" -m diyrl.mac_metrics --output "$POLICY_CACHE/mac-metrics.jsonl" \
  --worker "http://$STUDIO_IP:8910" --token-file "$GENERATION_TOKEN_FILE" --interval 5
```

Each row includes device-wide GPU utilization, occupied unified RAM, file-backed and compressed memory, memory pressure, and swap. Occupied RAM includes reclaimable cache. Worker status adds the policy version when ready and the counts of active trajectories and requests. Use `unix_seconds` to align samples with phase completion times in `generation-training.jsonl`. Omit `--worker` and `--token-file` to sample just the host, or use `--samples` for a finite capture.

### Bounded asynchronous rollouts

The 4B Mac inventories enable bounded async automatically. The Mac starts the next batch while the Sparks train. When training finishes, the Sparks join any remaining collection. If lookahead already finished, the learner can train immediately on a whole batch one policy version behind. The training samples record the originating policy for their generated tokens. An operator who needs every sampled token at lag zero can set `--rollout-mode sync`.

The Mac worker's `--slots` controls generation capacity. If a remote environment worker is also configured, its advertised slots cap concurrent episodes. In the async profile, `rollout_wait` measures how long the trainer waits for a batch, and the saved samples include the trajectory policy and rollout target for calculating policy lag. The driver snapshots persistent prompt cursors before submitting lookahead. Every managed 4B placement saves the prompt cursor alongside the native optimizer. The historical 0.8B qualification recipe retains its original datasource.

### Choose a model and rollout mode

Both 4B models support the four starter inventories. Spark-only runs collect a complete batch under one policy before training. With a Mac generator the default is bounded async, with at most one update of policy lag per sampled token. For an explicitly synchronous Spark-plus-Mac run, set `--rollout-mode sync`. Both modes preserve the TITO token IDs, logprobs and originating policy on each model turn.

The model profile selects the TITO parser and the supported Spark serving adapter. The adapter owns how its servers load weights and release memory. One training loop controls when to collect, train, checkpoint, and publish for both models. [Model profiles](../diyrl/profiles.py) · [Training loop](../diyrl/generation/pipeline.py)

| Model | Sync | Async | How the Spark returns memory to training |
|---|---|---|---|
| `qwen3-4B-Instruct-2507` | Exact policy | One-batch lookahead | Slime updates weights through CUDA IPC and releases the dense attention KV pools in its serving processes. |
| `qwen3.5-4B` | Exact policy | One-batch lookahead | A separate Spark service loads the verified checkpoint and exits its CUDA process, releasing attention KV and recurrent state. |

In these runs native checkpoints include optimizer state and the fixed-group prompt cursor. To reproduce an older run’s save numbering, select `--checkpoint-cadence job-local` or `slime-zero-based`. This setting changes which iterations save. The default `completed-iteration` saves at updates 10, 20, and so on for a ten-update interval. The trainer keeps the initial, checkpoint, terminal and two latest serving exports. Use `--keep-all-policy-exports` if you need every HF snapshot for offline comparisons.

With a KL loss, each Spark rank also needs scratch disk space for one copy of its frozen reference weights (7.83 GiB per rank in the Qwen3.5-4B two-Spark run). The trainer captures the weights on first load, verifies their SHA-256 values after each restore, and releases the scratch file when the actor exits. The per-tensor digests remain in `phase-swap/rank-<rank>/frozen-reference.json` under the run output directory.

### Large timeline reads

Use `--offload-timeline-reads` when a client audits complete turn histories during rollout collection. Each turn can include the entire prefix. Several long episodes finishing together can delay unrelated HTTP requests, including Studio lease cleanup.

The flag applies only to explicit `segment_view="timeline"` reads with `drain=false`. The proxy takes a read-only snapshot and renders one response at a time in a background thread. It checks the types of the token, loss-mask, logprob and version arrays before passing them to the JSON serializer. Metadata, transfer references and arrays with unexpected types still go through FastAPI's normal conversion. The trainer's consuming reads, sampling and policy admission are unchanged.

To check response bytes and loop delay on CPU, run the [synthetic comparison](../experiments/timeline_reads.py) from the repo root in the trainer environment. This compares the pinned Dressage endpoint with the optimized endpoint. It reports response size, time, maximum event-loop delay and concurrent write progress. The four overlapping reads can use substantial host RAM.

```bash
PYTHONPATH="$PWD:$PWD/upstream/dressage:$PWD/upstream/slime:${PYTHONPATH:-}" \
  python experiments/timeline_reads.py --turns 100 --tokens 65536 --readers 4
```

### Studio lease recovery

One logical TITO session can use several physical Studio slots over its lifetime. The hybrid router gives each acquisition a fresh `acq-<uuid>-<session suffix>` key and pins it to the exact policy selected for that turn. The worker sees the same key for registration, generation, abort and release. The proxy keeps the original session ID and policy history. A delayed release cannot affect a later acquisition, including one on the same policy.

For single-turn ownership, the proxy can [verify retirement in the generation reply](turn-release.md). Otherwise it waits for HTTP 204 on DELETE. A disconnect or lost acknowledgement triggers up to two more DELETE attempts on fresh connections, with a 12-second overall budget. HTTP 202 means the worker is still finishing a turn. If those replies are lost, the proxy can verify the exact retired acquisition within the remaining time. An unconfirmed release still blocks publication. Cleanup never resends a generation.

Upgrade the router and Mac worker together between runs. The URL format still works with an older worker, but only the updated worker rejects reordered registrations after release and distinguishes a pending release from a free slot. It remembers retired acquisition IDs until the next policy activation. Existing session-based clients keep their original routes.

Use the authenticated `GET /hybrid/status` to inspect `lease_cleanup`, each worker's `pending_releases` and its `first_failure`. Counts are cumulative for the proxy process except for the current number pending. `loop_lag_max_seconds` measures the longest observed event-loop delay while cleanup was pending. After a successful drain, the phase log and W&B include the numeric fields under `generation/phase/mac_pool_drain/lease_cleanup/*` or `generation/phase/cohort_drain/lease_cleanup/*`. A failed drain reports the first cause in the trainer traceback. Check the worker and proxy logs before restarting from a verified checkpoint.

The [CPU regression tests](../tests/test_lease_recovery.py) exercise the real proxy, worker routes, checkpoint transfer and policy activation with a simulated model. Run `python -m unittest discover -s tests -p test_lease_recovery.py` in the trainer environment. In a separate loopback test, three staggered replies overlapped a 5.23-second pause on the proxy loop. The original router lost one release and returned HTTP 503 on drain, even with a 30-second DELETE timeout. With recovery enabled the worker confirmed the release on attempt two, about 54 ms after the pause ended. All three slots drained.

### Diagnosing a lost Spark response

The disk-sidecar proxy uses fresh HTTP connections for Spark requests. A `ReadError` means the proxy could not read the reply. The controller may still have received and executed the request. Neither a healthy engine nor HTTP 409 from an abort resolves that uncertainty.

1. Find `Spark transport failure` in the proxy log. Use the hashed `turn`, worker and policy to match the controller log. The elapsed time and slot counts describe the original failure, before any follow-up request.
2. Check the controller's `stage=dispatch` and `stage=validated` events. Dispatch records the intent to call SGLang. Validation means the controller received a complete result with aligned scores. The absence of a log line cannot prove that no tokens were sampled.
3. A matching `proof=fenced` means the same controller activation has excluded native execution, including a delayed submission. This returns a non-retryable, turn-local 503. An unconfirmed fence or lost sampled reply still blocks the affected worker and its next drain. Keep the logs and resume from a verified checkpoint if necessary. Never resubmit an uncertain turn.

The authenticated `GET /hybrid/status` exposes cumulative `spark_dispatch` counters. Compare changes in `read_errors` to changes in `attempted` over the same proxy lifetime. Attempts count Spark actor and helper calls once each, excluding publisher probes. `fenced_before_dispatch` and `unconfirmed` also cover other transport failures. Successful drains forward these counters to the phase log and W&B. For a failed drain, use the proxy log because the final metrics may never be published.

### W&B metrics

Pass `--wandb-project YOUR_PROJECT` to the ALFWorld recipe to log to your own W&B project. The reward chart uses `rollout/raw_reward_trajectory_mean` for the batch consumed at each completed `train/step`. [Public training history](training-history.json) · [Mac GPU and unified memory metrics](#log-mac-gpu-and-unified-memory)

`generation-training.jsonl` records CUDA engine identity, KV release and rebuild, optimizer spill and reload timings, and learner logprob gaps. With W&B enabled, `generation/phase/*` charts the phase durations, weight transfer, and per-Spark memory and optimizer measurements against the phase's rollout ID. `rollout_wait` is the trainer's wait for a batch. Policy publication uses the ID of the batch that will consume those weights.

`hybrid/episodes/*` and `hybrid/worker/*` show episode counts, token counts, and prefix cache hit rates. `hybrid/prompt_groups/mixed` counts prompt groups that used both backends, and `hybrid/environment/*` shows environment lease and operation timings. `hybrid/logprob_gap/*` shows token-weighted mean, p95, and maximum absolute gaps by episode backend, token backend, and policy lag. The `hybrid/rollouts` W&B table has a version for each learner update with one row per observed episode. Its gap statistics and Mac, DGX, and lag token counts use loss-bearing tokens. An episode with zero scored tokens has blank gap statistics. Keep the environment cap and prompt batch settings equal for matched comparisons.

Within `hybrid/logprob_gap/token/*`, lag 0 uses the learner's starting policy for that update. Lag 1 uses the previous published policy, one learner iteration older. Each token in a mixed episode uses its own backend and lag. The signed `contrast/dgx_minus_mac/*/mean_abs_delta` series hold lag fixed, and `contrast/lag_1_minus_lag_0/*/mean_abs_delta` holds the backend fixed. W&B logs a contrast when both token groups have scores in the same update. A group with zero scored tokens has no mean gap.

## Troubleshooting the release recipes

| Symptom | What to check |
|---|---|
| The learner cannot see its GPU or fails on its first attention forward | Run the trainer image's `verify.py --gpu` as the same UID on each Spark. It exercises the packed BF16 attention shape used by Qwen3.5. Confirm that Ray sees one GPU per learner. |
| A Studio has free RAM but receives no calls | Check that the inventory selects Mac generation and that the worker reports a ready policy and available slots. An environment-only worker receives environment operations. In sync mode generation pauses during training. |
| A long Qwen3.5 turn exhausts the Spark worker’s context | Check the worker’s verified input and total-token bounds. For Spark-only generation the router limits the response to the remaining space. A Mac can admit longer turns when its verified window is large enough. |
| An optimizer checkpoint exists on only one Spark | Wait for the shared output tracker to advance to a complete iteration. Give both ranks the same complete native checkpoint path and prompt file when resuming. |
| Disk use grows between optimizer saves | The colocated trainer also writes a serving policy at each update, including when Qwen3 uses CUDA IPC to refresh its Spark weights. Inspect `policies/`, `train/`, local worker caches, and the `export` phase separately. [Checkpoint retention](#choose-a-model-and-rollout-mode) |
