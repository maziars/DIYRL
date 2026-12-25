# Qwen3.5-4B generation

Qwen3.5 combines full attention with recurrent Gated DeltaNet layers. DIYRL's native MLX and CUDA profiles use separate pinned SGLang runtimes. They can serve the same immutable BF16 policy checkpoint, with both workers reporting policy versions, exact generated token IDs and aligned scores.

## Install and launch

On an Apple Silicon Mac, use the native installer and keep its Git checkouts and virtual environment in place. Enable the prefix cache on the worker and use `--qwen35-prefill-block 512` with the long-context recipe. The block counts **input token positions** between canonical recurrent-state checkpoints. A short smoke worker uses two slots and a smaller context. [Mac installer](serving-runtime/README.md#native-mac-studio-worker) · [Short and full recipe settings](../../recipes/README.md#configure-the-workers-your-layout-uses)

Each learner Spark providing Qwen3.5 generation uses the guarded 0.5.9 image. The CPU controller stages a verified checkpoint, starts a versioned CUDA process, and releases that process before optimizer work by default. With `--keep-sglang-alive` on each Spark worker, the controller releases the generation caches and reloads the next policy into the paused engine. The Mac refreshes its live MLX weights after draining requests and invalidating old caches. Both schedules use the same per-model generation adapters. [CUDA image](serving-runtime/README.md#cuda-059-text-serving-image) · [Spark controller](spark-disk-phases.md)

## Automatic Studio cache sizing

Use `--max-total-tokens auto` on `diyrl.generation.worker` with `--qwen35-prefill-block 512`. It is the default for this profile. For at most 32 slots, a numeric override preserves manual mode without length-based admission. A standalone native server bypasses DIYRL admission and still needs a numeric limit. The Qwen3 dense profile retains its existing sizing behavior.

The worker samples available RAM and the Metal working-set limit at startup. It uses 75% of the smaller value, reserves room for two sets of model weights during reload, the MLX recycling limit, one private recurrent and convolution state per slot and all configured snapshots (four per request by default). The remaining estimate is split four ways for shared KV, private KV, growth and temporary copies. Each KV position costs 32 KiB for this BF16 model. This is a conservative planning rule. It cannot reserve system RAM against other applications. Start the worker with the intended background workload already present.

The worker checks the live pool size and slot count on startup and after each policy refresh. Authenticated `/status` reports the shared `max_total_tokens` and private `active_token_budget`. Each active request reserves prompt plus maximum output, rounded up to at least 4,096 positions and then to the next power of two. A prefix hit still needs private state. At 262,144 positions each private cache alone costs 8 GiB. A 32-slot Studio cannot hold 32 such histories in 256 GiB alongside its model and shared cache. Short requests can fill all slots. Longer requests queue in arrival order, with one deadline for waiting and execution. If even one full context cannot fit, startup fails.

The worker frees completed private caches after publishing their reusable prefix. Overlap and synchronous scheduling have separate completion hooks. A failure to connect or acquire a connection returns the reservation immediately. If delivery is uncertain, the worker keeps the reservation until a verified native drain and policy reload. Check `unconfirmed_requests` if requests start queuing after connection failures.

The Qwen3.5 MLX worker rounds its serving slots up to a fixed decode width of 16, 32, 48 or 64. Use `--slots 32` for the full starter on a 256 GiB Studio. To opt into the experimental wider profile, pass `--slots 48` or `--slots 64` with `--max-total-tokens auto` and `--qwen35-prefill-block 512`. Above 32 slots, the worker and trainer check automatic admission and snapshot reclamation. The direct server launcher and Spark sidecars remain capped at 32 for this profile.

The width is an upper bound on active requests. The automatic budget can admit far fewer long histories. The model pads unused compute rows to the selected width, while each real request keeps its own recurrent state. Pick a width using completed trajectories per hour and available memory for your actual prompt lengths. See the [three-width comparison](../../docs/v0.3.0-results.md#experimental-studio-width).

## Why the prefill and reuse intervals match

A 512-token block specifies how many **input** positions a normal full prefill forward processes. The last forward may be shorter. A reusable checkpoint contains the recurrent state, convolution history and corresponding full-attention KV prefix. A warm request can skip complete forwards. It still processes the uncached suffix and privately decodes the action. The setting does not limit the action length, the number of active trajectories or the size of the overall cache.

In BF16, changing the cuts between forwards can change scores even with the same input IDs. For an 8,193-token prompt, a cold 4,096-token schedule processes 4,096 + 4,096 + 1. On MLX, reusing a separately produced 4,608-token prefix can instead give 4,096 + 512 + 3,584 + 1 across producer and consumer. A token count divisible by 512 alone does not make these histories equivalent.

The guarded Spark profile uses one request per prefill batch. Decode uses eight static Triton KV splits and a padded CUDA graph of width 16 or 32. The trainer's trajectory slots control admission independently. To reproduce a run after checkpoint restore, keep each backend’s decode width the same as in the original run. The checkpoint stores the prompt cursor and learner state. It does not enforce the previous server width. A smaller block can improve reuse while increasing the number of prefill calls. Measure both effects on your workload. [Measured cache and engine checks](cache-experiments.md)

## Check your serving settings

The probes accept a JSON array of token IDs produced by the tokenizer for the model under test, for example `[42, 93, 101, 321]`. The matrix repeats the supplied prefix to the requested lengths. Use a dedicated worker: the test flushes its cache and creates cold and primed requests. Collect scores at identical token histories, checkpoint digests, and observed cache-hit lengths. A server with the optional live decode-width trace can verify actual concurrency for the strict gate. Without that instrumentation, pass `--no-require-trace` to the gate and interpret the results as offered concurrency only.

From the checkout root, create the results directory and save your token IDs as a JSON array at `results/prompt-ids.json`. The matrix records the serving machine’s model path.

```bash
mkdir -p results
python3 experiments/qwen35_mlx/prefix_matrix.py --prefix-ids results/prompt-ids.json \
  --url "$SGLANG_URL" --backend mlx --hash-local-checkpoint \
  --lengths 2049 --widths 1 --output results/matrix.json
python3 experiments/qwen35_mlx/prefix_gate.py results/matrix.json --grid 512 \
  --lengths 2049 --widths 1 --no-require-trace
```

Run the matrix on the serving machine to hash its local checkpoint. A strict gate compares sampled and queried token scores on matched prefixes and requires a real cache hit. Similarity across hardware is a separate comparison and can be measured with `--other` and `--other-grid`. [Matrix](prefix_matrix.py) · [Acceptance checks](prefix_gate.py) · [Native MLX probe](native_probe.py)

## v0.3.0 development probes

Use a disposable local cache on the same volume as the two BF16 model directories. These probes hard-link their input files and write native logs to the per-host log directory. Both checkpoints must have the same config and tokenizer and different weights. Use a fresh cache directory and a fresh run per command. Include the checkout and its pinned Dressage package on the Python path.

```bash
python -u experiments/qwen35_mlx/lease_refresh.py "$FIRST" "$SECOND" --cache "$LOCAL_CACHE/leases"
python -u experiments/qwen35_mlx/snapshot_pressure.py "$FIRST" --cache "$LOCAL_CACHE/pressure"
python -u experiments/qwen35_mlx/snapshot_pressure.py "$FIRST" --cache "$LOCAL_CACHE/abort" --capacities 128 --modes 1 --count 160 --length 8193 --cancel
python -u experiments/qwen35_mlx/retract_pressure.py "$FIRST" --cache "$LOCAL_CACHE/retraction"
python -u experiments/qwen35_mlx/width_gate.py "$FIRST" --cache "$LOCAL_CACHE/width"
python -u experiments/qwen35_mlx/long_widths.py "$FIRST" --cache "$LOCAL_CACHE/long"
```

The pressure test compares 128 and 256 recurrent slots with reclamation off and on. The width probes check actual prefix reuse, greedy scores and peak admitted requests at long boundaries. Do not infer a production concurrency setting from this probe. [Results and remaining limits](../../docs/v0.3.0-results.md#experimental-studio-width)
