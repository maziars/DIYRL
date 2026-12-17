# Qwen3.5-4B generation

Qwen3.5 combines full attention with recurrent Gated DeltaNet layers. DIYRL's native MLX and CUDA profiles use separate pinned SGLang runtimes. They can serve the same immutable BF16 policy checkpoint, with both workers reporting policy versions, exact generated token IDs and aligned scores.

## Install and launch

On an Apple Silicon Mac, use the native installer and keep its Git checkouts and virtual environment in place. Enable the prefix cache on the worker and use `--qwen35-prefill-block 512` with the long-context 16-slot recipe. The block counts **input token positions** between canonical recurrent-state checkpoints. A short smoke worker uses two slots and a smaller context. [Mac installer](serving-runtime/README.md#native-mac-studio-worker) · [Short and full recipe settings](../../recipes/README.md#configure-the-workers-your-layout-uses)

Each learner Spark providing Qwen3.5 generation uses the guarded 0.5.9 image. The CPU controller stages a verified checkpoint, starts a versioned CUDA process, and releases that process before optimizer work by default. With `--keep-sglang-alive` on each Spark worker, the controller releases the generation caches and reloads the next policy into the paused engine. The Mac refreshes its live MLX weights after draining requests and invalidating old caches. Both schedules use the same per-model generation adapters. [CUDA image](serving-runtime/README.md#cuda-059-text-serving-image) · [Spark controller](spark-disk-phases.md)

## Why the prefill and reuse intervals match

A 512-token block specifies how many **input** positions a normal full prefill forward processes. The last forward may be shorter. A reusable checkpoint contains the recurrent state, convolution history and corresponding full-attention KV prefix. A warm request can skip complete forwards. It still processes the uncached suffix and privately decodes the action. The setting does not limit the action length, the number of active trajectories or the size of the overall cache.

In BF16, changing the cuts between forwards can change scores even with the same input IDs. For an 8,193-token prompt, a cold 4,096-token schedule processes 4,096 + 4,096 + 1. On MLX, reusing a separately produced 4,608-token prefix can instead give 4,096 + 512 + 3,584 + 1 across producer and consumer. A token count divisible by 512 alone does not make these histories equivalent.

The guarded Spark profile uses one request per prefill batch. Decode runs with a padded CUDA graph of width 16. The trainer's trajectory slots control admission independently. A smaller block can improve reuse while increasing the number of prefill calls. Measure both effects on your workload. [Measured cache and engine checks](cache-experiments.md)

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
