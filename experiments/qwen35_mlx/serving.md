# Qwen3.5-4B generation

Qwen3.5 combines full attention with recurrent Gated DeltaNet layers. DIYRL's native MLX and CUDA profiles use separate pinned SGLang runtimes. They can serve the same immutable BF16 policy checkpoint, with both workers reporting policy versions, exact generated token IDs and aligned scores.

## Install and launch

On an Apple Silicon Mac, use the native installer and keep its Git checkouts and virtual environment in place. Enable the prefix cache on the worker and use `--qwen35-prefill-block 512` with the long-context 16-slot recipe. The block counts **input token positions** between canonical recurrent-state checkpoints. A short smoke worker uses two slots and a smaller context. [Mac installer](serving-runtime/README.md#native-mac-studio-worker) · [Short and full recipe settings](../../recipes/README.md#configure-the-workers-your-layout-uses)

Each learner Spark providing Qwen3.5 generation uses the guarded 0.5.9 image. The CPU controller stages a verified checkpoint, starts a versioned CUDA process, and releases that process before optimizer work. The Mac refreshes its live MLX weights after draining requests and invalidating old caches. Both schedules use the same per-model generation adapters. [CUDA image](serving-runtime/README.md#cuda-059-text-serving-image) · [Spark controller](spark-disk-phases.md)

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
