# CUDA generation between Spark learner steps

Run one authenticated CPU controller on each training Spark. Each controller receives the immutable Hugging Face checkpoint manifest from the learner. An optional Studio uses the same manifest. Each release stops its private CUDA process group, including the SGLang scheduler and detokenizer. The trainer waits for every participating Spark to release its CUDA process before restoring the optimizer. A Studio participating in generation keeps its MLX process resident across these transitions.

Build the guarded serving image on each Spark and give UID 1000 a dedicated writable local cache. [Build the CUDA image](serving-runtime/README.md#cuda-059-text-serving-image) Set `CHECKOUT`, `SPARK_CACHE`, `GENERATION_TOKEN_FILE`, `SPARK_ADDRESS` and `SPARK_ID` on that host. The address should be reachable from the trainer and the rollout proxy on your private network. The native SGLang listener binds only to loopback. `--init` reaps orphaned subprocesses. The auth file contains the same nonempty bearer token configured for this generation cohort.

```sh
SPARK_SERVING_IMAGE=diyrl-q35-serve:guarded-0.5.9
docker run -d --init --user 1000:1000 -e HOME=/tmp --gpus all --network host --shm-size=4g \
  --name "diyrl-phase-${SPARK_ID}" \
  -v "$CHECKOUT:/checkout:ro" -v "$SPARK_CACHE:/policy-cache" \
  -v "$GENERATION_TOKEN_FILE:/run/generation-token:ro" \
  -e PYTHONPATH=/checkout --entrypoint python3 \
  "$SPARK_SERVING_IMAGE" \
  -m diyrl.generation.spark_worker --worker-id "$SPARK_ID" \
  --checkpoint-cache /policy-cache --token-file /run/generation-token \
  --host "$SPARK_ADDRESS" --port 29806 --prefill-block 512 --slots 16 \
  --context-limit 36864 --max-total-tokens 80000
```

For automatic cache sizing, replace `--max-total-tokens 80000` with `--max-total-tokens auto` on both workers. At each activation, after optimizer eviction, SGLang profiles the memory available on that Spark and sizes both caches. This uses a static memory fraction of 0.7 and a recurrent-to-KV memory ratio of 0.9. The numerical guards, 16-wide CUDA graph and per-request context limit stay unchanged. Check the effective token capacity in the publication receipt and the recurrent state count in the native startup log. A numeric limit retains the fixed 64-state pool.

In the recipe inventory, map each Spark’s worker ID to its reachable HTTP(S) origin under `[spark_disk_workers]`. Set `generation_token_file` to the path of the shared token inside the trainer container. The raw trainer accepts the same settings through `--spark-disk-workers` (JSON) and `--generation-token-file`. A Studio that also generates uses the same token. [Inventory examples](../../recipes/README.md#configure-the-workers-your-layout-uses) Each Spark checks the manifest's byte-level identities, local guarded SGLang version, native model path/version, effective scheduler capacity, radix cache, CUDA graph and real output token scores before it opens admission. The 36,864-token native configuration advertises 36,857 input tokens and 36,862 total tokens. The router can hand a longer turn to the Studio under the same policy. Requests sent directly to an undersized Spark get a capacity error.

At startup the trainer reads the proxy and Spark workers' status. If a worker already serves another job, startup stops and leaves that job running. Each trainer release names its exact policy version. The release fences that version even when an upload or startup is still in progress. Delayed generation, activation or release for an old version cannot interrupt its successor. The worker retains the two most recently released checkpoint payloads plus the active or staging copy. It removes only manifest-listed payloads from its own cache and keeps the small manifest, native log and version tombstone. A resumed training invocation uses a new publication UUID.

Process offload pays for a fresh CUDA graph and model load on each Spark every update. The two Sparks do this in parallel. CPU controller processes remain up and CUDA generation uses the original SGLang native cache within each phase. These release receipts report host available memory and summed process RSS plus SGLang's weight, KV and graph estimates at startup. On a unified-memory Spark those counters overlap and should be read separately.
