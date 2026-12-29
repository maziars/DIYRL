# Shared routing for hybrid generation

With the Qwen3.5-4B disk-sidecar recipe, one SGLang Router on the head Spark can send each model call to an eligible Spark or Mac. Each engine keeps its own weights and cache. The proxy releases physical slots while the agent interacts with its environment. A logical Dressage session can span many such releases.

The [joint admission option](joint-admission.md) controls when a newly verified pool becomes visible. The separate `--smg-mac-addresses` setting affects placement without multiplying the Mac's memory or request capacity.

## Start a short run

Use the [existing worker setup](../recipes/README.md#configure-the-workers-your-layout-uses). Configure the physical origins in your inventory. Keep the existing Spark and Studio serving limits. Preview the command without `--run`, then start it on the Ray head.

```bash
python3 -m recipes.alfworld "$INVENTORY" --model qwen3.5-4B \
  --smoke --last-iteration 2 --output "$RESULTS/router-smoke" \
  --hybrid-router smg --router-port 30000 \
  --router-cache-threshold 0.75 \
  --router-balance-abs-threshold 8 \
  --router-balance-rel-threshold 1.25 --run
```

The thresholds shown are the starting values for SMG mode. The default selector stays `local`. The trainer accepts the same flags. SMG requires Spark generation with the disk-sidecar adapter. It implies `--release-after-turn`. For a matched baseline use `--hybrid-router local --release-after-turn` and remove the three threshold arguments. Omitting both flags restores the earlier local lease lifetime. Routing leaves the model, sampling settings, optimizer, prompt groups and loss unchanged.

The [trainer build](../release/runtime/README.md) already includes `sglang-router==0.3.2`. No CUDA rebuild is needed for a working v0.3.0 trainer image. The shared router starts as a child of the proxy. Leave its loopback port free. It also allocates private loopback listeners for metrics and worker adapters. The proxy uses a separate random router credential and retains the controller credential locally. Follow the [existing network restrictions](../recipes/README.md) for the physical worker endpoints.

**Offline startup.** The pinned router loads the Harmony vocabulary at startup, including for token-ID requests. Give the trainer user a writable cache and internet access on the first launch, or mount a populated local `TIKTOKEN_RS_CACHE_DIR` readable by that user. The proxy falls back to a user cache under `XDG_CACHE_HOME` or `~/.cache` when the image points to an unreadable directory. To prepare the offline cache on an internet-connected host:

```bash
mkdir -p "$HOME/.cache/diyrl/tiktoken-rs"
(
  cd "$HOME/.cache/diyrl/tiktoken-rs"
  file=fb374d419588a4632f3f557e76b4b70aebbca790
  curl --fail --location --output "$file" https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken
  echo "446a9538cb6c348e3516120d7c08b09f57c36495e2acfffe59a5bf8b0cfb1a2d  $file" | sha256sum --check
)
```

Mount that directory read-only in the head container, e.g. at `/router-cache`, and set `TIKTOKEN_RS_CACHE_DIR=/router-cache` inside it. The cache file is a router dependency. The model still receives the original Qwen token IDs.

## Tuning locality and load

The pinned cache-aware policy estimates a prefix match from requests seen by the router. It compares the space-separated decimal representation of input token IDs. It cannot observe actual accelerator cache eviction. Use engine receipts to measure real hits.

| Flag | SMG mode default | Effect |
| --- | ---: | --- |
| `--router-cache-threshold` | 0.75 | Prefer the matching worker when the fraction of matched routing characters exceeds this threshold. Increase it if a common system prompt attracts unrelated tasks to one host. |
| `--router-balance-abs-threshold` | 8 | Allow some load imbalance to preserve cache locality. A lower value favors redistributing work sooner. |
| `--router-balance-rel-threshold` | 1.25 | Require a meaningful relative difference as well as the absolute gap before overriding locality. |

Let H and L be the largest and smallest outstanding request counts among the model's workers. Load takes priority when **both** `H - L > absolute` and `H > L × relative`. The fallback when there is no strong match is the least loaded worker. Counts are per endpoint. A Studio with 64 slots and two Sparks with 16 each can initially receive similar numbers of requests. DIYRL enforces each physical limit before native dispatch. A selected full worker can queue requests until capacity becomes available, the policy changes, or the admission deadline expires. Compare time to finish the entire batch, especially its last few episodes, before raising the cache preference.

## Policy and request safety

- The [hybrid client](../diyrl/generation/hybrid_pool.py) keeps responsibility for rollout lag, context fit, admission, physical leases, aborts and verified policy receipts. The [SMG integration](../diyrl/generation/smg.py) registers a distinct model ID per verified policy in multi-model mode. Unscoped routing can mix policies. Evaluation requires the exact target. Training can use its permitted lag of at most one update and never move backward.
- One opaque, single-use ticket identifies a routing decision. SMG selects an adapter. The adapter has no code path to start generation. The original coroutine validates ownership and capacity and sends the original payload to the authenticated worker. A caller can mark an auxiliary call with `auxiliary=True` to isolate its prefix and keep it out of the actor timeline. Auxiliary calls advance the session's policy floor.
- If an engine cannot fit the prompt or its lease registration has rejected the call before dispatch, the pin cannot filter that subset of a model's workers. DIYRL resolves the constrained set locally. A stale selection can be reconsidered before sampling. Lost replies after possible sampling never trigger generation replay.
- Draining closes admission first. CUDA engines park only after physical work and release confirmations finish. The Studio can serve the next batch under the existing lookahead policy. A registry acknowledgement alone never authorizes a weight update. Uncertain sampling, unconfirmed cleanup and inconsistent updates block publication. A failed selector requires a clean restart from the last verified checkpoint.

## Monitoring and rollback

The existing authenticated `/hybrid/status` includes numeric router counters and active members. The phase log and W&B report cumulative selectors, stale decisions, capacity waits, constrained routes, errors, actor and auxiliary calls, and aggregate admission time under `generation/phase/<drain>/router/`. Overlapping admission times sum across requests.

W&B rollout counters under `hybrid/routing/` distinguish first calls, policy crossings, same-worker continuations and moves. Hit rate divides total cached tokens by total prompt tokens with cache data. `same_policy_move_rate` covers all consecutive calls on unchanged weights, including lookahead. `target/same_policy_move_rate` restricts those pairs to the batch's target version. A rate with no comparable transitions is omitted. Missing buckets have zero calls.

To roll back between jobs, preserve the full checkpoint, confirm all learners' shards and prompt cursor, and resume in a fresh output directory with the local selector. Keep `--release-after-turn` for the same lease lifetime. Downstream callers that switch back to the [v0.3.0 pin](https://github.com/maziars/DIYRL/releases/tag/v0.3.0) must also restore their previous helper and per-call release adaptations. Never combine a saved optimizer with a later, speculative prompt cursor.

[Router lifecycle tests](../tests/test_smg_process.py) · [Concurrent handoff and cancellation tests](../tests/test_router_races.py) · [Starter recipes](../recipes/README.md)

## Hardware checks

Two DGX Sparks and a Mac Studio completed two asynchronous Qwen3.5-4B ALFWorld updates with SMG. Each update collected four prompts × four attempts with at most eight actions and 256 generated tokens per call. The first publication admitted all three workers. Both Sparks parked for training and the Studio finished the second batch while the learner trained. The proxy recorded 242 selections with zero routing errors. The Studio retained its process across all three publications, with no pending or unresolved releases at shutdown.

The first batch had no nonzero advantages. The second scored 3,122 targets from four contributing trajectories and had full pre-clip gradient norm 0.0163. The distributed optimizer checkpoint, both rank receipts, prompt cursor and final 16-shard HF export were verified. These short checks exercise integration. They do not measure learning quality.

### Matched generation replay

We also compared the selectors on the same three machines without training. Each comparison loaded the same BF16 export twice under separate policy versions. It verified matching weight hashes, unchanged worker and scheduler identities, and zero hits on the first probe on each worker after each publication. Both arms released the slot after each call.

Each arm generated eight greedy tokens on each of three synchronized waves of 64 sessions, 16 tasks with four attempts each. The first 1,792 synthetic token IDs included a shared 768-ID prefix and 1,024 IDs per task. Each subsequent input appended the first arm's eight output IDs and 384 observation IDs. We shuffled the returning actors and verified identical prompt hashes across selectors. The timed batch includes the three waves and session finalization. It excludes publication, the separate context check and any optimizer or environment work.

| Order | Selector | Batch seconds | Generated tokens/s | Cache hit rate | Moves / 128 | p95 call seconds |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Local first | Local | 16.58 | 92.6 | 55.2% | 35 | 8.32 |
| Local first | SMG | 13.14 | 116.9 | 70.5% | 0 | 4.57 |
| SMG first | SMG | 12.72 | 120.8 | 69.2% | 0 | 4.64 |
| SMG first | Local | 17.09 | 89.9 | 54.7% | 27 | 8.76 |

Mean generation batch time fell from 16.84 to 12.93 seconds (23% less time). The first wave averaged 8.56 seconds locally and 4.22 seconds with SMG. The two returning waves combined averaged 8.23 seconds locally and 8.68 seconds with SMG. The shared router sometimes queued calls at a Spark's 16-slot limit. The benefit depends on how many calls share a prefix and when the slowest call finishes. This test covers short synchronized generations. It does not establish the effect on long browser trajectories or end-to-end training speed.

All 178 paired requests that stayed on the same hardware backend matched greedy IDs and selected-token scores exactly. Of the 206 moving between CUDA and MLX across the two comparisons, 192 matched greedy IDs. Each native reply was checked against the request, worker, policy and token metadata. Both selectors also completed a separate 65,535-position prompt. An earlier control run stopped after a native HTTP read failure between bursts. The comparisons above use fresh local controller connections in both arms.
