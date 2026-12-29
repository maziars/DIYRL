# Opening an asynchronous generation pool together

**Release candidate.** Joint admission is opt-in for asynchronous training with a Mac generator and one or two Spark disk sidecars. Existing commands still admit workers as they become ready. Both modes load weights in parallel. This feature does not change the model, loss, rollout groups, optimizer, checkpoint format or evaluation schedule.

On a long multi-turn rollout, a request can become bound to a busy Spark while the Mac is still draining. A later turn may continue using that Spark because it now has a warm prefix. With joint admission, the first selection on the new policy sees the entire planned pool. The Mac still generates on the previous policy while the Sparks train and stage weights. Transfers, probes and the wait for the last required worker can overlap.

## Try it

Use the same checkout for the trainer, proxy, sidecars and Mac controller. The existing ARM64 trainer image includes the pinned router. No CUDA or dependency upgrade is required. Restart the controller processes between jobs. Refresh the Mac's editable plugin installation using the [worker setup](training-reference.md#run-generation-on-a-mac-studio). Keep the authentication token private and policy caches local.

For a short Qwen3.5-4B test, start [the disk sidecars](../experiments/qwen35_mlx/spark-disk-phases.md) and the Mac worker. Set the following paths and network variables as in the [training reference](training-reference.md#run-generation-on-a-mac-studio).

```bash
"$MLX_PYTHON" -m diyrl.generation.worker --sglang-python "$MLX_PYTHON" \
  --checkpoint-cache "$POLICY_CACHE" --token-file "$GENERATION_TOKEN_FILE" \
  --host "$STUDIO_IP" --port 8910 --enable-prefix-cache \
  --slots 2 --context-length 8192 --qwen35-prefill-block 512 \
  --max-total-tokens auto --finish-pool-writes
```

On the head Spark, use an edited [one-Spark](../recipes/one-spark-mac.toml) or [two-Spark](../recipes/two-sparks-mac.toml) inventory. This command previews the job. Append `--run` to launch it in the prepared environment.

```bash
python3 -m recipes.alfworld "$INVENTORY" --model qwen3.5-4B \
  --generation both --rollout-mode async --generation-admission joint \
  --hybrid-router smg --smg-mac-addresses 2 --spark-generation-slots 2 \
  --smoke --last-iteration 2 --output "$RESULTS/joint-smoke"
```

To isolate the barrier, repeat with `--generation-admission immediate` and a fresh output directory. Keep every other setting fixed. The two-update smoke checks integration. On short workloads the extra wait can outweigh the savings.

### Independent controls

| Option | Where | Behavior |
|---|---|---|
| `--generation-admission joint` | Recipe or trainer | The first new-policy selection waits for verification of all workers in the plan. Defaults to `immediate`. Local and SMG selectors both work. |
| `--smg-mac-addresses N` | Recipe or trainer with `--hybrid-router smg` | One through four addresses, default one. More addresses can favor the Mac on cold choices. All addresses share its one process, physical slots, leases, recurrent states and KV. No fixed traffic fraction is guaranteed. |
| `--finish-pool-writes` | Qwen3.5 MLX worker | Materialize shared K/V writes after prefill and request release. This prevents lazy writes from retaining private buffers. The controller verifies the hook on startup and reload. |
| `--auto-kv-token-cap N` | Qwen3.5 MLX worker with automatic admission | Reduce each pool independently to at most N positions. Use a multiple of 512 large enough for a rounded full context. |
| `--shared-kv-tokens S --private-kv-tokens P` | Qwen3.5 MLX worker with `--max-total-tokens auto --finish-pool-writes` | Request an exact pair with length-based admission. Both values are required. Do not combine with the common cap. The worker rejects an unsafe or infeasible plan rather than silently resizing it. |

SMG releases the physical lease between model calls. With local routing use `--release-after-turn` for the same behavior. Existing [router thresholds](shared-router.md#tuning-locality-and-load) still apply. Synchronous phases keep their existing exact-policy contract. The Mac-only and Slime IPC paths do not use this gate.

### Long histories on a large Studio

The following worker options reproduce a downstream **66,560-position** configuration with one 256 GiB Studio. Use only for a matching context and after checking available unified memory. They do not describe the short smoke or the default 262,144-position recipe.

```bash
"$MLX_PYTHON" -m diyrl.generation.worker --sglang-python "$MLX_PYTHON" \
  --checkpoint-cache "$POLICY_CACHE" --token-file "$GENERATION_TOKEN_FILE" \
  --host "$STUDIO_IP" --port 8910 --enable-prefix-cache \
  --slots 64 --context-length 66560 --qwen35-prefill-block 512 \
  --max-total-tokens auto --finish-pool-writes \
  --shared-kv-tokens 2097152 --private-kv-tokens 1055750 \
  --timeout 1200 --trajectory-timeout 3600
```

For the matched routing layout, use four Studio addresses, 16 generation slots per Spark and the default SMG thresholds. KV positions cost 32 KiB on this model. The pair above reserves 64 GiB of shared prefix capacity and a 32.22 GiB aggregate private budget. Private allocations start at 4,096 positions and double to cover the full prompt plus requested maximum output, including cached tokens. At 65,536 positions, a request costs 2 GiB. At 65,537 it costs 4 GiB. The 64-slot limit does not mean 64 such requests fit simultaneously.

The default [planner](../diyrl/generation/mlx_capacity.py) remains conservative. Explicit private reservations cannot exceed its estimate. To enlarge the shared pool, the startup check accounts for two model copies, recurrent and convolution states, the recycling allowance, shared KV, private KV, two private-sized temporary buffers and 24 GiB of headroom. For the measured layout this requires about **219.7 GiB** of both available memory and Metal working-set budget. It is a startup estimate. Watch memory pressure, compression, swap growth, private queue time and drained MLX active bytes through repeated reloads. Reduce the requested pools or return to automatic sizing if they do not fit.

## What changes at publication

1. The caller decides whether Sparks are needed. Completed lookahead can require only the Mac. A separate exact-version consumer can still request the full pool. A terminal export with no consumers admits nobody.
2. Workers stage and probe concurrently. The previous Mac phase drains before the Mac swaps weights in place. Open logical conversations retain their TITO history, version floor and deadline. Undispatched actors and helpers wait without selecting a new owner.
3. The trainer submits one verified plan. The proxy validates the prior publication, model manifest, physical identities, serving limits, process identities and membership. SMG must confirm every address before any new worker is selectable, including routes constrained by input length.
4. One event-loop operation installs the physical map and wakes waiters. A retry of the same active publication returns its receipt. A drain names its owning publication. A late activation cannot overwrite a different Studio epoch. A lost or uncertain generation is never sent to another worker.

The trainer writes `joint_admission` to `generation-training.jsonl`. It contains per-worker verification and hold times, the opening time, physical worker and endpoint counts, open sessions and waiting calls. The generation phase metrics in W&B include hold times, admission times and first dispatch delays. The authenticated proxy status contains the current publication receipt. Confirm that its owners remain active before using a receipt for recovery. An old receipt alone cannot re-open a phase.

After a failed or interrupted activation, let the Studio finish its in-flight control operation and verify the resident version and idle state. If ownership is uncertain, restart the affected controller after draining it. Use a fresh proxy and a verified full checkpoint with its matching cursor. To roll back, select `immediate` between jobs. Remove the optional Mac and SMG flags before using v0.3.1. Never reconfigure a live rollout.

## Evidence and limitations

A downstream prototype used two Sparks and one Studio. An actor-only replay of 64 sessions held weight exports, prompt hashes, output lengths, routing thresholds, addresses and memory budgets fixed. The 1,350 requests included 48.27 million prompt positions and 119,493 generated tokens.

| Metric | Immediate | Joint |
|---|---:|---:|
| Median first-call wait | 15.6 s | 22.0 s |
| p95 first-call wait | 301.7 s | 46.7 s |
| New-policy returns that changed worker | 35 / 692 | 1 / 692 |
| Batch wall time | 1,181.65 s | 1,010.45 s |

Waiting 31.3 seconds for all workers reduced batch wall time by 171.2 seconds in that pair. The replay simulated learner delay, excluded browsers and helpers, and two calls used different policy versions between arms. This is a prototype measurement. The general implementation still needs hardware qualification through training, publication, checkpoint and resume before a default change.

The local [proxy race tests](../tests/test_generation_admission.py) and [publisher tests](../tests/test_joint_publication.py) cover partial registration, stale control requests, lost acknowledgements, cancelled turns, expired deadlines and simulated physical workers. The SMG integration uses the actual pinned router executable on loopback.
