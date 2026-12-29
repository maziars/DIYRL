# ALFWorld measurements

## v0.3.2 joint admission

[Two-Spark and Studio qualification](joint-admission.md#release-qualification-on-two-sparks-and-one-studio) covers asynchronous training and resume, full optimizer moment checks and a policy handoff with eight open sessions.

## v0.3.1 shared routing

The [routing checks](shared-router.md#hardware-checks) cover two parallel learners, three generation workers and Studio-only lookahead. The local path is the rollback control.

## v0.3.0 trainer and resume checks

The [v0.3.0 results](v0.3.0-results.md) cover all four starter placements, data-parallel and context-parallel training, optimizer restore and Studio policy changes. [Upgrade instructions](v0.3.0-upgrade.md) cover the existing trainer image and the Mac plugin.

## v0.2.0 trainer and resume checks

The ARM64 trainer built from a clean clone with an empty BuildKit builder. Both Sparks ran the same Docker image and passed the GB10 packed FlashAttention forward and backward check and the FLA gated normalization checks. DIYRL and its pinned upstream packages came from the mounted checkout. [Dependency audit](upstream.md) · [Build instructions](../release/runtime/README.md)

Each Qwen3-4B pair started with two synchronous ALFWorld updates. A fresh process then loaded the native checkpoint from shared storage, verified all **398 policy tensors** against the saved export and continued asynchronously with a Studio. The number of learners stayed fixed across resume. Each update sampled two prompts × two trajectories, with four actions, a 256-token response limit and an 8,192-token context. Each Spark had four routing slots and the Studio had two.

| Learners | Schedule | Updates | Scored tokens on Sparks | Scored tokens on Studio | Gradient norms | Saved iteration |
|---|---|---|---:|---:|---|---:|
| One Spark | Sync | 1, 2 | 393, 396 | 0, 0 | 0.130, 0.127 | 2 |
| One Spark | Async with Studio | 3, 4 | 195, 0 | 194, 469 | 0.108, 0.131 | 4 |
| Two Sparks | Sync | 1, 2 | 393, 389 | 0, 0 | 0.130, 0.233 | 2 |
| Two Sparks | Async with Studio | 3, 4 | 292, 0 | 97, 494 | 0.107, 0.133 | 4 |

In both async runs the Studio collected the entire fourth batch during lookahead. Its tokens were one update behind the learner. All other scored tokens had zero lag. The Studio kept one SGLang child process through initial publication and both weight refreshes. The native checkpoint cursors advanced from sample 8 to 16. Each save produced two distributed shards per Spark. Both Spark-only runs verified optimizer reloads on every update.

These short games produced zero policy-gradient loss. The 0.01 entropy term supplied the gradients. This check exercises the complete training and recovery path. See [the long-context controls](long-context-results.md) for comparisons of gradients and optimizer updates on nonzero objectives.

### Qwen3.5-4B with static CP=2

Two Sparks trained on four prompts × eight trajectories per update. The rollout limit was 16 actions, 512 response tokens per turn and a 36,864-token context. Both Sparks used 32 generation slots, automatic cache sizing, 512-token prefill and prefix boundaries, and persistent CUDA engines. The learner used head sharding, automatic optimizer eviction, and 65,536 resident or 131,072 evicted positions per GPU. After update 2, a fresh pair of trainers restored the native checkpoint and matched all 426 policy tensors before adding the Studio with 32 slots and automatic MLX cache sizing.

| Update | Schedule | Scored tokens, Spark / Mac | Successes | Policy loss | Gradient norm | Mean absolute logprob gap, nats |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Sync | 43,379 / 0 | 6 of 32 | 0.06818 | 1.422 | 0.00925 |
| 2 | Sync | 48,764 / 0 | 11 of 32 | −0.01200 | 1.013 | 0.01164 |
| 3 | Async | 33,007 / 12,789 | 4 of 32 | −0.00791 | 1.792 | 0.01157 |
| 4 | Async | 0 / 46,269 | 0 of 32 | 0 | 0 | 0.01450 |

The gap compares the learner and rollout scores on the sampled tokens. The first three batches used the current policy. The Studio finished the entire fourth batch one update behind, so the optimizer stayed resident on both Sparks during training. All 32 episodes in that batch completed, with 488 tool calls, 47 invalid actions and no successes. Group centering left no learning signal. Across all four batches, 120 episodes completed and eight were truncated. Response lengths, loss masks and finite rollout scores aligned on all 128 trajectories. Different prompts and policy ages make this unsuitable for comparing reward across devices.

The slower Spark took 38.9 s for initial activation and 13.8 s for the next in-place refresh. Both Spark scheduler processes kept their original IDs. Cache release took 0.62 and 0.57 s. During the resumed run the Studio applied both refreshes in place. Thirty-two slots is a per-worker limit. These batches had 32 trajectories total, so this test does not measure three saturated servers. See [fixed-workload throughput and cache checks](../experiments/qwen35_mlx/cache-experiments.md) and [full-window training measurements](long-context-results.md#capacity-retest-with-fixed-gated-normalization).

### Prepared SFT and RL

Two independent invocations of the [JSONL trainer](long-context.md#prepared-sft-and-rl-updates) used real masked histories of 29,511 and 29,002 tokens. A budget of 14,848 positions per GPU forced two microbatches in each update. Adam stayed resident. Both ranks reported an SFT loss of 0.74022406 and gradient norm of 15.19948. A fresh process on each rank restored iteration 1 and the data cursor, skipped the consumed SFT record and ran the appended policy update exactly once. Both reported RL loss 0.00369075 and gradient norm 0.06618.

The external policy reducer divided the masked sum by 262,144 before Slime's outer average. The test used synthetic behavior scores of −1.5 and opposite unit advantages. It tests the package boundary and checkpoint continuity. [Earlier frozen controls](long-context-results.md#frozen-rl-on-real-masked-histories) isolate the numerical effect of normalization and parallelism.

## Starter configuration checks

A clean clone rendered all four inventories for Qwen3-4B and Qwen3.5-4B with both short and full settings. The 16 commands passed the trainer argument parser. Each assigned four routing slots to every learner Spark. The two Mac inventories also selected their configured generator and one batch of async lookahead. Forty explicit placement combinations and five worker-capacity cases passed separately. To rerun the recipe tests in the trainer environment, use `python3 -m unittest discover -s tests -p test_release_recipes.py`. [Starter inventories and commands](../recipes/README.md) · [Regression tests](../tests/test_release_recipes.py)

## Release candidate hardware

The following measurements are from the earlier v0.1.0 qualification.

All four Qwen3-4B starter placements completed two optimizer updates and saved checkpoint 2 with their default schedules and four generation slots per Spark. Each batch used two prompts × two samples. The joint runs used short lab inventories with the real worker addresses. After substituting those addresses, the shipped Mac templates produced identical trainer commands. The Studio advertised two additional slots for these checks.

| Setup | Evidence |
|---|---|
| One Spark without a Mac, Qwen3-4B-Instruct-2507 | The `one-spark.toml` starter served all 16 replies in each update on CUDA. The 394 and 396 scored tokens had zero policy lag. Collection took 7.03 s and 8.19 s. The CUDA scheduler released and rebuilt its cache, and the learner restored its optimizer on each pass. Host-wide memory in use peaked at 101.83 GiB. |
| Two Sparks without a Mac, Qwen3-4B-Instruct-2507 | The unmodified placement defaults in `two-sparks.toml` gave each Spark four generation slots. Both Sparks trained and each generated eight model replies per update. All 786 scored tokens used the current policy. Rollout collection took 7.06 s and 7.50 s. The same CUDA schedulers released and rebuilt their caches, and both ranks saved optimizer checkpoint 2. |
| One Spark and a Studio, Qwen3-4B-Instruct-2507 | The `one-spark-mac.toml` starter used bounded async with four Spark slots and two Studio slots. On the first update each generated eight replies, with 391 scored tokens at lag zero. The Studio completed all 16 replies for update 2 during lookahead, with 460 scored tokens at lag one. After policy publication, the learner waited 0.000184 s for the already collected batch. The Studio refreshed twice in the same MLX process. |
| Two Sparks and a Studio, Qwen3-4B-Instruct-2507 | All three generators served the first batch under the default bounded-async schedule. Spark A generated four replies, Spark B eight, and the Studio four. All 394 scored tokens used the current policy. The Studio generated all 16 follow-up batch replies at lag one (458 scored tokens). The learner’s wait for that batch after publication was 0.000152 s. The NAS held both Spark receipts, all four optimizer shards and both rollout files. |

These measurements came from historical trainer images. The reported collection times cover two short updates with an 8,192-token context. Use the same checkpoint, prompts, rollout settings and image for hardware comparisons. [Reproduce the short runs](../recipes/README.md#short-4b-topology-check)

## Clean install and optimizer resume

The v0.1.0 release checks use the trainer compiled from the public sources. On one Spark the check starts from the original Qwen3 weights, trains two colocated updates and saves checkpoint 2. A new container then reads that checkpoint from shared storage, checks the restored actor and optimizer, consumes the next four trajectories and saves checkpoint 3. The two-Spark check loads a previously saved two-rank checkpoint and exercises generation, training and saving across both GPUs. The release includes a machine-readable report with the build, per-check results and limits of the comparison. [v0.1.0 source-build results](https://github.com/maziars/DIYRL/releases/tag/v0.1.0) · [Resume a short recipe](../recipes/README.md#inspect-and-resume)

## Two Sparks with or without a Studio generator

Two Spark learners ran two synchronous Qwen3.5-4B updates with two prompts, two samples, up to four actions, two generation slots per Spark and Spark-local environments. With Spark-only generation, rollout collection took 24.64 and 24.68 seconds. Adding a Studio with two slots gave 24.8 and 17.4 seconds. The Studio served 16 of 30 turns in the joint case. These are single observations per configuration, and each batch had only four trajectories. A separate resume from the Spark-generated checkpoint matched all 426 initial actor tensors and completed the third optimizer update. [Matched smoke setup](../recipes/README.md#short-4b-topology-check)

## Other hardware checks

A one-Spark fixed-batch comparison against a Dressage baseline matched all 320 exported tensors at the two inspected checkpoints. A six-task frozen-policy evaluation of the base and two short-trained policies returned 0/6 for each. It checks the agent, tool and environment interfaces across all six task families. [Frozen-policy evaluation](heldout.md) · [Training reward history](training-history.json)
