# Zero-gradient skipping on one and two Sparks

**Design proposal for v0.3.0.** The current implementation runs on CP=2, DP=1. The proposed change makes eligibility depend on the objective. The parallel layout determines how to assign the work. Keep skipping opt-in, preserve the existing dense defaults, and use the [reduction contract](zero-gradient-packing.md) across layouts.

## What the current code does

- [DIYRL's trainer](../../diyrl/train.py) couples CP=1 to a reference checkpoint and a KL loss coefficient of 0.001. Its CP=2 setup disables both KL terms. The [4B smoke recipe](../../recipes/alfworld.py) also enables an entropy gradient on CP=1. Neither is a property of context parallelism.
- [Dressage's converter](https://github.com/Accio-Lab/Dressage/blob/3e3142fe8ea07e4504c3b20a936a4c201a3de44c/dressage/rollout/convert_samples.py#L83-L180) processes complete prompt groups and supplies prompt-equal denominators for GRPO. [Slime's GRPO path](https://github.com/THUDM/slime/blob/fb42ae456fac8166afb604f13b30d22bb3c75053/slime/backends/megatron_utils/loss.py#L686-L827) broadcasts a processed scalar over the response. This gives an early decision only if later transformations cannot change eligibility.
- [Slime's rollout manager](https://github.com/THUDM/slime/blob/fb42ae456fac8166afb604f13b30d22bb3c75053/slime/ray/rollout.py#L810-L875) partitions rows before sending them to the learners. [The post-advantage hook](https://github.com/THUDM/slime/blob/fb42ae456fac8166afb604f13b30d22bb3c75053/slime/backends/megatron_utils/actor.py#L413-L516) runs later. The [current sparse scheduler](../../diyrl/long_context/sparse.py) expects every rank to see the same update. Across DP ranks, local index 3 can refer to unrelated trajectories. An elementwise OR over these ranks would be incorrect.
- [Slime's planner](https://github.com/THUDM/slime/blob/fb42ae456fac8166afb604f13b30d22bb3c75053/slime/utils/dp_schedule.py#L87-L212) can already pack globally and balance packs across DP ranks. It needs at least one row per rank and enough complete logical rollouts for the requested batch size. Passing 12 retained rollouts to a planner expecting 64 fails. Changing the learner's logical size to 12 changes both gradients and scheduler progress.

## CPU scheduling evidence

We used the pinned Slime scheduler with the lengths, final scalar advantages and masks from 11 archived updates. Each contained 64 logical rollouts. The replay used CP=1, DP=2, a 65,536-position pack budget, first fit, `balance_data=True` and `balance_by_flops=False`. Every retained segment appeared exactly once. Both ranks had equal microbatch counts. No model ran.

| How the work was assigned | Aggregate excess work on the heavier rank | Worst update | Update 4 estimated split |
| --- | ---: | ---: | ---: |
| Partition all rows, then count only contributing work in each partition | 21.2% | 64.6% | 77.9% / 22.1% |
| Pack and balance the contributing rows globally | 1.7% | 28.2% | 50.3% / 49.7% |

For each step, sum Slime's estimated forward FLOPs for active rows on each rank. Aggregate excess is twice the sum of the per-step maxima divided by total active work, minus one. This measures estimated imbalance, not elapsed time. Slime's estimator approximates hybrid-attention cost. The hardest step had four active rows. Exact load equality is not always possible.

Of 152 active segments, 127 exceeded 24,576 positions. The largest had 65,535. The replay's 65,536 budget establishes scheduling feasibility only. Qualify actual padded memory and optimizer residency separately. Do not change the segment policy as a side effect of enabling skipping.

## Implementation sequence

### 1. Resolve the objective independently of placement

- [ ] Add explicit KL controls to the online trainer and recipe. Preserve existing defaults when omitted. An explicit reference-free configuration sets `kl_coef=0`, `kl_loss_coef=0`, `use_kl_loss=False` and omits the reference load. Keep reward KL and loss KL distinct. Do not turn either off implicitly when a user requests skipping.
- [ ] Extract one objective check shared by online and prepared RL. Require finite, final advantages, an additive reduction, and no other gradient source on skipped rows. A nonzero entropy coefficient, auxiliary loss, distillation or value objective can contribute even at zero policy advantage. Keep otherwise valid but ineligible recipes dense and log the reason. Reject incompatible configuration or an unsupported explicitly requested reduction before training.
- [ ] Make the existing declaration explicit about *when* it can prove zero contribution. A verified GRPO scalar or precomputed leave-one-out advantage can be final at conversion. Whitening, a custom advantage function, rejection logic or a learner-dependent transformation may require the actor's actual tensors. Never infer eligibility from raw reward. A zero reward may have a negative advantage. Detached TIS and clipping stay in the caller's loss.
- [ ] Separate the permission to use a custom CP scoring function from permission to skip work. Support a dense control with the same objective, masks, reduction, correction and hyperparameters.

### 2. Freeze the logical update once

- [ ] Convert the complete batch before selecting any work. Give each original segment a stable ordinal alongside rollout ID and prompt membership. Retain the complete prompt group, rewards, masks, behavior scores, provenance and cursor. No refill, no change to sample membership and no truncation by the scheduler.
- [ ] Freeze native `rollout_mask_sums` and any custom normalization data on the complete update. Keep the original N for the loss, optimizer schedule, checkpoint cadence and collection metrics. Only the temporary pack planner sees the active rollout count. Preserve multiple segments of a rollout even if they land on different ranks. Reuse [the existing coefficient calculation](../../diyrl/long_context/reductions.py).
- [ ] Keep a segment iff any eligible target has a nonzero final advantage under the verified objective. Preserve the whole contributing history. For CP, combine local bits only within the group sharing a sequence. For DP, use distinct row identities. The two operations must not share a world-wide elementwise reduction.

### 3. Use one scheduler with layout-specific placement

| Layout | Where the decision belongs | How to execute |
| --- | --- | --- |
| CP=1, DP=1 | After final advantage calculation on the one learner | Repack locally with Slime, using CP=1 tail padding. No distributed eligibility reduction. |
| CP=2, DP=1 | Existing post-advantage hook | Keep the tested CP ownership checks and one common execution order. Remove hard-coded CP size from shared helpers. |
| CP=1, DP=2 | Before DP partitioning when final eligibility is available | Plan active rows globally, balance packs once and send each rank its own indexed rows. Revalidate eligibility against actual final advantages on the learners. |
| DP=2 with eligibility known only on the learner | After the original partition | Keep dense for the first implementation. A later extension can exchange metadata, repack locally and equalize counts. Redistribute full payloads only if the additional transfer is justified. |

- [ ] Start with the single-rank path. Reuse the [CP=1 budget and optimizer code](../../diyrl/gb10/dp_packing.py). Give the reducer CP=1 response offsets using the full response, including valid empty responses. Preserve the existing CP=2 shifted-logit slices. Apply frozen coefficients exactly once on both paths.
- [ ] For DP=2, introduce a narrow DIYRL adapter at conversion-to-split. Keep Slime's original tensorization, Ray transport and collection logging. The pin lacks an active-row argument on `build_dp_schedule`. Prefer a supported hook if available, otherwise version-check the single schedule call in a disposable rollout-manager module. Never change `args.global_batch_size`, patch the learner's global planner or edit a submodule. Current [upstream Slime](https://github.com/THUDM/slime/blob/main/slime/data/batch_builder.py) moved the split into `BatchBuilder`. Keep that binding isolated from the planner.
- [ ] Call Slime's `build_dp_schedule` with just the active rows and their distinct rollout count for one optimizer update. Use first fit under the token budget, then `--balance-data` for pack assignment. The pin's separate `--balance-by-flops` can exceed the pack cap. Map every local pack back to original ordinals and return the original `global_batch_sizes=[N]`. Respect CPU and GPU memory limits before any reference or actor forward.
- [ ] Initially keep inactive rows in the complete per-rank data partitions for validation and collection diagnostics. Assign them once outside the execution indices. Preserve the full-to-local map across Slime's `process_rollout_data`, which consumes `partition`. Allow partial coverage only for a verified sparse plan. Validate the disjoint union of actual active rows, logical membership, denominator, step identity and equal microbatch counts across DP ranks before backward. Reject mismatched plans on all ranks together.
- [ ] Split packs to equalize counts, never split a trajectory merely for balance. If there is one active segment on two Sparks, run it once and give the other rank a minimal aligned, fully masked synchronization block. If there are zero, both ranks take a real zero-gradient optimizer step with one masked block each. Keep placeholders out of rewards, metrics and cursors. Preserve an error for a mathematically undefined reduction such as a token mean with no targets.
- [ ] Run [DP preflight](../../diyrl/gb10/dp_packing.py) on the actual execution packs, after the final decision and before any model work. Coordinate eviction by microbatch index and retain one verified reload per update. Reduce metric numerators and scored coverage globally. Never average per-rank means or count padding as a rollout.

### 4. Verify before enabling a new layout

- [ ] CPU scheduling tests for zero, one, odd, all and uneven survivors, including one rank owning all active work originally. Include repeated rollout IDs, masked siblings, negative and tiny nonzero advantages, explicit rejection of oversized rows, altered masks, and disagreeing ranks. Test correct 128-position tail alignment on CP=1 and per-segment 256 alignment on CP=2.
- [ ] Compare skipping off and on from identical starting weights and optimizer state for native prompt weighting, rollout mean, fixed divisor, global token mean and the external fixed-reducer/TIS case. Include a zero update between two nonzero updates. Check loss, pre-clip gradients, clipping, both Adam moments, parameter changes, scheduler increment, publication version and the first update after resume. Account for [Slime scaling](https://github.com/THUDM/slime/blob/fb42ae456fac8166afb604f13b30d22bb3c75053/slime/backends/megatron_utils/loss.py#L1287-L1318) and [Megatron's microbatch division](https://github.com/NVIDIA/Megatron-LM/blob/1dcf0dafa884ad52ffb243625717a3471643e087/megatron/core/pipeline_parallel/schedules.py#L220-L244) once.
- [ ] On available hardware, start with CP=1 on one Spark, then two Sparks in DP, then repeat the existing CP=2 control. Use the same reference-free objective across layouts. Include one-sided eviction, a real no-target rank and full-length rows that fit the configured budgets. Do not require a speedup measurement. Leave the supported CP=2 path available throughout the migration.
