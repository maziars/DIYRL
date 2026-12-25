# Zero-gradient skipping on one and two Sparks

**Implemented, opt-in.** The objective determines eligibility. The layout determines how to assign the work. The [upgrade guide](../../docs/v0.3.0-upgrade.md#zero-gradient-skipping) shows the flags. The [reduction contract](zero-gradient-packing.md) covers custom losses.

## Why the decision happens at different points

- [DIYRL's trainer](../../diyrl/train.py) defaults CP=1 to a reference checkpoint and KL loss coefficient of 0.001. Pass `--kl-loss-coef 0` to omit both. Its CP=2 setup disables both KL terms. The [4B smoke recipe](../../recipes/alfworld.py) also enables an entropy gradient on CP=1. Neither is a property of context parallelism.
- [Dressage's converter](https://github.com/Accio-Lab/Dressage/blob/3e3142fe8ea07e4504c3b20a936a4c201a3de44c/dressage/rollout/convert_samples.py#L83-L180) processes complete prompt groups and supplies prompt-equal denominators for GRPO. [Slime's GRPO path](https://github.com/THUDM/slime/blob/fb42ae456fac8166afb604f13b30d22bb3c75053/slime/backends/megatron_utils/loss.py#L686-L827) broadcasts a processed scalar over the response. This gives an early decision only if later transformations cannot change eligibility.
- [Slime's rollout manager](https://github.com/THUDM/slime/blob/fb42ae456fac8166afb604f13b30d22bb3c75053/slime/ray/rollout.py#L810-L875) partitions rows before sending them to the learners. [The post-advantage hook](https://github.com/THUDM/slime/blob/fb42ae456fac8166afb604f13b30d22bb3c75053/slime/backends/megatron_utils/actor.py#L413-L516) runs later. The [CP=2 scheduler](../../diyrl/long_context/sparse.py) expects both ranks to see the same update. Across DP ranks, local index 3 can refer to unrelated trajectories. An elementwise OR over these ranks would be incorrect.
- [Slime's planner](https://github.com/THUDM/slime/blob/fb42ae456fac8166afb604f13b30d22bb3c75053/slime/utils/dp_schedule.py#L87-L212) can already pack globally and balance packs across DP ranks. It needs at least one row per rank and enough complete logical rollouts for the requested batch size. Passing 12 retained rollouts to a planner expecting 64 fails. Changing the learner's logical size to 12 changes both gradients and scheduler progress.

## CPU scheduling evidence

We used the pinned Slime scheduler with the lengths, final scalar advantages and masks from 11 archived updates. Each contained 64 logical rollouts. The replay used CP=1, DP=2, a 65,536-position pack budget, first fit, `balance_data=True` and `balance_by_flops=False`. Every retained segment appeared exactly once. Both ranks had equal microbatch counts. No model ran.

| How the work was assigned | Aggregate excess work on the heavier rank | Worst update | Update 4 estimated split |
| --- | ---: | ---: | ---: |
| Partition all rows, then count only contributing work in each partition | 21.2% | 64.6% | 77.9% / 22.1% |
| Pack and balance the contributing rows globally | 1.7% | 28.2% | 50.3% / 49.7% |

For each step, sum Slime's estimated forward FLOPs for active rows on each rank. Aggregate excess is twice the sum of the per-step maxima divided by total active work, minus one. This measures estimated imbalance, not elapsed time. Slime's estimator approximates hybrid-attention cost. The hardest step had four active rows. Exact load equality is not always possible.

Of 152 active segments, 127 exceeded 24,576 positions. The largest had 65,535. The replay's 65,536 budget establishes scheduling feasibility only. Qualify actual padded memory and optimizer residency separately. Do not change the segment policy as a side effect of enabling skipping.

## Placement

| Layout | When eligibility is available | How DIYRL assigns work |
| --- | --- | --- |
| CP=1, DP=1 | After advantage calculation | Repack the local segments. Pad the concatenated stream to a multiple of 128. |
| CP=2, DP=1 | After calculation of CP-owned token advantages | Combine eligibility bits across ranks sharing each segment. Both ranks follow the same order. Align each segment to 256 positions. |
| CP=1, DP=2 | Processed scalar advantages available after conversion | Plan contributing work globally. Distribute packs and the complete original metadata, then check actual eligibility on each learner before backward. |
| CP=1, DP=2 | Unknown until after partitioning | Preserve dense execution for native normalization. An explicit reduction that cannot be frozen safely raises an error. |

The [DP planner](../../diyrl/long_context/dp_schedule.py) calls Slime's first-fit packer and balances the resulting packs by estimated work. It keeps one optimizer update. Only the temporary planner sees the number of active rollouts. Learning-rate progress, cursor, loss normalization and coverage refer to all original rollouts. Splitting a rollout across segments never splits it across optimizer steps.

The [manager adapter](../../diyrl/gb10/sparse_manager.py) verifies the file hash and imports a private copy of the pinned Ray class with two changes. It replaces the scheduling call and attaches one plan per learner to the existing transport. Only DP=2 with a requested, eligible objective uses this adapter. Upgrading Slime requires reviewing that binding and running the [transport test](../../tests/test_sparse_manager.py). The [newer Slime layout](https://github.com/THUDM/slime/blob/main/slime/data/batch_builder.py) moves the split into a batch builder.

All original segments reach exactly one DP learner. Only the contributing ones are in the model iterator. An idle rank runs a masked 128-position block to keep collectives aligned. This also covers an odd number of unsplittable packs. On an all-zero update each rank executes one such block. Momentum, Adam, publication and the learning-rate schedule advance. Placeholders have no rollout identity in collection logs. A token mean with no eligible targets remains undefined.

Each learner checks update and rank identity, the integrity of its schedule, input tokens, masks, behavior logprobs, processed rewards and original denominators. The actual masked advantages must agree with the predicted set. Ranks exchange the update fingerprint and validate the [optimizer plan](../../diyrl/gb10/dp_packing.py) together. A rejected assignment fails the update before backward. The first microbatch that requires an optimizer spill on either rank triggers a coordinated spill. Both ranks restore once before Adam.

## Verification and limits

- [Scheduler tests](../../tests/test_sparse_dp_plan.py) cover zero, one, odd and uneven active counts, repeated IDs, masked siblings, tiny and negative advantages, budget violations, altered data and stale decisions. [Analytic tests](../../tests/test_sparse_reductions.py) check the global denominators.
- [Hardware results](../../docs/v0.3.0-results.md#learner-correctness) report full gradient lengths, sampled direction and relative error, Adam checks and scheduler progress. Only the reference-free policy configurations described in the upgrade guide are eligible.
- The current implementation requires TP=PP=1, one optimizer step per collected batch, and at least one original segment per DP rank. It can handle fewer *contributing* segments than ranks. Prepared DP=2 is limited to RL. Prepared rows are replicated on the CPU, then only each rank's partition moves to the GPU.
- Inactive segments still use transport and input storage. Removing those copies would need a separate collection and validation design. The optimization targets model computation.
