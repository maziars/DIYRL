# Skipping zero-gradient work across loss reductions

**Implemented in the v0.3.0 development branch, opt-in.** See the [upgrade guide](../../docs/v0.3.0-upgrade.md#zero-gradient-skipping). Use [one Spark, two data-parallel Sparks or two context-parallel Sparks](sparse-parallelism.md), TP=PP=1, one optimizer update per collected batch, sampled behavior logprobs and no preliminary learner scoring pass. Keep the dense schedule as the default and as the reference for every comparison.

A zero-advantage trajectory can contribute **zero to the numerator and still count in the denominator**. Select work for the learner only after the objective has assigned weights to the entire update. This saves forward and backward computation on eligible segments. It leaves generation, prompt groups, filtering and the logical training batch unchanged.

[Proposed CP=1 and DP=2 extension](sparse-parallelism.md) · [CPU scheduling replay](sparse-parallelism.md#cpu-scheduling-evidence)

## Separate three decisions

1. **The caller defines the objective.** Validate all rewards, compute final advantages using complete groups, and apply the caller's masks. Preserve scored failures in group statistics. A failed attempt can have negative advantage and must train. Never infer an advantage from the reward field.
2. **The reduction defines the weight of each contribution.** Compute the normalizers and any fixed weights once from the original logical update. Retain them even for a rollout split across several microbatches. Pass the same reduction to the dense and optimized paths.
3. **The scheduler chooses which complete segments to execute.** Omit a segment only if the objective guarantees its loss contribution and gradient are zero. Preserve the full context of every contributing segment, including observations and masked tokens. Never compact tokens inside a history, replace a skipped rollout or recompute a baseline over the survivors.

## Loss reductions to qualify

Let `N` be the number of original logical rollouts, counted once across segments. Let `S_i` be the sum of masked token policy losses for rollout `i`, including its clipping and detached importance weights. Let `T_i` count the original eligible targets across **all** its segments, including unmasked targets with zero advantage. Let `T = sum(T_i)`.

The initial implementation keeps Slime's outer division by `N`. The reducer can supply a coefficient for each segment's masked loss sum before that division. The original rollout ID determines which coefficient to use. All coefficients below are computed before scheduling.

| Reduction | Intended update loss | Coefficient before Slime divides by N |
| --- | --- | --- |
| Mean of rollout token means | `sum(S_i / max(T_i, 1)) / N` | `1 / max(T_i, 1)` |
| Fixed divisor per rollout, including Dr. GRPO | `sum(S_i) / (N * D)` | `1 / D` for a positive caller-supplied constant. Use `D = 1` for the mean of rollout sums. |
| Mean over all eligible tokens | `sum(S_i) / T` | `N / T` when `T > 0` |
| External weighted mean of rollout means | `sum(w_i * S_i / max(T_i, 1)) / W` | `N * w_i / (W * max(T_i, 1))` for fixed nonnegative weights with original sum `W > 0` |

The weighted case is the example for external callers. Equal prompt weighting with unequal group sizes is one use. A reducer may instead define a denominator per segment or per prompt from the complete membership. A microbatch-local mean generally changes when rows are repacked. Keep it dense unless the caller provides an equivalent update-wide decomposition.

**Test fixture.** Three rollouts have target counts `[2, 3, 5]` and loss sums `[4, 0, 5]`. The middle rollout has exactly zero advantage. Split the last rollout into two segments with two and three targets, with all three targets in the second segment at zero advantage. Only four targets need scoring, yet the global denominator is still ten and the last rollout's denominator is still five.

| Reduction | Expected dense and optimized result |
| --- | ---: |
| Mean of rollout token means | 1.0 |
| Fixed divisor of 8 | 0.375 |
| Global token mean | 0.9 |
| Weighted rollout means with weights 2, 1, 1 | 1.25 |

Recomputing the global token mean over only the four scored targets gives `9 / 4 = 2.25` instead of `9 / 10 = 0.9`. Also test a 64-rollout update with 12 active rollouts. For a fixed divisor, dividing by 12 instead of 64 would amplify the pre-clipping gradient by about 5.33 times.

## Contract for integrations

The following contract applies to the development branch.

- **Objective eligibility.** An opt-in loss adapter identifies its supported objective and reducer together. It must guarantee that omitted terms are identically zero for every learner output and cannot change any retained term. For a pure additive policy gradient, use the final per-token advantage and loss mask. A scalar shortcut requires proof that all owned token advantages match it. Use exact zeros. Reject nonfinite inputs before selection.
- **Frozen reduction.** Give the adapter the complete update's stable segment indices, rollout and prompt membership, masks, lengths and final advantage metadata. It returns immutable normalization data, the rule for zero denominators and additive weights associated with original indices. The scheduler may select indices but cannot alter weights. No environment-specific names, reward rules, fixed batch sizes or magic denominators belong in DIYRL.
- **Dense fallback.** Keep existing validation errors for unsupported configurations. For otherwise valid training, use the dense path and record the reason if the loss or reducer lacks a verified contract. Require both KL coefficients to be zero and KL loss disabled. Exclude entropy gradients, auxiliary losses, critics, distillation, MTP, cross-example terms that depend on learner outputs, and stochastic or stateful paths whose effects change with repacking. A detached per-token multiplier is eligible only if it leaves zero terms zero and preserves retained terms and denominators. Test the actual clipping and importance sampling path.
- **Extension boundary.** Keep the existing custom policy reducer interface for compatible reducers. Slime currently gives that callback only microbatch lengths, masks and a mode flag. Supply any missing update context through a DIYRL adapter scoped to the current training step, cleared on success or failure. Never infer support from a callback name. A custom reducer that already divides by a fixed budget must not receive the same factor twice.

DIYRL separates the reduction into two operations. The scheduler only selects segment indices.

| Operation | Responsibility |
| --- | --- |
| [`prepare_update(rollout_ids, target_counts, ...)`](../../diyrl/long_context/reductions.py) | Freeze one coefficient per original segment. The online declaration runs first and can decline the optimization. |
| `reduce_pack(coefficients, original_indices, local_losses, local_masks)` | Apply that plan to local token contributions. Return an additive scalar before Slime's outer scaling. Never derive the batch size from the current pack. |

For a caller with an existing fixed-divisor objective, keep its advantage computation, clipped policy loss and detached importance weights. Declare the divisor once, choose either the caller's reducer or the built-in fixed reducer, then delegate pack selection and distributed scheduling to DIYRL. Compare the same batch with skipping disabled and enabled before removing the caller's scheduling patch.

## Integration order

For DP=2, first build a [global schedule](../../diyrl/long_context/dp_schedule.py) from the final scalar advantages and the original masks. Split the full payload using this assignment and recheck every decision on the receiving learner. The CP-only steps below apply when both ranks process the same segments.

1. Use the pinned [Slime actor's postprocessing hook](https://github.com/THUDM/slime/blob/fb42ae456fac8166afb604f13b30d22bb3c75053/slime/backends/megatron_utils/actor.py#L493-L515) after advantage computation. Compose it with [DIYRL's existing hook](../../diyrl/long_context/online.py). Keep the original tensors, behavior scores, rollout identities, provenance and logical batch sizes.
2. Compute an eligibility bit per segment. When token advantages are sharded, combine rank-local contributions with a logical OR across CP ranks. Count full replicated masks once. Verify original IDs, segment order, normalizers, retained indices and final packs on both ranks before mutating the schedule. Coordinate validation errors so neither rank enters model collectives alone.
3. Reuse the [budget planner](../../diyrl/long_context/packing.py). Only its temporary schedule uses the number of retained logical rollouts. Map indices back to the original partition. Slime already holds references to the iterator and microbatch-count lists. Update them together in place or rebuild all consumers consistently. Preserve the existing schedule when all segments contribute.
4. Preserve the [outer loss scaling](https://github.com/THUDM/slime/blob/fb42ae456fac8166afb604f13b30d22bb3c75053/slime/backends/megatron_utils/loss.py#L1254-L1319). Slime multiplies by the actual microbatch count and Megatron cancels it. Keep the original step size and CP scaling. Never apply a survivor-count correction. The [static training step](../../diyrl/long_context/step.py) currently rejects native per-token loss mode. Implement the global token mean through the frozen scale above. Native Slime clamps each segment count to at least one, which differs from a true token mean for fully masked segments.
5. If every term vanishes, preserve a zero-gradient Adam update, including momentum, weight decay and scheduler progress. Test one minimal aligned block with zero loss on both ranks and no fabricated rollout. For `T = 0`, require the dense reducer's explicit empty-update rule. Preserve an error if the dense objective is undefined. Keep the prompt cursor, policy versions, checkpoint and evaluation cadence unchanged.

## Acceptance tests

- [x] Use an independent dense calculation for every reduction, then compare dense, repacked-only and skipped schedules. Include repeated and noncontiguous rollout IDs, unequal prompt groups, masked subsegments, mixed-sign and tiny nonzero advantages, one-sided CP targets and scored failures. Split a rollout across packs and change pack order. Verify every surviving token's weight.
- [x] Exercise undeclared and incompatible objectives, data-dependent reductions, invalid values and intentional rank disagreement. Require a documented dense fallback or a coordinated error as appropriate. No rank may silently select a different schedule.
- [x] Test a contributing update, an all-zero update, then another contributing update. Compare the full pre-clip gradient norm and its ratio as well as sampled gradient cosine and relative L2 error, clipping, parameters, both Adam moments, scheduler counters and the first update after checkpoint resume. Use repeated BF16 controls and test optimizer-resident and evicted cases.
- [x] Check actual forward counts, gradient accumulation and optimizer progress on two Sparks with fixed Qwen3.5-4B inputs. Use [correctness comparisons](../../docs/v0.3.0-results.md#learner-correctness) rather than a speed requirement.
- [ ] Keep collection metrics over all rollouts. Report active and collected rollouts, segments, targets, processed positions, zero-advantage and fully masked counts with overlap. Give each diagnostic its own numerator, denominator and scored coverage. Omit unavailable learner diagnostics on padding-only updates.
- [x] Publish synthetic examples, compatibility limits and a migration guide. A downstream caller should be able to keep its own advantage and loss functions, replace only its scheduling patch, and compare one dense and one optimized update before switching.
