# Qwen3.5-4B training measurements on two DGX Sparks

## Test conditions

Two GB10s with 128 GB of shared system memory each, one process per Spark, a direct QSFP link, RDMA and rank-local NVMe. The learner used BF16 weights, FP32 accumulated gradients, distributed Adam, one recomputed layer per checkpoint, TP=PP=DP=1 and CP=2. The PyTorch allocator ceiling was 94 GiB per process. The installed ARM64 image was the existing rc3 trainer. All Python code under test came from the mounted checkout and the [pinned submodules](upstream.md). See the [separate release checks](qualification.md#v020-trainer-and-resume-checks) for the tests repeated on the newly compiled trainer.

We first measured head sharding, packing, transfer and lifecycle behavior. A subsequent short-input investigation identified a rank-dependent FLA kernel choice. The [final kernel controls](#controlling-gated-normalization-and-flash-launches) below distinguish the retests from those original measurements.

The [hardware checks](../experiments/static_context/README.md) have three different scopes.

* The isolated attention and frozen model tests measure one backward pass on unchanged weights. They exclude Adam and generation.
* Prepared updates call the production trainer directly. They include the loss, gradient synchronization, clipping, optimizer and any required NVMe transfers. They exclude model initialization, generation and saving native checkpoints. The corpus has real pretokenized histories and masked labels. RL capacity checks reuse those histories and masks with synthetic behavior scores and advantages. They exercise the real chunked projection, policy loss and hybrid telemetry. No learning-quality conclusions follow from these scores.
* Online checks include generation, policy transfer, phase changes and publication. Short online checks cannot establish serving capacity at the full training window.

## Where the missing gradient went

Slime's original GDN gathers full hidden states, then returns a different slice of the output on each rank. The backward pass returns only the local input slice of the local derivative. An earlier token can affect a later token owned by the other rank. Its gradient must include **both** ranks' derivatives. The corrected gather uses a sum reduce-scatter. The head implementation transforms token shards to head shards and applies the inverse permutation in backward.

At 2,048 positions with upstream gradient only at position 512, the unsharded rank-zero input-gradient norm was 64.681. Stock Slime returned zero. Both corrected implementations recovered 64.681. At position 1,536 the analogous rank-one norm was 326.098. Stock returned zero again and both corrections recovered it. All forward outputs agreed. Both checks use zero-based positions.

At 29,511 tokens, 4,079 supervised targets and 29,696 padded positions, **every mode had mean NLL 0.635368**. The following comparisons use all reduced FP32 parameter-gradient shards against the first head-sharded pass. The same full-attention implementation was used throughout.

| GDN path | Gradient cosine | Relative L2 error | Warm forward + backward + sync |
|---|---:|---:|---:|
| Head sharding, repeat | 0.999929 | 1.192% | 14.44 s |
| Gather, corrected | 0.999928 | 1.199% | 18.23 s |
| Gather, original | 0.976904 | 23.367% | 18.10 s |

The first head pass took 45.87 s and the first original pass took 53.57 s. Their warm times differ by 20.2%. Compared with the corrected gather, head sharding cut warm time by 20.8%. These are individual whole-model timings. The layer timings below use the median of three warm forward and backward runs at 97,536 positions with recomputation. Memory is the incremental peak above the live model and buffers.

| GDN path | Layer time | Incremental allocation |
|---|---:|---:|
| Head sharding | 0.752 s | 9.17 GiB |
| Gather, corrected | 1.347 s | 18.14 GiB |
| Gather, original | 1.316 s | 18.14 GiB |

Head sharding saved 44.2% of corrected layer time and 49.4% of incremental memory. The attention control uses a per-row causal Flash SDPA kernel after rotary embeddings. It avoids relying on a TE context-parallel kernel for packed 256-wide GQA on GB10. CP=1 keeps the standard model specification.

## Frozen full-parameter updates

The following table uses the same initial policy, unshifted masked labels, 322,304 parameter-relative samples from the reduced FP32 gradient and corresponding FP32 masters and moments. The input-gradient probe records 32 channels at each first-layer input position. Errors are relative L2 against the first head-sharded run at that shape. Adam delta means the **change** in FP32 masters, a much smaller quantity than their absolute values. First-step Adam is sensitive to sign changes near zero.

| Test | Max score gap, nats | Gradient cosine | Gradient error | Input gradient error | Adam delta error |
|---|---:|---:|---:|---:|---:|
| 29,511 tokens, CP=2 repeat | 0 | 0.999934 | 1.148% | 1.780% | 8.53% |
| 29,511 tokens, unsharded with matched Flash SDPA | 0 | 0.999938 | 1.117% | 1.780% | 8.62% |
| 29,511 tokens, original CP=1 Transformer Engine | 0.31173 | 0.972057 | 23.846% | 51.924% | 37.56% |
| 29,511 + 29,002 tokens, packed repeat | 0 | 0.999957 | 0.933% | 1.671% | 7.96% |
| Same two trajectories, separate microbatches | 0.00000191 | 0.999955 | 0.951% | 1.712% | 8.03% |

The unsharded matched control swaps only the full-attention core in the probe. CP=1 still computes all GDN and full-attention heads without redistribution. All 4,079 active logprobs matched with this backend. Changing that kernel on CP=1 changed NLL from 0.634901 to 0.635368. The standard CP=1 recipes retain their original attention backend. Do not interpret scores from different kernels as a pure test of the gradient exchange.

The two real rows contained 6,068 targets. One pack and two microbatches produced the same 0.74022406 loss with one optimizer step. The synthetic isolation check replaced all IDs of an ignored neighbor. Every score of the other trajectory stayed identical. A separate test placed all SFT and RL targets on rank one. Both ranks completed backward, reduction and Adam. A two-process CPU test covers one-sided file corruption, and rejects the update on both ranks.

## Checkpoint and optimizer controls

The short probe took an SFT step and saved a native checkpoint, then ran RL without restarting. Both ranks subsequently restored iteration 1 from the merged checkpoint. Every sampled master and live BF16 weight matched at the start of the next update, as did every score and the 0.0004833313 RL objective. The sampled gradients varied across backward executions. Each row below compares the same restored checkpoint with the uninterrupted next step. Only the forced case moved 23.50 GiB per rank.

| Transfer policy after resume | Reduced gradient cosine | Gradient error | Input gradient error | Adam delta error |
|---|---:|---:|---:|---:|
| Automatic, resident | 0.999771 | 2.20% | 8.26% | 0.69% |
| Never evict | 0.991572 | 13.22% | 50.20% | 2.24% |
| Always evict | 0.994205 | 11.03% | 42.11% | 1.97% |

The largest backward difference occurred with all optimizer state resident. The identical starting samples and scores rule out a detectable pre-forward policy change on this fixture. They do not prove that the backward pass is reproducible. Independent first-step Adam updates on these short random IDs can amplify small differences enough to change subsequent gradients substantially. Compare RL layouts directly from the same weights.

To distinguish an optimizer error from variation in backward, the CPU probe replayed Adam from each run's own observed reduced gradients and matching previous state. Across 17 checks, including real masked histories, clipping, restore and forced eviction, maximum first- and second-moment relative errors were 2.42e−7 and 1.30e−5. Maximum FP32 parameter error was 5.96e−8 absolute. Maximum relative error in the update itself was 0.055%. The spill verifier hashes all transferred bytes. Gradient and parameter comparisons in this section are sampled.

The reference-free RL probe used the real Slime policy loss and a caller-supplied masked sum with an outer logical batch count of two. From identical initial weights, changing the per-rollout denominator from 262,144 to 131,072 changed the objective from 0.0004513265 to 0.0009026530. Relative to twice the original gradient, error was 1.35% and cosine 0.999961. The unmodified repeat varied by 2.32%. Corrected gather and head sharding gave identical scores, with gradient cosine 0.999583.

## Short synthetic inputs

Two rows of 247 and 515 seeded random IDs stress quarter boundaries and arbitrary next-token labels. With 256 and 768 padded positions, the packed learner receives 512 local positions. Splitting the pack yields 128 and 384. Before the short-projection fix, a layer trace found one to six changed BF16 elements per rank and row in the first GDN layer's narrow A and B projections. Their inputs agreed. All this happens before the convolution uses a trajectory boundary. The recurrent layers amplified the difference.

The GB10 adapter now extends only those two matrix inputs to at least 512 rows. It immediately removes the extra projection outputs. No extra tokens enter attention, convolution, recurrence, loss or communication. At 512 or more local positions the code does no extra work. On this fixture every traced layer output then agreed between packed and separate forwards. The last projection and backward can still depend on shape.

| Frozen comparison | Maximum score gap | Reduced gradient cosine | Relative L2 error |
|---|---:|---:|---:|
| SFT split, before | 0.041095 | 0.989261 | 14.62% |
| SFT split, after | 0.00000191 | 0.998588 | 6.11% |
| RL split, before | 0.041095 | 0.780491 | 67.20% |
| RL split, after | 0.00000191 | 0.999887 | 2.31% |

This fixture remains more sensitive to rounding than the real SFT rows. In particular the SFT difference exceeds the 0.71% same-shape repeat. The random-ID SFT comparison between stock CP=1 and CP=2 gave cosine 0.7475. Matching Flash raised it to 0.9990. For random-ID RL, before controlling normalization and head count, the unsharded Flash comparison had gradient cosine 0.9846 with 60.2% relative error. The signed clipped objective is particularly sensitive here. A forward trace on the same short synthetic pack found the first difference between the two single-rank attention backends at layer 4's full-attention core. An initial trace restricted to rank zero first detected a difference at layer 2’s GDN output projection. A full trace of both ranks, described below, localized an earlier difference. These results do not establish shape-independent BF16 execution, and tolerances measured on the real SFT rows should not be used to promise parity on arbitrary synthetic RL batches.

## Online ALFWorld lifecycle

The [v0.2.0 release checks](qualification.md#qwen35-4b-with-static-cp2) cover persistent Spark servers, real policy gradients, a shared checkpoint and Studio-assisted resume. The earlier short check below used process release and a smaller rollout budget.

The two-update sync check used two prompts × two samples, up to four environment actions, a 256-token response limit and 8,192-position Spark sidecars. Both learners imported the mounted upstream actor. The two CUDA SGLang processes served a versioned HF export with prefix caching, drained and exited before each training phase. The trainer deferred optimizer restore until after gradient synchronization. Both rounds verified the reload. The first round had only master weights to spill (7.83 GiB per rank). The second had 23.50 GiB with the Adam moments initialized.

| Round | Serving publish | Rollouts | Release | Train including restore | Export after update |
|---|---:|---:|---:|---:|---:|
| 1 | 101.53 s | 27.57 s | 4.88 s | 77.43 s | 8.73 s |
| 2 | 102.03 s | 20.41 s | 4.47 s | 44.05 s | 6.26 s |

The run recorded both rollout batches, exported policies 0 through 2 and saved the native training checkpoint at iteration 2. All short episodes had zero reward and both group-centered gradients were zero. This demonstrates the lifecycle including publication and telemetry. Use the nonzero prepared objectives to verify training math. No Studio or sustained learning experiment was included.

## Performance and memory

**Suggested starting budgets for both objectives** are 65,536 resident and 131,072 evicted positions per GPU with automatic eviction. These numbers include per-trajectory alignment. Keep 78,208 as an opt-in resident limit for dedicated trainers. The 156,416-position pack fit with initialized Adam, but both ranks had to retry an allocation and one host reached 10.3 GiB available. Different allocator histories and concurrent services can consume that margin.

Times below are seconds. Forward includes loss computation. Backward includes activation recomputation. Sync is the final gradient reduction. Out / in shows NVMe eviction and verified restore. Step includes clipping, Adam and final metrics. Total also includes input checks, allocator cleanup, instrumentation and rank waits. Each time and memory peak uses the larger rank value. Free shows the lower Linux MemAvailable in GiB sampled every 0.5 s. Rates count globally padded positions once per update divided by the longer rank duration. Each row is one measured update. Maxima of individual phases need not add to the total.

### Resident Adam

| Padded positions and objective | Forward | Backward | Sync | Out / in | Step | Total | Peak allocated / reserved GiB | Free GiB | Positions/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 29,696 SFT | 3.25 | 10.77 | 0.59 | — | 0.74 | 15.35 | 53.5 / 57.5 | 45.7 | 1,934 |
| 29,696 RL | 3.25 | 10.75 | 0.59 | — | 0.66 | 15.21 | 53.5 / 57.5 | 45.8 | 1,952 |
| 61,440 SFT | 6.94 | 25.04 | 0.59 | — | 0.74 | 33.37 | 59.0 / 65.7 | 38.3 | 1,841 |
| 61,440 RL | 7.92 | 25.20 | 0.59 | — | 0.66 | 34.32 | 59.0 / 65.7 | 38.4 | 1,790 |
| 125,440 SFT | 14.92 | 55.02 | 0.59 | — | 0.74 | 71.30 | 69.9 / 89.0 | 15.0 | 1,759 |
| 125,440 RL | 14.89 | 55.28 | 0.59 | — | 0.66 | 71.45 | 69.9 / 89.0 | 15.0 | 1,756 |
| 156,416 SFT | 18.77 | 73.86 | 0.59 | — | 0.74 | 93.85 | 75.3 / 89.8 | 13.3 | 1,667 |
| 156,416 RL | 19.15 | 74.06 | 0.60 | — | 0.66 | 94.26 | 75.3 / 89.8 | 13.3 | 1,660 |
| 156,416 RL, dense | 20.95 | 75.86 | 0.60 | — | 0.77 | 98.31 | 75.3 / 87.8 | 15.9 | 1,591 |
| 156,416 SFT, split | 23.80 | 82.42 | 0.59 | — | 0.74 | 107.46 | 70.2 / 89.8 | 13.1 | 1,456 |
| 156,416 RL, split | 19.25 | 73.15 | 0.59 | — | 0.66 | 93.47 | 70.2 / 89.8 | 13.3 | 1,673 |

Rows of 29,511 and 61,231 real tokens had 4,079 and 1,434 active targets. The 74,430 + 50,803 pack had 4,114. The 97,499 + 29,002 + 29,511 pack had 9,245. The dense RL variant used 39,004 synthetic targets. The split cases ran the same three rows as two resident microbatches in a single update at the default limit. The first split SFT pass took 107.46 s, including first use of that pack geometry. With the same split, RL took 93.47 s versus 94.26 s unsplit. Peak allocation fell by 5.1 GiB and neither split triggered a transfer. Reserved memory includes cached blocks from the preceding larger pack.

The first 29,511-token SFT update took 64.44 s including Adam initialization. First-use SFT times for the other three shapes were 68.78, 106.96 and 132.90 s before their warm repeats. The 29,511-token first RL took 16.09 s. The larger RL timings follow SFT on the same geometry. Shape-specific setup, including kernel compilation, can dominate short runs. These are first uses in a loaded process with a persistent kernel cache. Container startup and model loading are excluded.

### NVMe eviction

| Padded positions and objective | Forward | Backward | Sync | Out / in | Step | Total | Peak allocated / reserved GiB | Free GiB | Positions/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 239,872 SFT, first use | 63.35 | 236.48 | 0.59 | 21.31 / 33.73 | 0.74 | 356.83 | 66.1 / 84.0 | 19.4 | 672 |
| 239,872 RL | 46.57 | 210.69 | 0.60 | 21.46 / 34.59 | 0.66 | 315.11 | 66.1 / 84.0 | 19.8 | 761 |
| 29,696 then 262,144 SFT | 72.47 | 285.11 | 0.59 | 21.13 / 33.21 | 0.74 | 413.93 | 69.9 / 92.4 | 11.2 | 705 |
| 262,144 then 29,696 RL | 55.56 | 264.18 | 0.59 | 20.96 / 34.01 | 0.66 | 376.56 | 69.9 / 92.1 | 10.8 | 775 |
| 262,144 SFT, warm | 52.16 | 253.10 | 0.59 | 20.39 / 34.72 | 0.74 | 362.46 | 69.9 / 92.1 | 10.8 | 723 |
| 262,144 RL, warm | 52.32 | 252.52 | 0.60 | 20.77 / 33.83 | 0.66 | 361.42 | 69.9 / 92.1 | 10.8 | 725 |
| 262,144 RL, dense, first use | 74.57 | 296.20 | 0.59 | 20.85 / 35.62 | 0.74 | 428.94 | 69.9 / 92.4 | 11.0 | 611 |

The longest real row had 239,744 tokens and 7,843 targets. Its aligned length was 239,872. To exercise the full native window we extended the same row by 22,400 masked positions. Dense RL supervised every fourth response position among the real tokens, for 59,936 targets. No test trained on 262,144 real or fully supervised tokens.

Each update in this table started with initialized Adam, released unused allocator blocks before timing and evicted **once**. Each rank wrote and verified 23.50 GiB. In the short-first case the optimizer was resident for 14,848 local positions and out for 131,072. In the reverse order it stayed out for both microbatches. The first full-window SFT forward and backward together took about 343.5 s for the long microbatch alone. The warm singleton took 305.3 s. The warm SSD round trip took 55.1 s for SFT and 54.6 s for RL. The 239,872-position run and the mixed-order tests had no allocator retries. The host swap-out counters advanced by 48 and 173 pages across the two mixed-order cases and stayed flat during both warm singleton updates.

The mixed and regular full-window probes checked sampled accumulated FP32 gradients before and after transfer, and compared sampled BF16 weight hashes across ranks after Adam. The denser RL run used the production learner and verified the active-token telemetry count. Its objective is synthetic. These checks establish training capacity under the stated conditions. Serving has separate context and memory limits.

## Frozen RL on real masked histories

The same 29,511 and 29,002-token histories used for SFT supplied 6,068 RL targets. The preceding frozen SFT forward provided reference scores for those exact token IDs. We supplied +1 and −1 advantages and a rollout denominator of 262,144. All tests started from the original BF16 checkpoint and used the real chunked projection, Slime policy loss, CP metrics and Adam. This controls for the choice of policy and tests alignment and scaling. The scores are teacher-forced, so this does not measure a rollout engine's probability calibration.

| Comparison with one CP=2 pack | Max score gap, nats | Gradient cosine | Gradient error | Input gradient error | Adam delta error |
|---|---:|---:|---:|---:|---:|
| CP=2 repeat 1 | 0 | 0.999896 | 1.443% | 1.792% | 7.61% |
| CP=2 repeat 2 | 0 | 0.999902 | 1.403% | 1.760% | 7.65% |
| CP=2, separate microbatches | 0.00000191 | 0.999902 | 1.402% | 1.724% | 7.66% |
| CP=1, matched Flash SDPA | 0 | 0.999891 | 1.482% | 1.759% | 7.57% |

Loss equaled the independent masked objective of −0.00398635864 in every row. Three CP=2 executions gave gradient norms 0.121096, 0.121023 and 0.121157. The split execution gave 0.121084 and CP=1 gave 0.120964. Halving the per-rollout denominator to 131,072 gave loss −0.00797271729 and norm 0.242046. Compared with twice the original gradient, cosine was 0.999905 and relative error was 1.385%. The unsharded comparison is close to the repeat spread on these histories. The short random-ID stress case above shows why that result is workload-specific.

## Standalone CLI and data cursor

Two separate invocations of `python3 -m diyrl.long_context.train` exercised the [JSONL entry point](long-context.md#prepared-sft-and-rl-updates). We deliberately used a 14,848-position local budget with eviction disabled to force the 29,511 and 29,002-token rows into separate microbatches. The first invocation took an SFT step with loss 0.74022406 and gradient norm 15.20414. It saved both optimizer shards and the input cursor.

The second invocation loaded the merged NAS checkpoint at iteration 1. It verified the consumed input prefix, skipped that SFT record and trained exactly once on the appended RL record. This test used synthetic scores of −1.5, opposite unit advantages and an external reducer with denominator 262,144 loaded through `--pg-reducer`. Both ranks reported loss 0.00368558 and gradient norm 0.064505. Both checkpoint copies completed and the shared tracker advanced to iteration 2. This checks the CLI and the external package boundary. The frozen-score experiment above isolates numerical equivalence.

## Controlling gated normalization and Flash launches

The two GPUs independently autotuned FLA's gated RMSNorm. On the 247 + 515 fixture one Spark chose 16 rows per forward tile and the other chose 32, both with 16 warps. With a full gather on each GPU, the weights, Q/K/V projections, gates and GDN recurrent outputs compared exactly. The first gated normalization differed at 22 of 4,194,304 BF16 elements, with maximum difference 0.00024414. Splitting the one-GPU projection matrix multiplications into equal halves left that discrepancy unchanged.

The static learner now selects an existing 16-row tile with 16 warps in forward and four in backward, the configuration both Sparks had used on larger shapes. It limits this override to the learner step and checks the FLA source first. On the same short fixture, all 288 recorded intermediate tensors per rank then agreed between the corrected gather and distributed heads. Both still recovered the missing cross-boundary signal. With the seed used by the committed probe, heads recovered the reference norms 64.681 and 153.934 at positions 512 and 1,536. Stock returned zero on the affected peer. The second signal uses a different random draw from the earlier isolated test.

The first remaining CP=1 difference appeared at the first full-attention core, in layer 4. A single 16-query-head Flash call versus two eight-head calls can give different results even with identical Q/K/V. With the gate tile fixed and all 16 heads in a single call, the short control's maximum score difference was 0.08035 nats. The unsharded eight-head control retains every sequence, projection, parameter and gradient on one GPU. It changes only the launch grouping for Flash and matches the gated norm settings. Standard single-Spark training remains unchanged.

| Short RL compared with final CP=2 | Max score gap, nats | Gradient cosine | Gradient error | Input gradient error | Adam delta error |
|---|---:|---:|---:|---:|---:|
| Same launches, repeat | 0 | 0.999964 | 1.153% | 1.321% | 5.67% |
| Unsharded, two eight-head calls | 0.00000095 | 0.999949 | 1.644% | 2.006% | 6.56% |
| Corrected gather | 0 | 0.999796 | 4.495% | 5.004% | 7.89% |
| Separate microbatches | 0.00000095 | 0.999745 | 5.410% | 4.985% | 9.38% |

The repeat and split controls used identical launch choices in a disposable process. The final implementation scoped the choices to each update. Repeating the 58,513-token real-history RL case with the final implementation gave the same objective and every score as the original CP=2 test. Sampled gradient cosine was 0.999874 with 1.587% error. The fix removes one source of rank-dependent rounding. BF16 gradients and updates still vary across repetitions and layouts.

### Capacity retest with fixed gated normalization

Each row is a new full-parameter update with the scoped kernel guard. The phase definitions are the same as in [performance and memory](#performance-and-memory).

| Padded positions and objective | Forward | Backward | Sync | Out / in | Step | Total | Peak allocated / reserved GiB | Free GiB | Positions/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 29,696 SFT, first use | 5.37 | 42.07 | 0.62 | — | 1.42 | 49.51 | 47.3 / 48.3 | 56.2 | 600 |
| 29,696 SFT, warm | 3.23 | 10.73 | 0.59 | — | 0.74 | 15.29 | 53.5 / 57.5 | 46.9 | 1,942 |
| 29,696 RL, first RL | 4.08 | 10.78 | 0.59 | — | 0.66 | 16.06 | 53.5 / 57.5 | 46.8 | 1,849 |
| 262,144 SFT, first use | 67.84 | 287.53 | 0.60 | 21.45 / 33.84 | 0.75 | 412.85 | 69.9 / 92.5 | 11.0 | 635 |
| 262,144 RL, warm | 52.37 | 253.32 | 0.67 | 20.61 / 35.19 | 0.66 | 363.43 | 69.9 / 92.2 | 10.7 | 721 |

The warm full-window RL update took 0.6% longer than the original warm RL check. The warm short SFT update took 0.4% less time. Neither change establishes a speed difference from a single pair. No allocations retried during the retest. Both full-window runs used 239,744 real tokens, 22,400 masked positions and 7,843 active targets. The gradient norms were 8.8110 for SFT and 0.06950 for RL. The upper resident, dense RL and online checks above predate the final gated normalization guard.

### Initialized optimizer on real histories

The final learner loaded the same native SFT checkpoint twice and took the next RL step over both real rows in one pack. It used the frozen pre-SFT token scores, opposite unit advantages and the fixed 262,144 denominator. The model had already taken one SFT step. Its mean absolute difference from those frozen scores was 0.03485 nats. This comparison holds the starting policy, masks and previous optimizer state fixed.

Auto left Adam resident at 29,440 positions per GPU. Always wrote 23.50 GiB per rank, ran forward and backward without Adam, then restored and verified the shards. The slower eviction took 21.27 s and the slower reload took 33.90 s. Both executions agreed on every sampled starting master and BF16 weight, all 6,068 token scores and loss −0.0039706407. Norms were 0.228197 and 0.227822.

| Forced versus resident | Cosine | Relative L2 |
|---|---:|---:|
| Reduced parameter gradient | 0.999918 | 1.294% |
| First-layer input gradient | 0.999860 | 1.679% |
| Change in FP32 masters | 0.999950 | 1.004% |
| Adam first moment after update | 0.999993 | 0.380% |
| Adam second moment after update | 0.999998 | 0.185% |

The relative gradient difference is comparable to the frozen BF16 repeats on these histories. Parameter and state comparisons use the same sampled coordinates as the earlier checks. The reload checksum independently covers the entire spilled shard.
