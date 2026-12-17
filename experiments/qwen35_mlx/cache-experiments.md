# Qwen3.5-4B cache and phase checks

These tests used the same unquantized BF16 checkpoint and tokenizer on a DGX Spark with the guarded CUDA SGLang 0.5.9 image and a Mac Studio with the patched MLX SGLang 0.5.23 runtime. They compare each server with itself. They do not establish agreement across devices or with the learner.

## How often to checkpoint a prefix

The [native matrix](prefix_matrix.py) compares cold requests with real warm hits. In addition to matching generated IDs, we compare the scores of four fixed token IDs, plus each selected token when its ID matches. Comparisons stop at the first divergent continuation. Each block size B was tested on histories of 2B − 1, 2B, 2B + 1, 2,049 and 12,225 positions. The longer histories also used temperature 1 with no truncation. The target ran alone or alongside 15 distinct requests. These are offered widths. A request can finish before another request decodes.

For all four intervals, the cold and warm scores matched exactly on both backends at the same width. The Spark had 14 verified hits per interval. The Studio had 12. At exactly 2B it kept only the final snapshot, which the repeat could not reuse because it had to process the last input position. Those two misses per interval are excluded. A separate turn crossing a boundary during decode reused the previous prefill checkpoint and replayed the action. It agreed with cold prefill as well.

### Timed replay

Each entry is aggregate **generated tokens per second**, starting empty / primed. Four recorded ALFWorld histories supplied eight trajectories each. Sixteen slots refilled individually. Each trajectory had two to four turns with recorded observation suffixes and fixed output lengths. Each pass generated 8,096 tokens across 96 calls. Priming was outside the timed interval. These single passes measure serving on this replay, with no learner, environment execution or policy transfer.

| Forward and reuse interval | Spark | Studio |
| ---: | ---: | ---: |
| 64 | 103.9 / 128.0 | 282.0 / 363.7 |
| 128 | 135.0 / 155.8 | 282.0 / 348.5 |
| 256 | 154.9 / 171.8 | 329.0 / 376.1 |
| 512 | 164.1 / 178.0 | 347.3 / 383.0 |

On the primed Spark replay, 64 processed 29,995 uncached input tokens and 512 processed 48,363. Larger forwards more than offset the extra work here. On a single repeated 12,225-token prompt, 64 reused 12,224 tokens and answered in 79 ms, versus 11,776 tokens and 147 ms at 512. The corresponding cold calls took 11.88 s and 2.72 s. A workload with many near-identical long prompts can favor a different tradeoff.

## What happens when the intervals differ

A diagnostic server allowed a one-token producer to publish a partial final prefill block. With 512-token full forwards and a 64-token publication grid, each backend reproduced the cold result at all 12 aligned hits. At 24 off-boundary hits per backend, every comparison changed at least one score and six changed the greedy continuation. The maximum absolute gap on a matching selected token was 0.881 nats on CUDA and 0.326 on MLX. The corresponding maxima across the wider set of queried scores were 6.676 and 5.375 nats.

To isolate cache restore from prefill splitting, the next diagnostic used 4,096-token full forwards. For each target it compared three paths.

1. Flush the cache and prefill the whole request.
2. Flush, prime exactly the intended prefix, check the native hit count and score the target with that prefix restored.
3. Flush again and repeat the whole request, forcing the same intermediate cut as the producer. Require zero cached tokens.

The control changes the forward boundaries while removing any state transfer between requests. For example, an 8,193-token cold request uses 4,096 + 4,096 + 1. For a producer ending at 4,608, MLX used 4,096 + 512 + 3,584 + 1 across the two requests. CUDA used 4,096 + 512 + 3,585. A change in scores between these paths does not by itself identify a particular kernel or dtype conversion.

The targets contained 8,193, 12,225 and 12,289 positions, offered alone and, for the first two lengths, with 15 peers. A producer stopped at 4,096 or 8,192, plus one of 0, 256, 512, 1,024, 2,048, 3,584 or 4,096 positions where the requested grid and target length allowed. Every measured warm hit reached its requested length. The following rows cover hits **inside** a 4,096-token block. CUDA changed only the publication guard. It accepted a 256-token grid, so its 512-aligned subset is included in the first row. MLX ran each grid separately because it also cuts the final forward at the last eligible snapshot.

| Backend and eligible hits | Score changes | Greedy changes | Max selected gap | Max queried gap | Warm vs forced split |
| --- | ---: | ---: | ---: | ---: | ---: |
| Spark, multiples of 256 | 25/25 | 2/25 | 0.1904 | 3.2106 | 0 |
| Spark, multiples of 512 | 20/20 | 2/20 | 0.1904 | 3.2106 | 0 |
| Studio, 256 grid | 25/25 | 0/25 | 0.2956 | 7.0078 | 0 |
| Studio, 512 grid | 18/20 | 0/20 | 0.2956 | 2.8669 | 0 |

Both CUDA greedy changes occurred on the 12,225-token target with a 10,240-token hit, once alone and once with peers. All gaps are absolute logprob differences in nats. Every aligned restore matched exactly, eight per configuration. Both exact interior cases on the Studio used a 12,225-token prompt and a hit at 11,776. The cold path on the 512 grid already split at 11,776 to capture its last snapshot. With the 256 grid it split at 12,032 instead.

The matched empty-cache control reproduced all warm scores and greedy IDs, including the changed ones. This isolates an effect of the forward cuts in these tests. The guard should reuse a state only when its construction and the remaining forward schedule agree with cold prefill. A finer publication interval alone cannot guarantee that property. Keep the training profile at 512 for both intervals.

## Batch sensitivity is a separate test

To avoid testing each block size only around its own boundaries, a second pass reused identical cold inputs at 127–129, 255–257, 511–513, 1,023–1,025 and 2,049 positions. It compared the target alone with the same target offered with 15 short peers. MLX agreed exactly in all 52 comparisons. CUDA had a small score change at the fourth generated position for lengths 127–129 at **every** block size. All greedy IDs matched. The other 40 CUDA comparisons were exact. The maximum queried or selected gap here was 0.0853 nats rounded up. This is a decode sensitivity with no cache hit. A cache parity pass alone does not prove batch invariance.

The pinned Triton decode implementation can choose how to split the KV reduction using lengths from the whole batch. Setting `SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS=true` on a disposable server removed the discrepancies on all 13 lengths at both 64 and 512. This affects decode only and does not address incompatible prefill checkpoints. The 512 replay with static splits produced 115.4 / 178.8 generated tokens per second empty / primed. The empty trial overlapped checkpoint copying on the host. Treat its timing as confounded. The training runs kept the existing decode configuration.

## Keeping the Spark engines resident

The [opt-in Spark lifecycle](spark-disk-phases.md#keep-the-spark-engines-alive-between-updates) was checked separately from the interval experiments. After loading a different trained policy in place, the first 2,049-token request had zero cached tokens. Repeating it reused 2,048. The reloaded model and a fresh instance of the same checkpoint agreed on four greedy IDs and 20 selected and queried scores.

Two isolated loads of the same 16-shard export took 45.9 and 45.5 seconds with memory mapping. Disabling memory mapping gave 9.6 and 7.4 seconds for weight loading, plus 3.4 and 3.2 seconds to rebuild the pools and graph. Launching a fresh instance from that export with the same loader took 24.0 seconds. These are local server times, excluding policy transfer.

### Full training loop

Both two-update ALFWorld checks used two GB10 learners with static CP=2, head-sharded linear attention, four prompts × eight samples per update, up to 16 actions, 512 response tokens per turn, 36,864 context, 16 slots per generator, automatic Spark cache sizing and a 512-token prefill interval. Each test started from the same BF16 model and saved after the second update. The environment ran on the Sparks. The asynchronous check added a Studio generator. These short, sampled runs verify transitions. They do not measure a steady-state training speedup.

| Seconds | Spark-only sync | With Studio, async |
| --- | ---: | ---: |
| Initial Spark activation, slower worker | 34.5 | 29.4 |
| In-place activation, slower worker | 12.1 | 13.1 |
| Initial cohort staging and activation | 44.4 | 41.6 |
| Next cohort staging and activation | 22.4 | 24.5 |
| Cache release, steps 1 / 2 | 0.58 / 0.55 | 0.68 / 0.59 |
| Total publication, initial / next | 55.3 / 47.4 | 52.8 / 49.1 |

Activation is part of the cohort time. Total publication also includes manifest preparation and optimizer eviction. In particular, the second eviction moved the initialized Adam state and took about 21 seconds on both runs. The initial eviction took about seven seconds.

Both sync workers generated 16 trajectories per update, including all 402 second-batch turns on the refreshed policy. In async the Studio and two Sparks served 11, 11 and 10 trajectories respectively in batch one. The Studio served all 398 turns of the 32 second-batch trajectories under the previous policy. Its native log shows 395 generation calls finishing strictly inside the first training interval, with a one-second margin at each end. The batch became ready just after the learner decided to wake the Sparks. Both refreshed Spark workers passed their data-plane probes but had no second-batch traffic left to serve. This is a case where in-place loads reduce activation time, yet waking the Sparks at all can waste time.

Both runs completed the optimizer updates, saved at iteration two and shut down their Spark engines. The merged checkpoint in each run had four distributed shards with sizes matching the two host receipts, the prompt cursor at sample 64 and a final policy index covering 426 tensors. These runs did not test resume. In both runs a rollout worker reported a W&B connection reset in its exit callback. Both W&B runs nevertheless reached the finished state and showed the second training step, gradient norm and reward. A longer run would be needed to characterize steady-state overhead, recurring allocator pressure or the memory margin for full-window training.
