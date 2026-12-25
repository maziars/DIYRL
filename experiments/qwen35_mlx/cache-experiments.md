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

### Paired Spark replay at wider concurrency

We ran a separate serving replay on both Sparks, reversing the order within each pair of configurations. Each pass used eight distinct held-out ALFWorld prompts × eight trajectories, 192 requests and 16,192 generated tokens. Slots refilled per trajectory. Each server used automatic cache sizing, 512-token prefill blocks and one request per prefill batch. The diagnostic widened both the serving limit and the single padded CUDA graph to the listed width. The training checks in this experiment used 16 slots. The [Spark controller](spark-disk-phases.md) now supports 16 or 32. The 48-slot configuration was diagnostic only.

These are means per Spark, one pass per machine per cell. The last column averages the two machines' median request latencies in the primed pass. The other columns measure aggregate generated tokens per second.

| Slots and Triton splits | Empty start | Primed | Median turn, primed |
| --- | ---: | ---: | ---: |
| 16, dynamic | 174.9 | 185.8 | 5.92 s |
| 16, fixed at 8 | 175.4 | 186.2 | 5.90 s |
| 32, fixed at 8 | 222.4 | 235.7 | 9.00 s |
| 48, fixed at 8 | 228.7 | 243.0 | 11.20 s |

Both machines reached each configured concurrency. The input-token hit rate was 80.10% starting empty and 83.34% primed at every width. No request was retracted or retried. At 16, the difference between split policies was under 0.4% in either condition. Moving to 32 with fixed splits gained about 27% throughput. The additional gain at 48 was about 3%, with higher latency. These are serving results on a fixed-length replay. These measurements exclude learner memory, optimizer swaps and the stragglers in a full training batch.

The [pinned Triton backend](https://github.com/sgl-project/sglang/blob/v0.5.9/python/sglang/srt/layers/attention/triton_backend.py#L182-L232) can divide a request's history into a different number of partial reductions depending on the other requests. Floating-point rounding depends on how those partial results are merged. The [upstream deterministic backend](https://github.com/sgl-project/sglang/pull/10694) also addresses this problem using a per-length rule. Here we only set the static-split environment variable.

With dynamic splits, both Sparks reproduced the discrepancy for lengths 127–129, with a maximum selected-token gap of 0.01751 nats and a maximum queried gap of 0.06261. Greedy IDs stayed the same. With fixed splits, each width matched exactly when offered alone versus with peers at all seven lengths (127, 128, 129, 255, 1,025, 2,049 and 7,402). The three longer prompts also matched on verified warm hits. The two Sparks agreed at each width.

Changing the graph width itself changed the second greedy ID at lengths 128 and 2,049 for both wider graphs relative to 16, even when the target ran alone. Across the 22 matching generated positions before any divergence, the maximum selected-token gap was 0.0982 nats for 32 and 0.1108 for 48. Keep the graph width fixed when comparing cache behavior. A fixed graph can still admit and finish requests individually.

## Intermediate state on the Studio

The native MLX diagnostic (MLX 0.32.5, mlx-lm 0.32.2) copied the live FP32 Gated DeltaNet accumulator inside the Metal kernel at one chosen position per forward. It paired this with the preceding three BF16 convolution inputs and the BF16 attention keys and values through the same position. Model weights stayed BF16. The 24 recurrent layers need 48 MiB of FP32 state and 1.125 MiB of convolution history per retained boundary. The eight attention layers use 32 KiB per token, shared with the existing attention cache. Retaining every possible boundary would add substantial memory pressure.

Capturing alone left the original final logits and cache unchanged. Restoring a snapshot and executing the suffix was more sensitive. The first measured differences included the outputs of a Gated DeltaNet gate projection and the MLP down projection with matching inputs. Keeping a high-precision snapshot alone could not prevent the remaining forward pass from changing.

We tested the seven interior multiples of 512 in each of two consecutive 4,096-token blocks of one recorded history. A case counts as exact when all vocabulary logits match at the end of the block and after one more identical token, relative to an uninterrupted forward in the same configuration.

| Projection scheduling in native MLX | Exact restores |
| --- | ---: |
| Unmodified | 2/14 |
| Both small Gated DeltaNet gates and MLP down projection in 256-row tiles | 10/14 |
| Also tile full-attention K and V at 256 rows | 14/14 |
| All five projection types at 512 rows | 14/14 |

The last variant also matched on all 14 alternate suffixes and all 14 independently prefilled prefixes. At the finer 256-token grid, 256-row tiling of all five projections matched 28 of 30 cases, so the 512-grid result does not establish arbitrary-boundary equivalence.

### SGLang check with longer forwards

We also tried a simpler server implementation. It kept the existing last eligible prefill snapshot per producer, split at that position and otherwise advanced to the next absolute multiple of 4,096. It used the five 512-row projection tiles above. This test used the existing auxiliary state pool without the Metal capture hook. The model embedding and the SGLang attention KV pool both reported BF16.

All 42 verified restores matched cold inference on four greedy IDs and their selected and queried logprobs. We checked seven interior prefix lengths per target, with targets of 4,097, 8,193 and 12,225 tokens offered alone and with 15 peers. The six cold controls also matched the original 512-step server. A separate producer crossing 1,024 during decode exposed only the 512-token prefill hit. Prefilling the same history exposed a 1,024-token hit. Both consumers matched cold.

The initial four-group Studio replay measured 347.0 / 383.6 generated tokens per second empty / primed for the existing setup and 346.2 / 383.6 for the prototype. Those figures describe the whole replay. They tell us little about long prefill performance.

### Isolating prefill from decode

We then traced the actual input length at each model call in SGLang. With a 512-token cache grid, the 12,225-token cold prompt took 23 forwards of 512 and a tail of 449 on the existing profile. The prototype took 4,096 + 4,096 + 3,584 + 449. It still ended a forward at the last eligible snapshot. This grid is the spacing between eligible input positions, independent of the total memory reserved for cache.

The table gives median wall time in seconds for an empty-cache request generating **one token** with logprobs. Within each grid we rotated the order of the three schedules on one warmed-up server and flushed the cache between requests. Each 12,225-token cell had five trials. The other cells had three. The 32,769-token timing input repeated a recorded history. It was not a separate agent trajectory.

| Maximum forward / grid | Computation inside a forward | 4,097 | 12,225 | 32,769 |
| --- | --- | ---: | ---: | ---: |
| 512 / 512 | Existing profile | 0.401 | 1.224 | 3.840 |
| 4,096 / 512 | Unrestricted, inconsistent | 0.364 | 1.103 | 3.394 |
| 4,096 / 512 | Five projections tiled at 512 | 0.408 | 1.232 | 3.766 |
| 256 / 256 | Existing profile at 256 | 0.513 | 1.581 | 5.212 |
| 4,096 / 256 | Five projections tiled at 256, inconsistent | 0.463 | 1.407 | 4.197 |
| 4,096 / 256 | Also tile attention at 256 | 0.469 | 1.475 | 4.852 |

The unrestricted 4,096 / 512 schedule cut latency 9–12% but changed the first greedy token on the 4,097-token input relative to 512 / 512. On the 12,225-token prompt, the 121 ms saving disappeared when the five projections were executed in 512-row tiles. Timing only the complete non-final forwards through MLX evaluation gave 10,240 input tokens/s for the original, 11,454 unrestricted and 10,171 with tiles. The last partial forward, token selection and HTTP round trip are included only in the wall-time table.

### Checking the replay in both orders

We switched between the original 512 / 512 and guarded 4,096 / 512 schedules in the same server, flushing between passes. Both runs used 16 slots, 32 trajectories and 96 requests per pass. We fixed initial prompts, observation suffixes, input and output lengths and checked the aggregate cache work. The sampled actions varied even when repeating the same configuration with the same requested seeds. Use the separate greedy tests for numerical comparisons.

| Generated tokens/s | Existing 512 / 512 | Guarded 4,096 / 512 |
| --- | ---: | ---: |
| Empty start, existing first | 346.0 | 346.5 |
| Empty start, prototype first | 347.0 | 346.3 |
| Primed | 383.8 | 383.5 |

On each empty start, only nine requests used a forward above 512 in the prototype, and only one forward reached 4,096. Total forward calls fell from 193 to 156. Once primed, neither schedule ran a forward above 512 and both used 146 calls. The 512-token grid had already removed most of the prefill work that could benefit from a larger forward.

### Can the Studio reuse multiples of 256?

With 256-row projection tiles alone, four of 12 verified restores changed scores and one changed greedy IDs. The maximum matching selected-token gap was 0.5311 nats. On a 256-token suffix, the first difference measured in the first full-attention layer was at the input to its output projection. Further tiling the query or output projection did not resolve it.

The successful diagnostic split full attention into groups of 256 consecutive query positions. Each group attended to the keys and values through its own end position, with a causal mask. This kept the attention shapes consistent when removing a cached prefix. All 33 verified warm restores matched cold on four greedy IDs and their selected and queried scores, including 20 hits between the 512-token boundaries. We tested 4,097 and 12,225 input tokens, alone or offered with 15 peers. The separate producer crossing a checkpoint during decode matched cold as well.

Each grid was checked against its own cold path. On the 4,097-token cold prompt, the guarded 256 and 512 configurations produced different first greedy tokens, IDs 248046 and 498 respectively. On the 12,225-token prompt, both produced the same four IDs with different scores. Keep the serving configuration fixed when comparing cache hits against misses.

On a 12,225-token consumer after a 12,080-token producer, the finer grid reused 12,032 instead of 11,776 tokens. The median time to return one token fell from 82.6 to 65.6 ms over three trials each. The benefit depended on how often the extra 256 tokens could be reused.

| Guarded 4,096-token forwards | Empty start, 512 grid | Empty start, 256 grid | Primed, 512 grid | Primed, 256 grid |
| --- | ---: | ---: | ---: | ---: |
| Uncached input tokens | 72,427 | 67,819 | 48,363 | 42,219 |
| Input token hit rate | 81.76% | 82.92% | 87.82% | 89.37% |
| Forward calls | 156 | 173 | 146 | 164 |
| Generated tokens/s | 345.8 | 336.6 | 382.1 | 379.6 |

Each cell is one four-group replay with the same 8,096 generated tokens by count. The finer grid saved 12.7% of uncached input work in the primed pass by token count, but increased the number of forward calls and required more attention tiles. A small single-pass difference in generated throughput is insufficient evidence of a sustained slowdown. Keep 512 / 512 as the default for this workload. The prototypes do not test retaining every intermediate state, pressure-driven eviction or hot reload.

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

## Studio concurrency and private cache lifetime

A 256 GiB M5 Ultra served BF16 Qwen3.5-4B through the patched SGLang 0.5.23 MLX worker. Each replay used eight recorded ALFWorld prompts, eight trajectories per prompt, two to four turns each, recorded observation suffixes and 192 live calls. Each pass generated 16,192 tokens across 631,543 input positions. Slots refilled independently. The first pass started empty. The second primed each prompt group outside the timer. These are serving measurements without training or live environment time.

| Worker slots | Empty start, tokens/s | Primed, tokens/s | Primed hit rate | Primed median call |
| --- | ---: | ---: | ---: | ---: |
| 16 | 329 | 341 | 70.8% | 3.14 s |
| 32 | 401 | 482 | 83.3% | 4.32 s |

The automatic worker planned 1,091,072 shared positions at 16 slots and 1,062,400 at 32 from the available memory at each launch. The pinned runner also reserves four auxiliary slots per request slot. Changing slot count therefore changes recurrent cache capacity. A repeat in reverse order reached 342 and 479 generated tokens/s primed. An earlier fixed-pool control at 196,608 positions and 36,864 context reached 350 and 413 tokens/s from empty, then 377 and 485 primed. Timing variation and hit rates prevent attributing a speedup to automatic memory sizing.

To hold cache work fixed, 64 greedy requests each reused exactly 2,048 of 2,049 input tokens and generated 96 tokens. The 16-slot worker reached 651 generated tokens/s and the 32-slot worker reached 949. All returned IDs and selected scores agreed across these requests. Single and concurrent probes agreed at 11 prompt lengths from 127 to 12,225. All five reusable cases hit their intended prefix and matched cold scores. On both widths, refreshing the same weights with a new policy version preserved the scheduler PID and cleared a previously verified 2,048-token hit. These tests did not fill the 262,144-position context or measure hours of sustained memory pressure.

### Regression for one-token requests

The original cleanup hook ran during MLX overlap scheduling. Canonical Qwen3.5 serving disables overlap. In the synchronous loop, a request can finish in prefill and leave its private buffers allocated until a later decode. The original plugin also returned a successful cleanup status whenever overlap was disabled. With no intervening decode, one warm-up and 12 single-token requests left 13 private entries. After adding a hook following synchronous result processing, the same sequence left zero. MLX active memory at the end dropped from 16.13 to 14.05 GiB in the 196,608-position comparison. Retained radix prefixes are intentional.

Run the following against an idle, disposable native MLX server with the 512-token profile. It flushes that server's cache, checks the private request count after every one-token reply and requires 12 real 512-token hits.

```bash
python3 experiments/qwen35_mlx/mlx_completion_probe.py --url http://127.0.0.1:30000
```

## TODO when the Mac Studio is idle

The [MLX serving profile](../../diyrl/generation/qwen35_serving.py) caps concurrency at 32 because we have verified fixed decode widths of 16 and 32. We have yet to measure the Studio's throughput ceiling.

### Verify lease recovery on the live worker

- [ ] On an isolated 32-slot worker, repeat the [CPU lease checks](../../docs/training-reference.md#studio-lease-recovery) across two in-place policy refreshes. Exercise both session close and per-turn release while reading long histories. Drop one DELETE before delivery and lose one acknowledgement after delivery. Verify one native generation per request, no held slots at drain, unchanged process IDs and the new policy on the next turn. Record retry counts, maximum loop delay and drain time. Keep both cache settings and concurrency fixed for this check.

### First fix recurrent snapshot allocation at 32 concurrent requests

Keep concurrency and decode width at 32 until the checks below pass. A request can restore an earlier prefix and still fail to save its next snapshot. The reported Mamba usage excludes evictable states, so it can look low even when no slot is free.

- [ ] On an idle Studio, reproduce `MLX auxiliary-state track slot allocation failed` on a disposable worker with 128 recurrent slots. Replay multi-turn histories up to 66,000 tokens long enough to fill the pool. Record free, evictable and protected slots at allocation time, snapshot attempts, retries, skips and restores.
- [ ] Add a version-checked DIYRL hook for the pinned MLX runner. Reclaim the snapshot shortfall through SGLang's radix cache and retry once. Preserve locked states. If nothing can be reclaimed, continue generation without publishing an unmatched KV prefix or a decode-produced snapshot.
- [ ] Force both reclaimable and fully protected pools. Verify that reclaiming an unlocked state lets the next turn reuse the new 512-token-aligned prefix. Check that pinned branches survive and that cold and warm greedy IDs and selected-token logprobs agree on identical histories. Repeat after cancellation and policy refresh.
- [ ] Compare 128 and 256 recurrent slots with the fix off and on using the same replay. Account for the pool size in the [MLX memory planner](../../diyrl/generation/mlx_capacity.py). Report skipped snapshots per attempt, reused and recomputed tokens, trajectories/hour and peak RAM. Record the verified 32-request baseline before testing wider batches.

### Then test higher concurrency

- [ ] With the verified snapshot fix enabled, compare **32 versus 64**. Test 48, 96 and 128 as memory permits. Enable wider batches only in an experimental MLX profile. Verify the live decode width and slot count at startup and after reload. Keep the released limits unchanged during testing.
- [ ] Hold the BF16 Qwen3.5-4B checkpoint, tokenizer, patched SGLang version, 512-token prefill and reuse intervals, prefix caching and `--max-total-tokens auto` fixed. Repeat the eight-prompt × eight-trajectory replay above with empty and primed caches in both run orders. For saturation tests, queue several waves of independent prompt groups so even 128 slots can refill per trajectory.
- [ ] Replay mixed-length histories up to 66,000 tokens with short generated actions and recorded observations. Test prompt plus maximum output at 65,535, 65,536, 65,537 and 66,000 positions. Verify that private KV reservations rise from 2 to 4 GiB above 65,536. Record actual active requests, padded rows, queue time and cache hits.
- [ ] Compare greedy IDs and selected-token logprobs against width 32 at identical histories under light, partial and full load. Use [prefix_matrix.py](prefix_matrix.py) and [prefix_gate.py](prefix_gate.py) to verify real prefix hits and cold versus warm agreement. Report p99 and maximum absolute score gaps.
- [ ] Run the [one-token cleanup check](#regression-for-one-token-requests) on the idle worker at each width. Then test cancellations under sustained load and drain before an in-place policy refresh. Verify private buffers drain, the scheduler PID stays fixed, the new version serves and old prefixes miss.
- [ ] Publish generated tokens/s, completed trajectories/hour, p50 and p95 latency, GPU utilization, peak and steady RAM, swap, retries and timeouts. Recommend a wider profile only if it passes correctness checks, retains memory headroom and repeatedly completes more trajectories per hour.
