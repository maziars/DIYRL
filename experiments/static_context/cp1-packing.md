# Training with packed sequences at CP=1

Can larger local packs shorten an optimizer update on one Spark (DP=1) or two Sparks (DP=2) without changing the examples, loss or optimizer state? Keep the parallelism layout fixed throughout each run.

## What already works

The [online learner](../../diyrl/train.py) enables Slime's dynamic batching on both layouts. The [4B profiles](../../diyrl/profiles.py) set a 24,576-token budget per GPU. [Slime's scheduler](https://github.com/THUDM/slime/blob/fb42ae456fac8166afb604f13b30d22bb3c75053/slime/utils/dp_schedule.py) packs complete segments within an update by first fit, splits packs if needed to give both ranks equal microbatch counts and uses `--balance-data` to distribute the estimated work. Each rank can process a different number of trajectories.

[Slime's Megatron adapter](https://github.com/THUDM/slime/blob/fb42ae456fac8166afb604f13b30d22bb3c75053/slime/backends/megatron_utils/data.py) concatenates each pack, pads its tail to a multiple of 128 at TP=1 and supplies cumulative sequence boundaries through [PackedSeqParams](https://github.com/NVIDIA/Megatron-LM/blob/1dcf0dafa884ad52ffb243625717a3471643e087/megatron/core/packed_seq_params.py). A physical batch dimension of one can contain many independent trajectories. The [Qwen3.5 plugin](https://github.com/THUDM/slime/blob/fb42ae456fac8166afb604f13b30d22bb3c75053/slime_plugins/models/qwen3_5.py) passes the boundaries to both short convolution and Gated DeltaNet.

The [prepared SFT and RL trainer](../../diyrl/long_context/trainer.py) sets CP to the world size. Its two-rank path is CP=2, DP=1. Supporting prepared DP=2 requires explicit data partitioning, loss scaling and coordinated optimizer residency. The online CP=1 path already has DP scheduling.

## What the archived lengths show

We replayed the saved segment lengths through pinned Slime at CP=1, TP=PP=1, with dynamic batching and rank balancing. Each update had 128 distinct rollouts and one segment per rollout. The table counts **microbatches per rank summed across updates**. Only the first Qwen3 DP=2 entry was also checked against actual training logs. These are schedule counts, with no new GPU timing measurements.

| ALFWorld inputs | Layout | 24,576 | 32,768 | 49,152 | 65,536 |
|---|---|---:|---:|---:|---:|
| Qwen3-4B, six updates | DP=1 | 201 | 149 | 100 | 75 |
| Qwen3-4B, six updates | DP=2 | 102 | 75 | 51 | 39 |
| Qwen3.5-4B, five updates | DP=1 | 245 | 181 | 120 | 90 |
| Qwen3.5-4B, five updates | DP=2 | 124 | 91 | 62 | 46 |

The six Qwen3 updates logged 22, 14, 12, 20, 17 and 17 actor microbatches per rank, exactly matching the replay. At 24,576, tail padding added less than 0.3% to real tokens on both DP=2 fixtures. Larger packs could reduce launch and per-microbatch overhead. They still process the same real tokens and can increase peak memory.

Keep first fit as the control. Slime's separate `--balance-by-flops` option exceeded 24,576 tokens in 110 of 234 Qwen3.5 packs in the DP=2 replay. The largest needed 26,842 positions before padding. Its [upstream benchmark](https://github.com/THUDM/slime/pull/2017) used different hardware and scheduling code.

## TODO when the Sparks are idle

### First separate segment length from the packing budget

The online CP=1 launcher takes 24,576 from the 4B model profile on both DP=1 and DP=2. [Dressage](https://github.com/Accio-Lab/Dressage/blob/3e3142fe8ea07e4504c3b20a936a4c201a3de44c/dressage/rollout/artifacts/samples.py#L281-L326) clips each training segment to that length, including prompt, actions and observations. One logical rollout can produce several segments. The [ALFWorld compact filter](../../diyrl/environments/compact.py) then zeros the truncated segment's reward and loss mask. Separately, Slime uses the same value for the sum of segment lengths in one microbatch on one GPU. Generation has its own context and per-turn output limits.

- [ ] Expose the per-GPU pack budget independently of the training segment policy. Test 24,575, 24,576 and 24,577 tokens, plus a rollout with two 16,384-token segments. At a 24,576 pack budget, the two segments must occupy different packs in the same optimizer update. For an oversized singleton, use a qualified larger memory budget or fail explicitly before dispatch. Slime alone permits an over-budget singleton.
- [ ] Freeze complete updates before any budget-dependent clipping. Vary only the pack budget and verify identical tokens, IDs, rewards, advantages, behavior scores, masks and denominators. Include uneven lengths, masked targets, long observations and nonzero gradients.

### Verify filtering and conditional optimizer eviction

- [ ] Test the proposed `--max-training-sequence-length` independently of memory limits. Compare explicit rejection with opt-in ALFWorld masking for overlength segments. Verify the masked case contributes no token loss, retains its zero reward in the group baseline and preserves the logical update size. Keep generation limits unchanged.
- [ ] Check `never`, `auto` and `always` at and just above each per-GPU budget multiplied by CP, accounting for padding. Under `auto`, split packs of individually fitting rows before spilling. A larger evicted budget alone must cause no transfer. Test an allowed singleton above the resident limit, then reject one beyond evicted capacity before forward.
- [ ] On DP=2, test an update where only one rank needs eviction. Coordinate both ranks, reuse any generation spill and verify at most one eviction and reload per update. Check accumulated gradients across transfers and verify the restored optimizer after synchronization and before Adam. Qualify memory limits separately on one and two Sparks.

### Then benchmark the learner

- [ ] Start with Qwen3.5-4B on one Spark and on two Sparks independently. Use a fixed-update driver that accepts both layouts. The current two-Spark online CLI requires live generation. Compare one segment per microbatch, the shipped 24,576 budget and 32,768 on identical short inputs. Try 49,152 and 65,536 only with measured memory headroom. Warm Adam first. Keep the reference, KL, entropy, precision, recomputation and optimizer policy fixed within each comparison.
- [ ] For long browser histories, compare DP=2 with CP=2 on the same reference-free objective and active rows. Include 65,535, 65,536 and 66,000 positions. Use a budget that fits the longest padded row or report the layout as infeasible. Keep the full logical batch denominator even when some rows contribute zero. Test a rank with no active targets.
- [ ] For prepared DP=2, reuse the Slime schedule. Check global membership and equal microbatch counts while allowing different rank-local packs. Reduce supervised token counts globally for SFT and preserve the global rollout denominator for RL. Coordinate any optimizer transfers across ranks. The existing CP step expects identical rank-local inputs.
- [ ] Compare masks, per-token scores, loss, gradient cosine and relative L2, clipping, Adam deltas and the update after resume against repeated BF16 controls. Mutate one packed neighbor and check the other sequences. Verify the same rollout groups and zero dropped, duplicated or clipped positions.
- [ ] Alternate trial order and report cold and repeated warm timings. Measure the slower rank's update time, forward, backward, reference pass, synchronization, SSD transfers, optimizer step, useful tokens/s, padding, peak allocated and reserved memory, allocator retries and minimum available RAM. Check end-to-end ALFWorld timings separately. Keep the current default unless a larger budget wins repeatedly with numerical parity and safe memory headroom.
