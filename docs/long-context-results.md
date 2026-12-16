# Qwen3.5-4B training measurements on two DGX Sparks

## Test conditions

Two GB10s with 128 GB of shared system memory each, one process per Spark, a direct QSFP link, RDMA and rank-local NVMe. The learner used BF16 weights, FP32 accumulated gradients, distributed Adam, one recomputed layer per checkpoint, TP=PP=DP=1 and CP=2. The PyTorch allocator ceiling was 94 GiB per process. The installed ARM64 image was the existing rc3 trainer. All Python code under test came from the mounted checkout and the [pinned submodules](upstream.md). No new CUDA build was used.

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
