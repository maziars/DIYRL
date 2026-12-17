# Qwen3.5-4B with two-way context parallelism

Use this opt-in learner when a single Qwen3.5-4B text trajectory is too large for one DGX Spark. Both Sparks work on the same optimizer update. Each holds the full BF16 model and FP32 gradient buffers. Megatron shards Adam and the FP32 master parameters across the two ranks. The Mac is optional for generation. The default recipes still use context parallel size 1.

The static path requires two GB10s, one process per device, CP=2, TP=PP=DP=1, distributed Adam, full layer recomputation and zero dropout. It uses a fixed context group for the entire job. There is no reference model, KL penalty, KL loss or entropy gradient. Online training uses recorded behavior logprobs. Entropy remains a diagnostic.

See the [measured results](long-context-results.md) and [reproducible controls](../experiments/static_context/README.md) before changing budgets.

## Prepare the hosts

Use the [trainer image and assets](../recipes/README.md#prepare-the-trainers) and [pinned submodules](upstream.md). Run the same checkout and image on both Sparks. Keep disposable optimizer files on local NVMe. Allow at least 24 GiB of free scratch **in addition to** model exports and native checkpoints on each rank. Use a fresh output root for every run. For resume, mount a complete native checkpoint tree at the same path on both nodes.

For the measured transport, connect the Sparks by QSFP. Pass the corresponding RDMA devices to the trainer containers, allow locked memory, and select the connected interface and HCAs on each host. Confirm the names with `ip link` and `ibv_devinfo`. Set `NCCL_IB_DISABLE=0` explicitly in the head container to enable the online recipe's RDMA override. Different host interface names require matching per-host configuration.

For prepared data, add these options before the image name in the [trainer container command](../recipes/README.md#prepare-the-trainers) on both hosts. Set `HOST_DATA` to the directory containing `updates.jsonl`.

```bash
--device=/dev/infiniband --ulimit memlock=-1:-1 --mount "type=bind,source=$HOST_DATA,target=/data,readonly"
```

Run the GPU verifier on each host. Prepare the pinned Qwen3.5-4B model and its matching Megatron conversion once, then share or copy the complete models directory to the second Spark. This command skips the ALFWorld fixtures.

```bash
python3 release/runtime/verify.py --checkout /opt/DIYRL --gpu
python3 -m diyrl.prepare_assets --model qwen3.5-4B --only megatron --assets /assets
```

## Prepared SFT and RL updates

One nonempty JSONL line describes **one entire optimizer update**. Rank 0 and rank 1 read identical inputs. The preparation layer validates both before any model forward. An update can have a different number of rows and microbatches from the previous one.

```jsonl
{"objective":"sft","rows":[{"input_ids":[11,22,33,44],"labels":[-100,-100,33,44]},{"input_ids":[14,23,42],"labels":[-100,23,42]}]}
{"objective":"rl","rows":[{"rollout_id":1,"input_ids":[11,22,33,44],"loss_mask":[1,0,1],"rollout_log_probs":[-2.0,0,-1.2],"advantages":1},{"rollout_id":2,"input_ids":[11,22,55],"loss_mask":[1,1],"rollout_log_probs":[-2.1,-1.4],"advantages":-1}]}
```

These small synthetic rows illustrate alignment. Supply your own tokenization, reward and group-centered advantages. Never substitute illustrative probabilities for the behavior scores from a real rollout.

* SFT labels are **unshifted** and have exactly the input length. Mask the first token and ignored targets with `-100`. The label at position t uses the output at t−1 of the same row. Supervised tokens receive equal weight over the whole optimizer update.
* RL arrays describe the response suffix, including zero-mask observation positions. At least one prompt token is required. Each score must correspond to the exact sampled ID. Advantages may be per response token or a scalar per row. Provide a rollout ID on every row or omit all IDs. Give segments of the same rollout the same ID for token-weighted rollout reduction. The default prepared RL loss averages over logical rollouts.
* To customize just the policy gradient, pass `--pg-reducer my_package.loss.make_reducer`. Install that package on **both** trainers. Slime calls the factory with total lengths, response lengths, global response masks and a per-token averaging flag. It returns a callable on local response losses. For a fixed denominator C, return the CP-local masked sum divided by C. Slime applies the outer 1/B factor, where B is the count of logical rollouts. A second division by CP size, number of segments or accumulation length gives the wrong gradient. The [hardware test](../experiments/static_context/verify_update.py) has an example. Set the same denominator on both ranks and keep it fixed across resume. The trainer checks the reducer import path. The caller controls any settings read inside that reducer.

### Launch on a pair of Sparks

The standalone command uses a PyTorch process group directly. There is no Ray or SGLang requirement for the prepared-data job. Use a free port, the same `MASTER_ADDR` and `MASTER_PORT` on both ranks, and the direct-link IP of the first Spark. Run this inside each trainer container. Set `RANK=0` on the first and `RANK=1` on the second. The example expects a read-only checkout at `/opt/DIYRL`, a read-only input at `/data/updates.jsonl`, and a local SSD mount at `/results`.

```bash
cd /opt/DIYRL
export PYTHONPATH=/opt/DIYRL:/opt/DIYRL/upstream/slime:/opt/DIYRL/upstream/dressage:${PYTHONPATH:-}
export LOCAL_RANK=0 WORLD_SIZE=2 MASTER_PORT=29510
export CUDA_DEVICE_MAX_CONNECTIONS=1 OMP_NUM_THREADS=4
: "${RANK:?set RANK on each host}" "${MASTER_ADDR:?set the rank-zero IP}"
: "${LINK_IFACE:?set the QSFP interface}" "${LINK_HCAS:?set the connected RDMA ports}"
export RANK MASTER_ADDR
export NCCL_SOCKET_IFNAME="=${LINK_IFACE}" GLOO_SOCKET_IFNAME="${LINK_IFACE}"
export NCCL_IB_DISABLE=0 NCCL_IB_HCA="=${LINK_HCAS}"
python3 -m diyrl.long_context.train \
  --hf-checkpoint /assets/models/Qwen3.5-4B \
  --megatron-checkpoint /assets/models/Qwen3.5-4B_torch_dist \
  --updates /data/updates.jsonl --save-interval 10 \
  --resident-tokens-per-gpu 65536 --evicted-tokens-per-gpu 131072 \
  --optimizer-eviction auto --output "${CHECKPOINT_ROOT:-/results}/diyrl"
```

A full checkpoint is saved at the selected interval and on the final update. To resume, add `--resume-from /shared/old-run/diyrl/train`, change the output directory, and keep the content and order of previously consumed records identical. The CLI checks a SHA-256 cursor alongside the native checkpoint. It ignores empty lines and normalizes line endings. It then skips exactly the restored number of updates. The Python API accepts one complete update at a time via `diyrl.long_context.trainer.initialize(...)`, `trainer.update(rows, objective, budgets)` and `trainer.save()`. API users own their data cursors and reducer configuration.

On systems using nas-artifacts, create a single ID with `rl-run -p diyrl -e long-context --print-run-id` on the first host. Run both ranks with that ID through `rl-run -p diyrl -e long-context -r "$ID" --prune-local -- nas-docker run --user 1000:1000 -e HOME=/tmp ...`. Set the output from the **container's** `CHECKPOINT_ROOT` and send logs to its `RUN_RANK_DIR`. Wait for both sync workers to confirm the native checkpoint before resuming from the NAS.

With `--prune-local`, each Spark retains the newest staged iteration and removes older local iterations once the NAS has a complete copy. Starting a new run ID leaves the previous run’s staging directory in place. Budget space separately for local serving policies and optimizer swap files.

## Online ALFWorld

The prepared-data command above skips game assets. Run `python3 -m diyrl.prepare_assets --assets /assets --only alfworld` once and make the resulting `/assets/alfworld` tree available at that path on both Sparks. [Start the two-node Ray cluster](training-reference.md#start-a-two-spark-ray-cluster) and use a two-Spark inventory with [the Qwen3.5 sidecars](../experiments/qwen35_mlx/spark-disk-phases.md). Start with a short smoke run in the Ray head container.

```bash
python3 -m recipes.alfworld /tmp/diyrl.toml --model qwen3.5-4B \
  --context-parallel-size 2 --optimizer-eviction auto \
  --smoke --last-iteration 2 --output "${CHECKPOINT_ROOT:-/results}/diyrl-online" --run
```

This changes the learner. The generation workers still have their own context and KV limits. The 8,192-position smoke profile and 36,864-position Spark-only serving profile cannot generate a 262,144-position turn. For a larger history, supply prepared examples or a generator with verified capacity. The controller can send eligible requests to a Mac while the Sparks train. A spill already made for generation stays out through gradient synchronization in auto or always mode. Terminal shutdown restores the optimizer. The default CP=1 paths retain their existing KL and phase behavior.

## Memory policy and correctness

Lengths include the entire history. Round each row up to 256 positions **before** scheduling, then divide the sum by two for positions per GPU. For instance, 97,499 + 29,002 + 29,511 tokens consume 156,416 padded positions, or 78,208 per rank. The resident limit of 65,536 splits this into two microbatches of one update, avoiding an unnecessary transfer.

| Policy | Behavior |
|---|---|
| `never` | Pack at the resident budget. Reject an oversized row before forward. A generation spill is restored before training. |
| `auto` | Pack at the resident budget. A singleton that exceeds it can spill once if it fits the evicted limit. |
| `always` | Use the evicted budget and start with the optimizer out even on short updates. Intended for comparison. |

The implementation rejects context overflow, invalid labels and incomplete schedules. It never clips a trajectory to the learner budget. An individual sequence must fit the model context and the chosen policy. The scheduler preserves rollout membership and can rearrange complete rows within the update. Every trajectory retains its own THD boundary and resets rotary positions, short convolution and recurrent state.

GDN projects locally, redistributes complete head groups with all-to-all, reconstructs each trajectory in time order, and returns outputs to token owners before gating and projection. For fewer than 512 local positions, only the two narrow gate projections receive extra zero rows to stabilize GB10 BF16 reductions. The extra rows are discarded before any exchange or state update. Full attention uses per-row causal Flash SDPA after Megatron RoPE. For a correctness control, `--gdn gather` uses full hidden states with a summed reduce-scatter adjoint. It needs more memory. Use short cases only.

The static learner uses the existing FLA gated RMSNorm kernels. Independent autotuning can choose different reduction orders on identical Sparks. During each static update, DIYRL checks the FLA source and selects one existing tile for each direction. It restores the previous choices even on failure. This assumes one active Megatron actor per process. Ordinary CP=1 training keeps its existing kernels and tuning.

The output projection selects supervised positions and computes logits in 128-token chunks. Each target is owned by the rank with the preceding hidden state. An empty local selection keeps its backward edge so that all ranks participate. Only Adam moments and FP32 masters move to SSD. A checksum failure aborts the update. Restart from the last native checkpoint. A spill file is disposable scratch and cannot be used to resume.
