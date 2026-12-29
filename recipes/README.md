# ALFWorld on your hardware

Choose the inventory that matches your hardware. All four starters use BF16 Qwen3-4B-Instruct-2507, and every Spark both generates rollouts and trains. The inventories describe hardware. The model and training settings come from the same recipe.

| Your hardware | Inventory to copy | Generation | Schedule |
|---|---|---|---|
| One Spark | [one-spark.toml](one-spark.toml) | The Spark | Synchronous |
| Two Sparks | [two-sparks.toml](two-sparks.toml) | Both Sparks | Synchronous |
| One Spark and a Mac | [one-spark-mac.toml](one-spark-mac.toml) | The Spark and the Mac | Bounded asynchronous |
| Two Sparks and a Mac | [two-sparks-mac.toml](two-sparks-mac.toml) | Both Sparks and the Mac | Bounded asynchronous |

In every starter, TextWorld environments run on the Spark hosting the rollout process. Without a Mac, the Sparks finish generating a batch, free generation memory, train on the batch and return to generation with updated weights. With a Mac generation endpoint, the Mac can start the next batch during training. If collection is still in progress when the Sparks finish training, they rejoin the Mac. If the batch is ready, the Sparks proceed directly to the next training step. Submit the recipe once on the Ray head. It prints the exact `diyrl.train` command by default. Add `--run` to execute it. [Measured hardware runs](../docs/qualification.md)

For Qwen3.5-4B on two Sparks, `--context-parallel-size 2` distributes each trajectory over both GPUs. The [long-context guide](../docs/long-context.md) describes the reference-free objective, optimizer eviction and separate generation limits.

## Prepare the trainers

Run the following block in Bash on each Spark host from its DIYRL checkout. Give every learner the same local trainer image. The example creates asset and result directories under your home directory. Set `HOST_ASSETS` or `HOST_RESULTS` to another absolute path before running the block to use a different SSD or a shared results directory. UID 1000 needs write access to both directories. [Build the trainer](../README.md#first-run) · [Verify the GPU runtime](../release/runtime/README.md#verify-the-installed-image)

On the Ray head, set `HOST_ENVIRONMENT_TOKEN` to the host token-file path if you use a Mac environment worker. Set `HOST_GENERATION_TOKEN` if a Mac or Qwen3.5-4B Spark sidecar generates. Each file must be readable by UID 1000. The conditional mounts below match the paths in the supplied inventories. For Spark-only Qwen3 training or the one-Spark 0.8B smoke, leave both variables unset.

```bash
git submodule update --init upstream/dressage upstream/slime
TRAINER_IMAGE=${TRAINER_IMAGE:-diyrl-trainer:gb10-source}
HOST_ASSETS=${HOST_ASSETS:-"$HOME/diyrl-data/assets"}
HOST_RESULTS=${HOST_RESULTS:-"$HOME/diyrl-data/results"}
mkdir -p "$HOST_ASSETS" "$HOST_RESULTS"
worker_mounts=()
if [[ -n ${HOST_ENVIRONMENT_TOKEN:-} ]]; then
  worker_mounts+=(--mount "type=bind,source=$HOST_ENVIRONMENT_TOKEN,target=/run/secrets/diyrl-environment,readonly")
fi
if [[ -n ${HOST_GENERATION_TOKEN:-} ]]; then
  worker_mounts+=(--mount "type=bind,source=$HOST_GENERATION_TOKEN,target=/run/secrets/diyrl-generation,readonly")
fi
docker run --rm -it --gpus all --network host --ipc host --hostname "$(hostname -s)" --user 1000:1000 -e HOME=/tmp \
  -e USER="$(id -un)" -e LOGNAME="$(id -un)" \
  -e PYTHONPATH=/opt/DIYRL:/opt/DIYRL/upstream/dressage:/opt/DIYRL/upstream/slime:/opt/diyrl-megatron \
  "${worker_mounts[@]}" \
  --mount "type=bind,source=$PWD,target=/opt/DIYRL,readonly" \
  --mount "type=bind,source=$HOST_ASSETS,target=/assets" \
  --mount "type=bind,source=$HOST_RESULTS,target=/results" \
  --workdir /opt/DIYRL "$TRAINER_IMAGE" bash
```

Inside the trainer container, verify the runtime with your actual user and GPU. Prepare the assets on one Spark, then share or copy the completed tree to `/assets` on every learner. The preparer writes the HF model, matching Megatron conversion, fixture tree and `train.jsonl`. Game paths in prepared prompts are relative to `/assets/alfworld/alfworld_data`, including when the Mac stores its identical fixture tree elsewhere. [Asset preparation](../diyrl/prepare_assets.py)

```bash
python3 release/runtime/verify.py --checkout /opt/DIYRL --gpu
MODEL=qwen3-4B-Instruct-2507
python3 -m diyrl.prepare_assets --model "$MODEL" --assets /assets
```

Inside the head container, copy your chosen inventory to `/tmp/diyrl.toml` (for example, `cp recipes/one-spark.toml /tmp/diyrl.toml`). Edit `head_ip` and the worker addresses for your network. In a Mac inventory, set `generation_worker` and mount the matching `generation_token_file`. Start the Mac generation worker before launching the trainer. On two Sparks, use the Spark with the lower IPv4 address as head and mount the checkout and assets at the same container paths. [Mac generation worker](#configure-the-workers-your-layout-uses) · [Two-Spark setup](../docs/training-reference.md#start-a-two-spark-ray-cluster)

These containers share the host network. Ray uses ports 24331 and 24332 on the head for the cluster and dashboard. Its dashboard agent uses a separate port on each learner for job submission. The examples reserve 24333 for that agent. If another service already uses 24333 on a Spark, choose an unused agent port on that Spark.

```bash
# Inside the head container. Replace the example with head_ip from your inventory.
SPARK_HEAD_IP=192.0.2.10
ray start --head --node-ip-address="$SPARK_HEAD_IP" --port=24331 \
  --dashboard-host=127.0.0.1 --dashboard-port=24332 --dashboard-agent-listen-port=24333 \
  --num-gpus=1 --disable-usage-stats
export RAY_ADDRESS="$SPARK_HEAD_IP:24331"
```

Only for a two-Spark run, join the cluster from the second Spark's trainer container. Replace both example addresses.

```bash
SPARK_HEAD_IP=192.0.2.10
SECOND_SPARK_IP=192.0.2.11
ray start --address="$SPARK_HEAD_IP:24331" --node-ip-address="$SECOND_SPARK_IP" \
  --dashboard-agent-listen-port=24333 --num-gpus=1
```

`--output` must name a fresh directory visible at the same path to the trainers. If your cluster uses `rl-run` and `nas-docker`, start each trainer container under `rl-run -r "$RUN_ID" -p "$PROJECT" -e "$EXPERIMENT" --prune-local -- nas-docker run --user 1000:1000 -e HOME=/tmp …`, with the same run ID on both ranks. Omit `--output` inside that container to use `$CHECKPOINT_ROOT/diyrl`. `--prune-local` keeps the newest local checkpoint and removes older iterations after the NAS confirms them. Keep policy worker caches on local storage.

For one Spark, a local SSD is sufficient for training and resume. For two Sparks, a shared directory mounted as `/results` on both ranks gives you a complete checkpoint in one place. The share can live on a Spark or a NAS. Two separate SSDs mounted at the same container path produce two halves of the native checkpoint. To resume that layout, use a complete copy containing the files from both ranks, the tracker, and the prompt cursor. The launcher verifies the shard list on each Spark.

## Run a first update

### Short 4B topology check

Run this in the head container with the Qwen3-4B assets prepared above. All four starters use the same two-update command. The preview shows the Spark count, generation slots, any Mac endpoint, and the selected rollout mode.

```bash
INVENTORY=/tmp/diyrl.toml
RESULTS=/results
python3 -m recipes.alfworld "$INVENTORY" --smoke --last-iteration 2 --output "$RESULTS/qwen3-smoke"
python3 -m recipes.alfworld "$INVENTORY" --smoke --last-iteration 2 --output "$RESULTS/qwen3-smoke" --run
```

Each short update collects two prompts × two samples, with up to four environment actions and 256 response tokens per turn in an 8,192-token context. An entropy coefficient of 0.01 lets the optimizer change weights even when group rewards tie. Synchronous update 2 uses the refreshed weights for every sampled token. In bounded async, the Mac can finish the entire lookahead batch on the preceding policy, one update behind. Both schedules save the native optimizer at update 2. The [resume example](#inspect-and-resume) continues this checkpoint through update 3.

For a full run, omit `--smoke` and choose an absolute update target. The 4B profiles use 16 prompts × 8 samples (128 trajectories per update), up to 30 actions and 4,096 response tokens per turn. They save the optimizer every ten updates and at the terminal update. Add `--wandb-project YOUR_PROJECT` to enable online logging when the trainer has W&B credentials. [Model profiles](../diyrl/profiles.py)

If you used a Mac for the smoke, let that job finish, stop its worker in the Mac terminal and launch the full-context worker for your model. Then run the trainer in the head container. [Short and full Mac worker commands](../docs/training-reference.md#run-generation-on-a-mac-studio)

```bash
python3 -m recipes.alfworld "$INVENTORY" --last-iteration 100 --output "$RESULTS/qwen3-full" --run
```

For Qwen3.5-4B disk-sidecar setups, add `--hybrid-router smg` to try [shared prefix-aware routing](../docs/shared-router.md). Omit it for the existing selector. Both support one or two learner Sparks and an optional Mac. Use `--release-after-turn` with the local selector to match the shared router's lease lifetime.

For asynchronous Qwen3.5 training with Spark disk sidecars and a Mac, add `--generation-admission joint` to let the first turn see the entire planned pool. With SMG, `--smg-mac-addresses` adjusts routing independently. [Launch examples, memory limits and rollback](../docs/joint-admission.md)

For Qwen3.5-4B, prepare its assets, start the Spark sidecar on each learner, and use `--model qwen3.5-4B` with the same inventory and short or full command. A generating Mac also needs the hybrid model's worker settings below. To reproduce the matched short comparison, use `two-sparks.toml` and add `--spark-generation-slots 2`. For the Studio arm, use `two-sparks-mac.toml`, keep the two slots per Spark, give the Studio two slots, and add `--rollout-mode sync`. Both arms use the default Spark-local environments. [Qualification results](../docs/qualification.md#two-sparks-with-or-without-a-studio-generator)

For a smaller one-update check on one Spark, set `ONE_SPARK_INVENTORY` to your edited `one-spark.toml`. Its Qwen3.5-0.8B qualification profile uses one prompt with two samples, up to four actions, and 224 response tokens per turn.

```bash
python3 -m diyrl.prepare_assets --model qwen3.5-0.8B --assets /assets
python3 -m recipes.alfworld "$ONE_SPARK_INVENTORY" --model qwen3.5-0.8B --output "$RESULTS/first-08b" --run
```

## Configure the workers your layout uses

**Mac generation.** Set `generation_worker` and `generation_token_file`. On the Mac, start `diyrl.generation.worker` with a local `--checkpoint-cache`. The short 4B worker example uses two slots and an 8,192-token context. For the long-context Qwen3 4B recipe, use the pinned MLX runtime and `--enable-prefix-cache --slots 16 --context-length 262144 --max-total-tokens 393216`. For long-context Qwen3.5-4B on a 256 GiB Studio, use the patched MLX runtime with `--enable-prefix-cache --qwen35-prefill-block 512 --slots 32 --context-length 262144 --max-total-tokens auto`. Try 16 slots for smaller hosts or fewer trajectories. [How automatic sizing limits active turns](../experiments/qwen35_mlx/serving.md#automatic-studio-cache-sizing) The trainer and participating workers use the same generation token file contents. The inventory holds file paths only. [Worker install and short-run command](../docs/training-reference.md#run-generation-on-a-mac-studio) · [Qwen3.5 serving options](../experiments/qwen35_mlx/serving.md#install-and-launch)

**Spark generation for Qwen3 4B.** The trainer launches the CUDA engines through Slime. Select `--spark-generation-slots` to set the number of simultaneous trajectories per Spark. Four is the recipe default. Each CUDA engine reports the input and total context it can actually serve with the available unified memory. The router uses those limits when admitting a turn. In the Spark-only configuration the trainer creates its own temporary control credential.

**Spark generation for Qwen3.5-4B.** Build the guarded ARM64 CUDA serving image and start one `diyrl.generation.spark_worker` sidecar per participating Spark before submitting the run. Use a local cache, `--worker-id` equal to that trainer's hostname, the same generation token on all participating workers, and reachable origins in `[spark_disk_workers]`. For full batches, use `--slots 32 --prefill-block 512 --context-limit 36864 --max-total-tokens auto --keep-sglang-alive` on each sidecar and `--spark-generation-slots 32` on the trainer. Both Sparks must use the same graph width. The short recipe can use 16-wide sidecars with the default four routing slots. Release the process between updates if training needs the extra RAM. See [Spark engine lifecycle](../experiments/qwen35_mlx/spark-disk-phases.md#keep-the-spark-engines-alive-between-updates). [Guarded image build](../experiments/qwen35_mlx/serving-runtime/README.md#cuda-059-text-serving-image) · [Sidecar start command](../experiments/qwen35_mlx/spark-disk-phases.md)

For Qwen3.5-4B when all generators are Sparks, the recipe passes `--context-length 36864`. At that configured limit the measured per-request bounds were 36,857 input tokens and 36,862 tokens including requested output. The router checks the live receipt from each worker. When only Sparks generate, the router can shorten the requested output to fit the eligible Spark with the most space. An input beyond the reported input limit needs a generator with a larger window. With a Mac generator the 4B default is 262,144 as configured in the Mac setup. The learner's 24,576-token per-GPU budget is unchanged by this placement choice. [Native capacity and worker setup](../experiments/qwen35_mlx/spark-disk-phases.md)

### Advanced placement overrides

- To put TextWorld on a Mac, start `diyrl.environments.worker` there with the same game fixtures and add `--environments mac` to the recipe. Its `--slots` controls how many environment processes can run concurrently. Edit the two environment fields in a Mac inventory, or add them above the `[spark_disk_workers]` table in a Spark-only inventory. Mount the environment token file as UID 1000-readable and use a separate token for generation. The two endpoints can be on the same Mac or different Macs. [Environment worker setup](../docs/training-reference.md#run-alfworld-environments-on-a-mac)

  ```toml
  environment_worker = "http://192.0.2.20:8900"
  environment_token_file = "/run/secrets/diyrl-environment"
  ```

- For an environment-only Mac, use the inventory for your Spark count, configure the environment worker above and pass `--environments mac --generation spark --rollout-mode sync`. The Sparks still generate and train.
- To reserve the Sparks for training, use a Mac inventory and pass `--generation mac`. The Mac then serves all generation.
- To collect a whole batch on the Sparks and Mac before each training step, use a Mac inventory and pass `--rollout-mode sync`.

## Inspect and resume

Read `run.json` for the actual topology and training arguments. For a managed run, `generation-training.jsonl` records rollout, weight publication and optimizer phase timings. `rollouts/` contains the TITO samples. `train/latest_checkpointed_iteration.txt` records the saved native iteration and `policies/` holds exports for serving.

Resume into a **new** output directory. Set `PREVIOUS_TRAIN` to the complete native `train/` directory visible at the same path on every learner, including `latest_checkpointed_iteration.txt`, every optimizer shard, and `diyrl-cursors/` for the 4B recipes. For the local example above this is `$RESULTS/qwen3-smoke/train`. With shared staging, use the verified durable copy. The saved cursor travels with the optimizer when you change which machines generate. Keep the same prompt file and batch settings. `--last-iteration` is an absolute optimizer iteration. This example continues the short Qwen3 run above from update two through update three. [Checkpoint validation and resume](../docs/training-reference.md#restore-a-complete-optimizer-checkpoint)

```bash
python3 -m recipes.alfworld "$INVENTORY" --model qwen3-4B-Instruct-2507 \
  --smoke --resume-from "$PREVIOUS_TRAIN" --last-iteration 3 --output "$RESULTS/resumed" --run
```

For an older checkpoint without a cursor, add `--resume-prompt-sha256` with the original prompt file’s SHA-256. DIYRL checks the archived collector and sampling settings before replaying the prompt sequence. A historical run that previously reset its cursor needs a checkpoint with a known prompt position.

For additional trainer options, copy the printed `diyrl.train` command and append the desired flags. `python3 -m diyrl.train --help` lists the supported arguments.
