# <img src="docs/diyrl-logo.svg" width="56" height="56" align="absmiddle" alt=""> DIYRL

Train agentic LLMs in ALFWorld on one or two NVIDIA DGX Sparks, optionally with an Apple Silicon Mac. Every starter recipe makes every learner Spark available for generation between training steps. Adding a Mac generator lets it work alongside the Sparks and collect the next batch while they train. The default model is BF16 Qwen3-4B-Instruct-2507. [See its training curve](#what-has-been-measured)

## What's new

**[v0.3.3](https://github.com/maziars/DIYRL/releases/tag/v0.3.3)** improves reliability for long, multi-turn rollouts. The Mac can [release a slot in the generation reply](docs/turn-release.md), and the proxy spends less time [encoding large histories](docs/training-reference.md#large-timeline-reads). Spark workers now [trace lost replies](docs/training-reference.md#diagnosing-a-lost-spark-response) without resampling. An [optional combined MLX memory budget](docs/mlx-memory-budget.md) lets you size both caches together. [Hardware checks and limitations](docs/turn-release.md#hardware-checks-in-v033)

**[v0.3.2](https://github.com/maziars/DIYRL/releases/tag/v0.3.2)** adds [joint generation admission](docs/joint-admission.md). The Sparks and Mac load a new policy in parallel and can start taking its requests together. Tune the Mac's share of routing decisions and its shared and private KV memory budgets independently. All three changes are opt-in.

**[v0.3.1](https://github.com/maziars/DIYRL/releases/tag/v0.3.1)** adds an optional [shared SGLang Router](docs/shared-router.md) for Qwen3.5 disk-sidecar runs. Use `--hybrid-router smg` to favor a worker that has already seen a prompt prefix. The router shares traffic across the available machines and releases generation slots between agent calls. You can tune when load takes priority over cache reuse. The original local selector remains the default.

**[v0.3.0](https://github.com/maziars/DIYRL/releases/tag/v0.3.0)** adds [zero-gradient skipping](docs/v0.3.0-upgrade.md#zero-gradient-skipping) on one or two Sparks. When the objective permits it, the learner skips segments with no gradient while keeping every rollout in its prompt group and the original loss normalization. With two data-parallel Sparks, DIYRL balances the remaining work across both learners.

You can now set the training segment limit separately from the per-GPU packing budget. On a Mac, Qwen3.5 can reuse more cached prefixes under memory pressure. The router also retries lost slot releases without repeating a completed generation.

[Upgrade from v0.2.0](docs/v0.3.0-upgrade.md) · [Training and resume checks](docs/v0.3.0-results.md#learner-correctness) · [Choosing 32, 48 or 64 Mac slots](docs/v0.3.0-results.md#choosing-32-48-or-64) · [Changelog](CHANGELOG.md)

## Choose your hardware

| Hardware | Generation | Training | Default schedule | Starter inventory |
|---|---|---|---|---|
| One Spark | Spark | Spark | Synchronous phase swap | [one-spark.toml](recipes/one-spark.toml) |
| Two Sparks | Both Sparks | Both Sparks | Synchronous phase swap | [two-sparks.toml](recipes/two-sparks.toml) |
| One Spark + Mac | Spark and Mac | Spark | Bounded async | [one-spark-mac.toml](recipes/one-spark-mac.toml) |
| Two Sparks + Mac | Both Sparks and Mac | Both Sparks | Bounded async | [two-sparks-mac.toml](recipes/two-sparks-mac.toml) |

Copy the inventory for your hardware and set the addresses. The same launch command uses the listed Spark count and adds the configured Mac generator. If the Mac has already finished the next batch when training ends, the Sparks can go straight to the next update. Environments run on the rollout host by default. You can explicitly move environments to a Mac, dedicate the Sparks to training, or change the schedule for a comparison. The generation and environment endpoints may be on separate Macs, with independent capacity limits. [Worker setup and placement overrides](recipes/README.md) · [Hardware checks](docs/qualification.md)

### Connect the machines

A single Spark can run the full recipe on its own. To match the network setup we used for multi-machine runs, wire the machines as follows.

- **Spark to Spark.** Run one supported QSFP direct-attach cable between the ConnectX-7 ports on the two Sparks. Select the connected interface on each Spark for distributed training. [NVIDIA’s cable and port guide](https://docs.nvidia.com/dgx/dgx-spark/spark-clustering.html) · [Two-Spark trainer setup](docs/training-reference.md#start-a-two-spark-ray-cluster)
- **Sparks to Mac Studio.** Plug each Spark’s Ethernet port and the Studio’s Ethernet port into the **same 10 GbE switch**. Check that each wired link negotiates **10 Gb/s** before comparing timings. This network carries rollout traffic and updated model weights to the Mac. Use the Studio’s wired LAN address in the `generation_worker` URL and in `environment_worker` if the Studio hosts the environments. [Mac worker configuration](recipes/README.md#configure-the-workers-your-layout-uses)

## First run

Build the Linux ARM64 trainer once on a Spark from a Git clone. The build fetches its CUDA base and source dependencies from public origins. You can reuse a working v0.2.0 or v0.3.0 image with the v0.3.3 checkout mounted. The v0.2.0 trainer took **41 min 07 s** to build and load on a Spark with an empty BuildKit cache. Docker reported **26.7 GiB** for the image. For two learners, copy this exact image to the second Spark before starting Ray. [Build and verify the trainer](release/runtime/README.md#build-on-a-spark)

```bash
git clone --branch v0.3.3 --recurse-submodules --shallow-submodules https://github.com/maziars/DIYRL.git DIYRL
cd DIYRL
export BUILDX_BUILDER=diyrl-build
docker buildx inspect "$BUILDX_BUILDER" >/dev/null 2>&1 || docker buildx create --name "$BUILDX_BUILDER" --driver docker-container
export TRAINER_IMAGE=diyrl-trainer:gb10-source
release/runtime/build-trainer.sh
```

1. On each Spark, verify the built image as the user who will train. [GPU check](release/runtime/README.md#verify-the-installed-image)
2. Start a trainer container as UID 1000 on each Spark with the checkout, assets and outputs mounted. Start Ray on the learner Sparks. [Trainer image and verification](release/runtime/README.md) · [Container, Ray and worker token mounts](recipes/README.md#prepare-the-trainers)
3. Copy your chosen inventory into the trainer container as `/tmp/diyrl.toml` and set the head address. For a Mac inventory, also set the Mac generator address and start its worker. [Configure the workers](recipes/README.md#configure-the-workers-your-layout-uses)
4. Prepare the model and games so they are visible to each learner at the same paths. Run the two-update smoke from the head container. It uses two prompts × two samples per update and saves the optimizer at update 2. [Asset preparation](docs/assets.md)

```bash
python3 -m diyrl.prepare_assets --model qwen3-4B-Instruct-2507 --assets /assets
python3 -m recipes.alfworld /tmp/diyrl.toml --smoke --last-iteration 2 --output /results/first --run
```

Omit `--run` to preview the trainer command. Inside a container launched by `rl-run` and `nas-docker`, omit `--output` to use the installation's staged checkpoint root. A smaller one-update Qwen3.5-0.8B diagnostic is available for a single Spark. [Short-run recipes](recipes/README.md#run-a-first-update)

On success, `train/latest_checkpointed_iteration.txt` contains `2`. The sampled trajectories are in `rollouts/`, and `policies/rollout-2/` contains the HF export for inference. To continue learning, pass the complete native `train/` directory to `--resume-from` and choose a fresh output directory. A two-rank checkpoint needs shards from both Sparks. The 4B recipes also restore the saved prompt position. [Resume command](recipes/README.md#inspect-and-resume)

The [v0.3.0 checks](docs/v0.3.0-results.md) cover training, policy refresh and checkpoint resume. The v0.2.0 build record gives the measured build time and local trainer image ID. [Source-build results](https://github.com/maziars/DIYRL/releases/tag/v0.2.0) · [How resume is checked](docs/qualification.md#clean-install-and-optimizer-resume)

## The full 4B recipe

The full recipe uses 16 prompts × 8 samples per update, up to 30 environment actions, 4,096 response tokens per turn and an optimizer save every 10 updates. With a Mac, bounded async lets each sampled token be at most one learner update old.

If your smoke run used a Mac, wait for it to finish, then stop its worker with Ctrl-C in the Mac terminal and start the Qwen3 full-context worker. The context changes from 8,192 to 262,144 tokens. Policy updates within each run still load in place. Then launch training on the head Spark. [Mac worker commands](docs/training-reference.md#run-generation-on-a-mac-studio)

```bash
python3 -m recipes.alfworld /tmp/diyrl.toml --last-iteration 100 --output /results/qwen3-4b --run
```

The hybrid-attention Qwen3.5-4B uses the same placement choices with a guarded CUDA worker on each generating Spark and its own MLX prefix-cache settings. [Model defaults](diyrl/profiles.py) · [Qwen3.5 serving setup](experiments/qwen35_mlx/serving.md)

Dressage supplies the agent loop, reward, and token-in/token-out bookkeeping. SGLang serves tokens on CUDA and Apple Silicon. Slime and Megatron run the learner. DIYRL routes generation, leases remote environments, verifies policy updates and saves the state needed to resume. [Changing a model, task, or reward](docs/customizing.md)

For long trajectories on two Sparks, see [static context parallelism for Qwen3.5-4B](docs/long-context.md). It covers prepared full-parameter SFT, replayed RL updates and the opt-in ALFWorld learner. The v0.2.0 checkout pins [upstream Slime and Dressage](docs/upstream.md). You can enable CP=2 for long sequences while keeping the default data-parallel layout for shorter jobs. [Two-Spark measurements](docs/long-context-results.md#performance-and-memory)

## What has been measured

Qwen3-4B-Instruct-2507 trained on ALFWorld for **134 optimizer updates** on two DGX Sparks using earlier trainer images. The Dressage fork trained the baseline through update 60. DIYRL resumed its optimizer checkpoint and trained the next 74 updates. Each update sampled eight trajectories for each of 16 prompts. A trajectory earns a reward of 1 when the agent completes the task.

![ALFWorld training success at every optimizer update from 1 to 134 and its trailing 10-update mean. DIYRL resumed the Dressage baseline at checkpoint 60. Both Sparks joined the Mac for generation after checkpoint 100.](docs/training-history.svg)

| Completed updates | Training code | Generation | Mean training success |
|---|---|---|---:|
| 1–40 | Dressage fork | Mac Studio, 32 trajectory slots | 25.2% |
| 41–60 | Dressage fork | Mac Studio, 16 trajectory slots | 39.5% |
| 61–100 | DIYRL | Mac Studio, 16 trajectory slots | 48.4% |
| 101–134 | DIYRL | Mac Studio and both Sparks | 56.2% |

These percentages describe one continuing policy on successive training batches. The original W&B dashboards require project access. Every plotted value and its reward definition are public here. [View the per-update rewards (JSON)](docs/training-history.json)

The v0.2.0 checks ran Qwen3 on one and two Sparks, saved checkpoint 2, then resumed each run with a Studio through checkpoint 4. Both resumes matched all 398 policy tensors. In each run the Studio finished the fourth rollout batch while the Sparks trained on the third. These short games had zero policy-gradient loss. [Hardware results and limits](docs/qualification.md#v020-trainer-and-resume-checks)

Two Sparks trained Qwen3.5-4B for two synchronous updates using their own generators. A new job restored checkpoint 2 from shared storage, matched all 426 actor tensors, and trained update 3. Adding a Studio to the two-Spark setup gave it 16 of 30 turns over the same two fresh batches, with an in-place weight refresh. Rollout collection took 24.6 / 24.7 seconds on the Sparks and 24.8 / 17.4 seconds with the Studio. Each batch had four trajectories. [Matched settings, times and hardware evidence](docs/qualification.md#two-sparks-with-or-without-a-studio-generator)

A historical one-Spark fixed-batch comparison matched all 320 policy tensors across DIYRL and the Dressage fork at both checked exports. The six-game held-out smoke scored 0/6 for the historical base and two short-trained policies. [One-Spark checks](docs/qualification.md#other-hardware-checks) · [Run the six-game evaluation](docs/heldout.md)

For installation trouble, start with the image’s GPU check and the output tracker. The hardware guide explains CUDA memory release, policy verification, and the older run commands. [Runtime verification](release/runtime/README.md) · [Training reference](docs/training-reference.md) · [Guide to logging your own W&B metrics](docs/training-reference.md#wb-metrics)

## License

DIYRL was developed by Maziar Sanjabi and is distributed under Apache-2.0. Model, dataset and dependency licenses apply to their respective artifacts. [License](LICENSE) · [Attributions](NOTICE) · [Trainer source and notices](release/runtime/text-sources.md)
