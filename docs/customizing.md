# Use your checkpoint or change the task

## Start from a compatible checkpoint

Select the DIYRL profile matching your checkpoint’s architecture, tokenizer, native chat template and tool-call syntax. Keep your model artifacts in a dedicated asset directory. The preparer accepts compatible unquantized BF16 Hugging Face weights and runs the same pinned Slime conversion and model arguments used by the trainer. Every Spark needs the same converted weights and tokenizer at the paths in the launch command. [Asset and custom-weight commands](assets.md) · [Model profiles](../diyrl/profiles.py)

ALFWorld training produces a native Megatron checkpoint under `train/` and a Hugging Face serving export under `policies/`. Use the serving export to run inference on the trained policy. Use the native checkpoint to continue the optimizer and learning-rate schedule. The 4B recipes check the saved prompt cursor against the prompt file when Sparks, a Mac, or both generate. [Inspect and resume](../recipes/README.md#inspect-and-resume)

## Change an ALFWorld reward

The environment agent sets `sample.metadata["task_success"]` after applying an action and reading the simulator's result. The pinned ALFWorld reward returns 1 for a win and 0 otherwise. To try another reward, place a registered Dressage reward in your own module, select its name in each prompt’s `metadata.reward_fn`, and change the `DRESSAGE_REWARD_MODULES` entry in `diyrl.train.worker_environment` to load your module. The ALFWorld launcher explicitly sets that entry for Ray workers. Keep a deterministic win and loss fixture and check the raw reward before interpreting any group-normalized training metrics. [Reward implementation](https://github.com/Accio-Lab/Dressage/blob/3e3142fe8ea07e4504c3b20a936a4c201a3de44c/dressage/recipes/alfworld/reward.py) · [Worker environment](../diyrl/train.py)

## Add an environment or architecture

A Dressage whitebox agent handles each episode through the model proxy. The ALFWorld example opens an episode locally or by a remote lease, calls `self.chat` with the action tools, executes a parsed action, and appends the environment observation. Reuse the TITO path so that the exact sampled token IDs, policy versions, logprobs, and loss masks survive across turns. Add a replay of a known episode before moving a new environment to another host. The released environment service implements TextWorld's ALFWorld interface. A browser task needs its own environment adapter, reset and cleanup semantics, and reward. [ALFWorld episode agent](../diyrl/environments/alfworld.py) · [Remote environment API](../diyrl/environments/worker.py)

A new architecture needs a matching Slime/Megatron configuration and HF conversion, a TITO template and parser, and a generation adapter qualified on the intended hardware. Test an actual tool call, cold and reused prefixes, and a saved policy update before registering the architecture as supported. [Model profiles](../diyrl/profiles.py) · [Serving consistency checks](../experiments/qwen35_mlx/serving.md)
