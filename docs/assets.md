# Prepare ALFWorld and model inputs

Run this command from the recursively cloned DIYRL checkout inside the Spark trainer container. Mount a writable local SSD directory at `/assets` and expose one CUDA GPU for the initial Megatron conversion. The default model is `qwen3.5-0.8B`. A Mac can run the ALFWorld preparation stage with Python 3.11 or later. [Spark trainer setup](../release/runtime/README.md) · [Training recipes](../recipes/README.md)

```bash
python3 -m diyrl.prepare_assets --assets /assets --model qwen3.5-0.8B
```

The command downloads public HF weights and tokenizer files from an immutable revision, converts the initial weights with the pinned Slime model arguments, and prepares Dressage's ALFWorld prompts and TextWorld games. The 0.8B model needs 1.77 GB for its HF files, about 1.51 GB for the converted text weights and about 2.12 GB for ALFWorld. Allow additional space for training outputs. [Slime converter](https://github.com/maziars/slime/blob/832e501fceea78ae5476be2d598b42491f639d51/tools/convert_hf_to_torch_dist.py) · [Dressage prompt preparer](https://github.com/Accio-Lab/Dressage/blob/3e3142fe8ea07e4504c3b20a936a4c201a3de44c/examples/data/alfworld/prepare_alfworld.py)

| `--model` | Pinned HF snapshot | HF download |
|---|---|---:|
| `qwen3.5-0.8B` | [Qwen3.5-0.8B at 2fc0636](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) | 1.77 GB |
| `qwen3-4B-Instruct-2507` | [Qwen3-4B-Instruct-2507 at cdbee75](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/cdbee75f17c01a7cc42f958dc650907174af0554) | 8.06 GB |
| `qwen3.5-4B` | [Qwen3.5-4B at 851bf6e](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) | 9.34 GB |

### Files used by the trainer and environment workers

```text
/assets/
  models/Qwen3.5-0.8B/             HF model, tokenizer and chat template
  models/Qwen3.5-0.8B_torch_dist/  initial Megatron release checkpoint
  alfworld/train.jsonl              3,553 training prompts
  alfworld/valid_seen.jsonl         140 seen-validation prompts
  alfworld/valid_unseen.jsonl       134 unseen-validation prompts
  alfworld/alfworld_data/           compiled games and their PDDL/JSON sidecars
```

Prepare the tree once and mount or copy it at the same container path on both learners. Each environment worker needs `alfworld_data` and can use its own local path. Spark recipes pass `--environment-root /assets/alfworld/alfworld_data`. Configure a Mac environment worker's fixture root to point to its copy of that directory. Prepared prompts use the original Dressage game paths, which DIYRL resolves under that root. The training prompt SHA256 is `44ae24af0135ad09aa2683f8bfb0e849c52f4516ff3250f4c6b620d1d897a130`. It matches the historical ALFWorld corpus used by the recipes. [ALFWorld source archives](https://github.com/alfworld/alfworld/blob/0.4.2/scripts/alfworld-download)

### Separate stages, existing weights and retries

```bash
# Fetch the games and write all three prompt files on a Spark or Mac.
python3 -m diyrl.prepare_assets --assets /assets --only alfworld

# Fetch HF weights and tokenizer. This stage needs huggingface_hub on the first download.
python3 -m diyrl.prepare_assets --assets /assets --model qwen3-4B-Instruct-2507 --only hf

# Convert the same pinned weights on a Spark. This also fetches them if missing.
python3 -m diyrl.prepare_assets --assets /assets --model qwen3-4B-Instruct-2507 --only megatron

# Read an existing compatible, unquantized BF16 HF checkpoint for conversion.
python3 -m diyrl.prepare_assets --assets /assets --model qwen3.5-4B \
  --only megatron --hf-checkpoint /models/my-qwen35-4b
```

For a fine-tuned model, start with a complete unquantized BF16 checkpoint using the selected profile's architecture, tokenizer and tool-call template. Mount the same HF directory at the same path on each Spark. Use a dedicated asset root for each starting checkpoint. The preparer reads the original HF directory in place and writes its Megatron conversion under the selected asset root. Pass the same model, asset root and HF path to the recipe. Once the games and weights are ready, this previews a one- or two-Spark launch using the inventory you configured. Add `--run` to execute it.

```bash
python3 -m recipes.alfworld "$INVENTORY" --model qwen3.5-4B \
  --assets /assets --hf-checkpoint /models/my-qwen35-4b --output "$RESULTS/custom-policy"
```

The trainer reads `/models/my-qwen35-4b` for the HF model and tokenizer, and `/assets/models/Qwen3.5-4B_torch_dist` for the matching native weights. With a DIYRL-prepared conversion, `--run` hashes the selected HF directory once on the head Spark and checks it against the conversion receipt before launching. An ongoing training run resumes with `--resume-from` pointing to its **training checkpoint**, which includes optimizer state and the prompt cursor for a colocated 4B run.

Rerun the same preparation command to verify a prepared or copied tree. It hashes names and contents, including Megatron's hidden `.metadata`, and reports one `tree_sha256` per asset. Hashes of matching copies must agree across hosts. Verification of an intact complete tree works offline with the pinned checkout and uses no GPU. An interrupted build leaves the final asset unpublished. The next invocation can retry safely. A conflicting existing directory produces an error and its contents are preserved. Choose a separate asset root for different starting weights of the same model.

Use a fresh converted asset root after changing the pinned Slime model provider, Megatron revision, or trainer conversion runtime. The receipt identifies the converter script and model arguments and verifies the HF and converted files. Keeping the same converter script while upgrading one of its dependencies can change the conversion.
