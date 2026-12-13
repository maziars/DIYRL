"""Prepare versioned model and ALFWorld inputs for DIYRL on local disk."""

import argparse
import fcntl
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import NamedTuple
from urllib.request import urlopen

from diyrl.profiles import QWEN3, QWEN35, QWEN35_4B, slime_model_arguments

ROOT = Path(__file__).resolve().parents[1]
SLIME = ROOT / "upstream/slime"
DRESSAGE = ROOT / "upstream/dressage"
RECEIPT = ".diyrl-asset.json"


class ModelSource(NamedTuple):
    repo: str
    revision: str
    download_bytes: int
    text_model: str
    width: int
    layers: int


MODELS = {
    QWEN35: ModelSource("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17",
                        1769980465, "qwen3_5_text", 1024, 24),
    QWEN3: ModelSource("Qwen/Qwen3-4B-Instruct-2507", "cdbee75f17c01a7cc42f958dc650907174af0554",
                       8060917568, "qwen3", 2560, 36),
    QWEN35_4B: ModelSource("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",
                          9342907469, "qwen3_5_text", 2560, 32),
}
# These are the three text-game archives selected by alfworld-download in 0.4.2.
ALFWORLD_RELEASES = "https://github.com/alfworld/alfworld/releases/download"
ARCHIVES = {
    "0.2.2/json_2.1.1_json.zip": "25171f16e20ad7b048c47275c45b0babf3aa1cbab29cec97387922350a9844bc",
    "0.2.2/json_2.1.1_pddl.zip": "913942ebed06659ea0da2f8122512d98bc6add30d84961ca803132d8fbcad585",
    "0.4.0/json_2.1.2_tw-pddl.zip": "eea90499df27b9cb3147d1d1927264146d38194b575e25f70a82875545742dcb",
}
SPLITS = {"train": 3553, "valid_seen": 140, "valid_unseen": 134}


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def tree_digest(root):
    """Hash relative names and contents, including Megatron's hidden metadata."""
    digest = hashlib.sha256()
    for dirname, dirs, filenames in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d not in (".git", ".cache"))
        for name in sorted(filenames):
            path = Path(dirname) / name
            if path == root / RECEIPT or name == ".DS_Store":
                continue
            digest.update(path.relative_to(root).as_posix().encode() + b"\0")
            digest.update(bytes.fromhex(sha256(path)))
    return digest.hexdigest()


def prepare_directory(target, source, build):
    """Publish one complete asset directory or verify a previous publication."""
    if target.exists():
        record = target / RECEIPT
        if not record.is_file():
            raise ValueError(f"Existing directory has no DIYRL receipt: {target}. Choose a fresh asset root.")
        receipt = json.loads(record.read_text())
        if receipt["source"] != source or receipt["tree_sha256"] != tree_digest(target):
            raise ValueError(f"Asset identity differs from the receipt for {target}. Choose a fresh asset root.")
        return receipt
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f".{target.name}-", dir=target.parent) as tmp:
        candidate = Path(tmp) / "asset"
        candidate.mkdir()
        details = build(candidate)
        receipt = {"source": source, "tree_sha256": tree_digest(candidate), **details}
        (candidate / RECEIPT).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        candidate.rename(target)
    return receipt


def check_space(path, required):
    free = shutil.disk_usage(path).free
    if free < required:
        raise ValueError(f"{path}: {free:,} free bytes, {required:,} bytes requested")


def prepare_fixtures(candidate):
    preparer = DRESSAGE / "examples/data/alfworld/prepare_alfworld.py"
    if not preparer.is_file():
        raise ValueError("Initialize the pinned upstream/dressage submodule to prepare ALFWorld.")
    upstream = runpy.run_path(str(preparer))
    data = candidate / "alfworld_data"
    fixture_prefix = upstream["DEFAULT_ALFWORLD_DATA"].relative_to(upstream["REPO_ROOT"])
    check_space(candidate, 2_300_000_000)
    for release, expected in ARCHIVES.items():
        archive = candidate / Path(release).name
        print(f"Downloading {release}", file=sys.stderr, flush=True)
        with urlopen(f"{ALFWORLD_RELEASES}/{release}", timeout=120) as response, archive.open("wb") as f:
            shutil.copyfileobj(response, f)
        if sha256(archive) != expected:
            raise ValueError(f"ALFWorld archive checksum mismatch: {release}")
        with zipfile.ZipFile(archive) as bundle:
            bundle.extractall(data)
        archive.unlink()

    prompts = {}
    for split, expected_count in SPLITS.items():
        rows = upstream["collect_games"](str(data), split)
        if len(rows) != expected_count:
            raise ValueError(f"Expected {expected_count} ALFWorld {split} games, found {len(rows)}")
        output = candidate / f"{split}.jsonl"
        with output.open("w", encoding="utf-8") as stream:
            for row in rows:
                metadata = row["metadata"]
                game = (DRESSAGE / metadata["game_file"]).resolve().relative_to(data).as_posix()
                # Preserve the fork's prompt bytes and hence its saved cursor.
                # The DIYRL environment resolves this prefix against the chosen fixture root.
                metadata["game_file"] = (fixture_prefix / game).as_posix()
                # Upstream infers this from the path. Local parent directory names
                # such as 'clean-install' must not change the inferred task type.
                metadata["task_type"] = upstream["get_task_type"](game)
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        prompts[output.name] = {"rows": len(rows), "sha256": sha256(output)}
    return {"prompts": prompts}


def validate_hf(path, model):
    config = json.loads((path / "config.json").read_text())
    text = config.get("text_config", config)
    spec = MODELS[model]
    expected = (spec.text_model, spec.width, spec.layers)
    actual = (text.get("model_type"), text.get("hidden_size"), text.get("num_hidden_layers"))
    dtype = text.get("dtype", text.get("torch_dtype", config.get("dtype", config.get("torch_dtype"))))
    if actual != expected or dtype != "bfloat16" or any(c.get("quantization_config") for c in (config, text)):
        raise ValueError(f"Expected the unquantized BF16 {model} architecture in {path}")
    if not (path / "tokenizer.json").is_file() or not (path / "tokenizer_config.json").is_file():
        raise ValueError(f"Missing tokenizer in {path}")
    index = path / "model.safetensors.index.json"
    shards = set(json.loads(index.read_text())["weight_map"].values()) if index.is_file() else {"model.safetensors"}
    if not shards or any(Path(s).name != s or not (path / s).is_file() or not (path / s).stat().st_size
                         for s in shards):
        raise ValueError(f"Incomplete safetensors checkpoint in {path}")


def download_hf(candidate, model):
    from huggingface_hub import snapshot_download

    spec = MODELS[model]
    check_space(candidate, spec.download_bytes)
    snapshot_download(repo_id=spec.repo, revision=spec.revision, local_dir=candidate)
    validate_hf(candidate, model)
    return {}


def convert(candidate, hf, converter, model_args):
    import torch

    if not torch.cuda.is_available():
        raise ValueError("Megatron conversion needs one visible CUDA GPU in the ARM64 trainer container.")
    # The text-only release fits within the floating point HF weight size.
    check_space(candidate, sum(p.stat().st_size for p in hf.glob("*.safetensors")))
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(SLIME), env.get("MEGATRON_PATH", "/root/Megatron-LM"),
                                        env.get("PYTHONPATH", "")))
    subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=1",
                    str(converter), "--hf-checkpoint", str(hf), "--save", str(candidate), *model_args],
                   env=env, check=True)
    release = candidate / "release"
    if ((candidate / "latest_checkpointed_iteration.txt").read_text().strip() != "release"
            or not (release / ".metadata").is_file() or not (release / "common.pt").is_file()
            or not any(release.glob("*.distcp"))):
        raise ValueError("The converter did not produce a complete Megatron torch_dist release.")
    return {}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets", type=Path, required=True, help="Local writable asset directory")
    parser.add_argument("--model", choices=MODELS, default=QWEN35)
    parser.add_argument("--only", choices=("alfworld", "hf", "megatron"), help="Prepare one component")
    parser.add_argument("--hf-checkpoint", type=Path, help="Use existing compatible HF weights in place")
    args = parser.parse_args(argv)
    root = args.assets.resolve()
    spec = MODELS[args.model]
    name = spec.repo.split("/")[-1]
    hf = args.hf_checkpoint.resolve() if args.hf_checkpoint else root / "models" / name
    if args.hf_checkpoint and root.is_relative_to(hf):
        parser.error("--assets must be outside the user-supplied HF checkpoint")
    root.mkdir(parents=True, exist_ok=True)
    result = {}
    with (root / ".diyrl-prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.only in (None, "alfworld"):
            target = root / "alfworld"
            source = {"revision": "alfworld-2.1.1", "archives": ARCHIVES, "prompt_paths": "dressage-relative"}
            result["alfworld"] = {"path": str(target), **prepare_directory(target, source, prepare_fixtures)}
        if args.only in (None, "hf", "megatron"):
            if args.hf_checkpoint:
                validate_hf(hf, args.model)
                hf_record = {"source": "user-supplied", "tree_sha256": tree_digest(hf)}
            else:
                hf_record = prepare_directory(hf, {"repo": spec.repo, "revision": spec.revision},
                                              lambda stage: download_hf(stage, args.model))
            result["hf"] = {"path": str(hf), **hf_record}
        if args.only in (None, "megatron"):
            target = root / "models" / f"{name}_torch_dist"
            model_args = slime_model_arguments(SLIME, args.model)
            converter = SLIME / "tools/convert_hf_to_torch_dist.py"
            source = {"model": args.model, "hf_tree_sha256": hf_record["tree_sha256"],
                      "converter_sha256": sha256(converter), "model_arguments": model_args}
            result["megatron"] = {"path": str(target), **prepare_directory(
                target, source, lambda stage: convert(stage, hf, converter, model_args))}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
