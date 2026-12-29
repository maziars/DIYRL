"""Print or run an ALFWorld training command for a local Spark and Mac inventory."""

import argparse
import ipaddress
import json
import os
from pathlib import Path
import shlex
import sys
import tomllib
from urllib.parse import urlsplit

from diyrl.generation import router_options
from diyrl.long_context import options
from diyrl.prepare_assets import MODELS, RECEIPT, tree_digest
from diyrl.profiles import PROFILES, QWEN3, QWEN35_4B


def origin(value):
    if isinstance(value, str):
        url = urlsplit(value)
        if (url.scheme in ("http", "https") and url.hostname and url.username is None
                and url.path in ("", "/") and not url.query and not url.fragment and url.port != 0):
            return value.rstrip("/")
    raise ValueError("Worker and dashboard URLs must be HTTP(S) origins without credentials, paths or queries")


def token_file(inventory, key):
    path = inventory.get(key)
    if not isinstance(path, str) or not Path(path).is_absolute():
        raise ValueError(f"Set {key} to an absolute token-file path visible inside the trainer container")
    return path


def command(args, inventory):
    nodes = inventory["trainer_nodes"]
    if type(nodes) is not int or nodes not in (1, 2):
        raise ValueError("trainer_nodes must be 1 or 2")
    head = str(ipaddress.IPv4Address(inventory["head_ip"]))
    generation = args.generation or ("both" if "generation_worker" in inventory else "spark")
    mac = generation in ("mac", "both")
    sparks = generation in ("spark", "both")
    rollout_mode = args.rollout_mode or ("async" if mac else "sync")
    if rollout_mode == "async" and not mac:
        raise ValueError("Async lookahead needs a Mac generating while the Sparks train")
    adapters = PROFILES[args.model].spark_adapters
    if sparks and not adapters and (nodes != 1 or mac):
        raise ValueError(f"{args.model} supports colocated generation on one Spark alone. "
                         "Choose a 4B model to generate on multiple devices, "
                         "or use a one-Spark inventory with --generation spark for the 0.8B diagnostic.")
    slots = 0
    if sparks and adapters:
        slots = args.spark_generation_slots if args.spark_generation_slots is not None else 4
        if slots < 1:
            raise ValueError("Choose at least one generation slot per participating Spark")
    elif args.spark_generation_slots is not None:
        raise ValueError("--spark-generation-slots applies to a 4B model generating on the Sparks")

    model_dir = args.assets / "models" / MODELS[args.model].repo.split("/")[-1]
    hf = args.hf_checkpoint or model_dir
    megatron = model_dir.with_name(model_dir.name + "_torch_dist")
    receipt = megatron / RECEIPT
    if args.run and receipt.is_file():
        expected = json.loads(receipt.read_text()).get("source", {}).get("hf_tree_sha256")
        if tree_digest(hf) != expected:
            raise ValueError(f"HF files at {hf} differ from the weights used to prepare {megatron}. "
                             "Set --hf-checkpoint to the original HF directory for this conversion.")
    data = args.assets / "alfworld"
    cmd = [sys.executable, "-m", "diyrl.train", "--model", args.model, "--trainer-nodes", str(nodes),
           "--node-ip", head, "--dashboard-url", origin(inventory.get("dashboard_url", "http://127.0.0.1:24332")),
           "--rollout-mode", rollout_mode, "--spark-generation-slots", str(slots),
           "--hf-checkpoint", str(hf), "--megatron-checkpoint", str(megatron),
           "--prompt-data", str(data / "train.jsonl"), "--environment-root", str(data / "alfworld_data"),
           "--last-iteration", str(args.last_iteration), "--output", str(args.output)]
    static = args.context_parallel_size == 2
    short_4b = args.smoke and args.model in (QWEN3, QWEN35_4B)
    if short_4b and args.entropy_coef is None:
        args.entropy_coef = 0. if static else 0.01
    options.resolve_online(args, PROFILES[args.model])
    if args.offload_timeline_reads:
        cmd.append("--offload-timeline-reads")
    if static:
        limits = options.budgets(args)
        if nodes != 2 or args.model != QWEN35_4B:
            raise ValueError("Static context training requires the two-Spark Qwen3.5-4B recipe")
        cmd.extend(["--context-parallel-size", "2", "--resident-tokens-per-gpu", str(limits.resident),
                    "--evicted-tokens-per-gpu", str(limits.evicted), "--optimizer-eviction", limits.policy,
                    "--gdn", args.gdn])
    elif args.dp_limits:
        limits = args.dp_limits
        cmd.extend(["--max-training-sequence-length", str(args.max_training_sequence_length),
                    "--overlength-policy", args.overlength_policy, "--resident-tokens-per-gpu", str(limits.resident),
                    "--evicted-tokens-per-gpu", str(limits.evicted), "--optimizer-eviction", limits.policy])
    cmd.extend(["--kl-loss-coef", str(args.kl_loss_coef)])
    if args.pg_reducer:
        cmd.extend(["--pg-reducer", args.pg_reducer])
    if args.skip_zero_gradient:
        cmd.append("--skip-zero-gradient")
    if args.pg_aggregation != "native":
        cmd.extend(["--pg-aggregation", args.pg_aggregation])
    if args.pg_divisor is not None:
        cmd.extend(["--pg-divisor", str(args.pg_divisor)])
    if args.pg_contract:
        cmd.extend(["--pg-contract", args.pg_contract])
    disk = slots > 0 and adapters[0] == "disk-sidecar"
    router_options.resolve_options(args, disk_sidecar=disk, hybrid=bool(slots),
                                   asynchronous=rollout_mode == "async", mac=mac)
    cmd.extend(router_options.proxy_arguments(args))
    if args.hybrid_router == "local" and args.router_port != router_options.DEFAULT_PORT:
        cmd.extend(["--router-port", str(args.router_port)])
    if disk:
        workers = inventory.get("spark_disk_workers")
        if not isinstance(workers, dict) or len(workers) != nodes:
            raise ValueError("List one spark_disk_workers hostname and origin for each trainer")
        workers = {name: origin(url) for name, url in workers.items()}
        if len(set(workers.values())) != nodes or slots > 32:
            raise ValueError("Each Spark sidecar needs a distinct origin and supports up to 32 routing slots")
        cmd.extend(["--spark-disk-workers", json.dumps(workers, sort_keys=True), "--generation-request-timeout", "1215"])
        if not mac and not short_4b:
            # The sidecar starts with the smaller of the published and its native context limit.
            cmd.extend(["--context-length", "36864"])
    if short_4b:
        cmd.extend(["--prompts-per-update", "2", "--samples-per-prompt", "2", "--env-steps", "4",
                    "--rollout-response-tokens", "256", "--context-length", "8192",
                    "--save-interval", "2"])
    if args.entropy_coef is not None:
        cmd.extend(["--entropy-coef", str(args.entropy_coef)])
    if mac:
        cmd.extend(["--generation-worker", origin(inventory["generation_worker"])])
    if mac or disk:
        cmd.extend(["--generation-token-file", token_file(inventory, "generation_token_file")])
    if args.environments == "mac":
        cmd.extend(["--environment-worker", origin(inventory["environment_worker"]),
                    "--environment-token-file", token_file(inventory, "environment_token_file")])
    if args.resume_from:
        cmd.extend(["--resume-from", str(args.resume_from)])
    if args.resume_prompt_sha256:
        cmd.extend(["--resume-prompt-sha256", args.resume_prompt_sha256])
    if args.wandb_project:
        cmd.extend(["--wandb-project", args.wandb_project])
    return cmd


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path, help="TOML file containing your trainer and worker addresses")
    parser.add_argument("--assets", type=Path, default=Path("/assets"), help="Asset root created by diyrl.prepare_assets")
    parser.add_argument("--model", choices=MODELS, default=QWEN3)
    parser.add_argument("--hf-checkpoint", type=Path, help="HF directory used for this asset root's Megatron conversion")
    parser.add_argument("--generation", choices=("spark", "mac", "both"),
                        help="Override the default pool of all learner Sparks and the inventory's Mac generator, if configured")
    parser.add_argument("--environments", choices=("spark", "mac"), default="spark",
                        help="Run episodes on the rollout Spark (default) or the inventory's Mac environment worker")
    parser.add_argument("--rollout-mode", choices=("sync", "async"),
                        help="Default to sync with Spark-only generation or one update of async lookahead with a Mac generator")
    parser.add_argument("--smoke", action="store_true",
                        help="Use the short 2 × 2 qualification settings for 4B models; 0.8B already uses smoke defaults")
    parser.add_argument("--spark-generation-slots", type=int, help="Concurrent trajectories per colocated Spark (default 4 on 4B)")
    parser.add_argument("--last-iteration", type=int, default=1, help="Absolute optimizer iteration to finish")
    parser.add_argument("--output", type=Path, help="New trainer output directory (default $CHECKPOINT_ROOT/diyrl)")
    parser.add_argument("--resume-from", type=Path, help="Complete native optimizer checkpoint root")
    parser.add_argument("--resume-prompt-sha256", help="Original prompt SHA-256 for a historical checkpoint without a saved cursor")
    parser.add_argument("--wandb-project", help="Enable online W&B logging in this project")
    parser.add_argument("--context-parallel-size", type=int, choices=(1, 2), default=1)
    parser.add_argument("--offload-timeline-reads", action="store_true", help="Render explicit non-draining timelines off the proxy loop")
    parser.add_argument("--entropy-coef", type=float, help="Override the recipe entropy regularizer")
    parser.add_argument("--router-port", type=int, default=router_options.DEFAULT_PORT)
    router_options.add_options(parser)
    options.online_options(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--print-command", action="store_true", help="Print the shell-quoted trainer command (default)")
    mode.add_argument("--run", action="store_true", help="Launch the printed command in this Python environment")
    args = parser.parse_args(argv)
    if args.last_iteration < 1:
        parser.error("--last-iteration must be a positive optimizer iteration")
    if not args.output:
        if not os.environ.get("CHECKPOINT_ROOT"):
            parser.error("Pass --output or set CHECKPOINT_ROOT to the run's checkpoint directory")
        args.output = Path(os.environ["CHECKPOINT_ROOT"]) / "diyrl"
    try:
        with args.inventory.open("rb") as stream:
            inventory = tomllib.load(stream)
        cmd = command(args, inventory)
    except KeyError as exc:
        parser.error(f"Missing inventory field {exc.args[0]} for the selected layout")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(shlex.join(cmd), flush=True)
    if args.run:
        os.execv(cmd[0], cmd)


if __name__ == "__main__":
    main()
