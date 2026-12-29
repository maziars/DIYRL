"""Run the ALFWorld trainer with pinned Dressage and Slime."""

import argparse
import asyncio
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, build_opener
import uuid

from diyrl.profiles import PROFILES, QWEN35, QWEN35_4B, slime_model_arguments
from diyrl.long_context import options
from diyrl.generation import router_options
from diyrl.generation.config import SPARK_PHASE_TIMEOUT
from diyrl.generation.pipeline import CHECKPOINT_CADENCES


ROOT = Path(__file__).resolve().parents[1]
DRESSAGE = ROOT / "upstream/dressage"
SLIME = ROOT / "upstream/slime"
ROLLOUT_SEED = 42


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hf-checkpoint", required=True, type=Path)
    parser.add_argument("--megatron-checkpoint", required=True, type=Path)
    parser.add_argument("--prompt-data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="New directory for this run")
    parser.add_argument("--model", choices=PROFILES, default=QWEN35)
    parser.add_argument("--trainer-nodes", type=int, choices=(1, 2), default=1)
    parser.add_argument("--last-iteration", type=int, default=1)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--resume-prompt-sha256", help="Restore the cursor for this hash of the original prompt data")
    parser.add_argument("--expected-initial-policy", type=Path, help="Verify the loaded actor against a trusted HF export")
    parser.add_argument("--fixed-batches", type=Path, help="Directory of trusted Slime set_*.pt fixtures")
    parser.add_argument("--environment-root", type=Path, help="ALFWorld fixture root for the DIYRL episode recipe")
    parser.add_argument("--environment-worker", help="HTTP origin of an ALFWorld environment worker")
    parser.add_argument("--environment-token-file", type=Path)
    parser.add_argument("--environment-revision", default="alfworld-2.1.1")
    parser.add_argument("--generation-worker", help="HTTP origin of a Mac generation worker")
    parser.add_argument("--generation-token-file", type=Path, help="Shared token for the configured HTTP generation workers")
    parser.add_argument("--generation-request-timeout", type=float, metavar="SECONDS",
                        dest="generation_request_timeout_floor",
                        help="Minimum proxy timeout per native turn in joint Studio and Spark generation")
    schedule = parser.add_mutually_exclusive_group()
    schedule.add_argument("--rollout-mode", choices=("sync", "async"), default="sync",
                          help="Collect the batch before training, or overlap one batch on the Mac")
    schedule.add_argument("--async-rollout", dest="rollout_mode", action="store_const", const="async",
                          help="Alias for --rollout-mode async")
    parser.add_argument("--spark-generation-slots", type=int,
                        help="Generation slots per colocated Spark (two Sparks alone default to 4 each)")
    parser.add_argument("--spark-adapter", choices=("slime-ipc", "disk-sidecar"),
                        help="Use a qualified Spark serving adapter; defaults to the model profile's first choice")
    parser.add_argument("--spark-disk-workers", type=json.loads, metavar="JSON",
                        help="Sidecar origins by hostname, overriding DIYRL_CLUSTER_SPARK_DISK_WORKERS")
    parser.add_argument("--prompts-per-update", type=int)
    parser.add_argument("--samples-per-prompt", type=int)
    parser.add_argument("--rollout-response-tokens", type=int)
    parser.add_argument("--context-length", type=int)
    parser.add_argument("--env-steps", type=int)
    parser.add_argument("--save-interval", type=int)
    parser.add_argument("--keep-all-policy-exports", action="store_true",
                        help="Keep every exported Mac serving policy for offline comparisons")
    parser.add_argument("--checkpoint-cadence", choices=CHECKPOINT_CADENCES,
                        help="Count completed learner updates or reproduce an archived checkpoint convention")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-team")
    parser.add_argument("--wandb-group")
    parser.add_argument("--use-rollout-logprobs", action="store_true")
    parser.add_argument("--local-parsers", action="store_true")
    parser.add_argument("--capture-native", action="store_true", help="Save exact native generation requests and replies")
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument("--sglang-mem-fraction-static", type=float)
    parser.add_argument("--node-ip", type=ipaddress.IPv4Address, required=True, help="Ray head address")
    parser.add_argument("--dashboard-url", default="http://127.0.0.1:8265")
    parser.add_argument("--proxy-port", type=int, default=18080)
    parser.add_argument("--router-port", type=int, default=router_options.DEFAULT_PORT)
    router_options.add_options(parser)
    parser.add_argument("--context-parallel-size", type=int, choices=(1, 2), default=1)
    parser.add_argument("--offload-timeline-reads", action="store_true", help="Render explicit non-draining timelines off the proxy loop")
    options.online_options(parser)
    args = parser.parse_args()
    if args.context_parallel_size == 2:
        if args.model != QWEN35_4B or args.trainer_nodes != 2 or args.entropy_coef or args.fixed_batches:
            parser.error("Static CP requires two Sparks, Qwen3.5-4B, online rollouts and zero entropy coefficient")
    try:
        options.resolve_online(args, PROFILES[args.model])
    except ValueError as exc:
        parser.error(str(exc))
    args.async_rollout = args.rollout_mode == "async"
    if args.spark_generation_slots is None:
        args.spark_generation_slots = 4 if args.trainer_nodes == 2 and not args.generation_worker else 0
    if (args.pg_aggregation != "native" or args.pg_contract) and not (
        args.spark_generation_slots or args.generation_worker or args.use_rollout_logprobs
    ):
        parser.error("Explicit policy reductions require --use-rollout-logprobs on an unmanaged learner")
    # The 0.8B qualification profile preserves its historical dataset behavior.
    args.checkpoint_prompt_cursor = bool(args.generation_worker or args.spark_generation_slots) and args.model != QWEN35
    for setting in ("prompts_per_update", "samples_per_prompt", "rollout_response_tokens",
                    "context_length", "env_steps", "save_interval"):
        if getattr(args, setting) is None:
            setattr(args, setting, getattr(PROFILES[args.model], setting))

    if not (DRESSAGE / "dressage").is_dir() or not (SLIME / "train.py").is_file():
        parser.error("Initialize upstream/dressage and upstream/slime with git submodule update --init")
    for name in (
        "hf_checkpoint", "megatron_checkpoint", "prompt_data", "output", "resume_from", "fixed_batches",
        "environment_root", "environment_token_file", "generation_token_file",
        "expected_initial_policy",
    ):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.expanduser().resolve())
    if not (args.hf_checkpoint.is_dir() and args.megatron_checkpoint.is_dir() and args.prompt_data.is_file()):
        parser.error("Provide existing HF checkpoint, Megatron checkpoint, and prompt data paths")
    if args.output.exists():
        parser.error(f"Choose a new output directory. {args.output} already exists")
    if args.fixed_batches and not any(args.fixed_batches.glob("set_*.pt")):
        parser.error("--fixed-batches must contain Slime set_*.pt fixtures")
    if args.environment_root and not args.environment_root.is_dir():
        parser.error("--environment-root must point to the Spark's ALFWorld fixture directory")
    if args.environment_worker:
        origin = urlsplit(args.environment_worker)
        if (origin.scheme not in {"http", "https"} or not origin.hostname or origin.username is not None
                or origin.path not in {"", "/"} or origin.query or origin.fragment):
            parser.error("--environment-worker must be an HTTP origin")
        if not args.environment_root or not args.environment_token_file or not args.environment_token_file.is_file():
            parser.error("--environment-worker requires --environment-root and --environment-token-file")
    elif args.environment_token_file:
        parser.error("--environment-token-file requires --environment-worker")
    if args.generation_request_timeout_floor is not None:
        if not (math.isfinite(args.generation_request_timeout_floor) and args.generation_request_timeout_floor > 0):
            parser.error("--generation-request-timeout must be a finite positive number of seconds")
        if not args.spark_generation_slots:
            parser.error("--generation-request-timeout requires joint generation with --spark-generation-slots")
    if args.generation_worker:
        origin = urlsplit(args.generation_worker)
        if (origin.scheme not in {"http", "https"} or not origin.hostname or origin.username is not None
                or origin.path not in {"", "/"} or origin.query or origin.fragment):
            parser.error("--generation-worker must be an HTTP origin")
        if not args.generation_token_file or not args.generation_token_file.is_file():
            parser.error("--generation-worker requires --generation-token-file")
        if args.fixed_batches:
            parser.error("Mac generation requires live rollouts")
    elif args.generation_token_file and (not args.spark_generation_slots or not args.generation_token_file.is_file()):
        parser.error("--generation-token-file must name a file for the configured generation workers")
    if args.async_rollout and not args.generation_worker:
        parser.error("--async-rollout requires --generation-worker")
    if not (args.generation_worker or args.spark_generation_slots) and args.checkpoint_cadence not in (None, "slime-zero-based"):
        parser.error("Spark-only upstream Slime training uses its native slime-zero-based checkpoint cadence")
    if args.spark_generation_slots < 0:
        parser.error("--spark-generation-slots must be nonnegative")
    if args.spark_generation_slots:
        if args.fixed_batches:
            parser.error("Colocated Spark generation requires live rollouts")
        supported = PROFILES[args.model].spark_adapters
        if not supported:
            parser.error(f"{args.model} has no qualified colocated Spark serving adapter")
        adapter = args.spark_adapter or ("disk-sidecar" if args.spark_disk_workers is not None else supported[0])
        if adapter not in supported:
            parser.error(f"{args.model} has been qualified with {', '.join(supported)}; requested {adapter}")
        args.spark_adapter = adapter
    elif args.spark_adapter or args.spark_disk_workers is not None:
        parser.error("A Spark serving adapter requires --spark-generation-slots greater than zero")
    if args.spark_adapter == "disk-sidecar":
        if not args.generation_token_file:
            parser.error("Provide the Spark sidecars' shared token with --generation-token-file")
        if args.spark_disk_workers is None:
            try:
                args.spark_disk_workers = json.loads(os.environ.get("DIYRL_CLUSTER_SPARK_DISK_WORKERS", "null"))
            except ValueError as error:
                parser.error(f"Invalid JSON in DIYRL_CLUSTER_SPARK_DISK_WORKERS: {error}")
        workers = args.spark_disk_workers
        if (not isinstance(workers, dict) or len(workers) != args.trainer_nodes
                or not all(isinstance(k, str) and k and isinstance(v, str) for k, v in workers.items())):
            parser.error("Supply one hostname and HTTP origin per trainer in --spark-disk-workers or DIYRL_CLUSTER_SPARK_DISK_WORKERS")
        origins = [urlsplit(v) for v in workers.values()]
        if (any(u.scheme not in {"http", "https"} or not u.hostname or u.username is not None
                or u.path not in {"", "/"} or u.query or u.fragment for u in origins)
                or len({(u.scheme, u.hostname, u.port) for u in origins}) != len(workers)):
            parser.error("Each Spark disk worker needs a distinct HTTP origin")
        if args.spark_generation_slots > 32:
            parser.error("The current Spark sidecar supports at most 32 slots per Spark")
    elif args.spark_disk_workers is not None:
        parser.error("--spark-disk-workers requires the disk-sidecar adapter")
    router_options.validate_options(parser, args, disk_sidecar=args.spark_adapter == "disk-sidecar",
                                    hybrid=bool(args.spark_generation_slots), asynchronous=args.async_rollout,
                                    mac=bool(args.generation_worker))
    if args.expected_initial_policy and (
        not (args.generation_worker or args.spark_generation_slots) or not args.expected_initial_policy.is_dir()
    ):
        parser.error("--expected-initial-policy requires a publishing trainer and a trusted HF export directory")
    if args.trainer_nodes > 1 and not (args.generation_worker or args.spark_generation_slots):
        parser.error("Two Sparks without a Mac generator need a positive --spark-generation-slots")
    if PROFILES[args.model].compact_alfworld and not args.fixed_batches and not args.environment_root:
        parser.error("The production ALFWorld profiles require --environment-root")
    if args.prompts_per_update < 1 or args.samples_per_prompt < 2:
        parser.error("GRPO requires at least one prompt per update and two samples per prompt")
    if min(args.rollout_response_tokens, args.env_steps, args.save_interval) < 1:
        parser.error("Response tokens, environment steps, and save interval must be positive")
    if args.context_length <= args.rollout_response_tokens:
        parser.error("The context window must fit the response and prompt")
    if not 0 <= args.entropy_coef < float("inf"):
        parser.error("--entropy-coef must be finite and nonnegative")
    if args.sglang_mem_fraction_static is None:
        args.sglang_mem_fraction_static = 0.4 if args.spark_generation_slots else 0.7
    if not 0 < args.sglang_mem_fraction_static < 1:
        parser.error("--sglang-mem-fraction-static must be between 0 and 1")
    restored = 0
    if args.resume_from:
        tracker = args.resume_from / "latest_checkpointed_iteration.txt"
        try:
            restored = int(tracker.read_text().strip())
        except (OSError, ValueError):
            parser.error(f"Expected a saved optimizer iteration in {tracker}")
        if restored < 1:
            parser.error(f"Expected a positive optimizer iteration in {tracker}")
    if args.resume_prompt_sha256 and (
        not args.resume_from or not re.fullmatch(r"[0-9a-f]{64}", args.resume_prompt_sha256)
    ):
        parser.error("--resume-prompt-sha256 requires --resume-from and a lowercase SHA-256")
    args.replay_legacy_cursor = False
    if args.resume_from and args.model != QWEN35 and not args.fixed_batches:
        try:
            if (args.resume_from / "diyrl-cursors").exists():
                if not args.checkpoint_prompt_cursor:
                    parser.error("This 4B checkpoint has a saved prompt cursor. Resume live Spark generation "
                                 "with --spark-generation-slots 4 or select a Mac generation worker.")
                _validate_prompt_cursor(args, args.resume_from, restored)
            else:
                if not args.resume_prompt_sha256:
                    parser.error("Restore diyrl-cursors/ from the complete checkpoint before resuming. "
                                 "For a historical fixed-group run that did not save cursors, pass "
                                 "--resume-prompt-sha256 with the original prompt file's verified hash.")
                _validate_legacy_cursor(args, restored)
                args.replay_legacy_cursor = True
        except RuntimeError as error:
            parser.error(str(error))
    if args.last_iteration <= restored:
        parser.error(f"--last-iteration must be greater than {restored}")
    args.first_iteration = restored + 1
    if not all(0 < port <= 65535 for port in (args.proxy_port, args.router_port)):
        parser.error("Port numbers must be in the range 1–65535")
    if args.proxy_port == args.router_port:
        parser.error("The proxy and router require distinct ports")
    return args


def trainer_command(args: argparse.Namespace) -> list[str]:
    profile = PROFILES[args.model]
    model_args = slime_model_arguments(SLIME, args.model)
    cp = getattr(args, "context_parallel_size", 1)
    kl = getattr(args, "kl_loss_coef", 0.001 if cp == 1 else 0.)
    plan_rl = cp == 1 and bool(getattr(args, "dp_limits", None)) and not kl and not args.entropy_coef
    limit = args.dp_limits.pack_limit if getattr(args, "dp_limits", None) else profile.max_tokens_per_gpu
    if cp == 2:
        model_args = options.model_args(model_args)
        limit = options.budgets(args).pack_limit
    output = args.output
    generate = (
        "diyrl.environments.alfworld.generate" if args.environment_root
        else "dressage.recipes.alfworld.agent_whitebox.generate"
    )
    managed = args.generation_worker or args.spark_generation_slots
    trainer = ["-m", "diyrl.generation.trainer"] if managed else ["-m", "diyrl.gb10.driver"]
    if args.spark_generation_slots and not args.spark_disk_workers:
        placement = ["--rollout-num-gpus", str(args.trainer_nodes), "--colocate", "--offload-rollout"]
    elif managed:
        placement = ["--rollout-num-gpus", "0", "--no-offload-rollout"]
    else:
        placement = ["--rollout-num-gpus", "1", "--colocate", "--no-offload-rollout"]
    converter = (
        "diyrl.generation.rollout.convert" if args.generation_worker
        else "dressage.rollout.convert_samples.convert_samples_to_train_data"
    )
    collector = "dressage.rollout.sync_rollout.generate_rollout_sync"
    if args.spark_generation_slots:
        collector = "diyrl.generation.hybrid_rollout.collect"
        generate = "diyrl.generation.hybrid_rollout.generate"
        converter = "diyrl.generation.hybrid_rollout.convert"
    elif args.async_rollout:
        collector = "diyrl.generation.rollout.collect"
        generate = "diyrl.generation.rollout.generate"
        converter = "diyrl.generation.rollout.convert_leased"
    elif profile.compact_alfworld and not args.generation_worker:
        converter = "diyrl.environments.compact.convert"
    source = (
        "diyrl.environments.dataset.CheckpointedALFWorldDataSource" if args.checkpoint_prompt_cursor
        else "diyrl.environments.dataset.ResumedALFWorldDataSource" if args.resume_prompt_sha256
        else "dressage.rollout.data_source.DressageDataSource"
    )
    rollout_log = "dressage.rollout.log_rollout.log_rollout_data"
    if args.fixed_batches:
        collector = "diyrl.gb10.replay.generate"
        converter = "diyrl.gb10.replay.convert"
        rollout_log = "diyrl.gb10.replay.skip_log"
    command = [
        sys.executable, *trainer, *model_args,
        "--actor-num-nodes", str(args.trainer_nodes), "--actor-num-gpus-per-node", "1",
        *placement, "--num-gpus-per-node", "1", "--no-offload-train",
        "--hf-checkpoint", str(args.hf_checkpoint),
        *(["--ref-load", str(args.megatron_checkpoint)] if kl else []),
        *(["--seq-length", "262144"] if cp == 2 else []),
        "--load", str(args.resume_from or args.megatron_checkpoint),
        "--save", str(output / "train"), "--save-interval", str(args.save_interval),
        "--save-hf", str(output / "policies/rollout-{rollout_id}"),
        "--custom-megatron-init-path", ("diyrl.long_context.online.init" if cp == 2 else "diyrl.gb10.streaming_save.configure"),
        *(["--rollout-data-postprocess-path", "diyrl.long_context.online.skip_disabled_kl"]
          if cp == 2 or plan_rl else []),
        "--rollout-function-path", collector,
        "--custom-generate-function-path", generate,
        "--custom-rm-path", "dressage.reward.custom_rm.custom_rm",
        "--data-source-path", source,
        "--custom-reward-post-process-path", "dressage.training.reward_post_process.reward_post_process",
        "--custom-convert-samples-to-train-data-path", converter,
        "--custom-rollout-log-function-path", rollout_log,
        "--prompt-data", str(args.prompt_data), "--input-key", "prompt",
        "--label-key", "label", "--metadata-key", "metadata", "--rollout-shuffle",
        "--num-rollout", str(args.last_iteration + 1), "--rollout-batch-size", str(args.prompts_per_update),
        "--n-samples-per-prompt", str(args.samples_per_prompt), "--rollout-max-response-len", str(args.rollout_response_tokens),
        "--global-batch-size", str(args.prompts_per_update * args.samples_per_prompt),
        *(["--balance-data"] if cp == 1 else []),
        "--rollout-temperature", "1.0", "--rollout-top-p", "1.0",
        "--optimizer", "adam", "--lr", "1e-6", "--lr-decay-style", "constant",
        "--weight-decay", "0.01", "--adam-beta1", "0.9", "--adam-beta2", "0.98",
        "--advantage-estimator", "grpo", "--entropy-coef", str(args.entropy_coef),
        "--eps-clip", "0.2", "--eps-clip-high", "0.28", "--eps-clip-c", "10.0",
        "--tensor-model-parallel-size", "1", "--pipeline-model-parallel-size", "1",
        "--context-parallel-size", str(cp), "--expert-model-parallel-size", "1",
        "--expert-tensor-parallel-size", "1", "--recompute-granularity", "full",
        "--recompute-method", "uniform", "--recompute-num-layers", "1",
        "--use-dynamic-batch-size", "--max-tokens-per-gpu", str(limit),
        "--log-probs-chunk-size", "128" if cp == 2 else "1024",
        "--attention-dropout", "0.0", "--hidden-dropout", "0.0",
        "--attention-softmax-in-fp32", "--attention-backend", "flash",
        *(["--use-kl-loss", "--kl-loss-coef", str(kl), "--kl-loss-type", "low_var_kl"] if kl
          else ["--kl-coef", "0", "--kl-loss-coef", "0"]),
        "--accumulate-allreduce-grads-in-fp32", "--empty-unused-memory-level", "1",
        "--seed", "1234", "--rollout-seed", str(ROLLOUT_SEED),
        "--rollout-num-gpus-per-engine", "1", "--sglang-mem-fraction-static", str(args.sglang_mem_fraction_static),
        "--sglang-attention-backend", "triton", "--sglang-max-mamba-cache-size", "400",
        "--sglang-chunked-prefill-size", "4096", "--sglang-cuda-graph-max-bs", "128",
        "--sglang-context-length", str(args.context_length),
        "--sglang-router-port", str(args.router_port), "--router-policy", "cache_aware",
        "--router-max-tree-size", "4194304", "--router-eviction-interval-secs", "10",
    ]
    if slots := getattr(args, "trajectory_slots", None):
        command.extend(["--sglang-server-concurrency", str(slots)])
    if args.spark_generation_slots:
        command.extend(["--sglang-max-running-requests", str(args.spark_generation_slots)])
    if getattr(args, "pg_reducer", None):
        command.extend(["--custom-pg-loss-reducer-function-path", args.pg_reducer])
    if args.spark_generation_slots or cp == 2 or plan_rl:
        command.extend([
            "--loss-type", "custom_loss", "--custom-loss-function-path", "diyrl.generation.hybrid_metrics.policy_loss",
        ])
    if args.resume_from:
        command.append("--use-checkpoint-opt-param-scheduler")
    if managed or args.use_rollout_logprobs:
        command.append("--use-rollout-logprobs")
    if not args.fixed_batches:
        command.extend(["--save-debug-rollout-data", str(output / "rollouts/{rollout_id}.pt")])
    if args.wandb_project:
        command.extend([
            "--use-wandb", "--wandb-project", args.wandb_project,
            "--wandb-group", args.wandb_group or output.name,
        ])
        if args.wandb_team:
            command.extend(["--wandb-team", args.wandb_team])
    return command


def worker_environment(args: argparse.Namespace) -> dict[str, str]:
    python_paths = [ROOT, DRESSAGE, SLIME]
    # Older trainer images exposed Megatron through this checkout. The release
    # image installs its import path for all users, including Ray workers.
    legacy_megatron = Path("/root/Megatron-LM")
    if os.access(legacy_megatron, os.R_OK | os.X_OK):
        python_paths.append(legacy_megatron)
    environment = {
        "PYTHONPATH": os.pathsep.join(map(str, python_paths)),
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONSAFEPATH": "1",
        "HF_HUB_OFFLINE": "1",
        "LOG_DIR": str(args.output),
        "SLIME_HOST_IP": str(args.node_ip),
        "MASTER_ADDR": str(args.node_ip),
        "DRESSAGE_PROXY_URL": f"http://127.0.0.1:{args.proxy_port}",
        "DRESSAGE_REWARD_MODULES": "dressage.recipes.alfworld.reward",
        "DRESSAGE_TRAJECTORY_PAYLOAD_LOG_DIR": str(args.output / "trajectory_payload"),
        "DRESSAGE_TRAJECTORY_ERROR_LOG_DIR": str(args.output / "trajectory_errors"),
        "ALFWORLD_MAX_STEPS": str(args.env_steps),
        "ALFWORLD_MAX_EPISODE_STEPS": str(args.env_steps),
        "WANDB_MODE": "online" if args.wandb_project else "disabled",
        "DIYRL_MODEL": args.model,
        "DIYRL_SPARK_ADAPTER": args.spark_adapter or "none",
        "DIYRL_SPARK_GENERATION_SLOTS": str(args.spark_generation_slots),
        "DIYRL_RESUMING": "1" if args.resume_from else "0",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:False",
        "CUDA_DEVICE_MAX_CONNECTIONS": "1",
        "NCCL_IB_DISABLE": "1",
        "NCCL_CUMEM_ENABLE": "0",
        "NCCL_NVLS_ENABLE": "0",
        "USE_CHUNKED_LOGPROB": "0" if args.entropy_coef else "1",
        "CHUNKED_LOGPROB_CHUNK_SIZE": "1024",
        "CHUNKED_LOGPROB_FP32_MATMUL": "0",
        "USE_VIRTUAL_REF": "1",
        "DIYRL_FIXED_BATCHES": str(args.fixed_batches or ""),
    }
    if getattr(args, "context_parallel_size", 1) == 2:
        for key in ("NCCL_IB_DISABLE", "NCCL_IB_HCA"):
            if key in os.environ:
                environment[key] = os.environ[key]
        environment.update(DIYRL_GDN=args.gdn, DIYRL_RESIDENT_TOKENS=str(args.resident_tokens_per_gpu),
                           DIYRL_EVICTED_TOKENS=str(args.evicted_tokens_per_gpu),
                           DIYRL_OPTIMIZER_EVICTION=args.optimizer_eviction,
                           CHUNKED_LOGPROB_CHUNK_SIZE="128", USE_VIRTUAL_REF="0")
    if getattr(args, "dp_limits", None):
        environment.update(DIYRL_DP_LIMITS=json.dumps(vars(args.dp_limits)),
                           DIYRL_SEGMENT_LIMIT=str(args.max_training_sequence_length),
                           DIYRL_OVERLENGTH=args.overlength_policy)
    if getattr(args, "context_parallel_size", 1) == 2 or getattr(args, "dp_limits", None):
        environment.update(DIYRL_SKIP_ZERO=str(int(getattr(args, "skip_zero_gradient", False))),
                           DIYRL_PG_AGGREGATION=getattr(args, "pg_aggregation", "native"),
                           DIYRL_PG_DIVISOR=str(getattr(args, "pg_divisor", None) or ""),
                           DIYRL_PG_CONTRACT=getattr(args, "pg_contract", None) or "")
    if args.environment_root:
        environment.update(
            DIYRL_ENVIRONMENT_ROOT=str(args.environment_root),
            DIYRL_ENVIRONMENT_REVISION=args.environment_revision,
            DIYRL_ENVIRONMENT_WORKER=args.environment_worker or "",
        )
    if args.environment_worker:
        # Ray's worker environment is recorded in run.json. Pass only the mounted file path.
        environment["DIYRL_ENVIRONMENT_TOKEN_FILE"] = str(args.environment_token_file)
    if args.generation_worker or args.spark_generation_slots:
        environment["DIYRL_ROLLOUT_SCHEDULE"] = "async" if args.async_rollout else "sync"
        environment["DIYRL_CHECKPOINT_CADENCE"] = args.checkpoint_cadence or "completed-iteration"
        environment["DIYRL_MAC_GENERATION_SLOTS"] = str(args.mac_generation_slots)
        if args.keep_all_policy_exports:
            environment["DIYRL_KEEP_ALL_POLICY_EXPORTS"] = "1"
        environment["DIYRL_GENERATION_WORKER"] = args.generation_worker or ""
        environment["DIYRL_GENERATION_TOKEN_FILE"] = str(args.generation_token_file)
        environment["DIYRL_GENERATION_ACTIVATION_TIMEOUT"] = str(args.generation_activation_timeout)
        environment["DIYRL_TRAJECTORY_TIMEOUT"] = str(args.trajectory_timeout)
        proxy_timeout = args.generation_request_timeout + 15
        if args.spark_generation_slots:
            proxy_timeout += args.generation_activation_timeout
        environment["DIYRL_PROXY_TIMEOUT"] = str(proxy_timeout)
    if args.spark_disk_workers:
        environment.update(
            DIYRL_SPARK_DISK_WORKERS=json.dumps(args.spark_disk_workers, sort_keys=True),
            DIYRL_GENERATION_ADMISSION=args.generation_admission,
            DIYRL_SMG_MAC_ADDRESSES=str(args.smg_mac_addresses if args.hybrid_router == "smg" else 0),
            DIYRL_MAC_WORKER_ID=args.mac_worker_id if args.generation_worker else "",
        )
    if args.resume_prompt_sha256:
        environment["DIYRL_RESUME_PROMPT_SHA256"] = args.resume_prompt_sha256
    if args.replay_legacy_cursor:
        environment["DIYRL_REPLAY_LEGACY_CURSOR"] = "1"
    if args.expected_initial_policy:
        environment["DIYRL_EXPECTED_INITIAL_POLICY"] = str(args.expected_initial_policy)
    if args.trainer_nodes > 1:
        # Let Slime resolve each local interface. Accelerator rank zero is on the Ray head.
        environment.pop("SLIME_HOST_IP")
        for name in ("NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME", "TP_SOCKET_IFNAME"):
            if value := os.environ.get(name):
                environment[name] = value
    return environment


def check_environment_worker(args: argparse.Namespace) -> int | None:
    if not args.environment_worker or args.fixed_batches:
        return
    import httpx

    token = args.environment_token_file.read_text().strip()
    if not token:
        raise ValueError("The environment token file is empty")
    try:
        response = httpx.get(
            f"{args.environment_worker.rstrip('/')}/status", headers={"Authorization": f"Bearer {token}"},
            timeout=5, trust_env=False,
        )
        status = response.raise_for_status().json()
    except (httpx.HTTPError, ValueError) as error:
        raise RuntimeError("Could not reach the configured environment worker") from error
    if status.get("dataset_revision") != args.environment_revision or status.get("environment_slots", 0) < 1:
        raise RuntimeError("The environment worker must offer ALFWorld slots for the configured dataset revision")
    return status["environment_slots"]


def generation_request_timeout(studio_timeout: float, requested_floor: float | None) -> float:
    if not math.isfinite(studio_timeout) or studio_timeout <= 0:
        raise ValueError("The Studio must report a finite positive generation timeout")
    return max(studio_timeout + 15, requested_floor or 0)


def proxy_command(args: argparse.Namespace) -> list[str]:
    if args.spark_generation_slots:
        command = [
            "-m", "diyrl.generation.hybrid_pool", *router_options.proxy_arguments(args),
            "--token-file", str(args.generation_token_file),
            "--request-timeout", str(args.generation_request_timeout),
            "--admission-timeout", str(args.generation_activation_timeout),
            "--trajectory-timeout", str(args.trajectory_timeout),
        ]
        if args.generation_worker:
            command.extend(["--worker", args.generation_worker])
    elif args.generation_worker:
        command = [
            "-m", "diyrl.generation.proxy", "--worker", args.generation_worker,
            "--token-file", str(args.generation_token_file),
            "--published", str(args.output / "published-policy.json"),
            "--request-timeout", str(args.generation_request_timeout),
        ]
        if args.async_rollout:
            command.append("--trajectory-leases")
    else:
        command = ["-m", "diyrl.gb10.proxy", "--router-url", f"http://{args.node_ip}:{args.router_port}"]
        if args.local_parsers:
            command.append("--local-parsers")
    if args.capture_native:
        command.extend(["--capture-native", str(args.output / "native-rollout.jsonl")])
    return [
        sys.executable, *command, "--checkpoint", str(args.hf_checkpoint), "--port", str(args.proxy_port),
        "--model", args.model, "--context-length", str(args.context_length),
    ]


def wait_for_proxy(proxy: subprocess.Popen, base: str, log: Path) -> None:
    # Keep loopback traffic independent of shell HTTP proxy settings.
    opener = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + 60
    while proxy.poll() is None and time.monotonic() < deadline:
        try:
            with opener.open(f"{base}/health", timeout=2):
                return
        except (URLError, TimeoutError):
            time.sleep(0.2)
    raise RuntimeError(f"Dressage proxy failed to start. See {log}")


async def stream_logs(client, submission_id: str) -> None:
    async for lines in client.tail_job_logs(submission_id):
        print(lines, end="", flush=True)


def _validate_legacy_cursor(args, iteration):
    """Allow replay only for a native checkpoint that identifies a known replay-only source."""
    import torch

    common = args.resume_from / f"iter_{iteration:07d}" / "common.pt"
    try:
        saved = torch.load(common, map_location="cpu", weights_only=False)
        settings = vars(saved["args"])
    except (OSError, KeyError, TypeError, ValueError) as error:
        raise RuntimeError(f"Cannot verify the historical rollout setup in {common}") from error
    sources = {"dressage.rollout.data_source.DressageDataSource", "diyrl.environments.dataset.ResumedALFWorldDataSource"}
    collectors = {"dressage.rollout.sync_rollout.generate_rollout_sync", "diyrl.generation.rollout.collect",
                  "diyrl.generation.hybrid_rollout.collect"}
    expected = {"rollout_batch_size": args.prompts_per_update, "n_samples_per_prompt": args.samples_per_prompt,
                "rollout_seed": ROLLOUT_SEED, "rollout_shuffle": True, "rollout_global_dataset": True}
    source = settings.get("data_source_path")
    if source not in sources:
        raise RuntimeError(f"This checkpoint requires its saved rollout cursor at {args.resume_from}/diyrl-cursors")
    # Every DIYRL launcher revision records an output capture for live rollouts
    # and omits it for the fixed-batch Slime path, which bypasses the data source.
    if settings.get("load_debug_rollout_data") or not settings.get("save_debug_rollout_data"):
        raise RuntimeError("Historical prompt replay requires a live rollout capture in the checkpoint "
                           "settings. Fixed batches and loaded rollout samples do not advance the prompt cursor.")
    if source == "dressage.rollout.data_source.DressageDataSource" and (
        not settings.get("load") or settings["load"] != settings.get("ref_load")
    ):
        # The old no-op loader reset to prompt zero on resume, regardless of optimizer iteration.
        raise RuntimeError("Cannot reconstruct an exact prompt cursor for this historical run. Its no-op "
                           "data source must have started from the original reference checkpoint for replay.")
    if (saved.get("iteration") != iteration or settings.get("rollout_function_path") not in collectors
            or any(settings.get(k) != value for k, value in expected.items())):
        raise RuntimeError("The archived fixed-group rollout settings must match before replaying a legacy cursor")
    with args.prompt_data.open("rb") as data:
        if hashlib.file_digest(data, "sha256").hexdigest() != args.resume_prompt_sha256:
            raise RuntimeError("The prompt file differs from the archived run")


def _validate_prompt_cursor(args, checkpoint_root, iteration):
    path = checkpoint_root / "diyrl-cursors" / f"rollout-{iteration}.json"
    try:
        record = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Expected a readable ALFWorld prompt cursor at {path}") from exc

    prompt_hash = hashlib.sha256()
    size = 0
    with args.prompt_data.open("rb") as stream:
        for line in stream:
            prompt_hash.update(line)
            if line.strip():
                try:
                    json.loads(line)
                except json.JSONDecodeError:
                    # The pinned Dressage text reader skips malformed JSONL rows.
                    continue
                size += 1
    digest = prompt_hash.hexdigest()
    source = {"prompt_sha256": digest, "dataset_size": size, "shuffle": True, "seed": ROLLOUT_SEED,
              "samples_per_prompt": args.samples_per_prompt, "prompts_per_update": args.prompts_per_update}
    if (not size or not isinstance(record, dict) or record.get("source") != source
            or (args.resume_prompt_sha256 and args.resume_prompt_sha256 != digest)):
        raise RuntimeError(f"ALFWorld cursor does not match the prompt file and sampling configuration: {path}")

    # Each trained update consumes one complete prompt batch. Retries reuse the same prompts.
    groups = iteration * args.prompts_per_update
    epoch, offset = divmod(groups - 1, size)
    expected = {"rollout_id": iteration, "group_index": groups, "sample_index": groups * args.samples_per_prompt,
                "epoch": epoch, "offset": offset + 1}
    if any(type(record.get(k)) is not int or record[k] != value for k, value in expected.items()):
        raise RuntimeError(f"ALFWorld cursor does not point to the next prompt after update {iteration}: {path}")


def validate_outputs(args: argparse.Namespace) -> None:
    tracker = args.output / "train/latest_checkpointed_iteration.txt"
    if not tracker.is_file() or tracker.read_text().strip() != str(args.last_iteration):
        raise RuntimeError(f"Expected checkpoint iteration {args.last_iteration} in {tracker}")
    if args.checkpoint_prompt_cursor:
        _validate_prompt_cursor(args, args.output / "train", args.last_iteration)
    policy = args.output / f"policies/rollout-{args.last_iteration}"
    if not any(policy.glob("*.safetensors")):
        raise RuntimeError(f"Expected a saved HF policy in {policy}")
    if args.fixed_batches:
        for step in range(args.first_iteration, args.last_iteration + 1):
            fingerprint = args.output / f"fingerprints/rank0_step{step}.pt"
            if not fingerprint.is_file():
                raise RuntimeError(f"Expected fixed-batch fingerprint {fingerprint}")


def main() -> int:
    args = arguments()
    if args.spark_generation_slots and not args.generation_token_file:
        # The IPC controller and Dressage collector both run on the Ray head.
        # Keep their loopback credential outside the run manifest and artifacts.
        with tempfile.NamedTemporaryFile(mode="w", prefix="diyrl-controller-") as token:
            token.write(secrets.token_urlsafe(32))
            token.flush()
            args.generation_token_file = Path(token.name)
            return run(args)
    return run(args)


def configure_worker_capacity(args: argparse.Namespace) -> None:
    environment_slots = check_environment_worker(args)
    args.mac_generation_slots = 0
    if args.generation_worker:
        from diyrl.generation.publish import worker_client

        with worker_client(args.generation_worker, args.generation_token_file) as worker:
            status = worker.get("/status", timeout=5).raise_for_status().json()
        if status["context_length"] < args.context_length or status["slots"] < 1:
            raise RuntimeError(f"The Mac worker needs a generation slot and context length {args.context_length}")
        if status.get("weight_reload") != "in_place":
            raise RuntimeError("Start the DIYRL Mac worker with the installed SGLang reload plugin")
        if status.get("reload_failed"):
            raise RuntimeError("The Mac generation worker needs recovery after a failed reload")
        if args.spark_disk_workers:
            args.mac_worker_id = status.get("worker_id")
            if not args.mac_worker_id or args.mac_worker_id in args.spark_disk_workers:
                raise RuntimeError("The Studio must report a distinct physical worker ID")
        args.mac_generation_slots = status["slots"]
        args.generation_activation_timeout = status["trajectory_activation_timeout"]
        args.trajectory_timeout = status["trajectory_timeout"]
        args.generation_request_timeout = generation_request_timeout(
            status["generation_timeout"], args.generation_request_timeout_floor,
        )
    elif args.spark_generation_slots:
        args.generation_activation_timeout = SPARK_PHASE_TIMEOUT
        args.trajectory_timeout = SPARK_PHASE_TIMEOUT
        args.generation_request_timeout = max(SPARK_PHASE_TIMEOUT + 15, args.generation_request_timeout_floor or 0)
    args.trajectory_slots = environment_slots
    if args.generation_worker or args.spark_generation_slots:
        generation_slots = args.mac_generation_slots + args.trainer_nodes * args.spark_generation_slots
        args.trajectory_slots = min(generation_slots, environment_slots) if environment_slots else generation_slots


def run(args: argparse.Namespace) -> int:
    configure_worker_capacity(args)
    from ray.job_submission import JobStatus, JobSubmissionClient

    command = trainer_command(args)
    worker_env = worker_environment(args)
    runtime = {"env_vars": worker_env, "worker_process_setup_hook": "diyrl.gb10.install"}
    submission_id = f"diyrl-{uuid.uuid4().hex[:12]}"
    client = JobSubmissionClient(args.dashboard_url)

    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", args.proxy_port))
    args.output.mkdir(parents=True)
    start_proxy = proxy_command(args)
    (args.output / "run.json").write_text(
        json.dumps({
            "offload_timeline_reads": args.offload_timeline_reads,
            "trainer": command, "proxy": start_proxy, "ray_runtime": runtime, "job_id": submission_id,
        }, indent=2) + "\n"
    )
    proxy_log = args.output / "proxy.log"
    from diyrl.gb10.timeline import proxy_env

    with proxy_env(worker_env, DRESSAGE, args.offload_timeline_reads) as proxy_vars, proxy_log.open("w") as stream:
        proxy = subprocess.Popen(
            start_proxy,
            cwd=args.output, env={**os.environ, **proxy_vars}, stdout=stream, stderr=subprocess.STDOUT,
        )
        try:
            wait_for_proxy(proxy, worker_env["DRESSAGE_PROXY_URL"], proxy_log)
            try:
                client.submit_job(
                    entrypoint=f"cd {shlex.quote(str(args.output))} && exec {shlex.join(command)}",
                    runtime_env=runtime,
                    submission_id=submission_id,
                )
                asyncio.run(stream_logs(client, submission_id))
                status = client.get_job_status(submission_id)
                if status in (JobStatus.PENDING, JobStatus.RUNNING):
                    raise RuntimeError(f"Log streaming ended while Ray job {submission_id} was {status}")
            except (Exception, KeyboardInterrupt):
                try:
                    client.stop_job(submission_id)
                except Exception as error:
                    print(f"Could not stop Ray job {submission_id}: {error}", file=sys.stderr)
                raise
            if status != JobStatus.SUCCEEDED:
                print(client.get_job_info(submission_id).message, file=sys.stderr)
                return 1
            validate_outputs(args)
            return 0
        finally:
            proxy.terminate()
            try:
                proxy.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proxy.kill()
                proxy.wait()


if __name__ == "__main__":
    sys.exit(main())
