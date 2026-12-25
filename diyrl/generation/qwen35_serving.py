"""Launch native Qwen3.5-4B SGLang serving with reusable hybrid prefill checkpoints."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys


PRODUCTION_PREFILL_BLOCK = 512
CUDA_WIDTHS = (16, 32)
MLX_WIDTHS = (16, 32, 48, 64)
TRITON_KV_SPLITS = 8

# Profile both pools after the trainer has evicted its optimizer on GB10.
SPARK_MEMORY_FRACTION = 0.7
SPARK_MAMBA_KV_RATIO = 0.9


def token_budget(value: str) -> int | None:
    """None selects the backend-specific automatic budget."""
    return None if value == "auto" else int(value)


def mlx_decode_width(slots: int) -> int:
    """The physical decode shape stays fixed even when some slots are idle."""
    if type(slots) is not int or not 1 <= slots <= MLX_WIDTHS[-1]:
        raise ValueError("The MLX profile supports 1 through 64 active requests")
    return next(width for width in MLX_WIDTHS if width >= slots)


def verify_serving_profile(backend: str, worker_id: str, receipt: dict) -> None:
    """Require the cache and kernel settings verified for Qwen3.5-4B training rollouts."""
    if backend == "mlx":
        width = mlx_decode_width(receipt.get("slots"))
        if width > 32 and (type(receipt.get("active_token_budget")) is not int
                           or receipt["active_token_budget"] <= 0 or receipt.get("reclaim_snapshots") is not True):
            raise RuntimeError(f"Studio {worker_id} needs automatic admission and snapshot reclamation above 32 slots")
        if receipt.get("qwen35_prefill_block") != PRODUCTION_PREFILL_BLOCK or receipt.get("decode_width") != width:
            raise RuntimeError(f"Studio {worker_id} requires a verified {PRODUCTION_PREFILL_BLOCK}-token "
                               f"prefill block and decode width {width}")
    elif backend == "cuda":
        settings = receipt.get("native_settings") or {}
        if (settings.get("chunked_prefill_size") != PRODUCTION_PREFILL_BLOCK or settings.get("prefill_max_requests") != 1
                or settings.get("enable_deterministic_inference") is not False
                or receipt.get("slots") not in CUDA_WIDTHS or settings.get("cuda_graph_bs") != [receipt["slots"]]
                or settings.get("triton_attention_num_kv_splits") != TRITON_KV_SPLITS
                or settings.get("static_kv_splits") is not True
                or settings.get("max_kv_splits") != TRITON_KV_SPLITS
                or settings.get("captured_widths") != [receipt["slots"]]):
            raise RuntimeError(f"Spark {worker_id} did not verify standard CUDA prefill with one request "
                               f"per {PRODUCTION_PREFILL_BLOCK}-token block")
    else:
        raise ValueError(f"Unknown Qwen3.5-4B serving backend {backend}")


def check_model(path: Path):
    config = json.loads((path / "config.json").read_text())
    text = config.get("text_config", config)
    if any(cfg.get(k) is not None for cfg in (config, text)
           for k in ("quantization", "quantization_config", "model_file")) or (path / "hf_quant_config.json").exists():
        raise ValueError("Use the original unquantized BF16 Qwen3.5-4B weights")
    dtype = text.get("dtype", text.get("torch_dtype", config.get("dtype", config.get("torch_dtype"))))
    if dtype is not None and dtype != "bfloat16":
        raise ValueError(f"Expected BF16 model configuration, got {dtype}")
    if text.get("model_type") != "qwen3_5_text" or text.get("hidden_size") != 2560:
        raise ValueError("This serving profile expects the Qwen3.5-4B text model")


def cache_options(backend: str, block: int, slots: int, *, cuda_kernels: str | None = None):
    if block < 64 or block % 64:
        raise ValueError("The prefill block must be a positive multiple of 64 tokens")
    if backend == "mlx":
        if cuda_kernels is not None:
            raise ValueError("The CUDA kernel selection applies only to Spark serving")
        return ["--chunked-prefill-size", "-1", "--disable-overlap-schedule",
                "--mamba-radix-cache-strategy", "no_buffer"], {
            "SGLANG_MLX_HYBRID_PREFILL_STEP": str(block), "SGLANG_MLX_HYBRID_PROMPT_ONLY": "1",
            "SGLANG_MLX_HYBRID_SINGLE_ROW_DECODE": "0", "SGLANG_MLX_QWEN35_ROW_SDPA": "1",
            "SGLANG_MLX_QWEN35_DECODE_WIDTH": str(mlx_decode_width(slots)), "SGLANG_MLX_USE_CUSTOM_ROPE": "0",
            "SGLANG_MLX_FUSE_SWIGLU": "0",
        }
    if backend != "cuda":
        raise ValueError(f"Unknown serving backend {backend}")
    if slots not in CUDA_WIDTHS:
        raise ValueError(f"CUDA requires one fixed graph width from {CUDA_WIDTHS}")
    flags = ["--chunked-prefill-size", str(block), "--disable-overlap-schedule", "--no-enable-multimodal",
             "--mamba-scheduler-strategy", "no_buffer", "--attention-backend", "triton", "--cuda-graph-bs", str(slots)]
    env = {"SGLANG_DIYRL_CANONICAL_PREFILL": "1"}
    if cuda_kernels == "standard":
        env["SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS"] = "true"
        return [*flags, "--prefill-max-requests", "1",
                "--triton-attention-num-kv-splits", str(TRITON_KV_SPLITS)], env
    if cuda_kernels not in (None, "deterministic"):
        raise ValueError(f"Unknown CUDA kernel selection {cuda_kernels}")
    env.update(SGLANG_TRITON_PREFILL_TRUNCATION_ALIGN_SIZE=str(block),
               SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM="0",
               SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT="0")
    return [*flags, "--enable-deterministic-inference"], env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["mlx", "cuda"], required=True)
    parser.add_argument("--cuda-kernels", choices=["deterministic", "standard"],
                        help="Standard CUDA kernels prefill one request at a time and batch decode at the configured width. "
                             "The default deterministic kernels support per-request sampling seeds.")
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--weight-version", required=True)
    parser.add_argument("--keep-sglang-alive", action="store_true",
                        help="Enable GB10 hybrid cache release and rebuild between training phases")
    parser.add_argument("--prefill-block", type=int, required=True)
    parser.add_argument("--slots", type=int, default=16)
    parser.add_argument("--context-length", type=int, default=34816)
    parser.add_argument("--max-total-tokens", type=token_budget, default=100000,
                        help="Aggregate token limit, or auto for native CUDA hybrid cache sizing")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=30000)
    args = parser.parse_args()
    model = args.model_path.resolve()
    check_model(model)
    flags, env = cache_options(args.backend, args.prefill_block, args.slots, cuda_kernels=args.cuda_kernels)
    if args.backend == "mlx" and args.slots > 32:
        parser.error("Use diyrl.generation.worker with automatic admission for MLX widths above 32")
    if args.max_total_tokens is None and args.backend != "cuda":
        parser.error("Standalone automatic sizing requires CUDA. Use diyrl.generation.worker for MLX auto admission")
    if args.context_length <= args.prefill_block or (
        args.max_total_tokens is not None and args.max_total_tokens < args.context_length
    ):
        parser.error("Token pool must cover the context, which must exceed one prefill block")
    os.environ.update(env)
    if args.backend == "mlx":
        os.environ.update(SGLANG_USE_MLX="1", SGLANG_PLUGINS="diyrl_mlx")
        os.environ.setdefault("SGLANG_MLX_CACHE_LIMIT_GB", "4")
        from sglang.srt.environ import envs
        from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner

        if (version("sglang") != "0.5.23" or not hasattr(MlxModelRunner, "_canonical_prefill")
                or not hasattr(envs, "SGLANG_MLX_QWEN35_DECODE_WIDTH")):
            parser.error("Install the DIYRL patched SGLang 0.5.23 MLX runtime")
        flags.extend(["--mlx-enable-sampling", "--device", "mps"])
    else:
        from sglang.srt.managers.tokenizer_manager import TokenizerManager
        from sglang.srt.mem_cache.mamba_radix_cache import MambaRadixCache

        if (version("sglang") != "0.5.9"
                or getattr(MambaRadixCache, "DIYRL_PREFILL_GRID_VERSION", None) != 1
                or getattr(TokenizerManager, "DIYRL_RETRACTION_GUARD_VERSION", None) != 2):
            parser.error("Install the guarded DIYRL SGLang 0.5.9 GB10 image with retraction guard v2")
        if args.cuda_kernels == "standard" and getattr(MambaRadixCache, "DIYRL_FIXED_GRAPH_VERSION", None) != 1:
            parser.error("Standard CUDA kernels require the fixed-graph patch in the guarded DIYRL image")
        if args.max_total_tokens is None:
            flags.extend(["--mem-fraction-static", str(SPARK_MEMORY_FRACTION),
                          "--mamba-full-memory-ratio", str(SPARK_MAMBA_KV_RATIO)])
        else:
            flags.extend(["--max-mamba-cache-size", str(4 * args.slots)])
    if args.max_total_tokens is not None:
        flags.extend(["--max-total-tokens", str(args.max_total_tokens)])
    argv = [sys.executable, "-m", "sglang.launch_server", "--model-path", str(model),
            "--weight-version", args.weight_version, "--host", args.host, "--port", str(args.port),
            "--dtype", "bfloat16", "--context-length", str(args.context_length),
            "--max-running-requests", str(args.slots),
            "--skip-server-warmup", *flags]
    if args.cuda_kernels == "standard":
        return _launch_standard(argv[3:], args.keep_sglang_alive)
    if args.keep_sglang_alive:
        parser.error("Persistent Spark engines require the guarded standard CUDA profile")
    os.execv(sys.executable, argv)


def _launch_standard(args, keep_alive):
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree
    from diyrl.gb10.cuda_phaseswap import _launch_http

    try:
        if keep_alive:
            args = [*args, "--weight-loader-disable-mmap"]
        _launch_http(prepare_server_args(args), phase_swap=keep_alive)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
