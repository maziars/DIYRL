"""Launch native Qwen3.5-4B SGLang serving with reusable hybrid prefill checkpoints."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys


PRODUCTION_PREFILL_BLOCK = 512
DECODE_WIDTH = 16

# Profile both pools after the trainer has evicted its optimizer on GB10.
SPARK_MEMORY_FRACTION = 0.7
SPARK_MAMBA_KV_RATIO = 0.9


def token_budget(value: str) -> int | None:
    """None leaves both hybrid pools to the native CUDA memory profiler."""
    return None if value == "auto" else int(value)



def verify_serving_profile(backend: str, worker_id: str, receipt: dict) -> None:
    """Require the cache and kernel settings verified for Qwen3.5-4B training rollouts."""
    if backend == "mlx":
        if receipt.get("qwen35_prefill_block") != PRODUCTION_PREFILL_BLOCK or receipt.get("decode_width") != DECODE_WIDTH:
            raise RuntimeError(f"Studio {worker_id} requires a verified {PRODUCTION_PREFILL_BLOCK}-token "
                               f"prefill block and decode width {DECODE_WIDTH}")
    elif backend == "cuda":
        settings = receipt.get("native_settings") or {}
        if (settings.get("chunked_prefill_size") != PRODUCTION_PREFILL_BLOCK or settings.get("prefill_max_requests") != 1
                or settings.get("enable_deterministic_inference") is not False):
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
    if not 1 <= slots <= DECODE_WIDTH:
        raise ValueError("This profile supports 1 through 16 active requests")
    if backend == "mlx":
        if cuda_kernels is not None:
            raise ValueError("The CUDA kernel selection applies only to Spark serving")
        return ["--chunked-prefill-size", "-1", "--disable-overlap-schedule",
                "--mamba-radix-cache-strategy", "no_buffer"], {
            "SGLANG_MLX_HYBRID_PREFILL_STEP": str(block), "SGLANG_MLX_HYBRID_PROMPT_ONLY": "1",
            "SGLANG_MLX_HYBRID_SINGLE_ROW_DECODE": "0", "SGLANG_MLX_QWEN35_ROW_SDPA": "1",
            "SGLANG_MLX_QWEN35_DECODE_WIDTH": str(DECODE_WIDTH), "SGLANG_MLX_USE_CUSTOM_ROPE": "0",
            "SGLANG_MLX_FUSE_SWIGLU": "0",
        }
    if backend != "cuda":
        raise ValueError(f"Unknown serving backend {backend}")
    if slots != DECODE_WIDTH:
        raise ValueError("The CUDA profile requires a 16-slot pool to capture a physical graph of width 16")
    flags = ["--chunked-prefill-size", str(block), "--disable-overlap-schedule", "--no-enable-multimodal",
             "--mamba-scheduler-strategy", "no_buffer", "--attention-backend", "triton", "--cuda-graph-bs", str(DECODE_WIDTH)]
    env = {"SGLANG_DIYRL_CANONICAL_PREFILL": "1"}
    if cuda_kernels == "standard":
        return [*flags, "--prefill-max-requests", "1"], env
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
                        help="Standard CUDA kernels prefill one request at a time and batch decode at width 16. "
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
    if args.max_total_tokens is None and args.backend != "cuda":
        parser.error("Automatic hybrid cache sizing requires CUDA")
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
            flags.extend(["--max-mamba-cache-size", "64"])
    if args.max_total_tokens is not None:
        flags.extend(["--max-total-tokens", str(args.max_total_tokens)])
    argv = [sys.executable, "-m", "sglang.launch_server", "--model-path", str(model),
            "--weight-version", args.weight_version, "--host", args.host, "--port", str(args.port),
            "--dtype", "bfloat16", "--context-length", str(args.context_length),
            "--max-running-requests", str(args.slots),
            "--skip-server-warmup", *flags]
    if args.keep_sglang_alive:
        if args.backend != "cuda" or args.cuda_kernels != "standard":
            parser.error("Persistent Spark engines require the guarded standard CUDA profile")
        from sglang.srt.server_args import prepare_server_args
        from sglang.srt.utils import kill_process_tree
        from diyrl.gb10.cuda_phaseswap import _launch_http

        try:
            # On GB10, SGLang's read-based loader avoids the very slow path
            # copying file-backed tensors to CUDA. It reads one HF shard at a time.
            _launch_http(prepare_server_args([*argv[3:], "--weight-loader-disable-mmap"]))
        finally:
            kill_process_tree(os.getpid(), include_parent=False)
        return
    os.execv(sys.executable, argv)


if __name__ == "__main__":
    main()
