"""Audit Qwen3.5 text-serving runtime requirements, imports and selected extras."""

import argparse
import ctypes
import hashlib
import importlib
from importlib import metadata
import json
from pathlib import Path
import platform
import sys

from packaging.requirements import Requirement
from packaging.tags import parse_tag, sys_tags
from packaging.utils import canonicalize_name


def verify_dependencies(root):
    """Check the full role closure, including extras introduced by dependencies."""
    pending = [Requirement(root)]
    seen = set()
    versions = {}
    while pending:
        requirement = pending.pop()
        name = canonicalize_name(requirement.name)
        package = metadata.distribution(name)
        versions[name] = package.version
        if not requirement.specifier.contains(package.version, prereleases=True):
            raise ValueError(f"{requirement} disagrees with installed {package.version}")
        for extra in sorted(requirement.extras | {""}):
            if (name, extra) in seen:
                continue
            seen.add((name, extra))
            provided = package.metadata.get_all("Provides-Extra", [])
            if extra and canonicalize_name(extra) not in {canonicalize_name(value) for value in provided}:
                raise ValueError(f"{name} does not declare requested extra {extra!r}")
            for spec in package.requires or []:
                child = Requirement(spec)
                if not child.marker or child.marker.evaluate({"extra": extra}):
                    pending.append(child)
    encoded = json.dumps(versions, sort_keys=True).encode()
    return {"package_count": len(versions), "closure_sha256": hashlib.sha256(encoded).hexdigest()}


def check_mac(source):
    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    modules = ["sglang.srt.hardware_backend.mlx.model_runner", "sglang.srt.hardware_backend.mlx.tp_worker",
               "sglang.srt.hardware_backend.mlx.kv_cache.auxiliary_state", "mlx_lm.models.qwen3_5",
               "sglang.srt.entrypoints.openai.serving_responses", "diyrl.generation.mlx_reload"]
    for name in modules:
        module = importlib.import_module(name)
        if name.startswith("sglang.") and not Path(module.__file__).resolve().is_relative_to(source / "python"):
            raise ValueError(f"{name} loaded outside the verified patched source")
    from sglang.srt.environ import envs

    expected = {
        "SGLANG_MLX_HYBRID_PROMPT_ONLY": True, "SGLANG_MLX_HYBRID_PREFILL_STEP": 64,
        "SGLANG_MLX_HYBRID_SINGLE_ROW_DECODE": False, "SGLANG_MLX_QWEN35_ROW_SDPA": True,
        "SGLANG_MLX_QWEN35_DECODE_WIDTH": 16, "SGLANG_MLX_USE_CUSTOM_ROPE": False,
    }
    flags = {name: getattr(envs, name).get() for name in expected}
    if flags != expected:
        raise ValueError(f"Patched MLX profile options differ from the install smoke: {flags}")
    plugins = metadata.entry_points(group="sglang.srt.plugins", name="diyrl_mlx")
    if len(plugins) != 1 or not callable(next(iter(plugins)).load()):
        raise ValueError("DIYRL MLX reload plugin is unavailable")
    return {"imports": modules, "flags": flags, "plugin": next(iter(plugins)).value}


def check_cuda(guarded):
    sglang = metadata.version("sglang")
    if guarded and sglang != "0.5.9":
        raise ValueError("The guarded CUDA profile requires SGLang 0.5.9")
    markers = {}
    modules = ["torch", "triton", "flashinfer", "sglang.srt.models.qwen3_5",
               "sglang.srt.managers.scheduler", "sglang.srt.layers.attention.triton_backend"]
    if sglang == "0.5.9":
        modules.append("sglang.srt.layers.attention.fla.fused_gdn_gating")
    elif sglang == "1.0.0":
        modules.append("sglang.srt.layers.attention.linear.gdn_backend")
    else:
        raise ValueError(f"Unsupported CUDA SGLang version {sglang}")
    for name in modules:
        importlib.import_module(name)
    if sglang == "0.5.9":
        from sglang.srt.mem_cache.mamba_radix_cache import MambaRadixCache
        from sglang.srt.server_args import ServerArgs
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        path = ["--model-path", "/unused"]
        if [parser.parse_args(path + flags).enable_multimodal for flags in (
            [], ["--enable-multimodal"], ["--no-enable-multimodal"]
        )] != [None, True, False]:
            raise ValueError("The default, vision and text-only SGLang CLI modes disagree")
        if getattr(MambaRadixCache, "DIYRL_PREFILL_GRID_VERSION", None) != 1:
            raise ValueError("Missing canonical prefill grid patch")
        if guarded:
            from sglang.srt.managers.tokenizer_manager import TokenizerManager
            markers = {
                "fixed_graph": getattr(MambaRadixCache, "DIYRL_FIXED_GRAPH_VERSION", None),
                "retraction_guard": getattr(TokenizerManager, "DIYRL_RETRACTION_GUARD_VERSION", None),
            }
            if markers != {"fixed_graph": 1, "retraction_guard": 2}:
                raise ValueError(f"Missing guarded CUDA serving build: {markers}")
    package = metadata.distribution("nvidia-cusparselt-cu13")
    path = next(package.locate_file(file) for file in package.files if file.name == "libcusparseLt.so.0")
    ctypes.CDLL(str(path))
    wheel = package.read_text("WHEEL")
    tags = set().union(*(parse_tag(line[5:]) for line in wheel.splitlines() if line.startswith("Tag: ")))
    if not tags.intersection(sys_tags()):
        raise ValueError("Installed cuSPARSELt wheel tag is incompatible")
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    return {**markers, "imports": modules, "cusparselt_library_sha256": sha, "wheel_tags": sorted(map(str, tags))}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=["mac", "cuda", "cuda-guarded"])
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    os_name, arch = platform.system(), platform.machine()
    if args.role == "mac":
        if (os_name, arch) != ("Darwin", "arm64") or not args.source:
            parser.error("mac requires native Apple Silicon and --source PATCHED_SGLANG")
        extra, checks = "sglang[srt_mps]", check_mac(args.source.resolve())
    else:
        if (os_name, arch) != ("Linux", "aarch64"):
            parser.error("cuda requires Linux ARM64")
        extra, checks = "sglang", check_cuda(args.role == "cuda-guarded")
    print(json.dumps({"os": os_name, "architecture": arch, "python": platform.python_version(),
                      "sglang": metadata.version("sglang"), "requirement": extra,
                      **verify_dependencies(extra), **checks}, indent=2))
