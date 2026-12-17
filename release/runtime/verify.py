"""Verify an installed Spark trainer image and its mounted DIYRL source checkout."""

import argparse
import hashlib
import importlib
import json
import os
import platform
import sys
from importlib.metadata import PackageNotFoundError, distribution, version
from importlib.util import find_spec
from pathlib import Path


VERSIONS = {
    "torch": "2.11.0a0+a6c236b9fd.nv26.3.46836102",
    "ray": "2.54.0",
    "transformers": "5.3.0",
    "sglang": "0.5.9",
    "sgl-kernel": "0.3.21",
    "transformer-engine": "2.10.0+769ed778",
    "flash-attn": "2.7.4.post1+git5231d95fe1.45164347",
    "torch-memory-saver": "0.0.9",
    "flash-linear-attention": "0.5.2",
    "textworld": "1.7.0",
    "alfworld": "0.4.2",
    "fast-downward-textworld": "20.6.4",
    "jericho": "3.3.1",
}

FILES = {
    ("sglang", "sglang/srt/layers/attention/vision.py"):
        "da6bec0e37a98fb263510436bad92fe4f1eb9aa707b52b99bcdbd3384debdd9f",
    ("flash-linear-attention", "fla/ops/gated_delta_rule/chunk.py"):
        "fd4e01dc22a8c139c2a6eb61e47ae472a50322e4b4fff006cc5039a4602b310e",
    ("transformer-engine", "transformer_engine/pytorch/attention/dot_product_attention/utils.py"):
        "c1deca742198ec4dc94588b720e70aad1945c820387dce43343959a07f579ac0",
    ("torch-memory-saver", "torch_memory_saver/entrypoint.py"):
        "ca80ef38812f3656bd13a6888e603f0b0d2b68ad56f0fea60a1d05312624ed90",
}

# The marked Python files have the same executable code as rc3. Keep each
# release's exact digests so a checkout can verify either installed image.
FILES_WITH_NOTICES = {
    ("sglang", "sglang/srt/layers/attention/vision.py"):
        "cf524fc4e737d80f080b6e6fae944a2cdd354717562f197e6911ba7b2e4bffd7",
    ("transformer-engine", "transformer_engine/pytorch/attention/dot_product_attention/utils.py"):
        "1c9232e0e9852f928ea1a16504076b04721967a0d41208a0f9e1d7390b8ecf6a",
    ("torch-memory-saver", "torch_memory_saver/entrypoint.py"):
        "58c231ab38339d54b379d007dc047b12b098d708fd14ef5e33023ae3e79fdc72",
}


def verify_text_profile(doc_dir):
    lock = set(Path(__file__).with_name("requirements-arm64.txt").read_text().splitlines())
    for name in ("fast-downward-textworld", "jericho"):
        archive = doc_dir / "sources" / f"{name.replace('-', '_')}-{VERSIONS[name]}.tar.gz"
        with archive.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if f"{name}=={VERSIONS[name]} --hash=sha256:{digest}" not in lock:
            raise ValueError(f"Source archive differs from the trainer lock: {archive.name}")
    try:
        distribution("decord2")
    except PackageNotFoundError:
        pass
    else:
        raise ValueError("The text trainer includes the decord2 video wheel")
    if find_spec("decord") is not None:
        raise ValueError("The text trainer includes the decord video module")


def verify_flash_attention(torch):
    from transformer_engine.pytorch.attention import DotProductAttention

    # Qwen3.5's 256-wide heads exercise the SM 12.1 FlashAttention dispatch.
    attention = DotProductAttention(8, 256, num_gqa_groups=2, attention_dropout=0.0,
                                    qkv_format="thd", attn_mask_type="padding_causal", layer_number=1)
    q, k, v = [torch.randn(16, heads, 256, device="cuda", dtype=torch.bfloat16, requires_grad=True)
               for heads in (8, 2, 2)]
    offsets = torch.tensor([0, 8, 16], device="cuda", dtype=torch.int32)
    output = attention(q, k, v, cu_seqlens_q=offsets, cu_seqlens_kv=offsets, max_seqlen_q=8, max_seqlen_kv=8)
    output.float().square().mean().backward()
    if not all(torch.isfinite(tensor).all().item() for tensor in (output, q.grad, k.grad, v.grad)):
        raise ValueError("FlashAttention returned non-finite output or gradients")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkout", required=True, type=Path, help="DIYRL checkout with both submodules")
    parser.add_argument("--gpu", action="store_true", help="run a packed BF16 FlashAttention forward and backward on GB10")
    args = parser.parse_args()
    if (sys.platform, platform.machine(), sys.version_info[:2]) != ("linux", "aarch64", (3, 12)):
        parser.exit(1, "Expected the Linux ARM64 CPython 3.12 trainer image\n")
    if args.gpu:
        # Match Megatron's --attention-backend flash. Set these before TE is imported.
        os.environ.update(NVTE_FLASH_ATTN="1", NVTE_FUSED_ATTN="0", NVTE_UNFUSED_ATTN="0")

    actual = {name: version(name) for name in VERSIONS}
    for name, expected in VERSIONS.items():
        if actual[name] != expected:
            parser.exit(1, f"Expected {name} {expected}, found {actual[name]}\n")
    doc_dir = Path("/usr/share/doc/diyrl-trainer")
    has_source_bundle = (doc_dir / "text-sources.md").is_file()
    files = FILES
    if has_source_bundle:
        verify_text_profile(doc_dir)
        files = FILES | FILES_WITH_NOTICES
    for (package, filename), digest in files.items():
        path = distribution(package).locate_file(filename)
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            parser.exit(1, f"Unexpected contents of {package}/{filename}\n")

    checkout = args.checkout.resolve()
    roots = {"diyrl": checkout, "dressage": checkout / "upstream/dressage", "slime": checkout / "upstream/slime"}
    sys.path[:0] = [str(root) for root in roots.values()]
    for name, root in roots.items():
        module = importlib.import_module(name)
        if not Path(module.__file__).resolve().is_relative_to(root / name):
            parser.exit(1, f"{name} was not imported from {root}\n")

    import torch
    from megatron.training import arguments
    import megatron.core
    from diyrl.gb10 import compat

    if megatron.core.__version__ != "0.16.0rc0":
        parser.exit(1, f"Unexpected Megatron Core {megatron.core.__version__}\n")
    for relative in compat.SOURCE:
        compat.check(relative)

    for name in ("ray", "sglang.srt.server_args", "flash_attn_2_cuda", "transformer_engine.pytorch",
                 "transformers", "textworld", "alfworld", "diyrl.train",
                 "dressage.proxy.tito", "slime.utils.arguments", "mbridge", "diyrl.gb10.actor",
                 "diyrl.long_context.spec"):
        importlib.import_module(name)
    report = {"packages": actual, "megatron_training": arguments.__file__,
              "image_profile": "gb10-rc4" if has_source_bundle else "gb10-rc3"}
    if args.gpu:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
            parser.exit(1, "Expected a visible compute capability 12.1 GPU\n")
        from diyrl.long_context import gate_norm

        gate_norm.bindings()
        report["fla_gated_norm"] = "verified source and both static launch configurations"
        verify_flash_attention(torch)
        report["gpu"] = torch.cuda.get_device_name()
        report["flash_attention_bf16_256"] = "forward and backward passed"
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
