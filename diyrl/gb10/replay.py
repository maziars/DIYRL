"""Fixed-batch qualification through Slime's rollout, converter and log hooks."""

import hashlib
import os
import re
from contextlib import contextmanager
from pathlib import Path

import torch


def generate(args, rollout_id, data_buffer, evaluation=False):
    from slime.utils.types import Sample

    if evaluation:
        raise ValueError("Fixed training fixtures cannot be used for evaluation")
    # A marker survives Slime's flattening. The fixture is already converted.
    return [[Sample(index=rollout_id)]]


def skip_log(*args, **kwargs):
    return True


def convert(args, samples):
    (marker,) = samples
    files = sorted(Path(os.environ["DIYRL_FIXED_BATCHES"]).glob("set_*.pt"))
    if not files:
        raise ValueError("No fixed batch fixtures found on the rollout worker")
    return torch.load(files[marker.index % len(files)], map_location="cpu", weights_only=True)


@contextmanager
def capture_step(actor, rollout_id):
    from slime.backends.megatron_utils import model

    original = model.train_one_step
    steps = []

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        steps.append(result)
        return result

    model.train_one_step = capture
    try:
        yield
    finally:
        model.train_one_step = original
    if len(steps) != 1:
        raise ValueError("A fixed fixture must describe exactly one optimizer update")
    _fingerprint(actor, rollout_id, *steps[0])


def representative_names(names):
    """Match the previous first-per-category fingerprint, including fused TE layers."""
    layers = sorted({int(m[1]) for name in names if (m := re.search(r"\.layers\.(\d+)\.", name))})
    mid = f".layers.{layers[len(layers) // 2]}." if layers else None
    categories = [("word_embeddings",), ("final_layernorm",), ("output_layer",)]
    if mid:
        categories += [(mid, "mlp", "linear_fc1"), (mid, "attention", "linear_proj")]
    result = set()
    for terms in categories:
        for name in names:
            if name.endswith("weight") and all(term in name for term in terms):
                result.add(name)
                break
    return result


@torch.no_grad()
def _fingerprint(actor, step, losses, grad_norm):
    from megatron.core import mpu

    actor.restore_masters()
    params = [(name, p) for chunk in actor.model for name, p in chunk.named_parameters()]
    selected = representative_names([name for name, _ in params])
    representatives = {}
    total = torch.zeros((), device="cuda", dtype=torch.float64)
    for name, p in params:
        total += p.float().square().sum(dtype=torch.float64)
        if name in selected:
            raw = p.contiguous().view(torch.uint8).cpu().numpy()
            representatives[name] = {"sha1": hashlib.sha1(raw).hexdigest()}
    rank = torch.distributed.get_rank()
    output = Path(os.environ["LOG_DIR"]) / "fingerprints" / f"rank{rank}_step{step}.pt"
    output.parent.mkdir(exist_ok=True)
    torch.save(
        {
            "step": step,
            "rank": rank,
            "dp_size": mpu.get_data_parallel_world_size(with_context_parallel=False),
            "n_params": len(params),
            "global_param_sq": total.item(),
            "per_param": representatives,
            "grad_norm": float(grad_norm),
            "loss": {k: float(v.mean() if torch.is_tensor(v) else v) for k, v in losses.items()},
        },
        output,
    )
