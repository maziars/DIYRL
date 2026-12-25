"""Freeze additive policy-loss weights before selecting learner work."""

from collections import Counter
from dataclasses import dataclass
import math
from typing import Mapping

import torch


@dataclass(frozen=True)
class Reduction:
    """A reviewed objective's declaration for a single, complete logical update.

    'native' preserves the existing reducer (including Dressage's prompt weights).
    A custom native reducer must itself be additive across arbitrary repacking.
    """
    mode: str = "native"
    divisor: float | None = None
    weights: Mapping | None = None
    final_at_conversion: bool = False


def prepare_update(rollout_ids, target_counts, *, reduction="rollout", divisor=None, weights=None):
    """Per-segment multipliers before Slime's *original* outer division by N."""
    totals = Counter()
    for rid, count in zip(rollout_ids, target_counts, strict=True):
        if type(count) is not int or count < 0:
            raise ValueError("Expected nonnegative integer target counts")
        totals[rid] += count
    n = len(totals)
    if not n or reduction not in ("rollout", "fixed", "token", "weighted"):
        raise ValueError("Expected a nonempty update and a supported reduction")
    if (reduction == "fixed") != (divisor is not None) or (reduction == "weighted") != (weights is not None):
        raise ValueError("Only fixed uses a divisor and only weighted accepts rollout weights")
    if reduction == "fixed":
        if not math.isfinite(divisor) or divisor <= 0:
            raise ValueError("The fixed loss divisor must be finite and positive")
        scale = torch.tensor(1 / divisor, dtype=torch.float32)
        if not torch.isfinite(scale) or scale <= 0:
            raise ValueError("The fixed loss scale must fit FP32")
        return (1 / divisor,) * len(rollout_ids)
    if reduction == "token":
        count = sum(totals.values())
        if not count:
            raise ValueError("Token mean is undefined without eligible tokens")
        return (n / count,) * len(rollout_ids)
    if weights is None:
        weights = dict.fromkeys(totals, 1.)
    if set(weights) != set(totals) or any(not math.isfinite(w) or w < 0 for w in weights.values()):
        raise ValueError("Supply one finite, nonnegative weight per original rollout")
    total = sum(weights.values())
    if not math.isfinite(total) or not total:
        raise ValueError("The sum of rollout weights must be positive and finite")
    return tuple(n * (weights[rid] / total) / max(1, totals[rid]) for rid in rollout_ids)


def reduce_pack(coefficients, original_indices, local_losses, local_masks):
    """Sum local contributions, retaining the autograd edge on an empty CP shard."""
    terms = []
    for i, values, mask in zip(original_indices, local_losses, local_masks, strict=True):
        if values.shape != mask.shape or values.ndim != 1 or not 0 <= i < len(coefficients):
            raise ValueError("Misaligned local losses, masks or segment indices")
        terms.append((values.float() * mask).sum() * coefficients[i])
    return torch.stack(terms).sum()


def policy_reducer(total_lengths, response_lengths, masks, calculate_per_token_loss):
    """Slime reducer factory. The scorer already determined the CP-owned offsets."""
    from diyrl.generation.hybrid_metrics import _batch

    batch = _batch.get()
    if calculate_per_token_loss or batch is None:
        raise RuntimeError("Frozen reductions require the DIYRL rollout-mean training step")
    positions = batch.get("response_offsets")
    local_masks = masks if positions is None else [m[pos] for m, pos in zip(masks, positions, strict=True)]
    sizes = [len(mask) for mask in local_masks]
    weights = batch["diyrl_coefficients"]

    def reduce(values):
        return reduce_pack(weights, range(len(weights)), values.split(sizes), local_masks)

    return reduce
