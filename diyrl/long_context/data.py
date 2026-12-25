"""External examples use unshifted labels or response-aligned behavior scores."""

from collections import Counter

import torch
import torch.nn.functional as F

from .packing import padded


def prepare(rows, objective, budgets, *, device="cuda", cp_size=2, dp_packing=False):
    """Convert a complete logical update. Never infer episode membership from a pack."""
    from slime.backends.megatron_utils.cp_utils import slice_log_prob_with_cp

    if objective not in {"sft", "rl"}:
        raise ValueError("Expected sft or rl")
    if any("rollout_id" in row for row in rows) and not all(
        type(row.get("rollout_id")) in (str, int) for row in rows
    ):
        raise ValueError("Supply an integer or string rollout_id for every row, or omit all IDs")
    ids = [r.get("rollout_id", i) for i, r in enumerate(rows)]
    lengths = [len(r["input_ids"]) for r in rows]
    size = len(set(ids))
    if dp_packing and (objective != "rl" or cp_size != 1):
        raise ValueError("Unpadded DP preparation requires CP=1 RL")
    packs = [] if dp_packing else budgets.plan(lengths, ids, size, cp_size)
    fields = dict(
        tokens=[],
        loss_masks=[],
        total_lengths=[],
        response_lengths=[],
        rollout_ids=ids,
        micro_batch_indices=packs,
    )
    if objective == "rl":
        fields.update(rollout_log_probs=[], advantages=[], source_names=[])
    else:
        fields.update(targets=[])
    sums = Counter()
    for row, n, rid in zip(rows, lengths, ids, strict=True):
        tokens = torch.as_tensor(row["input_ids"])
        if tokens.shape != (n,) or tokens.dtype != torch.long or tokens.min() < 0 or tokens.max() >= 248320:
            raise ValueError("Expected a flat sequence of Qwen3.5 token IDs")
        total = n if dp_packing else padded(n)
        pad = total - n
        if objective == "sft":
            labels = torch.as_tensor(row["labels"])
            if labels.shape != tokens.shape or labels.dtype != torch.long or labels[0] != -100:
                raise ValueError("Labels must match input length and mask the first target with -100")
            labels = labels[1:]
            mask = labels != -100
            if torch.any(mask & ((labels < 0) | (labels >= 248320))):
                raise ValueError("Invalid supervised target ID")
            fields["targets"].append(F.pad(labels.masked_fill(~mask, 0), (0, pad)).to(device))
        else:
            mask = torch.as_tensor(row["loss_mask"])
            if mask.ndim != 1 or not 0 < len(mask) < n or not ((mask == 0) | (mask == 1)).all():
                raise ValueError("Expected a binary response mask and a nonempty prompt")
            for key in ("rollout_log_probs", "advantages"):
                values = torch.as_tensor(row[key], dtype=torch.float32)
                if values.ndim == 0 and key == "advantages":
                    values = values.expand_as(mask)
                if values.shape != mask.shape or not torch.isfinite(values[mask.bool()]).all():
                    raise ValueError(f"Invalid or misaligned {key}")
                values = F.pad(values.masked_fill(~mask.bool(), 0), (0, pad))
                fields[key].append(slice_log_prob_with_cp(values, total, len(values)).to(device))
            fields["source_names"].append(row.get("source_name"))
        sums[rid] += int(mask.sum())
        fields["tokens"].append(F.pad(tokens, (0, pad)).to(device))
        fields["loss_masks"].append(F.pad(mask.to(torch.int32), (0, pad)).to(device))
        fields["total_lengths"].append(total)
        fields["response_lengths"].append(len(mask) + pad)
    count = sum(sums.values())
    if not count:
        raise ValueError("The entire optimizer update is masked")
    fields["rollout_mask_sums"] = [torch.tensor(sums[i], device=device) for i in ids]
    return fields, size
