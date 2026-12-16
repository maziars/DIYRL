"""Score only supervised states. Targets belong to the rank owning the preceding logit."""

import torch

from diyrl.gb10 import chunked_logprob as head


def score(batch, hidden, *, entropy=False, chunk_size=128):
    from slime.backends.megatron_utils.cp_utils import slice_log_prob_with_cp

    masks, targets, offsets = [], [], []
    for i, (n, r, mask, tokens) in enumerate(
        zip(
            batch["total_lengths"],
            batch["response_lengths"],
            batch["loss_masks"],
            batch["unconcat_tokens"],
            strict=True,
        )
    ):
        positions = slice_log_prob_with_cp(torch.arange(r, device=mask.device), n, r)
        offsets.append(positions)
        masks.append(mask[positions].bool())
        gold = batch["targets"][i] if batch.get("targets") is not None else tokens[-r:]
        targets.append(gold[positions])
    batch["response_offsets"] = offsets
    active = torch.cat(masks)
    positions = batch["full_loss_masks"].flatten().nonzero().flatten()
    weight = head._STASH["weight"]
    if weight is None or hidden.shape != (*batch["full_loss_masks"].shape, weight.shape[1]):
        raise RuntimeError("CP training needs the chunked output projection on packed hidden states")
    labels = torch.cat(targets)[active]
    if len(positions) != len(labels):
        raise RuntimeError("CP target ownership disagrees with the shifted Slime mask")
    # Even an empty local selection must retain a backward edge for collectives.
    values, ent = head.chunked_linear_logprob(
        hidden[0].index_select(0, positions), weight, labels, chunk_size, head._matmul_fp32(), entropy
    )

    def responses(x):
        return list(x.new_zeros(active.numel()).masked_scatter(active, x).split([len(m) for m in masks]))

    result = {"log_probs": responses(values)}
    if entropy:
        result["entropy"] = responses(ent)
    return result


def sft(args, batch, logits, sum_of_sample_mean):
    scores = score(batch, logits, chunk_size=args.log_probs_chunk_size)
    # Slime's outer reduction divides by logical rollout count. Cancel it
    # once and use the true supervised token count over the entire update.
    loss = -torch.cat(scores["log_probs"]).sum() * batch["token_scale"]
    batch["diyrl_notify"]("backward")
    return loss, {"loss": loss.detach()}
