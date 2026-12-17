"""GB10 integration probe. Each invocation starts a fresh learner on a deterministic fixture.

See docs/long-context.md for the mount layout. Use synthetic numeric inputs by default or select masked SFT rows
from a mounted corpus. No runtime state is changed outside of the disposable learner.
"""

import hashlib
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
import torch.distributed as dist

from diyrl.generation.hybrid_metrics import record_gaps
from diyrl.long_context import gate_norm, loss
from diyrl.long_context.packing import Budgets, padded
from diyrl.long_context.trainer import initialize


def fixed_sum(lengths, response_lengths, masks, per_token):
    """Example external reducer. The caller still owns the denominator."""
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean

    if per_token or denominator <= 0:
        raise ValueError("Expected a positive test denominator and rollout averaging")
    reduce = get_sum_of_sample_mean(lengths, response_lengths, masks, calculate_per_token_loss=True)
    return lambda values: reduce(values.float()) / denominator


def example(n, objective, index, *, isolate, perturb, one_shard):
    rng = torch.Generator().manual_seed(271 + index)
    ids = torch.randint(11, 4500, (n,), generator=rng).tolist()
    if index == 0 and perturb:
        ids = [v + 100 for v in ids]
    q = padded(n) // 4
    start = 19 if not index else 37
    mask = [
        int(
            (t % 11 == 1 or t in (q - 1, q, q + 1, 2 * q, 3 * q - 1, 3 * q, 3 * q + 1))
            and not (isolate and index == 0)
            and (not one_shard or q < t <= 3 * q)
        )
        for t in range(start, n)
    ]
    if objective == "sft":
        labels = [-100] * start + [v if m else -100 for v, m in zip(ids[start:], mask, strict=True)]
        return dict(input_ids=ids, labels=labels, rollout_id=index)
    return dict(
        input_ids=ids,
        loss_mask=mask,
        rollout_log_probs=[-11.0] * len(mask),
        advantages=1.0 if index == 0 else -1.0,
        rollout_id=index,
        source_name={
            "diyrl_generation": {
                "episode_backend": "mixed",
                "spans": [(0, q - start, "mac", 0), (q - start, len(mask), "cuda", 1)],
            }
        },
    )


@torch.no_grad()
def parameter_sample(learner, kind):
    """Use the same parameter-relative indices no matter which rank owns each shard."""
    parts = getattr(learner.optimizer, "chained_optimizers", None) or (learner.optimizer,)
    layout = {p: part for part in parts for p in part.model_param_group_index_map}
    chunks = []
    for name, p in sorted(learner.models[0].named_parameters()):
        stride = max(1, p.numel() // 1024)
        count = (p.numel() + stride - 1) // stride
        chunk = torch.zeros(count, dtype=torch.float32, device=p.device)
        if p in layout:
            part = layout[p]
            span = part._get_model_param_range_map(p)["param"]
            lo, hi = span.start, span.end
            first = (lo + stride - 1) // stride
            if kind == "grad":
                values = p.main_grad.flatten()[lo:hi]
            else:
                values = part._get_main_param_and_optimizer_states(p)[kind].flatten()
            assert values.numel() == hi - lo
            chosen = values[first * stride - lo :: stride]
            chunk[first : first + len(chosen)].copy_(chosen)
        chunks.append(chunk)
    result = torch.cat(chunks)
    dist.all_reduce(result)
    if not result.isfinite().all():
        raise ValueError(f"Nonfinite {kind}")
    return result.cpu()


def replicated_sample(learner):
    sample = torch.cat(
        [
            v.detach().view(-1)[:: max(1, v.numel() // 1024)].float()
            for _, v in sorted(learner.models[0].named_parameters())
        ]
    ).cpu()
    checks = [None] * dist.get_world_size()
    dist.all_gather_object(checks, hashlib.sha256(sample.numpy().tobytes()).hexdigest())
    assert len(set(checks)) == 1, "BF16 policy replicas disagree"
    return sample


def verify(learner, objective, plan, artifact):
    from megatron.core import mpu
    from megatron.core.utils import unwrap_model

    rank = mpu.get_context_parallel_rank()
    cp = mpu.get_context_parallel_world_size()
    lengths = (247, 515)
    rows = [
        example(
            n,
            objective,
            i,
            isolate=plan.get("isolate", False),
            perturb=plan.get("perturb", False),
            one_shard=plan.get("one_shard", False),
        )
        for i, n in enumerate(lengths)
    ]
    if requested := plan.get("trajectory"):
        if plan.get("one_shard") or plan.get("isolate"):
            raise ValueError("The external trajectory control needs the original masks")
        lengths = (requested,) if isinstance(requested, int) else tuple(requested)
        corpus = {}
        with Path(os.environ.get("CORPUS", "/input.jsonl")).open() as source:
            for item in map(json.loads, source):
                n = len(item["input_ids"])
                if n in lengths:
                    corpus.setdefault(n, {"input_ids": item["input_ids"], "labels": item["labels"]})
        if missing := set(lengths) - corpus.keys():
            raise ValueError(f"No masked rows of length {missing} in the supplied corpus")
        rows = [corpus[n] for n in lengths]
        if objective == "rl":
            # A frozen teacher-forced score is an alignment fixture, never
            # evidence of a real sampling distribution. Keep rewards synthetic.
            if len(rows) != 2:
                raise ValueError("The external RL control needs two trajectories")
            path = Path(plan["frozen_scores"])
            if not path.is_absolute():
                path = Path(os.environ["ARTIFACT_ROOT"]) / path
            frozen = torch.load(path, map_location="cpu", weights_only=True)
            if frozen["lp"].shape != (sum(map(padded, lengths)),):
                raise ValueError("Expected scores from the matching packed SFT control")
            start = 0
            for i, n in enumerate(lengths):
                labels = rows[i].pop("labels")
                ids = rows[i]["input_ids"]
                if any(y not in (-100, token) for y, token in zip(labels, ids, strict=True)):
                    raise ValueError("RL targets must be the recorded token IDs")
                rows[i].update(
                    loss_mask=[int(y != -100) for y in labels[1:]],
                    rollout_log_probs=frozen["lp"][start + 1 : start + n].tolist(),
                    advantages=1.0 if not i else -1.0,
                    source_name={
                        "diyrl_generation": {"episode_backend": "cuda", "spans": [(0, n - 1, "cuda", 0)]}
                    },
                )
                start += padded(n)
    limits = Budgets(**plan.get("limits", {}))
    samples = {"before": parameter_sample(learner, "param"), "live_before": replicated_sample(learner)}
    assert torch.equal(samples["before"].bfloat16().float(), samples["live_before"])
    original = loss.score
    width = sum(map(padded, lengths))
    lp = torch.zeros(width, device="cuda")
    coverage = torch.zeros_like(lp)
    gradients = torch.zeros((width, 32), device="cuda")
    hidden = torch.zeros_like(gradients)
    offsets = {padded(n): sum(map(padded, lengths[:i])) for i, n in enumerate(lengths)}
    assert len(offsets) == len(lengths), "Probe rows require distinct padded lengths"

    def record(batch, states, **kw):
        result = original(batch, states, **kw)
        for n, r, positions, values in zip(
            batch["total_lengths"],
            batch["response_lengths"],
            batch["response_offsets"],
            result["log_probs"],
            strict=True,
        ):
            keys = offsets[n] + n - r + positions
            lp[keys] = values.detach()
            coverage[keys] += 1
        return result

    def capture(module, args, kwargs):
        x = kwargs["hidden_states"] if "hidden_states" in kwargs else args[0]
        if not torch.is_grad_enabled() or not x.requires_grad:
            return
        ns = [
            b - a
            for a, b in zip(
                kwargs["packed_seq_params"].cu_seqlens_q.tolist()[:-1],
                kwargs["packed_seq_params"].cu_seqlens_q.tolist()[1:],
                strict=True,
            )
        ]
        indices = []
        for n in ns:
            idx = torch.arange(offsets[n], offsets[n] + n, device=x.device)
            if cp == 2:
                idx = torch.cat([idx.chunk(4)[k] for k in (rank, 3 - rank)])
            indices.append(idx)
        index = torch.cat(indices)
        hidden[index] = x.detach()[:, 0, :32].float()

        def input_gradient(grad):
            # The local objective is multiplied by CP before DDP averages parameter gradients.
            gradients[index] = grad.detach()[:, 0, :32].float() / cp

        x.register_hook(input_gradient)

    def trace(event, **details):
        if event == "reduced":
            samples["grad"] = parameter_sample(learner, "grad")
        if event == "optimizer":
            assert torch.equal(samples["grad"], parameter_sample(learner, "grad"))
        if event in ("forward", "evict", "reload"):
            print(json.dumps(dict(event=event, **details)), flush=True)

    layer = unwrap_model(learner.models[0]).decoder.layers[0].self_attention
    handle = layer.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        with patch.object(loss, "score", record), record_gaps() as gaps:
            result = learner.update(rows, objective, limits, notify=trace)
            num = sum(len(x) for x in gaps.arrays()[1].values())
    finally:
        handle.remove()
    for tensor in (lp, coverage, gradients, hidden):
        dist.all_reduce(tensor)
        assert tensor.isfinite().all()
    assert gradients.norm().item() > 0
    expected = 0
    oracle = 0
    for row, n in zip(rows, lengths, strict=True):
        start = offsets[padded(n)]
        if objective == "sft":
            mask = torch.tensor(row["labels"], device=lp.device) != -100
            values = lp[start : start + n][mask]
            assert (coverage[start + 1 : start + padded(n)] == 1).all()
            oracle -= values.sum().item()
        else:
            mask = torch.tensor(row["loss_mask"], device=lp.device).bool()
            values = lp[start + n - len(mask) : start + n][mask]
            assert (coverage[start + n - len(mask) : start + padded(n)] == 1).all()
            adv = row["advantages"]
            old = torch.tensor(row["rollout_log_probs"], device=lp.device)
            ratio = (values - old[mask]).exp()
            oracle -= torch.minimum(ratio * adv, ratio.clamp(0.8, 1.28) * adv).sum().item()
        expected += int(mask.sum())
    oracle /= expected if objective == "sft" else len(rows) * denominator
    if objective == "rl":
        if plan.get("one_shard"):
            assert num == (expected if rank == 1 else 0)
        actual = torch.tensor(num, device="cuda")
        dist.all_reduce(actual)
        assert int(actual) == expected
    assert abs(oracle - result["metrics"]["loss"]) <= max(2e-7, abs(oracle) * 2e-5), (oracle, result)
    samples.update(
        lp=lp.cpu(),
        input_grad=gradients.cpu(),
        layer_input=hidden.cpu(),
        coverage=coverage.cpu(),
        live_after=replicated_sample(learner),
    )
    for kind in ["param", "exp_avg", "exp_avg_sq"]:
        samples[kind] = parameter_sample(learner, kind)
    samples["delta"] = samples["param"] - samples["before"]
    assert samples["delta"].norm() > 0
    assert torch.equal(samples["param"].bfloat16().float(), samples["live_after"])
    if rank == 0:
        torch.save(samples, artifact)
    return {**result, "objective": objective, "oracle": oracle, "targets": expected}


def match_flash_backend(learner, *, groups=1):
    """Ablate TE versus PyTorch Flash without changing the CP=1 recipe or splitting heads."""
    from megatron.core.utils import unwrap_model
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def flash(
        query,
        key,
        value,
        attention_mask,
        attn_mask_type=None,
        attention_bias=None,
        packed_seq_params=None,
        **kwargs,
    ):
        assert attention_mask is None and attention_bias is None
        cu = packed_seq_params.cu_seqlens_q.tolist()
        rows = []
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            for start, end in zip(cu[:-1], cu[1:], strict=True):
                q, k, v = (x[start:end].contiguous().transpose(0, 1)[None] for x in (query, key, value))
                # Keep all Q/K/V and all gradients on one GPU. Optionally
                # match the number of heads per Flash launch in the CP=2 path.
                pieces = [
                    torch.nn.functional.scaled_dot_product_attention(
                        qh, kh, vh, is_causal=True, enable_gqa=True
                    )
                    for qh, kh, vh in zip(
                        q.chunk(groups, dim=1), k.chunk(groups, dim=1), v.chunk(groups, dim=1), strict=True
                    )
                ]
                attn = torch.cat(pieces, dim=1) if groups > 1 else pieces[0]
                rows.append(attn[0].transpose(0, 1).reshape(end - start, -1))
        return torch.cat(rows)

    assert dist.get_world_size() == 1
    patched = 0
    for layer in unwrap_model(learner.models[0]).decoder.layers:
        attn = layer.self_attention
        if hasattr(attn, "core_attention"):
            attn.core_attention.forward = flash
            patched += 1
    assert patched == 8


def resume_path(value):
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    if len(path.parts) != 1 or path.name == "..":
        raise ValueError("Use an absolute checkpoint tree or a single NAS run ID")
    return Path(os.environ["ARTIFACT_ROOT"]) / "projects/diyrl/runs" / path / "checkpoints/diyrl/train"


def main():
    global denominator
    plan = json.loads(Path(os.environ.get("PLAN", "/plan.json")).read_text())
    denominator = plan.get("denominator", 262144)
    output = Path(os.environ["CHECKPOINT_ROOT"]) / "diyrl"
    folder = Path(os.environ["RUN_RANK_DIR"])
    resume = resume_path(plan.get("resume"))
    learner = initialize(
        os.environ.get("HF", "/model"),
        os.environ.get("MEGATRON", "/release"),
        output,
        updates=100,
        resume=resume,
        gdn=plan.get("gdn", "heads"),
        reducer="__main__.fixed_sum",
    )
    try:
        matched = plan.get("match_flash_groups", False)
        if matched or plan.get("match_flash"):
            match_flash_backend(learner, groups=2 if matched else 1)
        if plan.get("check_boundary"):
            from check_boundary import check

            with gate_norm.fixed_gates(gate_norm.bindings()):
                check(learner)
        for objective in plan.get("objectives", ["sft", "rl"]):
            with gate_norm.fixed_gates(gate_norm.bindings() if matched else ()):
                record = verify(learner, objective, plan, folder / f"update-{learner.iteration + 1}.pt")
            print(json.dumps(record), flush=True)
            with (folder / "checks.jsonl").open("a") as stream:
                print(json.dumps(record), file=stream)
            if learner.iteration == plan.get("save"):
                learner.save()
        print("All checks passed", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
