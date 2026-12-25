"""Measure backend logprob gaps from the learner's existing forward pass."""

from collections import Counter, defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import numpy as np


_trace = ContextVar("hybrid_logprob_trace", default=None)
_batch = ContextVar("hybrid_logprob_batch", default=None)


class LogprobGaps:
    def __init__(self):
        self.backends = {}
        self.values = defaultdict(list)

    def observe(self, batch, learner_scores):
        for trajectory, metadata, mask, rollout, learner, offsets in zip(
            batch["rollout_ids"], batch["source_names"], batch["loss_masks"],
            batch["rollout_log_probs"], learner_scores,
            batch.get("response_offsets", [None] * len(learner_scores)), strict=True,
        ):
            mask = mask.detach().cpu().numpy().astype(bool)
            if offsets is not None:
                offsets = offsets.detach().cpu().numpy()
                mask = mask[offsets]
            if metadata is None:
                if mask.any():
                    raise ValueError("A trainable hybrid sample is missing generation provenance")
                continue
            trace = metadata["diyrl_generation"]
            backend = trace["episode_backend"]
            if self.backends.setdefault(trajectory, backend) != backend:
                raise ValueError("A hybrid episode has conflicting generation backends")
            if not mask.any():
                continue
            delta = (learner.detach().float() - rollout.detach().float()).abs().cpu().numpy()
            if len(delta) != len(mask):
                raise ValueError("Hybrid logprob telemetry received an unaligned learner score")
            matched = 0
            for start, stop, backend, lag in trace["spans"]:
                if offsets is None:
                    values = delta[start:stop][mask[start:stop]]
                else:
                    values = delta[mask & (offsets >= start) & (offsets < stop)]
                matched += len(values)
                if len(values):
                    self.values[(trajectory, backend, lag)].append(values)
            if matched != mask.sum():
                raise ValueError("Hybrid generation provenance does not cover the learner loss mask")

    def arrays(self):
        return self.backends, {key: np.concatenate(series) for key, series in self.values.items()}


@contextmanager
def record_gaps():
    gaps = LogprobGaps()
    token = _trace.set(gaps)
    try:
        yield gaps
    finally:
        _trace.reset(token)


def policy_loss(args, batch, logits, sum_of_sample_mean):
    from slime.backends.megatron_utils.loss import policy_loss_function

    if batch.get("diyrl_coefficients") is not None:
        from copy import copy

        if getattr(args, "custom_pg_loss_reducer_function_path", None):
            raise ValueError("Cannot combine a frozen reduction with a second policy reducer")
        args = copy(args)
        args.custom_pg_loss_reducer_function_path = "diyrl.long_context.reductions.policy_reducer"
    token = _batch.set(batch)
    try:
        result = policy_loss_function(args, batch, logits, sum_of_sample_mean)
        if notify := batch.get("diyrl_notify"):
            notify("backward")
        return result
    finally:
        _batch.reset(token)


def install():
    """Keep the pinned policy loss and observe its sampled-token scores."""
    from slime.backends.megatron_utils import loss, model

    native_batch = model.get_batch
    native_scores = loss.get_log_probs_and_entropy
    if getattr(native_batch, "_diyrl_hybrid_metrics", False):
        return

    @wraps(native_batch)
    def with_provenance(iterator, keys, *args, **kwargs):
        if _trace.get() is not None and "advantages" in keys:
            keys = [*keys, *(key for key in ("rollout_ids", "source_names") if key not in keys)]
        return native_batch(iterator, keys, *args, **kwargs)

    @wraps(native_scores)
    def with_gaps(*args, **kwargs):
        gaps, batch = _trace.get(), _batch.get()
        if batch is not None and getattr(kwargs.get("args"), "diyrl_static_context", False):
            from diyrl.long_context.loss import score

            output, scores = None, score(batch, args[0], entropy=True, chunk_size=kwargs["args"].log_probs_chunk_size)
        else:
            output, scores = native_scores(*args, **kwargs)
        if gaps is not None and batch is not None:
            gaps.observe(batch, scores["log_probs"])
        return output, scores

    with_provenance._diyrl_hybrid_metrics = True
    model.get_batch = with_provenance
    loss.get_log_probs_and_entropy = with_gaps


def _statistics(series):
    if not series:
        return {"tokens": 0}
    values = np.concatenate(series)
    if not np.isfinite(values).all():
        raise ValueError("The learner produced nonfinite sampled-token logprobs")
    return {
        "tokens": int(values.size), "mean_abs": float(values.mean(dtype=np.float64)),
        "p95_abs": float(np.quantile(values, 0.95)), "max_abs": float(values.max()),
    }


def _mean_gap_contrasts(metrics):
    pairs = {
        "dgx_minus_mac/lag_0": ("token/cuda/lag_0", "token/mac/lag_0"),
        "dgx_minus_mac/lag_1": ("token/cuda/lag_1", "token/mac/lag_1"),
        "lag_1_minus_lag_0/mac": ("token/mac/lag_1", "token/mac/lag_0"),
        "lag_1_minus_lag_0/dgx": ("token/cuda/lag_1", "token/cuda/lag_0"),
    }
    contrasts = {}
    for name, (left, right) in pairs.items():
        left_mean = metrics[left].get("mean_abs")
        right_mean = metrics[right].get("mean_abs")
        if left_mean is not None and right_mean is not None:
            contrasts[f"contrast/{name}"] = {"mean_abs_delta": left_mean - right_mean}
    return contrasts


def summarize(ranks):
    groups = defaultdict(list)
    episode_backends = {}
    episode_values = defaultdict(list)
    episode_counts = defaultdict(Counter)
    for backends, buckets in ranks:
        for trajectory, backend in backends.items():
            if episode_backends.setdefault(trajectory, backend) != backend:
                raise ValueError("Learner ranks disagree on the backend for a hybrid episode")
        for (trajectory, backend, lag), values in buckets.items():
            episode = backends[trajectory]
            for key in (
                "overall", f"episode/{episode}", f"token/{backend}", f"token/{backend}/lag_{lag}", f"token/lag_{lag}",
            ):
                groups[key].append(values)
            episode_values[trajectory].append(values)
            episode_counts[trajectory][backend] += values.size
            episode_counts[trajectory][f"lag_{lag}"] += values.size
    metrics = {f"episode/{key}": {"tokens": 0} for key in ("mac", "cuda", "mixed")}
    metrics.update({
        f"token/{backend}/lag_{lag}": {"tokens": 0}
        for backend in ("mac", "cuda") for lag in (0, 1)
    })
    metrics.update({key: _statistics(series) for key, series in groups.items()})
    if overall := metrics.get("overall"):
        for lag in (0, 1):
            by_lag = metrics.setdefault(f"token/lag_{lag}", {"tokens": 0})
            by_lag["fraction"] = by_lag["tokens"] / overall["tokens"]
    metrics.update(_mean_gap_contrasts(metrics))
    episodes = []
    for trajectory, backend in sorted(episode_backends.items()):
        counts = episode_counts[trajectory]
        episodes.append({
            "trajectory_id": trajectory, "backend": "dgx" if backend == "cuda" else backend,
            "mac_tokens": counts["mac"], "dgx_tokens": counts["cuda"],
            "lag_0_tokens": counts["lag_0"], "lag_1_tokens": counts["lag_1"],
            **_statistics(episode_values[trajectory]),
        })
    return metrics, episodes
