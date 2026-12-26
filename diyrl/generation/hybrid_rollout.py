"""Keep a Dressage episode's TITO tokens aligned with its native generation receipts."""

import asyncio
from collections import Counter, defaultdict
from copy import deepcopy
import logging
import math
import os
from pathlib import Path
from uuid import uuid4

from dressage.config import proxy_url
from dressage.rollout.generate.runtime import discard_proxy_session_best_effort
from dressage.rollout.multi_segment import mark_aborted_no_grad
import httpx

from .rollout import TARGET, _convert, _published_version, collect as collect_leased
from .config import synchronous_rollouts
from .scheduler import RolloutTarget, TRAJECTORY_TIMEOUT, policy_lag
from .wandb_metrics import define_hybrid_axis


logger = logging.getLogger(__name__)
GENERATION = "diyrl_generation"
TURNS = "diyrl_generation_turns"
BACKENDS = {"mac", "cuda"}
ENVIRONMENT_FIELDS = ("acquire_seconds", "operation_seconds", "native_seconds", "release_seconds", "capacity_retries")


def collect(args, rollout_id, data_buffer, evaluation=False):
    output = collect_leased(args, rollout_id, data_buffer, evaluation=evaluation)
    if not isinstance(output, list):
        output.metrics = {**(output.metrics or {}), **_rollout_metrics(output.samples)}
        if args.use_wandb:
            import wandb

            try:
                define_hybrid_axis(wandb.run)
            except Exception as error:
                logger.warning("Could not define the hybrid rollout axis in W&B (%s)", type(error).__name__)
    return output


async def generate(args, sample, sampling_params):
    from diyrl.environments.alfworld import generate as generate_episode

    # Dressage can retry the entire prompt group using its original samples.
    sample = deepcopy(sample)
    session = sample.session_id = f"alf-{uuid4().hex}"
    endpoint = f"{proxy_url().rstrip('/')}/hybrid/trajectories/{session}"
    finished = valid = False
    try:
        target = RolloutTarget.model_validate(sample.metadata[TARGET])
        token = Path(os.environ["DIYRL_GENERATION_TOKEN_FILE"]).read_text().strip()
        async with httpx.AsyncClient(
            headers={"Authorization": f"Bearer {token}"}, timeout=5, trust_env=False,
        ) as client:
            try:
                await _register(client, endpoint, target)
                timeout = float(os.environ.get("DIYRL_TRAJECTORY_TIMEOUT", TRAJECTORY_TIMEOUT))
                async with asyncio.timeout(timeout):
                    result = await generate_episode(args, sample, sampling_params)
                segments = result if isinstance(result, list) else [result]
                if not segments or any(
                    segment.remove_sample or segment.status == segment.Status.ABORTED for segment in segments
                ):
                    raise ValueError("Dressage did not finalize a hybrid trajectory")
                receipt = (await client.post(f"{endpoint}/finish", timeout=30)).raise_for_status().json()
                finished = True
                _attach_provenance(segments, target, receipt["turns"])
                valid = True
                return result
            finally:
                if not finished:
                    await _release(client, endpoint, session)
    except Exception:
        logger.exception("Hybrid ALFWorld trajectory failed: %s", session)
        mark_aborted_no_grad(sample, session_id=session, instance_id=sample.metadata.get("instance_id"))
        sample.status = sample.Status.ABORTED
        return sample
    finally:
        if not valid:
            await discard_proxy_session_best_effort(session)


async def _register(client, endpoint, target):
    try:
        response = await client.put(endpoint, json=target.model_dump())
    except httpx.TransportError:
        # An acknowledgement can be lost after the proxy registers the trajectory.
        response = await client.put(endpoint, json=target.model_dump())
    response.raise_for_status()


async def _release(client, endpoint, session):
    try:
        try:
            response = await client.delete(endpoint, timeout=2)
        except httpx.TransportError:
            response = await client.delete(endpoint, timeout=2)
        response.raise_for_status()
    except httpx.HTTPError:
        logger.warning("Could not release hybrid trajectory %s. Its registration will expire.", session)


def _attach_provenance(segments, target: RolloutTarget, turns: list[dict]) -> None:
    by_turn: dict[str, list[tuple]] = {}
    usage = []
    previous_lag = 1
    previous_turn_id = None
    previous_worker = None
    for turn in turns:
        turn_id, backend, version, worker = (
            turn["turn_id"], turn["backend"], turn["version"], turn["worker_id"],
        )
        lag = policy_lag(version, target)
        if not turn_id or backend not in BACKENDS or not worker or lag > previous_lag:
            raise ValueError("Invalid hybrid turn provenance")
        if turn_id != previous_turn_id and turn_id in by_turn:
            raise ValueError("Hybrid turn provenance is out of order")
        if turn_id == previous_turn_id and (lag != previous_lag or worker != previous_worker):
            raise ValueError("A hybrid policy or worker changed within one model turn")
        previous_lag = lag
        previous_turn_id = turn_id
        previous_worker = worker
        ids, scores = turn["output_ids"], turn["output_logprobs"]
        if not ids or len(ids) != len(scores):
            raise ValueError("Native output IDs and logprobs are not aligned")
        tokens = by_turn.setdefault(turn_id, [])
        for token, score in zip(ids, scores, strict=True):
            if type(token) is not int or type(score) not in (int, float) or not math.isfinite(score):
                raise ValueError("Native receipt contains an invalid sampled token")
            tokens.append((token, version, score, backend, lag))
        usage.append({
            "backend": backend, "worker_id": worker, "version": version, "turn_id": turn_id,
            "sampled_tokens": len(ids), "prompt_tokens": turn.get("prompt_tokens"),
            "cached_tokens": turn.get("cached_tokens"),
        })

    observed_turns = [turn_id for sample in segments for turn_id in sample.metadata["proxy_extra_info"]["turn_ids"]]
    if not observed_turns or observed_turns != list(by_turn):
        raise ValueError("Dressage TITO turn order does not match the native receipt")
    backends = {turn["backend"] for turn in usage}
    episode_backend = next(iter(backends)) if len(backends) == 1 else "mixed"
    for sample in segments:
        _attach_segment(sample, by_turn, episode_backend, final_turn=observed_turns[-1])
    segments[0].metadata[TURNS] = usage


def _attach_segment(sample, by_turn, episode_backend: str, *, final_turn: str) -> None:
    info = sample.metadata["proxy_extra_info"]
    expected = [token for turn_id in info["turn_ids"] for token in by_turn[turn_id]]
    count = info["output_token_count"]
    # When the backend exceeds the context window, Dressage can omit the final
    # response entirely. Its emitted IDs still have to match the native prefix.
    if count != len(expected) and not (
        info["turn_ids"][-1] == final_turn and sample.status == sample.Status.TRUNCATED
        and count == len(expected) - len(by_turn[final_turn])
    ):
        raise ValueError("Dressage TITO output token count does not match the native receipt")

    positions = _trainable_positions(sample)
    if len(positions) > count or (len(positions) != count and not sample.metadata.get("truncated")):
        raise ValueError("Dressage loss mask does not match the finalized output token count")
    spans = []
    for (offset, token, version, score), actual in zip(positions, expected[:len(positions)], strict=True):
        if (token, version, score) != actual[:3]:
            raise ValueError("Dressage TITO loss token differs from the native ID, version or logprob")
        backend, lag = actual[3:]
        if spans and spans[-1][1:] == [offset, backend, lag]:
            spans[-1][1] = offset + 1
        else:
            spans.append([offset, offset + 1, backend, lag])
    sample.metadata[GENERATION] = {"episode_backend": episode_backend, "spans": spans}


def _trainable_positions(sample) -> list[tuple]:
    length, tokens = sample.response_length, sample.tokens
    mask, scores = sample.loss_mask, sample.rollout_log_probs
    versions = sample.metadata.get("full_versions")
    if (
        not 0 <= length <= len(tokens) or mask is None or scores is None or versions is None
        or len(mask) != length or len(scores) != length or len(versions) != len(tokens)
        or sample.metadata["proxy_extra_info"].get("tito_logprobs_invalid")
    ):
        raise ValueError("Dressage TITO sample lacks aligned loss masks, versions or logprobs")
    start = len(tokens) - length
    return [
        (offset, tokens[start + offset], versions[start + offset], scores[offset])
        for offset, enabled in enumerate(mask) if enabled
    ]


def convert(args, samples):
    strict_policy = _published_version() if synchronous_rollouts() else None
    targets = set()
    provenance = []
    for sample in samples:
        if sample.remove_sample:
            provenance.append(None)
            continue
        target = RolloutTarget.model_validate(sample.metadata[TARGET])
        if strict_policy and (target.max_lag != 0 or strict_policy != f"{target.run}-{target.rollout_id:06d}"):
            raise ValueError("Refusing a stale or unverified synchronous learner batch")
        targets.add((target.run, target.rollout_id))
        generation = sample.metadata[GENERATION]
        expected = [(offset, lag) for start, stop, _backend, lag in generation["spans"]
                    for offset in range(start, stop)]
        actual = [(offset, policy_lag(version, target))
                  for offset, _token, version, _score in _trainable_positions(sample)]
        if actual != expected:
            raise ValueError("Hybrid training token positions or policy lags differ from the rollout proof")
        provenance.append({GENERATION: generation})
    if len(targets) > 1:
        raise ValueError("Hybrid training batch contains multiple rollout targets")
    data = _convert(args, samples)
    if "source_names" in data:
        raise ValueError("Hybrid telemetry requires the Slime source provenance field")
    # The pinned Slime sharder carries `source_names` as opaque per-sample data.
    data["source_names"] = provenance
    return data


def _record_route(counts, turn):
    counts["calls"] += 1
    prompt, cached = turn["prompt_tokens"], turn["cached_tokens"]
    if type(prompt) is int and type(cached) is int:
        counts["prompt_tokens"] += prompt
        counts["cached_tokens"] += cached
        counts["fresh_tokens"] += prompt - cached


def _rollout_metrics(groups) -> dict[str, int | float]:
    episodes = Counter({"mac": 0, "cuda": 0, "mixed": 0})
    worker_counts: dict[str, Counter] = defaultdict(Counter)
    environment_stats: dict[str, list[dict]] = defaultdict(list)
    routing = {name: Counter(calls=0) for name in (
        "first", "policy_change", "same_worker", "moved", "target/same_worker", "target/moved",
    )}
    mixed_groups = 0
    for group in groups:
        group_backends = set()
        for sample in group:
            meta = sample.metadata
            if not (turns := meta.get(TURNS)):
                continue
            episode_backend = meta[GENERATION]["episode_backend"]
            episodes[episode_backend] += 1
            environment = meta.get("diyrl_environment")
            if isinstance(environment, dict) and environment.get("placement") in {"local", "remote"}:
                environment_stats[environment["placement"]].append(environment)
            group_backends.update(turn["backend"] for turn in turns)
            for worker in {turn["worker_id"] for turn in turns}:
                worker_counts[worker]["episodes"] += 1
            for worker, _turn_id in {(turn["worker_id"], turn["turn_id"]) for turn in turns}:
                worker_counts[worker]["turns"] += 1
            previous = None
            target = meta.get(TARGET)
            target_version = None
            if target:
                target = RolloutTarget.model_validate(target)
                target_version = f"{target.run}-{target.rollout_id:06d}"
            for turn in turns:
                if previous is None:
                    route = "first"
                elif turn["version"] != previous["version"]:
                    route = "policy_change"
                elif turn["worker_id"] == previous["worker_id"]:
                    route = "same_worker"
                else:
                    route = "moved"
                previous = turn
                _record_route(routing[route], turn)
                if turn["version"] == target_version and route in ("same_worker", "moved"):
                    _record_route(routing[f"target/{route}"], turn)
                counts = worker_counts[turn["worker_id"]]
                counts["sampled_tokens"] += turn["sampled_tokens"]
                if type(turn["prompt_tokens"]) is int and type(turn["cached_tokens"]) is int:
                    counts["prompt_tokens_with_cache_stats"] += turn["prompt_tokens"]
                    counts["cached_prompt_tokens"] += turn["cached_tokens"]
        mixed_groups += group_backends == BACKENDS
    metrics = {
        "hybrid/episodes/mac_only": episodes["mac"], "hybrid/episodes/dgx_only": episodes["cuda"],
        "hybrid/episodes/mixed": episodes["mixed"], "hybrid/prompt_groups/mixed": mixed_groups,
        **{f"hybrid/worker/{worker}/{counter}": value for worker, counts in worker_counts.items()
           for counter, value in counts.items()},
        **{f"hybrid/worker/{worker}/cache_hit_rate": counts["cached_prompt_tokens"] / prompt_tokens
           for worker, counts in worker_counts.items() if (prompt_tokens := counts["prompt_tokens_with_cache_stats"])},
    }
    for route, counts in routing.items():
        if counts["prompt_tokens"]:
            counts["hit_rate"] = counts["cached_tokens"] / counts["prompt_tokens"]
        metrics.update({f"hybrid/routing/{route}/{key}": value for key, value in counts.items()})
    for scope in ("", "target/"):
        moved = routing[scope + "moved"]["calls"]
        transitions = moved + routing[scope + "same_worker"]["calls"]
        if transitions:
            metrics[f"hybrid/routing/{scope}same_policy_move_rate"] = moved / transitions
    for placement, receipts in environment_stats.items():
        prefix = f"hybrid/environment/{placement}"
        metrics[f"{prefix}/episodes"] = len(receipts)
        metrics[f"{prefix}/release_failures"] = sum(receipt.get("release_failed") is True for receipt in receipts)
        for field in ENVIRONMENT_FIELDS:
            values = [receipt[field] for receipt in receipts if field in receipt]
            if values:
                metrics[f"{prefix}/{field}_mean"] = sum(values) / len(values)
    return metrics
