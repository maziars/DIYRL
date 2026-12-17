"""Connect leased generation to Dressage's rollout and TITO sample hooks."""

import asyncio
from contextlib import asynccontextmanager
from copy import deepcopy
import json
import logging
import math
import os
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from uuid import uuid4

import httpx
from dressage.rollout.convert_samples import convert_samples_to_train_data

from diyrl.environments.compact import filter_for_training
from diyrl.profiles import uses_compact_alfworld

from .config import synchronous_rollouts
from .scheduler import RolloutTarget, TRAJECTORY_TIMEOUT, policy_lag


logger = logging.getLogger(__name__)
TARGET = "diyrl_rollout_target"
POLICY = "diyrl_trajectory_policy"


def _published_version() -> str:
    path = Path(os.environ["LOG_DIR"]) / "published-policy.json"
    return json.loads(path.read_text())["version"]


def collect(args, rollout_id, data_buffer, evaluation=False):
    from dressage.rollout.sync_rollout import generate_rollout_sync

    version = _published_version()
    strict = synchronous_rollouts()
    target = RolloutTarget(run=version.split("-")[0], rollout_id=rollout_id, max_lag=0 if strict else 1)
    if strict and version != f"{target.run}-{rollout_id:06d}":
        raise ValueError("Synchronous collection requires the published policy for this exact rollout")
    target = target.model_dump(exclude_defaults=True)

    def get_samples(count):
        groups = data_buffer.get_samples(count)
        for group in groups:
            for sample in group:
                override = getattr(sample, "generate_function_path", None)
                if override and override != args.custom_generate_function_path:
                    raise ValueError("Leased rollouts require the DIYRL per-trajectory generation hook")
                sample.metadata[TARGET] = target
        return groups

    return generate_rollout_sync(args, rollout_id, SimpleNamespace(get_samples=get_samples), evaluation=evaluation)


@asynccontextmanager
async def _lease(session: str, target: RolloutTarget):
    origin = os.environ["DIYRL_GENERATION_WORKER"].rstrip("/")
    token = Path(os.environ["DIYRL_GENERATION_TOKEN_FILE"]).read_text().strip()
    endpoint = f"{origin}/trajectories/{session}"
    async with httpx.AsyncClient(
        headers={"Authorization": f"Bearer {token}"}, timeout=httpx.Timeout(5), trust_env=False,
    ) as client:
        try:
            async with asyncio.timeout(float(os.environ["DIYRL_GENERATION_ACTIVATION_TIMEOUT"])):
                while True:
                    try:
                        response = await client.put(endpoint, json=target.model_dump())
                    except httpx.TransportError:
                        pass
                    else:
                        if response.status_code not in (429, 503):
                            version = response.raise_for_status().json()["version"]
                            policy_lag(version, target)
                            break
                    await asyncio.sleep(0.25)
            yield version
        finally:
            # The worker may hold a slot even when the PUT response was lost.
            try:
                async with asyncio.timeout(5):
                    try:
                        response = await client.delete(endpoint, timeout=2)
                    except httpx.TransportError:
                        response = await client.delete(endpoint, timeout=2)
                    response.raise_for_status()
            except (httpx.HTTPError, TimeoutError):
                logger.warning("Could not release generation lease %s. It will expire on the worker.", session)


async def generate(args, sample, sampling_params):
    from dressage.rollout.multi_segment import mark_aborted_no_grad

    if os.environ.get("DIYRL_ENVIRONMENT_ROOT"):
        from diyrl.environments.alfworld import generate as generate_episode
    else:
        from dressage.recipes.alfworld.agent_whitebox import generate as generate_episode

    # Dressage retries a whole group. Keep the original samples reusable.
    sample = deepcopy(sample)
    session = sample.session_id = f"alf-{uuid4().hex}"
    try:
        target = RolloutTarget.model_validate(sample.metadata[TARGET])
        started = monotonic()
        async with _lease(session, target) as version:
            sample.metadata[POLICY] = version
            sample.metadata["diyrl_generation_acquire_seconds"] = monotonic() - started
            timeout = float(os.environ.get("DIYRL_TRAJECTORY_TIMEOUT", TRAJECTORY_TIMEOUT))
            async with asyncio.timeout(timeout):
                result = await generate_episode(args, sample, sampling_params)
        for segment in result if isinstance(result, list) else [result]:
            _check_loss_tokens(segment, version)
        return result
    except Exception:
        # Return an aborted sample so Slime's group gather finishes the siblings before retry.
        logger.exception("Leased ALFWorld trajectory failed: %s", session)
        mark_aborted_no_grad(sample, session_id=session, instance_id=sample.metadata.get("instance_id"))
        sample.status = sample.Status.ABORTED
        return sample


def _check_loss_tokens(sample, expected: str) -> None:
    if sample.remove_sample:
        return
    length = sample.response_length
    mask = sample.loss_mask
    scores = sample.rollout_log_probs
    versions = sample.metadata.get("full_versions", [])
    if mask is not None and len(mask) == length and not any(mask):
        return
    if not (
        0 < length <= len(sample.tokens) and mask is not None and scores is not None
        and len(mask) == len(scores) == length
        and len(versions) == len(sample.tokens)
        and all(
            version == expected and math.isfinite(score) for enabled, version, score
            in zip(mask, versions[-length:], scores, strict=True) if enabled
        )
    ):
        raise ValueError(f"TITO loss tokens do not match the published policy {expected}")


def convert(args, samples):
    expected = _published_version()
    for sample in samples:
        _check_loss_tokens(sample, expected)
    return _convert(args, samples)


def convert_leased(args, samples):
    published = _published_version()
    rollout_ids = set()
    for sample in samples:
        if sample.remove_sample:
            continue
        target = RolloutTarget.model_validate(sample.metadata[TARGET])
        policy_lag(published, target)
        rollout_ids.add(target.rollout_id)
        version = sample.metadata[POLICY]
        policy_lag(version, target)
        _check_loss_tokens(sample, version)
    if len(rollout_ids) > 1:
        raise ValueError("Training batch contains multiple rollout targets")
    return _convert(args, samples)


def _convert(args, samples):
    if uses_compact_alfworld(os.environ.get("DIYRL_MODEL")):
        data = filter_for_training(convert_samples_to_train_data, args, samples)
    else:
        data = convert_samples_to_train_data(args, samples)
    if getattr(args, "diyrl_static_context", False):
        from diyrl.long_context.online import align

        # Dressage represents an exhausted text-only retry as [0] with
        # no response. Keep the masked group member, giving CP a shiftable
        # row without changing the source rollout or its reward statistics.
        for i, sample in enumerate(samples):
            if (sample.remove_sample and data["tokens"][i] == [0]
                    and data["response_lengths"][i] == 0):
                data["tokens"][i] = [0, 0]
        return align(args, data)
    return data
