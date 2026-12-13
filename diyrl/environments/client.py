"""Open one ALFWorld episode on the Spark or a configured environment worker."""

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from time import monotonic
from uuid import uuid4

import httpx

from .native import EnvironmentSpec, EnvironmentStep, NativeEnvironment, fixture_digest, native_call, resolve_game


class Episode:
    def __init__(self, operation: Callable[[EnvironmentStep | None], Awaitable[dict]], metrics: dict):
        self.operation = operation
        self.metrics = metrics
        self.sequence = 0

    async def _call(self, step: EnvironmentStep | None) -> dict:
        start = monotonic()
        try:
            result = await self.operation(step)
        finally:
            self.metrics["operation_seconds"] += monotonic() - start
        self.metrics["native_seconds"] += result["seconds"]
        return result

    async def reset(self) -> dict:
        return await self._call(None)

    async def step(self, command: str) -> dict:
        step = EnvironmentStep(sequence=self.sequence + 1, command=command)
        result = await self._call(step)
        self.sequence = step.sequence
        return result


async def _request(client: httpx.AsyncClient, method: str, url: str, **kwargs) -> httpx.Response:
    # Replay the same lease ID and message if the acknowledgement was lost.
    try:
        return await client.request(method, url, **kwargs)
    except httpx.TransportError:
        return await client.request(method, url, **kwargs)


@asynccontextmanager
async def _remote_episode(spec: EnvironmentSpec, metrics: dict, worker_url: str, token: str):
    lease_id = str(uuid4())
    endpoint = f"{worker_url.rstrip('/')}/environment/{lease_id}"
    metrics["lease_id"] = lease_id
    async with httpx.AsyncClient(
        headers={"Authorization": f"Bearer {token}"}, timeout=httpx.Timeout(30, connect=5), trust_env=False,
    ) as client:
        async def operate(step: EnvironmentStep | None) -> dict:
            action = "reset" if step is None else "step"
            kwargs = {} if step is None else {"json": step.model_dump()}
            response = await _request(client, "POST", f"{endpoint}/{action}", **kwargs)
            response.raise_for_status()
            return response.json()

        try:
            start = monotonic()
            try:
                async with asyncio.timeout(120):
                    while True:
                        response = await _request(client, "PUT", endpoint, json=spec.model_dump())
                        if response.status_code != 409:
                            response.raise_for_status()
                            break
                        # Wait for the worker to finish an existing episode.
                        metrics["capacity_retries"] += 1
                        await asyncio.sleep(0.2)
            finally:
                metrics["acquire_seconds"] = monotonic() - start
            yield Episode(operate, metrics)
        finally:
            # A lost PUT acknowledgement may have reserved a slot. TTL covers a dropped client.
            start = monotonic()
            try:
                async with asyncio.timeout(3):
                    (await _request(client, "DELETE", endpoint)).raise_for_status()
            except (httpx.HTTPError, TimeoutError):
                metrics["release_failed"] = True
            finally:
                metrics["release_seconds"] = monotonic() - start


@asynccontextmanager
async def open_episode(
    root: Path, game: str, max_steps: int, revision: str, metrics: dict,
    *, worker_url: str | None = None, token: str | None = None,
):
    root = root.resolve()
    path = Path(game)
    relative = path.resolve().relative_to(root).as_posix() if path.is_absolute() else path.as_posix()
    path = resolve_game(root, relative)
    spec = EnvironmentSpec(
        revision=revision, game=path.relative_to(root).as_posix(), digest=fixture_digest(path), max_steps=max_steps,
    )
    metrics.update(
        placement="remote" if worker_url else "local", acquire_seconds=0.0, capacity_retries=0,
        operation_seconds=0.0, native_seconds=0.0, release_seconds=0.0,
        fixture_digest=spec.digest,
    )
    if worker_url:
        if not token:
            raise ValueError("An environment worker token is required")
        async with _remote_episode(spec, metrics, worker_url, token) as episode:
            yield episode
        return

    start = monotonic()
    env = NativeEnvironment(path, spec)

    async def operate(step: EnvironmentStep | None) -> dict:
        return await native_call(env.request, None if step is None else step.command)

    try:
        await native_call(env.receive)
        metrics["acquire_seconds"] = monotonic() - start
        yield Episode(operate, metrics)
    finally:
        start = monotonic()
        await native_call(env.close)
        metrics["release_seconds"] = monotonic() - start
