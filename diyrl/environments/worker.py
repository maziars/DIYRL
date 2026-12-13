"""Serve a bounded pool of native ALFWorld leases."""

import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass, field
import hmac
import logging
from pathlib import Path
import socket
from time import monotonic
from uuid import UUID, uuid4

from fastapi import Depends, FastAPI, Header, HTTPException
import uvicorn

from .native import EnvironmentSpec, EnvironmentStep, NativeEnvironment, fixture_digest, native_call, resolve_game


logger = logging.getLogger(__name__)


@dataclass
class EnvironmentLease:
    spec: EnvironmentSpec
    touched: float = field(default_factory=monotonic)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    env: NativeEnvironment | None = None
    initial: dict | None = None
    last_step: EnvironmentStep | None = None
    last_result: dict | None = None


class EnvironmentSlots:
    def __init__(self, root: Path, revision: str, slots: int, idle_timeout: float):
        self.root = root
        self.revision = revision
        self.slots = slots
        self.idle_timeout = idle_timeout
        self.leases: dict[str, EnvironmentLease] = {}

    @property
    def available(self) -> int:
        return self.slots - len(self.leases)

    async def acquire(self, lease_id: str, spec: EnvironmentSpec) -> None:
        if spec.revision != self.revision:
            raise HTTPException(422, "ALFWorld dataset revision unavailable")
        lease = self.leases.get(lease_id)
        if lease is None:
            if self.available <= 0:
                raise HTTPException(409, "environment slots full")
            lease = self.leases[lease_id] = EnvironmentLease(spec)
        async with lease.lock:
            self._check(lease_id, lease)
            if lease.spec != spec:
                raise HTTPException(409, "lease already has a different task")
            if lease.env is not None:
                return
            try:
                game = resolve_game(self.root, spec.game)
                digest = await asyncio.to_thread(fixture_digest, game)
            except (OSError, ValueError) as exc:
                await self._close(lease_id, lease)
                raise HTTPException(422, "ALFWorld fixture unavailable") from exc
            except BaseException:
                await self._close(lease_id, lease)
                raise
            if digest != spec.digest:
                await self._close(lease_id, lease)
                raise HTTPException(422, "ALFWorld fixture digest mismatch")
            try:
                lease.env = NativeEnvironment(game, spec)
                await native_call(lease.env.receive)
                lease.touched = monotonic()
            except BaseException:
                await self._close(lease_id, lease)
                raise

    def _lease(self, lease_id: str) -> EnvironmentLease:
        lease = self.leases.get(lease_id)
        if lease is None:
            raise HTTPException(404, "environment lease expired")
        return lease

    def _check(self, lease_id: str, lease: EnvironmentLease) -> None:
        if self._lease(lease_id) is not lease:
            raise HTTPException(409, "environment lease lost")

    async def _close(self, lease_id: str, lease: EnvironmentLease) -> None:
        try:
            if lease.env is not None:
                await native_call(lease.env.close)
        finally:
            self.leases.pop(lease_id, None)

    async def reset(self, lease_id: str) -> dict:
        lease = self._lease(lease_id)
        async with lease.lock:
            self._check(lease_id, lease)
            if lease.last_step is not None:
                raise HTTPException(409, "environment has already stepped")
            if lease.initial is None:
                try:
                    lease.initial = await native_call(lease.env.request, None)
                except BaseException:
                    await self._close(lease_id, lease)
                    raise
            lease.touched = monotonic()
            return lease.initial

    async def step(self, lease_id: str, step: EnvironmentStep) -> dict:
        lease = self._lease(lease_id)
        async with lease.lock:
            self._check(lease_id, lease)
            if step == lease.last_step:
                lease.touched = monotonic()
                return lease.last_result
            expected = 1 if lease.last_step is None else lease.last_step.sequence + 1
            if lease.initial is None or step.sequence != expected or (lease.last_result or {}).get("done"):
                raise HTTPException(409, "invalid environment step sequence")
            try:
                lease.last_result = await native_call(lease.env.request, step.command)
            except BaseException:
                await self._close(lease_id, lease)
                raise
            lease.last_step = step
            lease.touched = monotonic()
            return lease.last_result

    async def release(self, lease_id: str, *, expired_at: float | None = None) -> None:
        lease = self.leases.get(lease_id)
        if lease is None:
            return
        async with lease.lock:
            if self.leases.get(lease_id) is not lease:
                return
            if expired_at is not None and lease.touched > expired_at:
                return
            await self._close(lease_id, lease)

    async def reap(self) -> None:
        cutoff = monotonic() - self.idle_timeout
        for lease_id, lease in list(self.leases.items()):
            if not lease.lock.locked() and lease.touched <= cutoff:
                await self.release(lease_id, expired_at=cutoff)


def create_app(pool: EnvironmentSlots, token: str, *, smoke_game: Path | None = None) -> FastAPI:
    if not token:
        raise ValueError("An environment worker token is required")

    async def auth(authorization: str = Header(default="")) -> None:
        if not hmac.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "Invalid environment worker credentials")

    async def reap_expired() -> None:
        while True:
            await asyncio.sleep(min(5, pool.idle_timeout / 2))
            try:
                await pool.reap()
            except Exception:
                logger.exception("Could not reap expired environment leases")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if smoke_game:
            lease_id = str(uuid4())
            await pool.acquire(lease_id, EnvironmentSpec(
                revision=pool.revision,
                game=smoke_game.relative_to(pool.root).as_posix(),
                digest=fixture_digest(smoke_game),
                max_steps=4,
            ))
            try:
                await pool.reset(lease_id)
            finally:
                await pool.release(lease_id)
        reaper = asyncio.create_task(reap_expired())
        try:
            yield
        finally:
            reaper.cancel()
            with suppress(asyncio.CancelledError):
                await reaper
            for lease_id in list(pool.leases):
                try:
                    await pool.release(lease_id)
                except Exception:
                    logger.exception("Could not close environment lease %s", lease_id)

    app = FastAPI(lifespan=lifespan, dependencies=[Depends(auth)], docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/status")
    async def status() -> dict:
        return {
            "worker_id": socket.gethostname(),
            "dataset_revision": pool.revision,
            "environment_slots": pool.slots,
            "environment_available": pool.available,
        }

    @app.put("/environment/{lease_id}", status_code=204)
    async def acquire(lease_id: UUID, spec: EnvironmentSpec) -> None:
        await pool.acquire(str(lease_id), spec)

    @app.post("/environment/{lease_id}/reset")
    async def reset(lease_id: UUID) -> dict:
        return await pool.reset(str(lease_id))

    @app.post("/environment/{lease_id}/step")
    async def step(lease_id: UUID, action: EnvironmentStep) -> dict:
        return await pool.step(str(lease_id), action)

    @app.delete("/environment/{lease_id}", status_code=204)
    async def release(lease_id: UUID) -> None:
        await pool.release(str(lease_id))

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument("--dataset-revision", default="alfworld-2.1.1")
    parser.add_argument("--token-file", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8900)
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--lease-ttl", type=float, default=1800, help="Idle lease timeout in seconds")
    args = parser.parse_args()
    if args.slots < 1 or not 0 < args.lease_ttl < float("inf"):
        parser.error("Provide positive slots and a finite positive lease TTL")
    root = args.dataset_root.expanduser().resolve()
    smoke_game = next(root.rglob("*.tw-pddl"), None)
    if smoke_game is None:
        parser.error("The dataset root must contain ALFWorld .tw-pddl games")
    token = args.token_file.expanduser().read_text().strip()
    uvicorn.run(
        create_app(EnvironmentSlots(root, args.dataset_revision, args.slots, args.lease_ttl), token, smoke_game=smoke_game),
        host=args.host, port=args.port,
    )


if __name__ == "__main__":
    main()
