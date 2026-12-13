"""Schedule versioned trajectories on a generation worker."""

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass
from time import monotonic
from typing import Annotated

from fastapi import HTTPException
from pydantic import BaseModel, Field


SESSION_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}"
TrajectoryID = Annotated[str, Field(pattern=f"^{SESSION_PATTERN}$")]
TRAJECTORY_TIMEOUT = 1200


class RolloutTarget(BaseModel):
    run: str = Field(pattern=r"^[a-f0-9]{32}$")
    rollout_id: int = Field(ge=0)
    max_lag: int = Field(default=1, ge=0, le=1)


def policy_lag(version: str, target: RolloutTarget) -> int:
    run, _, step = version.partition("-")
    if run == target.run and step.isdecimal():
        lag = target.rollout_id - int(step)
        if 0 <= lag <= target.max_lag:
            return lag
    raise ValueError(f"Policy {version} is outside the allowed lag for rollout {target.rollout_id} of {target.run}")


@dataclass
class Lease:
    target: RolloutTarget
    version: str
    deadline: float
    request_id: str | None = None
    released: bool = False


class TrajectoryScheduler:
    """Hold one slot for each live episode and pin its turns to one policy."""

    def __init__(self, slots: int, timeout: float = TRAJECTORY_TIMEOUT):
        self.slots = slots
        self.timeout = timeout
        self._leases: dict[str, Lease] = {}
        self._changed = asyncio.Event()

    def _reap(self) -> None:
        now = monotonic()
        for session, lease in list(self._leases.items()):
            if lease.request_id is None and (lease.released or now >= lease.deadline):
                del self._leases[session]
                self._changed.set()

    @property
    def occupied(self) -> int:
        self._reap()
        return len(self._leases)

    def acquire(self, session: str, target: RolloutTarget, available_policy: str | None) -> str:
        self._reap()
        if lease := self._leases.get(session):
            if lease.target != target or lease.released or monotonic() >= lease.deadline:
                raise HTTPException(409, "Conflicting trajectory lease")
            return lease.version
        if available_policy is None:
            raise HTTPException(503, "Policy activation is in progress or generation is unavailable")
        try:
            policy_lag(available_policy, target)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        if len(self._leases) >= self.slots:
            raise HTTPException(429, "All trajectory slots are occupied")
        self._leases[session] = Lease(target, available_policy, monotonic() + self.timeout)
        return available_policy

    def release(self, session: str) -> None:
        if lease := self._leases.get(session):
            lease.released = True
            self._reap()

    @contextmanager
    def turn(self, session: str, request_id: str):
        lease = self._leases.get(session)
        if lease is None or lease.released or monotonic() >= lease.deadline:
            raise HTTPException(409, "Trajectory lease is unavailable")
        if lease.request_id is not None:
            raise HTTPException(409, "Trajectory already has a generation request")
        lease.request_id = request_id
        try:
            yield lease.version
        finally:
            lease.request_id = None
            self._reap()
            self._changed.set()

    def running_policy(self, session: str, request_id: str) -> str | None:
        lease = self._leases.get(session)
        return lease.version if lease and lease.request_id == request_id else None

    async def wait_idle(self) -> None:
        while self.occupied:
            deadlines = [lease.deadline for lease in self._leases.values() if lease.request_id is None]
            remaining = max(0, min(deadlines) - monotonic()) if deadlines else None
            self._changed.clear()
            try:
                async with asyncio.timeout(remaining):
                    await self._changed.wait()
            except TimeoutError:
                # An abandoned lease expires even when no more requests arrive.
                continue
