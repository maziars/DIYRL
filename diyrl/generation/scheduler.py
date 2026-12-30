"""Schedule versioned trajectories on a generation worker."""

import asyncio
from contextlib import contextmanager
from dataclasses import dataclass, field
import re
from time import monotonic
from typing import Annotated
from uuid import uuid4

from fastapi import HTTPException
from pydantic import BaseModel, Field


SESSION_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_-]{0,95}"
TrajectoryID = Annotated[str, Field(pattern=f"^{SESSION_PATTERN}$")]
TRAJECTORY_TIMEOUT = 1200
_ACQUISITION = re.compile(r"^acq-[a-f0-9]{32}-")


def acquisition_id(session: str) -> str:
    """A single-use physical trajectory key. The suffix is only for tracing."""
    prefix = f"acq-{uuid4().hex}-"
    return prefix + session[-(96 - len(prefix)):]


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
    dispatched: set[str] = field(default_factory=set)
    single_turn: bool = False


class TrajectoryScheduler:
    """Hold one slot for each live episode and pin its turns to one policy."""

    def __init__(self, slots: int, timeout: float = TRAJECTORY_TIMEOUT):
        self.slots = slots
        self.timeout = timeout
        self._leases: dict[str, Lease] = {}
        # None is an out-of-order DELETE fence. Only a retired lease can
        # supply evidence that an acquisition belonged to a particular policy.
        self._retired: dict[str, str | None] = {}
        self._changed = asyncio.Event()

    def policy_activated(self) -> None:
        # The router pins physical registrations to one exact version. Old
        # PUTs cannot pass policy_lag() once the worker changes policy.
        if self._leases:
            raise RuntimeError("Cannot change policy with outstanding leases")
        self._retired.clear()

    def _reap(self) -> None:
        now = monotonic()
        for session, lease in list(self._leases.items()):
            if lease.request_id is None and (lease.released or now >= lease.deadline):
                if _ACQUISITION.match(session):
                    self._retired[session] = lease.version
                del self._leases[session]
                self._changed.set()

    @property
    def occupied(self) -> int:
        self._reap()
        return len(self._leases)

    def acquire(self, session: str, target: RolloutTarget, available_policy: str | None, *,
                single_turn: bool = False) -> str:
        self._reap()
        if single_turn and not _ACQUISITION.match(session):
            raise HTTPException(409, "Single-turn release requires a physical acquisition")
        if _ACQUISITION.match(session) and target.max_lag != 0:
            raise HTTPException(409, "Physical acquisitions require an exact policy")
        if session in self._retired:
            raise HTTPException(409, "This acquisition has already been released")
        if lease := self._leases.get(session):
            if (lease.target != target or lease.single_turn != single_turn
                    or lease.released or monotonic() >= lease.deadline):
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
        self._leases[session] = Lease(target, available_policy, monotonic() + self.timeout,
                                      single_turn=single_turn)
        return available_policy

    def finish_single_turn(self, session: str) -> bool:
        """Called immediately after turn() exits, before returning a successful response."""
        lease = self._leases.get(session)
        return bool(lease and lease.single_turn and lease.request_id is None and self.release(session))

    def confirmed_retired(self, session: str, policy: str) -> bool:
        # A pending DELETE can retire an ID while its last native request still runs.
        # Unknown IDs (including after a process restart) are never positive evidence.
        return self._retired.get(session) == policy and session not in self._leases

    def release(self, session: str) -> bool:
        # DELETE can overtake a timed-out PUT, even if no slot exists yet.
        if _ACQUISITION.match(session):
            self._retired.setdefault(session, None)
        if lease := self._leases.get(session):
            lease.released = True
            self._reap()
        return session not in self._leases

    @contextmanager
    def turn(self, session: str, request_id: str):
        lease = self._leases.get(session)
        if lease is None or lease.released or monotonic() >= lease.deadline:
            raise HTTPException(409, "Trajectory lease is unavailable")
        if lease.request_id is not None:
            raise HTTPException(409, "Trajectory already has a generation request")
        if _ACQUISITION.match(session):
            if request_id in lease.dispatched or (lease.single_turn and lease.dispatched):
                raise HTTPException(409, "Generation request was already dispatched")
            lease.dispatched.add(request_id)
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
