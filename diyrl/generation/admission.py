"""Verified physical membership for a single run-local generation proxy."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass
import hashlib
import json
from time import monotonic, time
from typing import Literal
from uuid import uuid4
from urllib.parse import urlsplit

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator

from .protocol import Version, WorkerID


Backend = Literal["mac", "cuda"]


def _origin(value: str) -> str:
    parsed = urlsplit(value)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username is not None
            or parsed.path not in {"", "/"} or parsed.query or parsed.fragment or parsed.port == 0):
        raise ValueError("The generation worker URL must be an HTTP(S) origin")
    return value.rstrip("/")


class WorkerReady(BaseModel):
    backend: Backend
    url: str
    slots: int = Field(gt=0)
    version: Version
    native_version: str = Field(min_length=1)
    dispatch_epoch: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    max_input_tokens: int | None = Field(default=None, gt=0)
    max_context_tokens: int | None = Field(default=None, gt=0)

    _validate_origin = field_validator("url")(_origin)

    @model_validator(mode="after")
    def check_versions(self):
        if self.native_version.strip().lower() in {"", "-1", "none", "unknown"}:
            raise ValueError("The worker must confirm a native policy version")
        if self.backend != "cuda" and self.dispatch_epoch is not None:
            raise ValueError("Only Spark controllers can advertise a dispatch epoch")
        if self.backend == "mac" and self.native_version != self.version:
            raise ValueError("Mac workers publish the canonical policy version directly")
        return self

    def fits(self, prompt_tokens: int, new_tokens: int) -> bool:
        return (
            (self.max_input_tokens is None or prompt_tokens <= self.max_input_tokens)
            and (self.max_context_tokens is None or prompt_tokens + new_tokens <= self.max_context_tokens)
        )


class Cohort(BaseModel):
    version: Version
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    workers: dict[WorkerID, WorkerReady]


class VerifiedWorker(WorkerReady):
    """The trainer has checked the activation receipt and probed this native process."""

    model_config = ConfigDict(extra="forbid", strict=True)
    manifest_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    child_pid: int = Field(gt=0)
    scheduler_pid: int | None = Field(default=None, gt=0)
    max_input_tokens: int = Field(gt=0)
    max_context_tokens: int = Field(gt=0)


class Publication(Cohort):
    """Resolved async phase, authenticated by the trainer-to-proxy channel."""

    model_config = ConfigDict(extra="forbid")
    proxy_epoch: str = Field(pattern=r"^[0-9a-f]{32}$")
    previous_id: str | None = Field(pattern=r"^[0-9a-f]{64}$")
    use_sparks: StrictBool
    smg_mac_addresses: int = Field(ge=0, le=4, strict=True)
    workers: dict[WorkerID, VerifiedWorker]
    expires_at: float = Field(gt=0, allow_inf_nan=False)

    @field_validator("version")
    @classmethod
    def canonical_version(cls, value):
        step = value.split("-")[1]
        if len(step) > 18 or step != f"{int(step):06d}":
            raise ValueError("Use the canonical run and zero-padded iteration")
        return value

    @property
    def publication_id(self) -> str:
        # Stable across lost acknowledgements. Includes run, iteration, manifest,
        # every worker identity, native version, routing limit and origin.
        message = json.dumps(self.model_dump(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(message.encode()).hexdigest()


class DrainRequest(BaseModel):
    publication_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    backend: Backend
    timeout: float = Field(default=600, gt=0, le=3600)


@dataclass
class Worker:
    worker_id: str
    ready: WorkerReady
    accepting: bool = True
    failed: bool = False
    reserved: int = 0
    first_failure: str | None = None


class PublicationGate:
    """Serialize admission and scoped drains. Generation never takes this lock."""

    def __init__(self, slots: dict[str, int]):
        self.epoch = uuid4().hex
        self.slots = slots
        self.lock = asyncio.Lock()
        self.receipt = None
        self.drained = {}
        self.cancelled = set()
        self.closed = False
        self.opened = None
        self.first_dispatch = {}

    async def close(self):
        self.closed = True
        async with self.lock:
            pass  # Settle any registry mutation before closing the router.

    def cancel(self, publication_id):
        # A cancellation may overtake the PUT, or arrive during registry I/O.
        # A committed publication must go through its normal physical drains.
        if self.receipt and self.receipt["publication_id"] == publication_id:
            return self.receipt
        self.cancelled.add(publication_id)
        return None

    def _validate(self, pool, plan):
        addresses = pool.shared_router.mac_addresses if pool.shared_router else 0
        if plan.smg_mac_addresses != addresses:
            raise HTTPException(409, "Unexpected generation router layout")
        expected = {name for name, url in pool.disk_origins.items() if plan.use_sparks or url == pool.mac_origin}
        if set(plan.workers) != expected:
            missing = sorted(expected - plan.workers.keys())
            extra = sorted(plan.workers.keys() - expected)
            raise HTTPException(409, f"Incomplete generation plan (missing={missing}, unexpected={extra})")
        for name, ready in plan.workers.items():
            pool._check_disk_worker(name, ready)
            if (ready.version != plan.version or ready.manifest_sha256 != plan.manifest_sha256
                    or ready.slots != self.slots[ready.backend] or ready.max_input_tokens >= ready.max_context_tokens
                    or (ready.backend == "mac" and ready.scheduler_pid is None)):
                raise HTTPException(409, f"Unverified generation version, manifest or limits for {name}")
        previous_id = self.receipt["publication_id"] if self.receipt else None
        if plan.previous_id != previous_id:
            raise HTTPException(409, "Unexpected previous publication")
        if self.receipt:
            run, step = plan.version.split("-")
            last_run, last_step = self.receipt["version"].split("-")
            if run != last_run or int(step) != int(last_step) + 1:
                raise HTTPException(409, "Stale or out-of-order generation publication")
        if (pool.draining or pool.release_metrics.pending or pool.release_metrics.unresolved
                or any(w.failed or w.accepting or w.reserved or w.ready.backend not in self.drained
                       for w in pool.workers.values())):
            raise HTTPException(409, "Previous physical generation workers are not safely drained")

    @asynccontextmanager
    async def _transition(self, seconds):
        deadline = asyncio.get_running_loop().time() + seconds
        try:
            async with asyncio.timeout_at(deadline), self.lock:
                if asyncio.get_running_loop().time() >= deadline:
                    raise TimeoutError
                yield
        except TimeoutError as exc:
            raise HTTPException(504, "Generation admission transition timed out") from exc

    async def publish(self, pool, plan: Publication) -> dict:
        key = plan.publication_id
        if time() >= plan.expires_at:
            raise HTTPException(409, "Expired generation publication")
        async with self._transition(min(pool.admission_timeout, plan.expires_at - time())):
            if self.closed or key in self.cancelled or plan.proxy_epoch != self.epoch:
                raise HTTPException(409, "Cancelled publication or wrong proxy instance")
            if self.receipt and self.receipt["publication_id"] == key:
                if not all(w.accepting and not w.failed for w in pool.workers.values()):
                    raise HTTPException(409, "Publication has already started draining")
                if pool.shared_router is not None:
                    pool.shared_router.check()
                return self.receipt
            self._validate(pool, plan)
            candidates = {name: Worker(name, ready) for name, ready in plan.workers.items()}

            def commit():
                # One event-loop turn under the registry lock. Existing waiters
                # hold the same dict, so stale syncs see the committed contents.
                if self.closed or key in self.cancelled or time() >= plan.expires_at:
                    raise HTTPException(409, "Generation publication closed before commit")
                pool.workers.clear()
                pool.workers.update(candidates)
                self.drained.clear()
                self.first_dispatch.clear()
                self.opened = monotonic()
                self.receipt = {
                    "publication_id": key, "version": plan.version,
                    "manifest_sha256": plan.manifest_sha256, "workers": sorted(candidates),
                    "endpoints": len(pool.shared_router.adapters) if pool.shared_router else len(candidates),
                    "open_sessions": len(pool.episodes), "opened_at": time(),
                    "waiting_turns": sum(e.request_id is not None for e in pool.episodes.values()),
                }
                pool.changed.set()

            if pool.shared_router is None:
                commit()
            else:
                try:
                    await pool.shared_router.sync(candidates, commit=commit)
                except BaseException:
                    pool.changed.set()
                    raise
            return self.receipt

    async def drain(self, pool, request: DrainRequest) -> dict:
        async with self._transition(request.timeout):
            if not self.receipt or request.publication_id != self.receipt["publication_id"]:
                raise HTTPException(409, "Drain does not match the current generation publication")
            role = request.backend
            if not any(w.ready.backend == role for w in pool.workers.values()):
                raise HTTPException(409, "Backend is not in this publication")
            if role not in self.drained:
                result = await pool._drain(request)
                self.drained[role] = {**result, "publication_id": request.publication_id,
                                      "first_dispatch_seconds": dict(self.first_dispatch)}
            return self.drained[role]
