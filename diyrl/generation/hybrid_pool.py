"""Run-local generation leases and turn-boundary handoffs for Dressage TITO."""

import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict, dataclass, field
import hmac
import json
import logging
import math
import os
from pathlib import Path
from time import monotonic, time

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException
import httpx
import uvicorn

from diyrl.gb10.proxy import GB10RouterClient, tito_app
from diyrl.profiles import PROFILES, QWEN3

from . import router_options
from .admission import Backend, Cohort, DrainRequest, Publication, PublicationGate, Worker, WorkerReady, _origin
from .protocol import WorkerID, turn_key, validate_native_turn
from .config import synchronous_rollouts, uses_spark_disk_workers
from .lease_cleanup import ReleaseMetrics, release_lease
from .spark_dispatch import Turn, confirm_no_dispatch
from .scheduler import RolloutTarget, TRAJECTORY_TIMEOUT, TrajectoryID, acquisition_id, policy_lag


logger = logging.getLogger(__name__)
# Distinct from "no capacity": the membership change already happened.
_RESELECT = object()


@dataclass
class Episode:
    target: RolloutTarget
    deadline: float
    worker: Worker | None = None
    acquisition: str | None = None
    request_id: str | None = None
    selection_done: asyncio.Event | None = None
    last_served_version: str | None = None
    dispatched: set[str] = field(default_factory=set)
    abort_requested: bool = False
    releasing: asyncio.Task | None = None
    release_error: str | None = None
    closing: bool = False
    turns: list[dict] = field(default_factory=list)


class HybridRouterClient(GB10RouterClient):
    """Route complete model turns while preserving the caller's TITO session."""

    def __init__(
        self, mac_origin: str | None, token: str, *, request_timeout: float = 175, admission_timeout: float = 600,
        trajectory_timeout: float = TRAJECTORY_TIMEOUT, cohort_origins: dict[str, str] | None = None,
        individual_admission: bool = False, require_exact_policy: bool = False,
        router_origin: str = "http://127.0.0.1", release_after_turn: bool = False,
        shared_router=None, joint_slots: dict[Backend, int] | None = None, **transport_options,
    ):
        if not token:
            raise ValueError("The generation worker token file is empty")
        self.mac_origin = _origin(mac_origin) if mac_origin is not None else None
        if self.mac_origin is None and individual_admission:
            raise ValueError("Spark-only generation requires synchronous rollouts")
        # Disk workers share an authenticated, versioned transport. They can be admitted
        # individually during lookahead or atomically for a synchronous collection.
        self.disk_origins = None if cohort_origins is None else {k: _origin(v) for k, v in cohort_origins.items()}
        if self.disk_origins is not None:
            origins = set(self.disk_origins.values())
            if (len(origins) != len(self.disk_origins) or len(origins - {self.mac_origin}) not in (1, 2)
                    or (self.mac_origin is not None and self.mac_origin not in origins)):
                raise ValueError("Expected one or two distinct Spark origins and the configured Mac, if present")
        if shared_router is not None and self.disk_origins is None:
            raise ValueError("A shared router requires verified disk-sidecar endpoints")
        if joint_slots is not None and not (
            individual_admission and self.disk_origins and self.mac_origin
            and set(joint_slots) == {"mac", "cuda"} and min(joint_slots.values()) > 0
        ):
            raise ValueError("Joint admission requires asynchronous disk sidecars and a Mac generator")
        self.publications = PublicationGate(joint_slots) if joint_slots else None
        self.shared_router = shared_router
        self.release_after_turn = release_after_turn or shared_router is not None
        self.atomic_cohort = self.disk_origins is not None and not individual_admission
        self.require_exact_policy = self.atomic_cohort or require_exact_policy or self.mac_origin is None
        self.token = token
        timeout = httpx.Timeout(request_timeout, connect=5)
        super().__init__(self.mac_origin or _origin(router_origin), timeout=timeout, **transport_options)
        # Raw Slime CUDA engines use the unauthenticated client above. Only configured
        # Mac or disk-worker APIs receive the run's bearer token.
        auth = {"Authorization": f"Bearer {token}"}
        self.worker_api = None
        if self.mac_origin is not None:
            self.worker_api = GB10RouterClient(self.mac_origin, timeout=timeout, headers=auth, **transport_options)
        self.spark_api = None
        if self.disk_origins:
            # The proxy-to-sidecar hop is independent of the sidecar's own
            # native HTTP client. Avoid carrying idle sockets across bursts.
            spark = next(url for url in self.disk_origins.values() if url != self.mac_origin)
            options = dict(transport_options)
            limit = options["limits"].max_connections if "limits" in options else 100
            options["limits"] = httpx.Limits(max_connections=limit, max_keepalive_connections=0)
            self.spark_api = GB10RouterClient(spark, timeout=timeout, headers=auth, **options)
        self.spark_attempts = 0
        self.spark_read_errors = 0
        self.spark_fenced = 0
        self.spark_unconfirmed = 0
        self.release_metrics = ReleaseMetrics()
        self.retry_http = None
        if self.mac_origin:
            self.retry_http = httpx.AsyncClient(
                headers={"Authorization": f"Bearer {token}"}, trust_env=False,
                limits=httpx.Limits(max_keepalive_connections=0), transport=transport_options.get("transport"),
            )
        self.admission_timeout = admission_timeout
        self.trajectory_timeout = trajectory_timeout
        self.cohort = None
        self.closing_cohort = False
        self.workers: dict[str, Worker] = {}
        self.episodes: dict[str, Episode] = {}
        self.draining: set[Backend] = set()
        self.changed = asyncio.Event()

    async def sync_router(self):
        if self.shared_router is not None:
            await self.shared_router.sync(self.workers)

    def _check_disk_worker(self, name: str, ready: WorkerReady) -> None:
        if (self.disk_origins.get(name) != ready.url or ready.native_version != ready.version
                or ready.backend != ("mac" if ready.url == self.mac_origin else "cuda")):
            raise HTTPException(409, "A worker has the wrong identity, backend or native policy")

    def open_cohort(self, cohort: Cohort) -> None:
        if not self.atomic_cohort:
            raise HTTPException(409, "This proxy uses individual worker admission")
        if self.cohort == cohort and all(worker.accepting and not worker.failed for worker in self.workers.values()):
            return
        if (self.cohort is not None or self.episodes or self.draining or self.closing_cohort
                or any(w.failed or w.accepting or w.reserved for w in self.workers.values())):
            raise HTTPException(409, "Drain the previous cohort before admitting a policy")
        if set(cohort.workers) != set(self.disk_origins):
            raise HTTPException(409, "Incomplete or unexpected physical workers")
        for name, worker in cohort.workers.items():
            self._check_disk_worker(name, worker)
            if worker.version != cohort.version:
                raise HTTPException(409, "Worker policy differs from the published cohort")
        # No awaits between verification and admission of all configured worker records.
        self.workers = {name: Worker(name, ready) for name, ready in cohort.workers.items()}
        self.cohort = cohort
        self.changed.set()

    async def close_cohort(self, timeout: float) -> dict:
        if not self.atomic_cohort:
            raise HTTPException(409, "This proxy uses individual worker admission")
        if self.closing_cohort:
            raise HTTPException(409, "A cohort drain is in progress")
        self.closing_cohort = True
        try:
            self.cohort = None
            for worker in self.workers.values():
                worker.accepting = False
            self.changed.set()
            backends = {worker.ready.backend for worker in self.workers.values()}
            await asyncio.gather(*(self.drain(DrainRequest(backend=role, timeout=timeout)) for role in backends))
            if self.episodes:
                raise HTTPException(409, "A synchronous collection still has open episodes")
            return self.status()
        finally:
            self.closing_cohort = False

    def open_worker(self, worker_id: str, ready: WorkerReady) -> None:
        if self.publications is not None:
            raise HTTPException(409, "Use a verified phase publication instead of individual admission")
        if self.atomic_cohort:
            raise HTTPException(409, "Use atomic cohort publication for synchronous generation")
        if self.disk_origins is not None:
            self._check_disk_worker(worker_id, ready)
            if ready.max_context_tokens is None or ready.max_input_tokens is None:
                raise HTTPException(409, "Disk worker admission requires verified token limits")
        if ready.backend in self.draining:
            raise HTTPException(409, "Drain must finish before opening this backend")
        if ready.backend == "mac" and ready.url != self.mac_origin:
            raise HTTPException(409, "Mac worker origin does not match the configured endpoint")
        if any(other_id != worker_id and other.ready.url == ready.url for other_id, other in self.workers.items()):
            raise HTTPException(409, "The worker origin is already registered")
        if worker := self.workers.get(worker_id):
            if worker.failed or worker.ready.backend != ready.backend or worker.ready.url != ready.url:
                raise HTTPException(409, "Worker identity changed or needs recovery")
            if worker.accepting and worker.ready == ready:
                return
            if worker.accepting or worker.reserved:
                raise HTTPException(409, "Drain the worker before replacing its verified policy")
        self.workers[worker_id] = Worker(worker_id, ready)
        self.changed.set()

    def register(self, session: str, target: RolloutTarget) -> None:
        if self.publications is not None and self.publications.closed:
            raise HTTPException(503, "Generation proxy is shutting down")
        self._expire()
        if self.require_exact_policy:
            version = f"{target.run}-{target.rollout_id:06d}"
            if self.atomic_cohort and (self.cohort is None or self.cohort.version != version):
                raise HTTPException(409, "Trajectory requires the exactly published synchronous cohort")
            if target.max_lag != 0 or not any(w.accepting and w.ready.version == version for w in self.workers.values()):
                raise HTTPException(409, "Trajectory requires a verified worker with the exact synchronous policy")
        if episode := self.episodes.get(session):
            if episode.target != target or episode.closing:
                raise HTTPException(409, "Conflicting trajectory registration")
            return
        self.episodes[session] = Episode(target, monotonic() + self.trajectory_timeout)

    def _fault(self, worker: Worker, reason: str) -> None:
        logger.error("Closing hybrid worker %s: %s", worker.worker_id, reason)
        worker.first_failure = worker.first_failure or reason
        worker.failed = True
        worker.accepting = False
        if self.atomic_cohort:
            self.cohort = None
            for member in self.workers.values():
                member.accepting = False
        self.changed.set()

    def _start_release(self, session: str, episode: Episode) -> asyncio.Task | None:
        if episode.releasing is None and episode.worker is not None and not episode.release_error:
            if episode.worker.ready.backend == "mac":
                metrics = self.release_metrics
                metrics.pending += 1
                metrics.peak_pending = max(metrics.peak_pending, metrics.pending)
            episode.releasing = asyncio.create_task(self._release_worker(session, episode, episode.worker, monotonic()))
        return episode.releasing

    def _forget(self, session: str, episode: Episode) -> None:
        if self.episodes.get(session) is episode:
            del self.episodes[session]

    async def _release_worker(self, session: str, episode: Episode, worker: Worker, scheduled: float) -> None:
        try:
            if worker.ready.backend == "mac":
                episode.release_error = await release_lease(
                    self.worker_api.http, self.retry_http, self.release_metrics, origin=self.mac_origin,
                    worker=worker.worker_id, session=session, acquisition=episode.acquisition,
                    policy=worker.ready.version, scheduled=scheduled,
                )
        except (Exception, asyncio.CancelledError) as exc:
            # A detached cleanup must never turn an unexpected error into free capacity.
            episode.release_error = (
                f"Lease release worker={worker.worker_id} session={session} acquisition={episode.acquisition} "
                f"policy={worker.ready.version} elapsed_s={monotonic()-scheduled:.3f} "
                f"result={type(exc).__name__} disposition=unresolved"
            )
            if isinstance(exc, asyncio.CancelledError):
                raise
        finally:
            episode.releasing = None
            if worker.ready.backend == "mac":
                self.release_metrics.pending -= 1
            if episode.release_error:
                self.release_metrics.unresolved += 1
                self._fault(worker, episode.release_error)
            else:
                worker.reserved -= 1
                episode.worker = None
                episode.acquisition = None
                if episode.closing and episode.request_id is None:
                    self._forget(session, episode)
            self.changed.set()

    def _expire(self) -> None:
        now = monotonic()
        for session, episode in list(self.episodes.items()):
            if episode.request_id is None and now >= episode.deadline:
                episode.closing = True
                self._start_release(session, episode)
                if episode.worker is None:
                    self._forget(session, episode)

    async def drain(self, request: DrainRequest) -> dict:
        if self.publications is not None:
            return await self.publications.drain(self, request)
        if request.publication_id is not None:
            raise HTTPException(409, "This proxy does not use versioned phase admission")
        return await self._drain(request)

    async def _drain(self, request: DrainRequest) -> dict:
        if request.backend in self.draining:
            raise HTTPException(409, "A drain is already running for this backend")
        self.draining.add(request.backend)
        workers = [worker for worker in self.workers.values() if worker.ready.backend == request.backend]
        for worker in workers:
            worker.accepting = False
        self.changed.set()
        try:
            async with asyncio.timeout(request.timeout):
                while True:
                    for session, episode in self.episodes.items():
                        worker = episode.worker
                        if worker and worker.ready.backend == request.backend and episode.request_id is None:
                            self._start_release(session, episode)
                    for worker in workers:
                        if worker.failed:
                            raise HTTPException(503, f"Drain blocked by {worker.worker_id}: {worker.first_failure}")
                    if not any(worker.reserved for worker in workers):
                        break
                    self.changed.clear()
                    await self.changed.wait()
                # Physical reservations and cleanup, not a management response,
                # establish that the retiring backend has drained.
                await self.sync_router()
        except TimeoutError as exc:
            raise HTTPException(504, "Generation backend did not become idle") from exc
        finally:
            self.draining.remove(request.backend)
        receipt = {"backend": request.backend, "workers": [worker.worker_id for worker in workers]}
        if self.shared_router is not None:
            receipt["router"] = self.shared_router.status()
        if request.backend == "cuda" and self.disk_origins:
            receipt["spark_dispatch"] = self._dispatch_status()
        if request.backend == "mac":
            receipt["lease_cleanup"] = asdict(self.release_metrics)
        return receipt

    def _eligible(self, episode, excluded, prompt_tokens, new_tokens):
        latest = episode.last_served_version or (episode.turns[-1]["version"] if episode.turns else None)
        for worker in self.workers.values():
            ready = worker.ready
            if not worker.accepting or worker.failed or (worker.worker_id, ready.version) in excluded:
                continue
            if not ready.fits(prompt_tokens, new_tokens):
                continue
            try:
                lag = policy_lag(ready.version, episode.target)
            except ValueError:
                continue
            if latest is None or lag <= policy_lag(latest, episode.target):
                yield lag, worker

    def _choose(self, episode: Episode, excluded: set[tuple[str, str]], prompt_tokens: int, new_tokens: int) -> Worker | None:
        candidates = [
            (lag, w.reserved / w.ready.slots, w.worker_id, w)
            for lag, w in self._eligible(episode, excluded, prompt_tokens, new_tokens)
            if w.reserved < w.ready.slots
        ]
        return min(candidates)[-1] if candidates else None

    @staticmethod
    def _finish_selection(episode):
        if episode.selection_done is not None:
            episode.selection_done.set()
            episode.selection_done = None

    async def _destination(self, episode, excluded, ids, budget, auxiliary):
        """Constrain the policy first. Only the selected endpoint may claim a slot."""
        smg = self.shared_router
        if smg is None:
            return self._choose(episode, excluded, len(ids), budget)
        from .smg import SelectionUnavailable

        self._finish_selection(episode)
        smg.last_alias.set(None)
        smg.check()
        eligible = list(self._eligible(episode, excluded, len(ids), budget))
        if not eligible:
            return None
        best = min(lag for lag, _ in eligible)
        choices = [w for lag, w in eligible if lag == best]
        model = choices[0].ready.version
        # The pin filters by model, not by per-request maximum length or
        # temporary controller exclusions. Resolve such a constrained subset
        # locally before issuing any ticket. Never rerank a completed choice.
        cohort = [w for w in self.workers.values() if (w.accepting or w.reserved) and w.ready.version == model]
        if len(cohort) != len(choices):
            smg.counters["constrained"] += 1
            return min((w for w in choices if w.reserved < w.ready.slots),
                       key=lambda w: (w.reserved / w.ready.slots, w.worker_id), default=None)
        try:
            selected, episode.selection_done = await smg.select(self.workers, model, ids, auxiliary=auxiliary)
        except SelectionUnavailable:
            if all(w.accepting and self.workers.get(w.worker_id) is w for w in choices):
                raise
            smg.counters["stale"] += 1
            return _RESELECT
        waited = False
        while True:
            if episode.abort_requested or episode.closing or monotonic() >= episode.deadline:
                raise HTTPException(409, "Trajectory closed during worker selection")
            smg.check()
            # Re-read eligibility after every await. A worker with the same
            # name, URL and policy can still be a different cache incarnation.
            current = list(self._eligible(episode, excluded, len(ids), budget))
            if (not any(w is selected for w in choices)
                    or not any(w is selected and lag == best for lag, w in current)
                    or any(lag < best for lag, _ in current)):
                self._finish_selection(episode)
                smg.counters["stale"] += 1
                return _RESELECT
            if selected.reserved < selected.ready.slots:
                return selected
            if not waited:
                smg.counters["capacity_waits"] += 1
                waited = True
            self.changed.clear()
            with suppress(TimeoutError):
                await asyncio.wait_for(self.changed.wait(), 1.)

    async def _acquire(self, session, episode, input_ids, requested, auxiliary):
        prompt_tokens = len(input_ids)
        excluded = set()
        try:
            async with asyncio.timeout(min(self.admission_timeout, max(0., episode.deadline - monotonic()))):
                while True:
                    if self.publications is not None and self.publications.closed:
                        raise HTTPException(503, "Generation proxy is shutting down")
                    if episode.release_error:
                        raise HTTPException(503, episode.release_error)
                    if self.atomic_cohort and self.cohort is None:
                        raise HTTPException(409, "Synchronous generation cohort is closed")
                    if episode.abort_requested or episode.closing or monotonic() >= episode.deadline:
                        raise HTTPException(409, "Trajectory has closed, expired or been cancelled")
                    new_tokens = self._turn_budget(episode.target, prompt_tokens, requested)
                    if episode.releasing:
                        await asyncio.shield(episode.releasing)
                    elif worker := episode.worker:
                        if worker.accepting and worker.ready.fits(prompt_tokens, new_tokens):
                            return worker, new_tokens
                        await asyncio.shield(self._start_release(session, episode))
                    elif worker := await self._destination(episode, excluded, input_ids, new_tokens, auxiliary):
                        if worker is _RESELECT:
                            continue
                        worker.reserved += 1
                        episode.worker = worker
                        if worker.ready.backend == "mac":
                            # A physical lease is distinct from the logical TITO session.
                            # Retry this PUT with the same key and exact selected policy.
                            episode.acquisition = acquisition_id(session)
                            endpoint = f"{self.mac_origin}/trajectories/{episode.acquisition}"
                            run, step = worker.ready.version.split("-")
                            payload = RolloutTarget(run=run, rollout_id=int(step), max_lag=0).model_dump()
                            headers = {"X-DIYRL-Release-After-Turn": "1"} if self.release_after_turn else {}
                            try:
                                response = await self.worker_api.http.put(endpoint, json=payload, headers=headers, timeout=5)
                            except httpx.TransportError:
                                if episode.abort_requested or episode.closing or monotonic() >= episode.deadline:
                                    raise
                                response = await self.worker_api.http.put(endpoint, json=payload, headers=headers, timeout=5)
                            if response.status_code in {429, 503}:
                                excluded.add((worker.worker_id, worker.ready.version))
                                self._finish_selection(episode)
                                await asyncio.shield(self._start_release(session, episode))
                                continue
                            if response.is_error:
                                self._fault(worker, f"native registration failed (HTTP {response.status_code})")
                            response.raise_for_status()
                            try:
                                registered = response.json()
                            except ValueError:
                                registered = None
                            if not isinstance(registered, dict) or registered.get("version") != worker.ready.version:
                                self._fault(worker, "native lease returned a different policy")
                                raise HTTPException(502, "Native lease returned a different policy")
                        # The driver can close admission during the Mac lease RPC.
                        if self.shared_router is not None:
                            self.shared_router.check()
                        if (worker.accepting and not worker.failed and not episode.closing and not episode.abort_requested
                                and monotonic() < episode.deadline):
                            # An asynchronously published Spark may have become
                            # eligible while the Studio registered the old policy.
                            if self.shared_router is None or not any(
                                lag < policy_lag(worker.ready.version, episode.target)
                                for lag, _ in self._eligible(episode, excluded, prompt_tokens, new_tokens)
                            ):
                                return worker, new_tokens
                        self._finish_selection(episode)
                        await asyncio.shield(self._start_release(session, episode))
                    else:
                        self._expire()
                        self.changed.clear()
                        with suppress(TimeoutError):
                            await asyncio.wait_for(self.changed.wait(), 0.25 if excluded else 1)
                        excluded.clear()
        except TimeoutError as exc:
            raise HTTPException(504, "No eligible generation worker became available") from exc

    def _turn_budget(self, target: RolloutTarget, prompt_tokens: int, requested: int) -> int:
        if self.require_exact_policy:
            # The synchronous trainer publishes its workers before starting collection.
            version = f"{target.run}-{target.rollout_id:06d}"
            ready = [w.ready for w in self.workers.values() if w.accepting and w.ready.version == version]
        elif (self.disk_origins is not None and len(self.workers) == len(self.disk_origins)
              and all(w.accepting for w in self.workers.values())):
            # An async Spark can return from training with a larger KV capacity.
            ready = [w.ready for w in self.workers.values()]
        else:
            return requested
        if not ready or any(worker.fits(prompt_tokens, requested) for worker in ready):
            return requested
        if self.mac_origin is None and requested > 0:
            # A CUDA scheduler reserves positions within its configured context. Cap
            # at the largest verified window for this policy, even if that Spark is busy.
            remaining = [worker.max_context_tokens - prompt_tokens for worker in ready
                         if worker.max_context_tokens is not None and worker.fits(prompt_tokens, 1)]
            if remaining:
                return max(remaining)
            raise HTTPException(422, "No verified Spark can fit this prompt and one generated token")
        raise HTTPException(422, "The requested turn exceeds every verified worker context budget")

    def _endpoint(self, session: str, worker: Worker):
        if worker.ready.backend == "mac":
            return self.worker_api, f"{self.mac_origin}/trajectories/{self.episodes[session].acquisition}"
        if self.disk_origins is not None:
            return self.spark_api, f"{worker.ready.url}/policies/{worker.ready.version}"
        return self, worker.ready.url

    async def generate(
        self, input_ids, sampling_params, *, routing_key=None, request_id=None, worker_url=None,
        return_logprob=True, auxiliary=False, **kwargs,
    ):
        if not return_logprob:
            raise HTTPException(422, "Hybrid generation requires sampled-token logprobs")
        episode = self.episodes.get(routing_key)
        if episode is None or episode.closing or not request_id:
            raise HTTPException(409, "An open hybrid trajectory is required for generation")
        if episode.request_id is not None:
            raise HTTPException(409, "Trajectory already has a generation request")
        if request_id in episode.dispatched:
            raise HTTPException(409, "Generation request was already dispatched")
        if monotonic() >= episode.deadline:
            self._expire()
            raise HTTPException(409, "Trajectory registration expired")
        episode.request_id = request_id
        worker = None
        try:
            requested = sampling_params.get("max_new_tokens") or 0
            started = monotonic()
            worker, budget = await self._acquire(routing_key, episode, input_ids, requested, auxiliary)
            if self.shared_router is not None:
                self.shared_router.counters["admission_seconds"] += monotonic() - started
                self.shared_router.counters["auxiliary" if auxiliary else "actor"] += 1
            if budget != requested:
                sampling_params = {**sampling_params, "max_new_tokens": budget}
            client, endpoint = self._endpoint(routing_key, worker)
            turn = None
            if self.disk_origins and worker.ready.dispatch_epoch:
                turn = Turn(worker.worker_id, worker.ready.version, worker.ready.dispatch_epoch, turn_key(request_id))
                endpoint = f"{endpoint}/{turn.path}"
            episode.dispatched.add(request_id)
            dispatched_at = monotonic()
            if worker.ready.backend == "cuda" and self.spark_api is not None:
                # Count logical calls, including helpers, once even on a connect retry.
                self.spark_attempts += 1
            if self.publications is not None:
                self.publications.first_dispatch.setdefault(worker.worker_id, monotonic() - self.publications.opened)
            # A failed connection has sent no HTTP request. Keep the same lease,
            # endpoint and request ID for one retry. Never replay a write or read
            # failure: the model may already have sampled the turn.
            for attempt in range(2):
                try:
                    reply = await GB10RouterClient.generate(
                        client, input_ids, sampling_params, worker_url=endpoint,
                        routing_key=routing_key, request_id=request_id, **kwargs,
                    )
                    if worker.ready.backend == "mac":
                        validate_native_turn(reply.meta_info, request_id)
                    break
                except (TypeError, ValueError, KeyError, IndexError, OverflowError) as exc:
                    # A failed response conversion may follow successful sampling.
                    # Never treat it as a connection failure or retry the request.
                    raise httpx.DecodingError("Malformed native generation response") from exc
                except (httpx.ConnectTimeout, httpx.ConnectError) as exc:
                    if (attempt or not worker.accepting or episode.closing or episode.abort_requested
                            or monotonic() >= episode.deadline):
                        raise
                    logger.warning("Retrying connection to hybrid worker %s before dispatch (%s)",
                                   worker.worker_id, type(exc).__name__)
                except (httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError) as exc:
                    if worker.ready.backend == "cuda" and self.spark_api is not None:
                        if isinstance(exc, httpx.ReadError):
                            self.spark_read_errors += 1
                        # Record the original failure before any fence or abort adds latency.
                        logger.warning("Spark transport failure time=%.6f worker=%s policy=%s turn=%s "
                                       "role=%s elapsed_s=%.3f error=%s reserved=%d slots=%d "
                                       "attempted=%d read_errors=%d",
                                       time(), worker.worker_id, worker.ready.version, turn_key(request_id),
                                       "helper" if auxiliary else "actor", monotonic()-dispatched_at,
                                       type(exc).__name__, worker.reserved, worker.ready.slots,
                                       self.spark_attempts, self.spark_read_errors)
                    # Do not retry sampling. A validated fence can only turn
                    # this into a failed call with no native execution.
                    if (turn is not None and not episode.abort_requested and not episode.closing
                            and await confirm_no_dispatch(client.http, endpoint, turn, episode.deadline - monotonic())
                            and self.workers.get(turn.worker) is worker and episode.worker is worker
                            and not episode.abort_requested and not episode.closing and monotonic() < episode.deadline):
                        self.spark_fenced += 1
                        logger.warning("Spark turn hop=proxy_to_sidecar stage=before_native_dispatch "
                                       "worker=%s policy=%s turn=%s error=%s proof=fenced",
                                       turn.worker, turn.policy, turn.key, type(exc).__name__)
                        raise HTTPException(
                            503, {"error": "spark_turn_not_dispatched", "retryable": False, **turn.proof()},
                            headers={"x-should-retry": "false", "Cache-Control": "no-store"},
                        ) from exc
                    raise
            ready = worker.ready
            if (reply.weight_version != ready.native_version or not reply.output_versions
                    or any(version != ready.native_version for version in reply.output_versions)):
                self._fault(worker, "generated response did not match the verified native policy")
                raise HTTPException(502, "Generated response did not match the verified native policy")
            reply.meta_info["weight_version"] = ready.version
            reply.output_versions = [ready.version] * len(reply.output_ids)
            episode.last_served_version = ready.version
            # The controller has finished the physical turn before returning
            # its sampled result. Never count a missing or mismatched receipt
            # as free capacity. The existing finally path will DELETE instead.
            release = reply.meta_info.pop("diyrl_release", None)
            if self.release_after_turn and ready.backend == "mac":
                if release == {"acquisition": episode.acquisition, "policy": ready.version, "rid": request_id}:
                    self.release_metrics.inline_confirmed += 1
                    worker.reserved -= 1
                    episode.worker = None
                    episode.acquisition = None
                else:
                    self.release_metrics.inline_fallbacks += 1
                    if release is not None:
                        logger.warning("Verifying DELETE after mismatched receipt for worker=%s acquisition=%s",
                                       worker.worker_id, episode.acquisition)
            if auxiliary:
                # Helpers are version checked but have no trained actor tokens.
                return reply
            turn_prefix = f"dressage-{routing_key}-"
            turn_id = request_id.removeprefix(turn_prefix).rpartition("-")[0] if request_id.startswith(turn_prefix) else ""
            episode.turns.append({
                "turn_id": turn_id, "backend": ready.backend, "worker_id": worker.worker_id,
                "version": ready.version, "output_ids": reply.output_ids,
                "output_logprobs": reply.output_token_logprobs,
                "prompt_tokens": reply.meta_info.get("prompt_tokens"),
                "cached_tokens": reply.meta_info.get("cached_tokens"),
            })
            return reply
        except (httpx.ConnectTimeout, httpx.ConnectError) as exc:
            if worker is not None:
                self._fault(worker, f"could not connect to generation worker ({type(exc).__name__})")
            raise
        except httpx.HTTPStatusError as exc:
            if worker is not None:
                self._fault(worker, f"native generation failed (HTTP {exc.response.status_code})")
            raise
        except httpx.DecodingError:
            if worker is not None:
                self._fault(worker, "native response did not contain aligned token metadata")
            raise
        except (httpx.TransportError, asyncio.CancelledError) as exc:
            if worker is not None:
                if worker.ready.backend == "cuda" and self.spark_api is not None:
                    self.spark_unconfirmed += 1
                    cause = exc.__cause__
                    for _ in range(6):
                        if cause is None or cause.__cause__ is None:
                            break
                        cause = cause.__cause__
                    logger.error("Spark turn hop=proxy_to_sidecar stage=generate time=%.6f worker=%s policy=%s "
                                 "turn=%s role=%s prompt_tokens=%d elapsed_s=%.3f error=%s errno=%s",
                                 time(), worker.worker_id, worker.ready.version, turn_key(request_id),
                                 "helper" if auxiliary else "actor", len(input_ids), monotonic()-dispatched_at,
                                 type(exc).__name__, getattr(cause, "errno", None))
                self._fault(worker, f"native request completion is uncertain ({type(exc).__name__})")
                try:
                    await self._abort_native(routing_key, worker, request_id)
                except Exception as abort_error:
                    status = abort_error.response.status_code if isinstance(abort_error, httpx.HTTPStatusError) else None
                    logger.warning("Native abort unconfirmed worker=%s turn=%s error=%s status=%s",
                                   worker.worker_id, turn_key(request_id), type(abort_error).__name__, status)
            raise
        finally:
            self._finish_selection(episode)
            episode.request_id = None
            episode.abort_requested = False
            if self.release_after_turn or episode.closing or worker is None or not worker.accepting:
                self._start_release(routing_key, episode)
            if episode.closing and episode.worker is None:
                self._forget(routing_key, episode)
            self.changed.set()

    async def _abort_native(self, session: str, worker: Worker, request_id: str) -> None:
        client, endpoint = self._endpoint(session, worker)
        if self.disk_origins and worker.ready.dispatch_epoch:
            turn = Turn(worker.worker_id, worker.ready.version, worker.ready.dispatch_epoch, turn_key(request_id))
            endpoint = f"{endpoint}/{turn.path}"
        response = await client.http.post(f"{endpoint}/abort_request", json={"rid": request_id}, timeout=5)
        response.raise_for_status()

    async def abort_request(self, request_id, *, routing_key=None, worker_url=None, abort_all=False):
        if abort_all:
            raise ValueError("Hybrid generation aborts requests by trajectory and request ID")
        episode = self.episodes.get(routing_key)
        if episode and episode.request_id == request_id:
            episode.abort_requested = True
            self.changed.set()
            if episode.worker and request_id in episode.dispatched:
                await self._abort_native(routing_key, episode.worker, request_id)
        return {"success": True, "rid": request_id, "request_id": request_id}

    async def drop(self, session: str, *, finish: bool = False) -> dict | None:
        if not (episode := self.episodes.get(session)):
            if finish:
                raise HTTPException(404, "Unknown hybrid trajectory")
            return None
        if finish and (episode.request_id is not None or episode.closing):
            raise HTTPException(409, "Trajectory cannot be finished while a turn is active or closing")
        episode.closing = True
        self.changed.set()
        if episode.request_id is not None:
            if episode.worker and episode.request_id in episode.dispatched:
                with suppress(httpx.HTTPError):
                    await self._abort_native(session, episode.worker, episode.request_id)
            return None
        if task := self._start_release(session, episode):
            await asyncio.shield(task)
        if episode.worker is None:
            self._forget(session, episode)
        return {"turns": episode.turns} if finish else None

    def _dispatch_status(self):
        return {"attempted": self.spark_attempts, "read_errors": self.spark_read_errors,
                "fenced_before_dispatch": self.spark_fenced, "unconfirmed": self.spark_unconfirmed}

    def status(self) -> dict:
        self._expire()
        router = {"router": self.shared_router.status()} if self.shared_router is not None else {}
        publication = self.publications.receipt if self.publications is not None else None
        admission = {} if self.publications is None else {
            "proxy_epoch": self.publications.epoch, "publication": publication,
            "configured_workers": self.disk_origins, "routing_slots": self.publications.slots,
        }
        dispatch = {"spark_dispatch": self._dispatch_status()} if self.disk_origins else {}
        return {**router, **admission, **dispatch, "workers": {
            worker_id: {
                **worker.ready.model_dump(), "accepting": worker.accepting, "failed": worker.failed,
                "first_failure": worker.first_failure,
                "pending_releases": sum(e.worker is worker and e.releasing is not None
                                        for e in self.episodes.values()),
                "active_trajectories": worker.reserved,
                "in_flight": sum(episode.worker is worker and episode.request_id is not None
                                 for episode in self.episodes.values()),
            } for worker_id, worker in self.workers.items()
        }, "trajectories": len(self.episodes), "lease_cleanup": asdict(self.release_metrics)}

    async def get_weight_versions(self, **_kwargs):
        return {worker.ready.url: worker.ready.version for worker in self.workers.values() if worker.accepting}

    async def list_models(self):
        return {"object": "list", "data": [{"id": "proxy-model", "object": "model"}]}

    async def close(self) -> None:
        for worker in self.workers.values():
            worker.accepting = False
        self.changed.set()
        if self.publications is not None:
            await self.publications.close()
        await asyncio.gather(*(self.drop(session) for session in list(self.episodes)))
        if self.shared_router is not None:
            await self.shared_router.close()
        if self.spark_api is not None:
            await self.spark_api.close()
        if self.worker_api is not None:
            await self.worker_api.close()
        if self.retry_http is not None:
            await self.retry_http.aclose()
        await super().close()


def add_hybrid_routes(app: FastAPI, pool: HybridRouterClient) -> None:
    def require_token(authorization: str = Header(default="")) -> None:
        if not hmac.compare_digest(authorization.encode(), f"Bearer {pool.token}".encode()):
            raise HTTPException(401, "Invalid hybrid pool credentials")

    router = APIRouter(prefix="/hybrid", dependencies=[Depends(require_token)])

    @router.put("/workers/{worker_id}", status_code=204)
    async def open_worker(worker_id: WorkerID, ready: WorkerReady):
        pool.open_worker(worker_id, ready)
        await pool.sync_router()

    @router.put("/publication")
    async def publish(publication: Publication):
        if pool.publications is None:
            raise HTTPException(409, "Joint asynchronous admission is disabled")
        return await pool.publications.publish(pool, publication)

    @router.delete("/publication/{publication_id}")
    async def abort_publication(publication_id: str):
        if pool.publications is None:
            raise HTTPException(409, "Joint asynchronous admission is disabled")
        return pool.publications.cancel(publication_id)

    @router.put("/cohort", status_code=204)
    async def open_cohort(cohort: Cohort):
        pool.open_cohort(cohort)
        await pool.sync_router()

    @router.post("/cohort/drain")
    async def close_cohort():
        return await pool.close_cohort(timeout=1200)

    @router.post("/drain")
    async def drain(request: DrainRequest):
        if pool.atomic_cohort:
            raise HTTPException(409, "Drain the whole synchronous cohort")
        return await pool.drain(request)

    @router.get("/status")
    async def status():
        return pool.status()

    @router.put("/trajectories/{session}")
    async def register(session: TrajectoryID, target: RolloutTarget):
        pool.register(session, target)
        return {"target": target.model_dump()}

    @router.post("/trajectories/{session}/finish")
    async def finish(session: TrajectoryID):
        return await pool.drop(session, finish=True)

    @router.delete("/trajectories/{session}", status_code=204)
    async def drop(session: TrajectoryID):
        await pool.drop(session)

    app.include_router(router)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", help="Mac generation worker origin, when participating")
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--capture-native", type=Path)
    parser.add_argument("--model", choices=PROFILES, default=QWEN3)
    parser.add_argument("--context-length", type=int)
    parser.add_argument("--request-timeout", type=float, default=175)
    parser.add_argument("--admission-timeout", type=float, default=600)
    parser.add_argument("--trajectory-timeout", type=float, default=TRAJECTORY_TIMEOUT)
    parser.add_argument("--router-port", type=int, default=router_options.DEFAULT_PORT)
    router_options.add_options(parser)
    args = parser.parse_args()
    router_options.validate_options(parser, args, disk_sidecar=uses_spark_disk_workers(),
                                    asynchronous=not synchronous_rollouts(), mac=bool(args.worker))
    if not all(math.isfinite(value) and value > 0 for value in (
        args.request_timeout, args.admission_timeout, args.trajectory_timeout,
    )):
        parser.error("Generation timeouts must be positive and finite")
    strict = synchronous_rollouts()
    origins = None
    if uses_spark_disk_workers():
        origins = json.loads(os.environ["DIYRL_SPARK_DISK_WORKERS"])
        if args.worker:
            mac_id = os.environ["DIYRL_MAC_WORKER_ID"]
            if mac_id in origins:
                parser.error("Mac and Spark workers must have distinct IDs")
            origins[mac_id] = args.worker
    router_origin = f"http://127.0.0.1:{args.port}"
    shared_router = None
    if args.hybrid_router == "smg":
        from .smg import SharedRouter

        shared_router = SharedRouter(args)
    joint_slots = None
    if args.generation_admission == "joint":
        joint_slots = {"cuda": int(os.environ["DIYRL_SPARK_GENERATION_SLOTS"]),
                       "mac": int(os.environ["DIYRL_MAC_GENERATION_SLOTS"])}
    pool = HybridRouterClient(
        args.worker, args.token_file.read_text().strip(), capture=args.capture_native,
        shared_router=shared_router, release_after_turn=args.release_after_turn, joint_slots=joint_slots,
        request_timeout=args.request_timeout, admission_timeout=args.admission_timeout,
        trajectory_timeout=args.trajectory_timeout, cohort_origins=origins, individual_admission=not strict,
        require_exact_policy=strict, router_origin=router_origin,
    )
    app = tito_app(
        args.worker or router_origin, pool, args.checkpoint, local_parsers=True, model=args.model,
        context_length=args.context_length, partial_rollout=not strict, max_partial_rollout_preempts=None if strict else 1,
    )
    if shared_router is not None:
        original_lifespan = app.router.lifespan_context

        @asynccontextmanager
        async def lifespan(application):
            await shared_router.start()
            try:
                async with original_lifespan(application) as state:
                    yield state
            finally:
                # Dressage normally closes the client itself.
                if shared_router.process.returncode is None:
                    await shared_router.close()

        app.router.lifespan_context = lifespan
    add_hybrid_routes(app, pool)
    uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
