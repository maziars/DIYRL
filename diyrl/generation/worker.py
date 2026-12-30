"""Serve verified policies using a dedicated native SGLang process on a Mac."""

import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
from dataclasses import asdict
import hashlib
import hmac
import logging
import os
from pathlib import Path
import signal
import socket
from tempfile import NamedTemporaryFile
from time import monotonic
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
import httpx
import uvicorn

from diyrl.mac_metrics import WORKER_FIELDS, sample_host

from . import PROFILE_CONTEXT_LENGTH, mlx_capacity, mlx_snapshots
from .cache_retention import ActivatedPolicyRetention
from .mlx_reload import BUSY, MODEL_ASSETS, PLUGIN_NAME, POOL_WRITES_ENV, REJECTED
from .protocol import (CheckpointFile, Filename, Manifest, Version, file_identity, manifest_digest,
                       validate_generation, validate_native_turn)
from .qwen35_serving import PRODUCTION_PREFILL_BLOCK, cache_options, check_model, mlx_decode_width, token_budget
from .scheduler import RolloutTarget, TRAJECTORY_TIMEOUT, TrajectoryID, TrajectoryScheduler


logger = logging.getLogger(__name__)


def native_client(timeout: float) -> httpx.AsyncClient:
    # Both controllers call their local non-streaming engine over loopback.
    # Bursty traffic can reuse a socket just as SGLang closes it. A lost
    # response cannot be retried safely, so never pool idle native sockets.
    return httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=5), trust_env=False,
                             limits=httpx.Limits(max_keepalive_connections=0))


class CheckpointCache:
    def __init__(self, root: Path, keep_activated: int | None = None):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.retention = ActivatedPolicyRetention(self.root, keep_activated)

    def manifest(self, version: str) -> Manifest:
        path = self.root / version / ".manifest.json"
        try:
            return Manifest.model_validate_json(path.read_text())
        except FileNotFoundError as exc:
            raise HTTPException(404, "Unknown checkpoint") from exc

    def begin(self, manifest: Manifest) -> None:
        path = self.root / manifest.version / ".manifest.json"
        created = not path.parent.exists()
        path.parent.mkdir(exist_ok=True)
        if path.is_file():
            if self.manifest(manifest.version) != manifest:
                raise HTTPException(409, "Version already has a different checkpoint manifest")
            self.retention.stage(path.parent, created=False)
            return
        temporary = path.with_name(".manifest.pending")
        temporary.write_text(manifest.model_dump_json())
        temporary.replace(path)
        self.retention.stage(path.parent, created=created)

    def missing(self, manifest: Manifest) -> list[str]:
        directory = self.root / manifest.version
        return [
            name for name, identity in manifest.files.items()
            if not (directory / name).is_file() or file_identity(directory / name) != identity
        ]

    async def upload(self, version: str, name: str, request: Request) -> None:
        expected = self.manifest(version).files.get(name)
        if expected is None:
            raise HTTPException(404, "File is absent from the checkpoint manifest")
        target = self.root / version / name
        digest = hashlib.sha256()
        size = 0
        with NamedTemporaryFile(dir=target.parent, prefix=".upload-", delete=False) as stream:
            temporary = Path(stream.name)
            try:
                async for chunk in request.stream():
                    size += len(chunk)
                    if size > expected.size:
                        raise HTTPException(422, "Checkpoint file exceeds its declared size")
                    digest.update(chunk)
                    stream.write(chunk)
                if CheckpointFile(size=size, sha256=digest.hexdigest()) != expected:
                    raise HTTPException(422, "Checkpoint file size or digest differs from the manifest")
                stream.close()
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)


class PolicyReloadRejected(RuntimeError):
    """SGLang declined the update before mutating any weights."""


class MacSGLang:
    def __init__(
        self, cache: CheckpointCache, python: Path, slots: int, context_length: int, timeout: float, *,
        prefix_cache: bool = False, max_total_tokens: int | None = None, trajectory_timeout: float = TRAJECTORY_TIMEOUT,
        qwen35_prefill_block: int | None = None, recurrent_slots: int | None = None,
        finish_pool_writes: bool = False, auto_kv_token_cap: int | None = None,
        shared_kv_tokens: int | None = None, private_kv_tokens: int | None = None,
        kv_reserve_gib: float | None = None, kv_budget_gib: float | None = None,
    ):
        self.cache = cache
        self.python = python
        self.slots = slots
        self.context_length = context_length
        self.timeout = timeout
        if recurrent_slots is not None and (qwen35_prefill_block is None or recurrent_slots < slots * 4):
            raise ValueError("Recurrent slots require the Qwen3.5 profile and at least four slots per request")
        if finish_pool_writes and qwen35_prefill_block is None:
            raise ValueError("Finishing shared pool writes requires the Qwen3.5 MLX profile")
        if auto_kv_token_cap is not None:
            if qwen35_prefill_block is None or max_total_tokens is not None:
                raise ValueError("An automatic KV cap requires Qwen3.5 and --max-total-tokens auto")
            mlx_capacity.validate_cap(auto_kv_token_cap, context_length)
        self.requested_capacity = None
        if shared_kv_tokens is not None or private_kv_tokens is not None:
            if shared_kv_tokens is None or private_kv_tokens is None:
                raise ValueError("Specify both --shared-kv-tokens and --private-kv-tokens")
            if not finish_pool_writes or max_total_tokens is not None or auto_kv_token_cap is not None:
                raise ValueError("Explicit pools require --finish-pool-writes and auto admission without another cap")
            self.requested_capacity = mlx_capacity.Capacity(shared_kv_tokens, private_kv_tokens)
            self.requested_capacity.validate(context_length, slots)
        self.memory_budget = None
        if kv_budget_gib is not None or kv_reserve_gib is not None:
            if self.requested_capacity is None:
                raise ValueError("The total budget and reserve require --shared-kv-tokens and --private-kv-tokens")
            self.memory_budget = mlx_capacity.MemoryBudget.from_gib(kv_reserve_gib, kv_budget_gib)
        self.auto_kv_token_cap = auto_kv_token_cap
        self.finish_pool_writes = finish_pool_writes
        self.recurrent_slots = recurrent_slots
        self.qwen35_prefill_block = qwen35_prefill_block
        self.prefix_cache = prefix_cache or qwen35_prefill_block is not None
        if qwen35_prefill_block is not None:
            cache_options("mlx", qwen35_prefill_block, slots)
            if slots > 32 and (max_total_tokens is not None or not mlx_snapshots.enabled()
                               or qwen35_prefill_block != PRODUCTION_PREFILL_BLOCK):
                raise ValueError("Wide Qwen3.5 decode requires auto admission, snapshot reclamation and 512-token prefill")
            if context_length <= qwen35_prefill_block:
                raise ValueError("The worker context must exceed one prefill block")
        self.max_total_tokens = max_total_tokens
        self.capacity: mlx_capacity.Capacity | None = None
        self.admission: mlx_capacity.Admission | None = None
        self.process: asyncio.subprocess.Process | None = None
        self.scheduler_pid: int | None = None
        self.native_profile: dict[str, int] = {}
        self.active: Manifest | None = None
        self.reload_failed = False
        self.url = ""
        self.activation = asyncio.Lock()
        self.activation_epoch = uuid4().hex
        self.trajectories = TrajectoryScheduler(slots, timeout=trajectory_timeout)
        self.in_flight = 0
        self.idle = asyncio.Event()
        self.idle.set()
        self.http = native_client(timeout)

    @property
    def ready(self) -> bool:
        return (
            not self.reload_failed and self.active is not None and self.process is not None and self.process.returncode is None
        )

    async def _stop(self) -> None:
        process = self.process
        if process is not None:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                await asyncio.wait_for(process.wait(), 10)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                await process.wait()
            self.process = None
            self.scheduler_pid = None

    async def _start(self, manifest: Manifest) -> None:
        with socket.socket() as address:
            address.bind(("127.0.0.1", 0))
            port = address.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        path = self.cache.root / manifest.version
        budget = self.max_total_tokens or manifest.context_length * self.slots
        flags = ["--chunked-prefill-size", str(min(4096, manifest.context_length))]
        env = {**os.environ, "SGLANG_USE_MLX": "1", "SGLANG_PLUGINS": PLUGIN_NAME}
        env[POOL_WRITES_ENV] = "1" if self.finish_pool_writes else "0"
        if self.qwen35_prefill_block is not None:
            check_model(path)
            flags, settings = cache_options("mlx", self.qwen35_prefill_block, self.slots)
            env.update(settings)
            if self.recurrent_slots is not None:
                flags.extend(["--max-mamba-cache-size", str(self.recurrent_slots)])
            recycle = env.setdefault("SGLANG_MLX_CACHE_LIMIT_GB", "4")
            if self.max_total_tokens is None:
                capacity = await asyncio.to_thread(
                    mlx_capacity.profile, self.python, path, manifest.context_length, self.slots, recycle, self.recurrent_slots,
                    requested=self.requested_capacity, memory_budget=self.memory_budget,
                )
                if self.auto_kv_token_cap is not None:
                    capacity = capacity.capped(self.auto_kv_token_cap, manifest.context_length)
                self.capacity = capacity
                if capacity.estimate is not None:
                    logger.info("MLX startup memory plan %s", asdict(capacity.estimate))
                budget = capacity.shared
                logger.info("MLX token budgets for %d slots: %s", self.slots, capacity)
        elif not self.prefix_cache:
            flags.append("--disable-radix-cache")
        with (path / ".sglang.log").open("ab") as log:
            self.process = await asyncio.create_subprocess_exec(
                str(self.python), "-m", "sglang.launch_server",
                "--host", "127.0.0.1", "--port", str(port), "--model-path", str(path),
                "--weight-version", manifest.version, "--device", "mps", "--dtype", "bfloat16",
                "--mlx-enable-sampling", "--context-length", str(manifest.context_length),
                "--max-total-tokens", str(budget),
                "--max-running-requests", str(self.slots),
                *flags, "--skip-server-warmup",
                env=env,
                stdout=log, stderr=asyncio.subprocess.STDOUT, start_new_session=True,
            )
        deadline = monotonic() + self.timeout
        while monotonic() < deadline and self.process.returncode is None:
            try:
                response = await self.http.get(f"{self.url}/model_info", timeout=2)
                info = response.raise_for_status().json()
            except httpx.HTTPError:
                await asyncio.sleep(0.25)
                continue
            self._verify_identity(info, manifest)
            self.scheduler_pid = await self._plugin_pid()
            await self._probe(manifest, timeout=max(1, deadline - monotonic()))
            return
        raise RuntimeError(f"SGLang failed to start for {manifest.version}. See {path / '.sglang.log'}")

    def _verify_identity(self, info: dict, manifest: Manifest) -> None:
        path = self.cache.root / manifest.version
        if info.get("weight_version") != manifest.version or info.get("model_path") != str(path):
            raise RuntimeError("The native process loaded a different checkpoint")

    async def _plugin_pid(self) -> int:
        response = await self.http.get(f"{self.url}/server_info", timeout=10)
        states = response.raise_for_status().json().get("internal_states", [])
        plugin = states[0].get(PLUGIN_NAME, {}) if len(states) == 1 else {}
        if plugin.get("reload") is not True or plugin.get("reclaim") is not True or not plugin.get("pid"):
            raise RuntimeError("The native SGLang v0.5.23 process did not load the required DIYRL MLX hooks")
        if self.finish_pool_writes and plugin.get("pool_write_barrier") is not True:
            raise RuntimeError("The MLX scheduler did not install the requested shared KV write hook")
        if self.qwen35_prefill_block is not None and (
            plugin.get("prefill_block") != self.qwen35_prefill_block or plugin.get("decode_width") != mlx_decode_width(self.slots)
        ):
            raise RuntimeError("The live MLX runner did not activate the requested Qwen3.5 cache profile")
        if self.qwen35_prefill_block is not None:
            snapshots = plugin.get("snapshots", {})
            expected = mlx_snapshots.enabled()
            if (not snapshots.get("installed") or snapshots.get("enabled") is not expected
                    or snapshots.get("capacity") != (self.recurrent_slots or 4 * self.slots)):
                raise RuntimeError(f"Unverified MLX snapshot pool: {plugin.get('snapshots')}")
            max_input = plugin.get("max_input_tokens")
            max_context = plugin.get("max_context_tokens")
            if not (type(max_input) is int and type(max_context) is int
                    and 0 < max_input < max_context <= self.context_length):
                raise RuntimeError("The native Qwen3.5 scheduler did not report valid admission limits")
            self.native_profile = {
                "recurrent_slots": snapshots["capacity"], "reclaim_snapshots": expected,
                "qwen35_prefill_block": plugin["prefill_block"], "decode_width": plugin["decode_width"],
                "max_input_tokens": max_input, "max_context_tokens": max_context,
            }
            budget = self.capacity.shared if self.capacity else self.max_total_tokens
            if budget is None or plugin.get("max_total_tokens") != budget or plugin.get("slots") != self.slots:
                raise RuntimeError("The native MLX cache capacity differs from the requested plan")
            self.native_profile["max_total_tokens"] = budget
            if self.finish_pool_writes:
                self.native_profile["pool_write_barrier"] = True
            if self.capacity:
                # Only called on startup or after a verified native drain and cache flush.
                self.admission = mlx_capacity.Admission(self.capacity, self.slots, max_input, max_context)
                self.native_profile["active_token_budget"] = self.capacity.private
        return int(plugin["pid"])

    async def _probe(self, manifest: Manifest, *, timeout: float) -> None:
        count = 2 if self.qwen35_prefill_block else 1
        probe = await self.http.post(
            f"{self.url}/generate",
            json={
                "input_ids": [16, 17],
                "sampling_params": {"max_new_tokens": count, "ignore_eos": True, "temperature": 1, "top_k": -1, "top_p": 1},
                "return_logprob": True, "return_text_in_logprobs": False, "logprob_start_len": -1,
            }, timeout=timeout,
        )
        data = probe.raise_for_status().json()
        validate_generation(data, 2, manifest.version)
        if len(data["output_ids"]) != count:
            raise RuntimeError("The native MLX probe did not complete the requested decode")

    async def _reload(self, manifest: Manifest) -> None:
        deadline = monotonic() + self.timeout
        while True:
            response = await self.http.post(
                f"{self.url}/update_weights_from_disk",
                json={
                    "model_path": str(self.cache.root / manifest.version),
                    "weight_version": manifest.version, "flush_cache": True, "abort_all_requests": False,
                },
                timeout=max(1, deadline - monotonic()),
            )
            outcome = response.json()
            message = outcome.get("message", "")
            if (
                response.status_code == 400 and outcome.get("success") is False
                and isinstance(message, str) and message.startswith(REJECTED)
            ):
                if message == REJECTED + BUSY and monotonic() < deadline:
                    await asyncio.sleep(0.1)
                    continue
                raise PolicyReloadRejected(message)
            response.raise_for_status()
            if outcome.get("success") is not True:
                raise RuntimeError("SGLang did not confirm the native weight update")
            break
        identity = await self.http.get(f"{self.url}/model_info", timeout=5)
        self._verify_identity(identity.raise_for_status().json(), manifest)
        if await self._plugin_pid() != self.scheduler_pid:
            raise RuntimeError("The native scheduler changed during policy refresh")
        await self._probe(manifest, timeout=self.timeout)

    async def activate(self, manifest: Manifest, *, expected_epoch: str | None = None) -> dict:
        # A disconnected publisher may retry. Keep ownership of the cutover until it settles.
        task = asyncio.create_task(self._activate(manifest, expected_epoch))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            with suppress(Exception):
                while not task.done():
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        continue
                if not task.cancelled():
                    task.exception()
            raise

    async def _activate(self, manifest: Manifest, expected_epoch: str | None) -> dict:
        async with self.activation:
            if self.reload_failed or (self.active is not None and not self.ready):
                raise HTTPException(503, "The native worker needs recovery after a failed policy update or process exit")
            if self.ready and self.active == manifest:
                self.cache.retention.activated(manifest.version)
                return {
                    "version": manifest.version, "manifest_sha256": manifest_digest(manifest),
                    "child_pid": self.process.pid, "reused": True, "activation_epoch": self.activation_epoch,
                    "scheduler_pid": self.scheduler_pid, "load_mode": "unchanged",
                }
            # Compare inside the activation lock. An RPC that outlives its
            # publisher may not replace a later run's resident weights.
            if expected_epoch is not None and expected_epoch != self.activation_epoch:
                raise HTTPException(409, "The resident generation policy changed before activation")
            previous = self.active
            run, iteration = manifest.version.split("-")
            if previous and previous.version != manifest.version:
                old_run, old_iteration = previous.version.split("-")
                if old_run == run and int(iteration) <= int(old_iteration):
                    raise HTTPException(409, "Cannot activate an older policy in the same run")
                if previous.context_length != manifest.context_length or any(
                    previous.files.get(name) != manifest.files.get(name) for name in MODEL_ASSETS
                ):
                    raise HTTPException(409, "In-place reload requires the same context, model configuration, and tokenizer")
            if manifest.context_length > self.context_length or (
                self.max_total_tokens is not None and manifest.context_length > self.max_total_tokens
            ):
                raise HTTPException(422, "Checkpoint context exceeds the worker budget")
            if self.qwen35_prefill_block is not None and manifest.context_length <= self.qwen35_prefill_block:
                raise HTTPException(422, "Checkpoint context must exceed one prefill block")
            start = monotonic()
            if await asyncio.to_thread(self.cache.missing, manifest):
                raise HTTPException(409, "Checkpoint is incomplete or has failed verification")
            verified = monotonic()
            drain_timeout = self.timeout
            if self.trajectories.occupied:
                drain_timeout += self.trajectories.timeout + 5
            try:
                async with asyncio.timeout(drain_timeout):
                    await self.trajectories.wait_idle()
                    await self.idle.wait()
            except TimeoutError as exc:
                raise HTTPException(504, "Timed out draining generation requests") from exc
            drained = monotonic()
            try:
                if previous is None:
                    await self._start(manifest)
                else:
                    await self._reload(manifest)
            except PolicyReloadRejected as exc:
                raise HTTPException(422, str(exc)) from exc
            except Exception as exc:
                logger.exception("Could not activate policy %s", manifest.version)
                if previous is None:
                    await self._stop()
                else:
                    self.reload_failed = True
                raise HTTPException(503, "SGLang could not activate the requested policy") from exc
            self.trajectories.policy_activated()
            self.active = manifest
            self.activation_epoch = uuid4().hex
            self.cache.retention.activated(manifest.version)
            return {
                "version": manifest.version, "child_pid": self.process.pid, "reused": False,
                "activation_epoch": self.activation_epoch,
                "scheduler_pid": self.scheduler_pid, "load_mode": "initial" if previous is None else "in_place",
                "manifest_sha256": manifest_digest(manifest),
                "verify_seconds": verified - start, "drain_seconds": drained - verified,
                "load_seconds": monotonic() - drained,
            }

    def _require_policy(self, version: str) -> None:
        if not self.ready or self.active.version != version:
            raise HTTPException(409, "Requested policy is unavailable")

    async def generate(self, version: str, payload: dict) -> dict:
        if self.activation.locked():
            raise HTTPException(503, "Generation is paused during policy activation")
        return await self._generate(version, payload)

    async def generate_trajectory(self, session: str, payload: dict) -> dict:
        request_id = payload.get("rid")
        if not isinstance(request_id, str) or not request_id:
            raise HTTPException(422, "Leased generation requires a request ID")
        with self.trajectories.turn(session, request_id) as version:
            data = await self._generate(version, payload)
        # Only the authenticated controller can issue a release receipt. Do not
        # forward a native extension in this namespace. No await between leaving
        # the turn, freeing its physical slot and binding the receipt.
        meta = data["meta_info"]
        meta.pop("diyrl_release", None)
        if self.trajectories.finish_single_turn(session):
            meta["diyrl_release"] = {"acquisition": session, "policy": version, "rid": request_id}
        return data

    async def _generate(self, version: str, payload: dict) -> dict:
        self._require_policy(version)
        if self.qwen35_prefill_block is not None:
            # Direct scoring clients may omit the ID. Assign it before dispatch so
            # the reply and any cancellation still refer to this exact request.
            if payload.get("rid") is None:
                payload = {**payload, "rid": uuid4().hex}
            if not isinstance(payload["rid"], str) or not payload["rid"]:
                raise HTTPException(422, "Qwen3.5 generation requires a nonempty request ID")
        self.in_flight += 1
        self.idle.clear()
        try:
            if self.admission:
                async with asyncio.timeout(self.timeout), self.admission.reserve(payload):
                    return await self._dispatch(version, payload)
            return await self._dispatch(version, payload)
        except TimeoutError as exc:
            raise HTTPException(504, "MLX generation exceeded its queue and execution deadline") from exc
        finally:
            self.in_flight -= 1
            if not self.in_flight:
                self.idle.set()

    async def _dispatch(self, version: str, payload: dict) -> dict:
        try:
            response = await self.http.post(
                f"{self.url}/generate",
                json={**payload, "return_logprob": True, "return_text_in_logprobs": False, "logprob_start_len": -1},
            )
            data = response.raise_for_status().json()
            validate_generation(data, len(payload["input_ids"]), version)
            validate_native_turn(data["meta_info"], payload.get("rid"), strict=self.qwen35_prefill_block is not None)
            return data
        except (httpx.HTTPError, KeyError, ValueError, TypeError, OverflowError) as exc:
            # A failure to acquire or open a connection cannot have allocated
            # native KV. Only an uncertain dispatch needs an abort and a hold.
            if isinstance(exc, httpx.TransportError) and not isinstance(
                exc, (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout)
            ):
                await self._abort_failed_request(version, payload)
            logger.warning("SGLang generation failed for %s: %s", version, exc)
            raise HTTPException(502, "SGLang failed to return verified generation metadata") from exc
        except asyncio.CancelledError:
            await self._abort_failed_request(version, payload)
            raise

    async def abort(self, version: str, payload: dict) -> None:
        if self.activation.locked() and not self.in_flight:
            return
        self._require_policy(version)
        if self.admission and isinstance(payload.get("rid"), str) and self.admission.cancel_waiter(payload["rid"]):
            return
        response = await self.http.post(f"{self.url}/abort_request", json=payload, timeout=5)
        response.raise_for_status()

    async def _abort_failed_request(self, version: str, payload: dict) -> None:
        if rid := payload.get("rid"):
            if self.admission:
                self.admission.unconfirmed.add(rid)
            with suppress(HTTPException, httpx.HTTPError):
                await self.abort(version, {"rid": rid})

    async def close(self) -> None:
        async with self.activation:
            await self._stop()
            await self.http.aclose()


def create_app(worker: MacSGLang, token: str) -> FastAPI:
    if not token:
        raise ValueError("A generation worker token is required")

    async def auth(authorization: str = Header(default="")) -> None:
        if not hmac.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "Invalid generation worker credentials")

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await worker.close()

    app = FastAPI(lifespan=lifespan, dependencies=[Depends(auth)], docs_url=None, redoc_url=None, openapi_url=None)
    metrics_lock = asyncio.Lock()
    host_metrics = None
    sampled_at = 0.0

    @app.get("/status")
    async def status() -> dict:
        ready = worker.ready and not worker.activation.locked()
        return {
            "worker_id": socket.gethostname(), "activation_epoch": worker.activation_epoch,
            "activating": worker.activation.locked(),
            "startup_memory": (asdict(worker.capacity.estimate)
                               if ready and worker.capacity and worker.capacity.estimate else None),
            **{key: worker.native_profile.get(key) if ready else None
               for key in ("qwen35_prefill_block", "decode_width", "max_input_tokens", "max_context_tokens",
                           "max_total_tokens", "active_token_budget", "recurrent_slots", "reclaim_snapshots",
                           "pool_write_barrier")},
            "version": worker.active.version if ready else None,
            "manifest_sha256": manifest_digest(worker.active) if ready else None,
            "child_pid": worker.process.pid if ready else None,
            "scheduler_pid": worker.scheduler_pid if ready else None,
            "slots": worker.slots, "context_length": worker.context_length, "in_flight": worker.in_flight,
            "weight_reload": "in_place", "reload_failed": worker.reload_failed,
            "unconfirmed_requests": len(worker.admission.unconfirmed) if worker.admission else 0,
            "active_trajectories": worker.trajectories.occupied,
            "generation_timeout": worker.timeout, "trajectory_timeout": worker.trajectories.timeout,
            "trajectory_activation_timeout": worker.trajectories.timeout + 3 * worker.timeout + 60,
        }

    @app.get("/system/metrics")
    async def system_metrics() -> dict:
        nonlocal host_metrics, sampled_at
        async with metrics_lock:
            if host_metrics is None or monotonic() - sampled_at >= 2:
                host_metrics = await asyncio.to_thread(sample_host)
                sampled_at = monotonic()
        worker_status = await status()
        return {**host_metrics, "worker": {key: worker_status[key] for key in WORKER_FIELDS}}

    @app.put("/policies/{version}")
    async def stage(version: Version, manifest: Manifest) -> dict:
        if manifest.version != version:
            raise HTTPException(422, "Manifest version differs from the request")
        with worker.cache.retention.in_use(version):
            worker.cache.begin(manifest)
            return {"missing": await asyncio.to_thread(worker.cache.missing, manifest)}

    @app.put("/policies/{version}/files/{name}", status_code=204)
    async def upload(version: Version, name: Filename, request: Request) -> None:
        with worker.cache.retention.in_use(version):
            await worker.cache.upload(version, name, request)

    @app.post("/policies/{version}/activate")
    async def activate(version: Version, expected_epoch: str | None = Header(
            default=None, alias="X-DIYRL-Activation-Epoch")) -> dict:
        with worker.cache.retention.in_use(version):
            return await worker.activate(worker.cache.manifest(version), expected_epoch=expected_epoch)

    @app.post("/policies/{version}/generate")
    async def generate(version: Version, body: dict) -> dict:
        return await worker.generate(version, body)

    @app.post("/policies/{version}/abort_request", status_code=204)
    async def abort(version: Version, body: dict) -> None:
        await worker.abort(version, body)

    @app.put("/trajectories/{session}")
    async def acquire(session: TrajectoryID, target: RolloutTarget,
                      single_turn: bool = Header(False, alias="X-DIYRL-Release-After-Turn")) -> dict:
        if not worker.activation.locked() and not worker.ready:
            raise HTTPException(409, "There is no verified policy on the worker")
        available = worker.active.version if worker.ready and not worker.activation.locked() else None
        return {"version": worker.trajectories.acquire(session, target, available, single_turn=single_turn)}

    @app.get("/trajectories/{session}/release")
    async def release_status(session: TrajectoryID, response: Response) -> dict:
        response.headers["Cache-Control"] = "no-store"
        if (worker.activation.locked() or not worker.ready
                or not worker.trajectories.confirmed_retired(session, worker.active.version)):
            raise HTTPException(409, "No confirmed release for this acquisition")
        return {"acquisition": session, "policy": worker.active.version, "state": "retired"}

    @app.delete("/trajectories/{session}", status_code=204)
    async def release(session: TrajectoryID) -> Response:
        released = worker.trajectories.release(session)
        # A turn may still be finishing after cancellation. Only 204 confirms
        # that its slot is free. Repeating DELETE is safe in both states.
        return Response(status_code=204 if released else 202)

    @app.post("/trajectories/{session}/generate")
    async def generate_trajectory(session: TrajectoryID, body: dict) -> dict:
        return await worker.generate_trajectory(session, body)

    @app.post("/trajectories/{session}/abort_request", status_code=204)
    async def abort_trajectory(session: TrajectoryID, body: dict) -> None:
        request_id = body.get("rid")
        if isinstance(request_id, str) and (version := worker.trajectories.running_policy(session, request_id)):
            await worker.abort(version, {"rid": request_id})

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-cache", type=Path, required=True)
    parser.add_argument("--keep-activated-policies", type=int,
                        help="Retain this many activated file sets in a disposable serving cache (minimum 2)")
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--sglang-python", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8910)
    parser.add_argument("--slots", type=int, default=2)
    parser.add_argument("--context-length", type=int, default=PROFILE_CONTEXT_LENGTH)
    parser.add_argument("--enable-prefix-cache", action="store_true")
    parser.add_argument("--finish-pool-writes", action="store_true",
                        help="Materialize Qwen3.5 shared MLX KV writes after prefill and request release")
    parser.add_argument("--recurrent-slots", type=int, help="Qwen3.5 MLX snapshot pool, default 4 per request")
    parser.add_argument("--qwen35-prefill-block", type=int, help="Enable the patched Qwen3.5 hybrid prefix cache at this block size")
    parser.add_argument("--shared-kv-tokens", type=int, help="Exact Qwen3.5 shared KV positions, with private budget")
    parser.add_argument("--private-kv-tokens", type=int, help="Exact aggregate private reservation positions")
    parser.add_argument("--kv-reserve-gib", type=float,
                        help="Reserve GiB beyond an explicit pair of KV pools, selecting the combined memory check")
    parser.add_argument("--kv-budget-gib", type=float,
                        help="Ceiling in GiB on the whole explicit plan including reserve (default reserve 24 GiB)")
    parser.add_argument("--auto-kv-token-cap", type=int,
                        help="Upper bound in positions for each automatic Qwen3.5 shared and private KV budget")
    parser.add_argument("--max-total-tokens", type=token_budget,
                        help="Shared KV pool. Default auto sizes Qwen3.5 and gates private KV, dense models use slots × context.")
    parser.add_argument("--timeout", type=float, default=150)
    parser.add_argument("--trajectory-timeout", type=float, default=TRAJECTORY_TIMEOUT)
    args = parser.parse_args()
    if min(args.slots, args.context_length) < 1 or not all(
        0 < value < float("inf") for value in (args.timeout, args.trajectory_timeout)
    ):
        parser.error("Slots, context length, and timeout must be positive")
    if args.keep_activated_policies is not None and args.keep_activated_policies < 2:
        parser.error("--keep-activated-policies must preserve the active and previous policies")
    if args.max_total_tokens is not None and args.max_total_tokens < args.context_length:
        parser.error("--max-total-tokens must cover at least one full context")
    worker = MacSGLang(
        CheckpointCache(args.checkpoint_cache.expanduser(), args.keep_activated_policies), args.sglang_python.expanduser(),
        args.slots, args.context_length, args.timeout,
        prefix_cache=args.enable_prefix_cache, max_total_tokens=args.max_total_tokens,
        trajectory_timeout=args.trajectory_timeout, qwen35_prefill_block=args.qwen35_prefill_block,
        recurrent_slots=args.recurrent_slots, finish_pool_writes=args.finish_pool_writes,
        auto_kv_token_cap=args.auto_kv_token_cap,
        shared_kv_tokens=args.shared_kv_tokens, private_kv_tokens=args.private_kv_tokens,
        kv_budget_gib=args.kv_budget_gib, kv_reserve_gib=args.kv_reserve_gib,
    )
    if worker.memory_budget is not None and not logger.isEnabledFor(logging.INFO):
        logger.addHandler(logging.StreamHandler())
        logger.setLevel(logging.INFO)
        logger.propagate = False
    uvicorn.run(create_app(worker, args.token_file.expanduser().read_text().strip()), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
