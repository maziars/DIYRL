"""Serve verified Qwen3.5 checkpoints with process or cache release between learner phases."""

import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
import hmac
import logging
import os
from pathlib import Path
import signal
import socket
import sys
from time import monotonic, time

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
import httpx
import psutil
import uvicorn

from .protocol import Filename, Manifest, Version, manifest_digest, turn_key, validate_generation
from .qwen35_serving import CUDA_WIDTHS, SPARK_MAMBA_KV_RATIO, SPARK_MEMORY_FRACTION, TRITON_KV_SPLITS, token_budget
from .spark_dispatch import DispatchLedger, Turn
from .spark_residency import native_phase, release_cache, reload_and_resume
from .worker import CheckpointCache, native_client


logger = logging.getLogger(__name__)


def group_processes(pgid):
    members = []
    if pgid:
        for process in psutil.process_iter(["pid", "status"]):
            try:
                if process.info["status"] != psutil.STATUS_ZOMBIE and os.getpgid(process.pid) == pgid:
                    members.append(process)
            except (ProcessLookupError, psutil.NoSuchProcess):
                pass
    return members


def memory(pgid):
    rss = 0
    members = group_processes(pgid)
    for process in members:
        with suppress(psutil.NoSuchProcess):
            rss += process.memory_info().rss
    return {"host_available_bytes": psutil.virtual_memory().available, "serving_process_rss_sum_bytes": rss,
            "serving_process_count": len(members)}


class SparkWorker:
    def __init__(self, worker_id, cache, block, slots, max_total_tokens, timeout, *, context_limit=36864,
                 keep_alive=False):
        self.worker_id = worker_id
        self.cache = cache
        self.block = block
        self.slots = slots
        self.max_total_tokens = max_total_tokens
        self.context_limit = context_limit
        self.keep_alive = keep_alive
        self.parked = None
        self.timeout = timeout
        self.process = None
        self.version = None
        self.receipt = None
        self.dispatch = None
        self.in_flight = set()
        self.idle = asyncio.Event()
        self.idle.set()
        self.lock = asyncio.Lock()
        self.client = native_client(timeout)
        self.url = None

    def status(self):
        if self.receipt and self.process is not None and self.process.returncode is None:
            return {**self.receipt, "in_flight": len(self.in_flight)}
        if self.parked and not self.lock.locked() and self.process.returncode is None:
            return dict(self.parked)
        return {"worker_id": self.worker_id, "slots": self.slots, "version": None, "child_pid": None, "keep_alive": self.keep_alive,
                "state": "unavailable" if self.process or self.version or self.lock.locked() else "released",
                "in_flight": len(self.in_flight)}

    def retire(self, version):
        if version:
            folder = self.cache.root / version
            if folder.is_symlink():
                raise HTTPException(409, "A Spark policy requires a dedicated staging directory")
            folder.mkdir(exist_ok=True)
            fence = folder / ".released"
            if not fence.exists():
                fence.touch()

    def require_open(self, version):
        if (self.cache.root / version / ".released").exists():
            raise HTTPException(409, "This policy has already left its serving phase")

    def prune(self):
        # Only delete this sidecar's manifest-listed files. Keep small tombstones
        # so a retransmitted activation can never resurrect a retired policy.
        archived = sorted(
            (p for p in self.cache.root.glob("*/.released")
             if not p.parent.is_symlink() and (p.parent / ".spark-owned").is_file()
             and (p.parent / ".manifest.json").exists() and not (p.parent / ".pruned").exists()),
            key=lambda p: p.stat().st_mtime_ns, reverse=True,
        )
        for fence in archived[2:]:
            directory = fence.parent
            for name in self.cache.manifest(directory.name).files:
                (directory / name).unlink(missing_ok=True)
            (directory / ".pruned").touch()

    async def stop(self):
        self.receipt = self.parked = self.dispatch = None
        child = self.process
        before = memory(child.pid if child else None)
        if child:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGTERM)
            try:
                async with asyncio.timeout(min(20, self.timeout)):
                    await child.wait()
                    while group_processes(child.pid):
                        await asyncio.sleep(.1)
            except TimeoutError:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                async with asyncio.timeout(10):
                    await child.wait()
                    while group_processes(child.pid):
                        await asyncio.sleep(.1)
        after = memory(child.pid if child else None)
        if after["serving_process_count"]:
            raise RuntimeError("Spark inference processes still hold the phase")
        self.process = self.url = self.version = None
        return {"worker_id": self.worker_id, "state": "released", "released": True, "child_pid": None,
                "released_pid": child.pid if child else None, "before": before, "after": after}

    async def release(self, target=None):
        # Fence before waiting for boot, slow disk verification or a simultaneous release.
        self.retire(target)
        if target and self.version not in (None, target):
            raise HTTPException(409, "A different policy owns this Spark phase")
        self.retire(self.version)
        self.receipt = None
        async with asyncio.timeout(self.timeout + 35):
            async with self.lock:
                if target and self.version not in (None, target):
                    raise HTTPException(409, "A different policy owns this Spark phase")
                self.retire(self.version)
                with suppress(TimeoutError):
                    await asyncio.wait_for(self.idle.wait(), timeout=min(10, self.timeout))
                closed = await self.stop()
                self.prune()
                return closed

    async def park(self, version):
        """Close admissions and keep only the model and paused engine during training."""
        async with self.lock:
            if not self.keep_alive or self.version != version or self.in_flight:
                raise HTTPException(409, "An idle, persistent Spark engine on the requested policy is required")
            if self.parked and self.process.returncode is None:
                return self.parked
            if self.status().get("version") != version:
                raise HTTPException(409, "The Spark policy is not ready to be parked")
            self.retire(version)
            ready, self.receipt = self.receipt, None
            self.dispatch = None
            try:
                before = memory(self.process.pid)
                async with asyncio.timeout(self.timeout):
                    phase = await release_cache(self.client, self.url, ready)
                self.parked = {
                    "worker_id": self.worker_id, "state": "parked", "version": None,
                    "retired_version": version, "in_flight": 0, "child_pid": self.process.pid,
                    "scheduler_pid": phase["pid"], "released_bytes": phase["released_bytes"],
                    "kv_bytes": phase["kv_bytes"], "context_length": ready["native_settings"]["context_length"],
                    "before": before, "after": memory(self.process.pid),
                }
                self.prune()
                return self.parked
            except BaseException:
                await self.stop()
                raise

    async def activate(self, version):
        started = monotonic()
        directory = self.cache.root / version
        async with asyncio.timeout(self.timeout):
            async with self.lock:
                self.require_open(version)
                if self.status().get("version") == version:
                    return self.receipt
                previous = self.parked
                if previous:
                    owner, step = previous["retired_version"].split("-")
                    run, new_step = version.split("-")
                    if run != owner or int(new_step) <= int(step):
                        raise HTTPException(409, "A parked engine requires a later policy from the same run")
                if (self.process and not previous) or self.in_flight:
                    raise HTTPException(409, "Release the previous Spark generation phase before activation")
                self.version = version
                self.parked = None
                try:
                    manifest = self.cache.manifest(version)
                    context = min(manifest.context_length, self.context_limit)
                    if context <= self.block or (self.max_total_tokens is not None and context > self.max_total_tokens):
                        raise HTTPException(422, "Checkpoint context is outside the Spark worker limits")
                    if await asyncio.to_thread(self.cache.missing, manifest):
                        raise HTTPException(409, "The staged checkpoint differs from its manifest")
                    self.require_open(version)
                    metrics = {}
                    if previous:
                        if self.process.returncode is not None or previous["context_length"] != context:
                            raise RuntimeError("Cannot resume the parked Spark engine on this checkpoint")
                        metrics = await reload_and_resume(self.client, self.url, directory, version)
                        identity = (await self.client.get(self.url + "/model_info")).raise_for_status()
                    else:
                        identity = await self._launch(directory, version, context)
                    model = identity.json()
                    if model["weight_version"] != version or Path(model["model_path"]) != directory:
                        raise RuntimeError("Unexpected native checkpoint or policy identity")
                    probe = {"input_ids": [17, 18], "return_logprob": True, "logprob_start_len": -1,
                             "sampling_params": {"temperature": 0, "max_new_tokens": 2, "ignore_eos": True}}
                    scored = (await self.client.post(self.url + "/generate", json=probe)).raise_for_status().json()
                    validate_generation(scored, 2, version)
                    if len(scored["output_ids"]) != 2:
                        raise RuntimeError("The generation probe did not reach CUDA decode")
                    settings = (await self.client.get(self.url + "/server_info")).raise_for_status().json()
                    required = {"weight_version": version, "version": "0.5.9", "device": "cuda", "dtype": "bfloat16",
                                "attention_backend": "triton", "enable_deterministic_inference": False,
                                "cuda_graph_bs": [self.slots], "disable_cuda_graph_padding": False,
                                "triton_attention_num_kv_splits": TRITON_KV_SPLITS,
                                "disable_cuda_graph": False, "disable_radix_cache": False,
                                "chunked_prefill_size": self.block, "prefill_max_requests": 1,
                                "mamba_scheduler_strategy": "no_buffer", "enable_multimodal": False,
                                "context_length": context, "max_total_tokens": self.max_total_tokens}
                    if self.keep_alive:
                        required["weight_loader_disable_mmap"] = True
                    if self.max_total_tokens is None:
                        required.update(mem_fraction_static=SPARK_MEMORY_FRACTION,
                                        mamba_full_memory_ratio=SPARK_MAMBA_KV_RATIO)
                    actual = {key: settings.get(key) for key in required}
                    if actual != required:
                        raise RuntimeError(f"Native CUDA settings do not match the guarded profile: {actual}")
                    inner, = settings["internal_states"]
                    if (inner.get("diyrl_static_kv_splits") is not True
                            or inner.get("diyrl_max_kv_splits") != TRITON_KV_SPLITS
                            or inner.get("diyrl_capture_bs") != [self.slots]):
                        raise RuntimeError("Live Triton KV splits or captured CUDA graph width differ from the profile")
                    actual.update(static_kv_splits=True, max_kv_splits=TRITON_KV_SPLITS,
                                  captured_widths=inner["diyrl_capture_bs"])
                    if self.keep_alive:
                        phase = native_phase(inner)
                        if previous and (previous["scheduler_pid"] != phase["pid"]
                                         or previous["child_pid"] != self.process.pid):
                            raise RuntimeError("Spark scheduler identity changed during publication")
                        metrics.update(scheduler_pid=phase["pid"], kv_bytes=phase["kv_bytes"],
                                       load_mode="in_place" if previous else "initial")
                    if inner["effective_max_running_requests_per_dp"] < self.slots:
                        raise RuntimeError("Native CUDA scheduler cannot serve the requested slots")
                    if scored["meta_info"].get("total_retractions") != 0:
                        raise RuntimeError("Native startup probe retracted")
                    if (directory / ".released").exists():
                        raise HTTPException(409, "Spark activation was superseded by release")
                    # Pinned TpModelWorker reserves one position for decode, another in
                    # init_req_state and five more for input. Its input bound is exclusive.
                    capacity = int(inner["memory_usage"]["token_capacity"])
                    if self.max_total_tokens is None and capacity < context:
                        raise RuntimeError(f"Profiled KV pool holds {capacity} tokens, below context {context}")
                    limit = min(context, capacity)
                    self.dispatch = DispatchLedger()
                    self.receipt = {**metrics, "worker_id": self.worker_id, "slots": self.slots, "state": "ready",
                                    "dispatch_epoch": self.dispatch.epoch,
                                    "version": version, "native_version": version,
                                    "manifest_sha256": manifest_digest(manifest), "child_pid": self.process.pid,
                                    "max_context_tokens": limit - 2, "max_input_tokens": limit - 7,
                                    "seconds": monotonic() - started, "memory": memory(self.process.pid),
                                    "native_memory": inner["memory_usage"], "native_settings": actual,
                                    "probe_ids": scored["output_ids"], "probe_scores": scored["meta_info"]["output_token_logprobs"]}
                    return self.receipt
                except BaseException:
                    await self.stop()
                    raise

    async def _launch(self, directory, version, context):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        with (directory / ".spark-sglang.log").open("ab") as log:
            self.process = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "diyrl.generation.qwen35_serving",
                "--backend", "cuda", "--cuda-kernels", "standard", "--slots", str(self.slots),
                "--prefill-block", str(self.block), "--model-path", str(directory),
                "--weight-version", version, "--context-length", str(context),
                "--max-total-tokens", "auto" if self.max_total_tokens is None else str(self.max_total_tokens),
                "--port", str(port), *(["--keep-sglang-alive"] if self.keep_alive else []),
                stdout=log, stderr=log, start_new_session=True,
            )
        while self.process.returncode is None:
            if (directory / ".released").exists():
                raise HTTPException(409, "Spark activation was superseded by release")
            try:
                identity = await self.client.get(self.url + "/model_info", timeout=3)
                if identity.is_success:
                    break
            except httpx.TransportError:
                pass
            await asyncio.sleep(.25)
        else:
            raise RuntimeError(f"Spark SGLang exited during initialization; see {directory}/.spark-sglang.log")
        return identity

    def require_epoch(self, version, epoch):
        if (self.dispatch is None or self.dispatch.epoch != epoch or self.status().get("version") != version):
            raise HTTPException(409, "Stale or unavailable Spark activation")

    async def generate(self, version, payload, *, turn=None):
        if self.status().get("version") != version:
            raise HTTPException(409, "Spark generation is closed for this policy")
        rid = payload.get("rid")
        if (not isinstance(rid, str) or not rid or payload.get("stream") or not payload.get("return_logprob")
                or not isinstance(payload.get("input_ids"), list) or not payload["input_ids"]
                or not all(type(t) is int for t in payload["input_ids"])):
            raise HTTPException(422, "Expected one nonstreaming token-ID turn with a request ID and scores")
        sampling = payload.get("sampling_params") or {}
        output = sampling.get("max_new_tokens")
        prompt = len(payload["input_ids"])
        capacity = self.receipt
        if type(output) is not int or output < 1:
            raise HTTPException(422, "A positive generation budget is required")
        if prompt > capacity["max_input_tokens"] or prompt + output > capacity["max_context_tokens"]:
            raise HTTPException(422, "The turn exceeds this Spark worker's native token capacity")
        if rid in self.in_flight:
            raise HTTPException(409, "Duplicate in-flight request ID")
        if len(self.in_flight) >= self.slots:
            raise HTTPException(429, "No Spark generation slot is available")
        key = turn_key(rid)
        if turn is not None:
            self.require_epoch(version, turn.epoch)
            if turn.key != key or turn.policy != version or turn.worker != self.worker_id:
                raise HTTPException(409, "Spark turn identity mismatch")
        # No yield between checking this incarnation, claiming the request
        # and reserving the native slot. The legacy route honors fences too.
        if self.dispatch is not None:
            self.dispatch.claim(key)
        self.in_flight.add(rid)
        self.idle.clear()
        native_url = self.url
        started = monotonic()
        logger.info("Spark turn hop=sidecar_to_native stage=dispatch time=%.6f worker=%s policy=%s "
                    "turn=%s prompt_tokens=%d", time(), self.worker_id, version, key, prompt)
        try:
            async with asyncio.timeout(self.timeout):
                response = await self.client.post(native_url + "/generate", json=payload)
                if not response.is_success:
                    raise HTTPException(response.status_code, response.text[:512])
                body = response.json()
                validate_generation(body, len(payload["input_ids"]), version)
                meta = body["meta_info"]
                if (meta.get("id") != rid or meta.get("total_retractions") != 0
                        or (meta.get("finish_reason") or {}).get("type") not in ("length", "stop")
                        or self.status().get("version") != version):
                    raise HTTPException(409, "Discarding a cancelled, retracted or superseded turn")
                logger.info("Spark turn hop=sidecar_to_native stage=validated time=%.6f worker=%s policy=%s "
                            "turn=%s elapsed_s=%.3f outputs=%d", time(), self.worker_id, version, key,
                            monotonic()-started, len(body["output_ids"]))
                return body
        except (asyncio.CancelledError, TimeoutError, httpx.TransportError) as exc:
            logger.warning("Spark turn hop=sidecar_to_native stage=uncertain time=%.6f worker=%s policy=%s "
                           "turn=%s elapsed_s=%.3f error=%s", time(), self.worker_id, version, key,
                           monotonic()-started, type(exc).__name__)
            # The native scheduler can still be decoding after its HTTP client gives up.
            # Keep the original slot and request ID until the bounded abort attempt ends.
            if self.version == version and self.url == native_url:
                try:
                    async with asyncio.timeout(min(5, self.timeout)):
                        abort = await self.client.post(native_url + "/abort_request", json={"rid": rid})
                        abort.raise_for_status()
                except (httpx.HTTPError, TimeoutError) as error:
                    logger.warning("Could not confirm native abort for Spark turn %s (%s)", key, type(error).__name__)
            raise
        finally:
            self.in_flight.remove(rid)
            if not self.in_flight:
                self.idle.set()


def create_app(worker, token):
    if not token:
        raise ValueError("A nonempty generation token is required")

    def auth(authorization: str = Header(default="")):
        if not hmac.compare_digest(authorization.encode(), f"Bearer {token}".encode()):
            raise HTTPException(401, "Invalid Spark worker credentials")

    @asynccontextmanager
    async def lifespan(app):
        try:
            yield
        finally:
            await worker.release()
            await worker.client.aclose()

    app = FastAPI(lifespan=lifespan, dependencies=[Depends(auth)], docs_url=None, redoc_url=None, openapi_url=None)

    @app.get("/status")
    async def status():
        return worker.status()

    @app.put("/policies/{version}")
    async def stage(version: Version, manifest: Manifest):
        if version != manifest.version:
            raise HTTPException(422, "Version differs from checkpoint manifest")
        worker.require_open(version)
        directory = worker.cache.root / version
        created = not directory.exists()
        if directory.is_symlink():
            raise HTTPException(409, "A Spark policy requires a dedicated staging directory")
        worker.cache.begin(manifest)
        if created:
            (directory / ".spark-owned").touch()
        return {"missing": await asyncio.to_thread(worker.cache.missing, manifest)}

    @app.put("/policies/{version}/files/{name}", status_code=204)
    async def upload(version: Version, name: Filename, request: Request):
        worker.require_open(version)
        await worker.cache.upload(version, name, request)
        directory = worker.cache.root / version
        if (directory / ".pruned").exists():
            (directory / name).unlink(missing_ok=True)
        worker.require_open(version)

    @app.post("/policies/{version}/activate")
    async def activate(version: Version):
        return await worker.activate(version)

    @app.post("/park")
    async def park(version: Version):
        return await worker.park(version)

    @app.post("/release")
    async def release(version: Version):
        return await worker.release(version)

    @app.post("/policies/{version}/generate")
    async def generate(version: Version, request: Request):
        return await worker.generate(version, await request.json())

    @app.post("/policies/{version}/turns/{epoch}/{key}/generate")
    async def tracked_generate(version: Version, epoch: str, key: str, request: Request):
        # A fence may arrive while this body is still being transferred.
        payload = await request.json()
        return await worker.generate(version, payload, turn=Turn(worker.worker_id, version, epoch, key))

    @app.put("/policies/{version}/turns/{epoch}/{key}/fence")
    async def fence(version: Version, epoch: str, key: Filename, response: Response):
        worker.require_epoch(version, epoch)
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise HTTPException(422, "Invalid Spark turn key")
        response.headers["Cache-Control"] = "no-store"
        # No await between inspecting the live incarnation and installing the fence.
        return worker.dispatch.fence(Turn(worker.worker_id, version, epoch, key))

    @app.post("/policies/{version}/turns/{epoch}/{key}/abort_request")
    @app.post("/policies/{version}/abort_request")
    async def abort(version: Version, request: Request):
        payload = await request.json()
        if "epoch" in request.path_params:
            worker.require_epoch(version, request.path_params["epoch"])
            if not isinstance(payload.get("rid"), str) or request.path_params["key"] != turn_key(payload["rid"]):
                raise HTTPException(409, "Spark abort does not match this turn")
        if version != worker.version or not payload.get("rid") or payload["rid"] not in worker.in_flight:
            raise HTTPException(409, "No matching active turn")
        response = await worker.client.post(worker.url + "/abort_request", json={"rid": payload["rid"]}, timeout=10)
        return Response(response.content, status_code=response.status_code, media_type="application/json")

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-id", required=True)
    parser.add_argument("--checkpoint-cache", type=Path, required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", required=True, type=int)
    parser.add_argument("--slots", type=int, choices=CUDA_WIDTHS, default=16)
    parser.add_argument("--prefill-block", type=int, default=512)
    parser.add_argument("--keep-sglang-alive", action="store_true",
                        help="Keep the Qwen3.5 engine and weights in RAM and release the hybrid cache during training")
    parser.add_argument("--context-limit", type=int, default=36864)
    parser.add_argument("--max-total-tokens", type=token_budget, default=80000,
                        help="Aggregate token limit, or auto to size KV and recurrent pools after optimizer eviction")
    parser.add_argument("--timeout", type=float, default=1200)
    args = parser.parse_args()
    if (not 0 < args.prefill_block < args.context_limit or not 0 < args.timeout < 86400
            or (args.max_total_tokens is not None and args.context_limit > args.max_total_tokens)):
        parser.error("Invalid worker cache budget or timeout")
    worker = SparkWorker(args.worker_id, CheckpointCache(args.checkpoint_cache), args.prefill_block,
                         args.slots, args.max_total_tokens, args.timeout, context_limit=args.context_limit,
                         keep_alive=args.keep_sglang_alive)
    # HTTPX keeps idle sockets for five seconds. Let the client retire them
    # first so a new generation POST does not race the server's idle close.
    if not logger.isEnabledFor(logging.INFO):
        logger.addHandler(logging.StreamHandler())
        logger.setLevel(logging.INFO)
        logger.propagate = False
    uvicorn.run(create_app(worker, args.token_file.read_text().strip()), host=args.host, port=args.port,
                timeout_keep_alive=30)


if __name__ == "__main__":
    main()
