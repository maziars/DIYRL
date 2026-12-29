"""One loopback SGLang Router for verified, independently versioned generation engines.

SMG receives the prefix and an opaque routing ticket. Its HTTP callback only
names a destination. The original proxy coroutine owns every native call,
sampling parameter, abort and lease. A late callback cannot start a generation.
"""

import asyncio
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass, field
from importlib.metadata import version
import json
import logging
import math
import os
from pathlib import Path
import secrets
import socket
import sys
from typing import TYPE_CHECKING

import httpx

if TYPE_CHECKING:
    from .hybrid_pool import Worker

logger = logging.getLogger(__name__)
LOOPBACK = "127.0.0.1"


@dataclass
class Ticket:
    model: str
    ids: list[int]
    selected: asyncio.Future
    complete: asyncio.Event = field(default_factory=asyncio.Event)
    address: str | None = None


@dataclass
class Adapter:
    worker: "Worker"
    url: str
    runner: object
    router_id: str = ""
    name: str = ""


class SelectionUnavailable(RuntimeError):
    """No routing callback was accepted. No native request was issued."""


class SharedRouter:
    def __init__(self, args):
        self.port = args.router_port
        self.mac_addresses = getattr(args, "smg_mac_addresses", 1)
        if type(self.mac_addresses) is not int or self.mac_addresses not in range(1, 5):
            raise ValueError("Expected one through four addresses per Mac")
        self.last_alias = ContextVar("smg_selected_address", default=None)
        with socket.socket() as probe:
            probe.bind((LOOPBACK, 0))
            metrics_port = probe.getsockname()[1]
        self.settings = dict(
            host=LOOPBACK, port=self.port, prometheus_host=LOOPBACK, prometheus_port=metrics_port,
            enable_igw=True, policy="cache_aware", cache_threshold=args.router_cache_threshold,
            balance_abs_threshold=args.router_balance_abs_threshold,
            balance_rel_threshold=args.router_balance_rel_threshold,
            request_timeout_secs=math.ceil(args.trajectory_timeout) + 30,
            shutdown_grace_period_secs=2, disable_retries=True, disable_health_check=True,
            disable_circuit_breaker=True, log_level="warn",
        )
        self._key = secrets.token_urlsafe(32)
        # Management cannot queue behind the requests held open for load tracking.
        client = dict(base_url=f"http://{LOOPBACK}:{self.port}", trust_env=False,
                      headers={"Authorization": "Bearer " + self._key})
        self.admin = httpx.AsyncClient(**client, timeout=5)
        self.http = httpx.AsyncClient(**client, timeout=self.settings["request_timeout_secs"],
                                      limits=httpx.Limits(max_connections=None, max_keepalive_connections=96))
        self.process = None
        self.registry_failed = False
        self.verified_members = 0
        self.lock = asyncio.Lock()
        self.adapters: dict[str, Adapter] = {}
        self.tickets: dict[str, Ticket] = {}
        self.tasks = set()
        self.counters = dict(selected=0, stale=0, capacity_waits=0, constrained=0, errors=0,
                             actor=0, auxiliary=0, admission_seconds=0.)
        self.counters.update({f"mac_address_{i}": 0 for i in range(self.mac_addresses)})

    def status(self):
        return dict(self.counters, pending=len(self.tickets), members=self.verified_members,
                    registry_failed=self.registry_failed, registering=self.lock.locked(), mac_addresses=self.mac_addresses,
                    running=self.process is not None and self.process.returncode is None,
                    **{k: v for k, v in self.settings.items() if k.endswith("threshold")})

    def check(self):
        if self.registry_failed:
            raise RuntimeError("SMG registry update failed. No further admissions are permitted.")
        if self.process is None or self.process.returncode is not None:
            raise RuntimeError(
                f"The shared SGLang Router stopped (exit {getattr(self.process, 'returncode', None)}). "
                "Check the port and Harmony encoding cache. Restart from a verified checkpoint."
            )

    async def start(self):
        if version("sglang-router") != "0.3.2":
            raise RuntimeError("The hybrid router requires sglang-router==0.3.2")
        # The ARM image can inherit a root-only tiktoken directory. Respect
        # an explicit readable offline seed, otherwise use the trainer user's cache.
        env = os.environ.copy()
        path = env.get("TIKTOKEN_RS_CACHE_DIR")
        if not path or not os.access(path, os.R_OK | os.X_OK):
            base = Path(env.get("XDG_CACHE_HOME") or Path.home() / ".cache")
            cache = base / "diyrl" / "tiktoken-rs"
            cache.mkdir(parents=True, exist_ok=True)
            env["TIKTOKEN_RS_CACHE_DIR"] = str(cache)
        # Pass a fresh private credential over a pipe, never in argv or a log file.
        self.process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "diyrl.generation.smg", stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            env={**env, "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost", "TOKIO_WORKER_THREADS": "2",
                 "RAYON_NUM_THREADS": "1", "HF_HUB_OFFLINE": "1"},
        )
        try:
            self.process.stdin.write(json.dumps(dict(self.settings, api_key=self._key, parent_pid=os.getpid())).encode())
            await self.process.stdin.drain()
            self.process.stdin.close()
            async with asyncio.timeout(30):
                while True:
                    self.check()
                    try:
                        rows = await self._rows()
                    except httpx.ConnectError:
                        await asyncio.sleep(.05)
                        continue
                    if rows:
                        raise RuntimeError("Expected a new empty SGLang worker registry")
                    break
            logger.info("SMG started on loopback with settings %s", self.settings)
        except BaseException:
            await self.close()
            raise

    async def _rows(self):
        self.check()
        response = await self.admin.get("/workers")
        response.raise_for_status()
        rows = response.json()["workers"]
        if not isinstance(rows, list) or any(
            not isinstance(row, dict) or not all(isinstance(row.get(key), str) and row[key].strip()
                                                 for key in ("id", "url"))
            for row in rows
        ):
            raise RuntimeError("SMG returned a malformed registry")
        if any(type(row.get("is_healthy", row.get("healthy", False))) is not bool for row in rows):
            raise RuntimeError("SMG returned invalid worker health")
        by_url = {row["url"]: row for row in rows}
        if len(rows) != len(by_url) or len({row["id"] for row in rows}) != len(rows):
            raise RuntimeError("SMG returned duplicate worker URLs or IDs")
        return by_url

    async def _wait_registry(self):
        async with asyncio.timeout(12):
            while True:
                rows = await self._rows()
                if len(rows) == len(self.adapters) and set(rows) == {a.url for a in self.adapters.values()}:
                    if all(rows[a.url]["model_id"] == a.worker.ready.version and
                           rows[a.url].get("is_healthy", rows[a.url].get("healthy", False)) is True
                           for a in self.adapters.values()):
                        for adapter in self.adapters.values():
                            adapter.router_id = rows[adapter.url]["id"]
                        return
                await asyncio.sleep(.05)

    async def _bind(self, worker):
        from aiohttp import web

        model = worker.ready.version

        async def info(request):
            return web.json_response(dict(model_path=model, served_model_name=model, model_id=model,
                                          is_generation=True, dp_size=1, data=[{"id": model, "object": "model"}]))

        async def select(request):
            if not secrets.compare_digest(request.headers.get("Authorization", ""), "Bearer " + self._key):
                raise web.HTTPUnauthorized()
            data = await request.json()
            ticket = self.tickets.get(data.get("rid"))
            if (ticket is None or ticket.selected.done() or ticket.model != model
                    or data.get("model") != model or data.get("input_ids") != ticket.ids):
                raise web.HTTPConflict()
            ticket.address = adapter.name
            ticket.selected.set_result(worker)
            # Keep SMG's outstanding count until native generation settles.
            await ticket.complete.wait()
            return web.json_response({"ok": True})

        app = web.Application(client_max_size=8 * 1024**2)
        app.router.add_get("/{path:.*}", info)
        app.router.add_post("/generate", select)
        # SMG tries an HTTP/2 preface during discovery. This adapter is HTTP/1 only.
        server_logger = logging.getLogger(__name__ + ".discovery")
        server_logger.setLevel(logging.CRITICAL)
        runner = web.AppRunner(app, access_log=None, logger=server_logger, shutdown_timeout=1)
        await runner.setup()
        try:
            await web.TCPSite(runner, LOOPBACK, 0).start()
            adapter = Adapter(worker, f"http://{LOOPBACK}:{runner.addresses[0][1]}", runner)
            return adapter
        except BaseException:
            await runner.cleanup()
            raise

    async def sync(self, workers, *, commit=None):
        """Serialize asynchronous registry mutations. Local admission remains authoritative."""
        async with self.lock:
            self.check()
            try:
                await self._reconcile(workers)
                if commit is not None:
                    self.check()
                    commit()
                self.verified_members = len(self.adapters)
            except BaseException:
                # A cancelled POST/DELETE may still complete. Never trust or
                # reuse a partly confirmed registry. close() owns all listeners.
                self.verified_members = 0
                self.registry_failed = True
                raise

    async def _reconcile(self, workers):
        # Addresses change the selector's view, never the lease owner. Keep
        # all addresses until the last physical reservation has cleared.
        wanted = {}
        for name, worker in workers.items():
            if not ((worker.accepting and not worker.failed) or (worker.reserved and name in self.adapters)):
                continue
            wanted[name] = worker
            if self.mac_addresses > 1 and worker.ready.backend == "mac":
                for i in range(1, self.mac_addresses):
                    wanted[f"{name}#smg-{i}"] = worker  # '#' cannot appear in a physical worker ID.
        removed = [key for key, a in self.adapters.items() if wanted.get(key) is not a.worker]
        for key in removed:
            adapter = self.adapters[key]
            response = await self.admin.delete("/workers/" + adapter.router_id)
            response.raise_for_status()
            await adapter.runner.cleanup()
            del self.adapters[key]
        if removed:
            await self._wait_registry()
        added = False
        for name, worker in wanted.items():
            if name in self.adapters:
                continue
            adapter = await self._bind(worker)
            adapter.name = name
            self.adapters[name] = adapter
            response = await self.admin.post("/workers", json={
                "url": adapter.url, "model_id": worker.ready.version, "disable_health_check": True,
            })
            response.raise_for_status()
            added = True
        if added:
            await self._wait_registry()

    async def _send(self, ticket, key):
        try:
            response = await self.http.post("/generate", json=dict(
                rid=key, model=ticket.model, input_ids=ticket.ids, sampling_params={"max_new_tokens": 1},
            ), headers={"X-SMG-Routing-Key": key})
            response.raise_for_status()
        except (httpx.HTTPError, ValueError) as exc:
            self.counters["errors"] += 1
            logger.warning("SMG selector transport failed (%s)", type(exc).__name__)
        finally:
            if not ticket.selected.done():
                ticket.selected.set_exception(SelectionUnavailable("SMG returned without a worker selection"))

    async def select(self, workers, model, ids, *, auxiliary):
        # Distinct routing-only namespace for helpers. The engine always gets
        # the exact original IDs. SMG cache_aware ignores X-SMG-Routing-Key.
        await self.sync(workers)
        if not any(a.worker.ready.version == model and a.worker.accepting for a in self.adapters.values()):
            raise SelectionUnavailable("Policy retired while determining membership")
        key = secrets.token_hex(24)
        ticket = Ticket(model, [2147483647, *ids] if auxiliary else ids, asyncio.get_running_loop().create_future())
        self.tickets[key] = ticket
        task = asyncio.create_task(self._send(ticket, key))
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        try:
            async with asyncio.timeout(15):
                worker = await ticket.selected
            self.counters["selected"] += 1
            self.last_alias.set(ticket.address)
            if ticket.address and worker.ready.backend == "mac":
                _, _, lane = ticket.address.partition("#smg-")
                self.counters[f"mac_address_{lane or 0}"] += 1
            return worker, ticket.complete
        except BaseException:
            ticket.complete.set()
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
        finally:
            self.tickets.pop(key, None)

    async def close(self):
        for ticket in self.tickets.values():
            ticket.complete.set()
            ticket.selected.cancel()
        for task in list(self.tasks):
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        await asyncio.gather(*(a.runner.cleanup() for a in self.adapters.values()), return_exceptions=True)
        self.adapters.clear()
        self.verified_members = 0
        await self.http.aclose()
        await self.admin.aclose()
        if self.process is not None and self.process.returncode is None:
            with suppress(ProcessLookupError):
                self.process.terminate()
            try:
                await asyncio.wait_for(self.process.wait(), 4)
            except TimeoutError:
                self.process.kill()
                await self.process.wait()


def _run():
    # The proxy owns this child, including on a Linux trainer crash.
    settings = json.load(sys.stdin)
    parent = settings.pop("parent_pid")
    if sys.platform == "linux":
        import ctypes
        import signal
        if ctypes.CDLL(None).prctl(1, signal.SIGTERM, 0, 0, 0) or os.getppid() != parent:
            raise RuntimeError("Failed to bind SMG lifetime to proxy")
    from sglang_router.launch_router import launch_router
    from sglang_router.router_args import RouterArgs
    launch_router(RouterArgs(**settings))


if __name__ == "__main__":
    _run()
