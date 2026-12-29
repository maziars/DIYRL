"""Publish one learner export and fence each authenticated Spark before training."""

from concurrent.futures import ThreadPoolExecutor, wait
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import urlsplit

import httpx

from .protocol import WORKER_ID_PATTERN, manifest_digest
from .publish import publish, worker_client


class SparkDiskPool:
    def __init__(self, origins, token_file, timeout):
        if not isinstance(origins, dict) or not 1 <= len(origins) <= 2 or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("Expected one or two Spark worker origins and a finite positive phase timeout")
        self.origins = {}
        for name, origin in origins.items():
            if not isinstance(name, str) or not re.fullmatch(WORKER_ID_PATTERN, name):
                raise ValueError("Invalid Spark worker name")
            url = urlsplit(origin)
            if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None
                    or url.path not in ("", "/") or url.query or url.fragment or url.port == 0):
                raise ValueError("Each Spark endpoint must be an HTTP(S) origin")
            self.origins[name] = origin.rstrip("/")
        if len(set(self.origins.values())) != len(self.origins):
            raise ValueError("Spark workers must have distinct origins")
        self.token_file = Path(token_file)
        self.timeout = timeout
        self.target = None
        self.parked = None
        self.keep_alive = False
        self.engines = {}

    @classmethod
    def from_env(cls):
        return cls(json.loads(os.environ["DIYRL_SPARK_DISK_WORKERS"]),
                   Path(os.environ["DIYRL_GENERATION_TOKEN_FILE"]),
                   float(os.environ.get("DIYRL_GENERATION_ACTIVATION_TIMEOUT", 1200)))

    def _each(self, operation, timeout):
        # Do not wait unboundedly for a stalled upload. A subsequent release writes a
        # persistent version fence on both nodes, even if an activation arrives late.
        executor = ThreadPoolExecutor(max_workers=len(self.origins))
        futures = {name: executor.submit(operation, name, url) for name, url in self.origins.items()}
        try:
            _, pending = wait(futures.values(), timeout=timeout)
            if pending:
                raise TimeoutError("Spark worker phase exceeded its deadline")
            return {name: future.result() for name, future in futures.items()}
        finally:
            executor.shutdown(wait=False, cancel_futures=True)

    def begin_activation(self, manifest):
        """The owner must be able to fence every release before any upload can start."""
        if self.target is not None and self.target != manifest.version:
            raise RuntimeError("Release the previous Spark phase before activating another")
        self.target = manifest.version

    def prepare_worker(self, name, path, manifest, deadline=None):
        """Run in a worker thread. Only the coordinator may update pool ownership."""
        if self.target != manifest.version:
            raise RuntimeError("Activation belongs to a retired Spark policy")
        origin = self.origins[name]
        identity = manifest_digest(manifest)
        with worker_client(origin, self.token_file) as client:
            item = publish(client, path, manifest.version, manifest.context_length,
                           manifest=manifest, activation_timeout=self.timeout, deadline=deadline)
        if (item.get("worker_id") != name or item.get("state") != "ready"
                or item.get("manifest_sha256") != identity or item.get("native_version") != manifest.version
                or item.get("child_pid", 0) <= 0 or min(item["slots"], item["max_input_tokens"], item["max_context_tokens"]) <= 0):
            raise RuntimeError(f"Spark {name} returned an invalid readiness receipt")
        if self.keep_alive:
            ids = (item["child_pid"], item["scheduler_pid"])
            if (item["kv_bytes"] <= 0 or min(ids) <= 0 or
                    (self.parked and (ids != self.engines[name] or item.get("load_mode") != "in_place"))):
                raise RuntimeError(f"Spark {name} did not resume its original engine with a fresh cache")
        return {**item, "url": origin}

    def confirm_activation(self, version, receipts):
        if self.target != version or set(receipts) != set(self.origins):
            raise RuntimeError("Cannot confirm an incomplete or retired Spark activation")
        if self.keep_alive:
            self.engines = {name: (r["child_pid"], r["scheduler_pid"]) for name, r in receipts.items()}
        self.parked = None

    def activate(self, path, manifest):
        self.begin_activation(manifest)
        try:
            receipts = self._each(lambda name, _: self.prepare_worker(name, path, manifest), self.timeout)
            self.confirm_activation(manifest.version, receipts)
            return receipts
        except BaseException:
            self.release()
            raise

    def require_idle(self):
        def check(name, origin):
            with worker_client(origin, self.token_file) as client:
                state = client.get("/status", timeout=5).raise_for_status().json()
            if (state.get("worker_id") != name or state.get("state") != "released"
                    or state.get("child_pid") is not None or state.get("version") is not None
                    or state.get("in_flight") != 0):
                raise RuntimeError(f"Spark {name} is not idle; an existing phase may belong to another invocation")
            return state

        states = self._each(check, self.timeout)
        modes = {state.get("keep_alive") is True for state in states.values()}
        if len(modes) != 1:
            raise RuntimeError("Configure the same engine lifecycle on both Spark workers")
        self.keep_alive = modes.pop()
        return states

    def park(self):
        target = self.target
        if target is None or not self.keep_alive:
            raise RuntimeError("No active persistent Spark cohort to park")

        def suspend(name, origin):
            with worker_client(origin, self.token_file) as client:
                result = client.post("/park", params={"version": target},
                                     timeout=httpx.Timeout(self.timeout, connect=5)).raise_for_status().json()
            if (result.get("worker_id") != name or result.get("state") != "parked"
                    or result.get("retired_version") != target or result.get("version") is not None
                    or result.get("in_flight") != 0 or result.get("kv_bytes") != 0
                    or result.get("released_bytes", 0) <= 0
                    or (result.get("child_pid"), result.get("scheduler_pid")) != self.engines[name]):
                raise RuntimeError(f"Spark {name} did not confirm the cache release")
            return result

        receipts = self._each(suspend, self.timeout + 5)
        self.parked, self.target = target, None
        return receipts

    def release(self):
        target = self.target or self.parked
        if target is None:
            return self.require_idle()

        def stop(name, origin):
            with worker_client(origin, self.token_file) as client:
                timeout = httpx.Timeout(self.timeout, connect=5)
                response = client.post("/release", params={"version": target}, timeout=timeout)
                if response.status_code == 409 and self.parked and self.parked != target:
                    # A new publication can fail before it reaches every parked
                    # engine. Only the two versions owned by this pool are safe.
                    response = client.post("/release", params={"version": self.parked}, timeout=timeout)
                result = response.raise_for_status().json()
            if (result.get("worker_id") != name or result.get("state") != "released" or result.get("child_pid") is not None
                    or result.get("after", {}).get("serving_process_count") != 0):
                raise RuntimeError(f"Spark {name} did not release native generation")
            return result

        receipts = self._each(stop, self.timeout + 5)
        self.target = self.parked = None
        self.engines.clear()
        return receipts

    def close(self):
        return self.release()
