"""Publish one learner export to the authenticated phase workers and reclaim both serving processes."""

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

    def activate(self, path, manifest):
        if self.target is not None and self.target != manifest.version:
            raise RuntimeError("Release the previous Spark phase before activating another")
        self.target = manifest.version
        identity = manifest_digest(manifest)

        def start(name, origin):
            with worker_client(origin, self.token_file) as client:
                item = publish(client, path, manifest.version, manifest.context_length,
                               manifest=manifest, activation_timeout=self.timeout)
            if (item.get("worker_id") != name or item.get("state") != "ready"
                    or item.get("manifest_sha256") != identity or item.get("native_version") != manifest.version
                    or item.get("child_pid", 0) <= 0 or min(item["slots"], item["max_input_tokens"], item["max_context_tokens"]) <= 0):
                raise RuntimeError(f"Spark {name} returned an invalid readiness receipt")
            return {**item, "url": origin}

        try:
            return self._each(start, self.timeout)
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

        return self._each(check, self.timeout)

    def release(self):
        target = self.target
        if target is None:
            return self.require_idle()

        def stop(name, origin):
            with worker_client(origin, self.token_file) as client:
                result = client.post("/release", params={"version": target},
                                     timeout=httpx.Timeout(self.timeout, connect=5)).raise_for_status().json()
            if (result.get("worker_id") != name or result.get("state") != "released" or result.get("child_pid") is not None
                    or result.get("after", {}).get("serving_process_count") != 0):
                raise RuntimeError(f"Spark {name} did not release native generation")
            return result

        receipts = self._each(stop, self.timeout + 5)
        self.target = None
        return receipts

    def close(self):
        return self.release()
