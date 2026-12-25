"""Coordinate colocated CUDA generation separately from rollout collection."""

from contextlib import suppress
from copy import copy
import logging
import os
from pathlib import Path
from time import monotonic
from urllib.parse import urlsplit

import httpx
import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from slime.ray.rollout import start_rollout_servers
from slime.ray.utils import Lock, add_default_ray_env_vars
from slime.utils.http_utils import init_http_client

from .config import SPARK_PHASE_TIMEOUT as PHASE_TIMEOUT
from .lease_cleanup import drain_receipt
from .protocol import validate_generation
from .publish import worker_client


logger = logging.getLogger(__name__)
PHASE_STATE = "diyrl_gb10_phase_swap"


@ray.remote
class SparkEngines:
    """Own the native engines and Slime's weight-update handshake."""

    def __init__(self, collector):
        self.collector = collector
        self.server = None
        self.lock = Lock.options(num_cpus=1, num_gpus=0, runtime_env={
            "env_vars": add_default_ray_env_vars(),
        }).remote()

    def start(self, args, placement):
        init_http_client(args)
        servers, handles = start_rollout_servers(args, placement)
        self.server, = servers.values()
        ray.get(handles, timeout=PHASE_TIMEOUT)
        return ray.get([engine.get_url.remote() for engine in self.server.engines], timeout=30)

    def get_updatable_engines_and_lock(self):
        return (
            self.server.engines, self.lock, self.server.num_new_engines,
            self.server.engine_gpu_counts, self.server.engine_gpu_offsets,
        )

    def clear_updatable_num_new_engines(self):
        self.server.num_new_engines = 0

    def set_train_parallel_config(self, config):
        ray.get(self.collector.set_train_parallel_config.remote(config))

    def load(self, rollout_id):
        ray.get(self.collector.load.remote(rollout_id))

    def release(self):
        self.server.offload()

    def rebuild(self):
        self.server.onload_kv()

    def close(self):
        try:
            if self.server:
                ray.get([engine.shutdown.remote() for engine in self.server.engines], timeout=30)
        finally:
            if self.server:
                for engine in self.server.all_engines:
                    if engine is not None:
                        ray.kill(engine, no_restart=True)
            ray.kill(self.lock, no_restart=True)


class SparkPhaseSwap:
    def __init__(self, slots, collector):
        self.slots = slots
        self.controller = SparkEngines.options(
            num_cpus=1, num_gpus=0,
            scheduling_strategy=NodeAffinitySchedulingStrategy(ray.get_runtime_context().get_node_id(), soft=False),
            runtime_env={"env_vars": add_default_ray_env_vars()},
        ).remote(collector)
        self.routing = worker_client(os.environ["DRESSAGE_PROXY_URL"], Path(os.environ["DIYRL_GENERATION_TOKEN_FILE"]))
        self.engine_http = httpx.Client(timeout=httpx.Timeout(60, connect=5), trust_env=False)
        self.urls = []
        self.pids = {}
        self.spark_admitted = False
        self.mac_admitted = False
        self.pools_released = False

    def start(self, args, placement, record):
        started = monotonic()
        config = copy(args)
        # Clients use the leased engine directly. A disabled router port also skips registration.
        config.sglang_router_port = 0
        self.urls = ray.get(self.controller.start.remote(config, placement), timeout=PHASE_TIMEOUT)
        if len(self.urls) != args.rollout_num_gpus or not all(self.urls) or len(set(self.urls)) != len(self.urls):
            raise RuntimeError("The colocated placement did not start one CUDA engine per Spark")
        record("spark_engine_start", started, 0, engines=self._engine_states("ready"))
        # Free startup pools before restoring the first native optimizer checkpoint.
        self._release(0, record)

    def _engine_states(self, expected):
        states = []
        for url in self.urls:
            response = self.engine_http.get(f"{url}/server_info", timeout=10)
            state = response.raise_for_status().json()["internal_states"][0][PHASE_STATE]
            pid = state["pid"]
            if (state["state"] != expected or not pid or self.pids.setdefault(url, pid) != pid
                    or (expected == "released" and state["released_bytes"] <= 0)
                    or (expected == "ready" and state["kv_bytes"] <= 0)):
                raise RuntimeError(f"CUDA scheduler at {url} did not prove it was {expected}")
            states.append({"url": url, **state})
        return states

    def _drain(self, backend):
        response = self.routing.post(
            "/hybrid/drain", json={"backend": backend, "timeout": PHASE_TIMEOUT}, timeout=PHASE_TIMEOUT + 60,
        )
        return drain_receipt(response)

    def drain_sparks(self, rollout_id, record):
        if self.spark_admitted:
            started = monotonic()
            result = self._drain("cuda")
            self.spark_admitted = False
            record("spark_drain", started, rollout_id, result=result)

    def _release(self, rollout_id, record):
        if self.spark_admitted:
            raise RuntimeError("Drain Spark admission before releasing native generation memory")
        if not self.pools_released:
            started = monotonic()
            ray.get(self.controller.release.remote(), timeout=PHASE_TIMEOUT)
            record("spark_kv_release", started, rollout_id, engines=self._engine_states("released"))
            self.pools_released = True

    def enter_training(self, actor, rollout_id, record):
        self._release(rollout_id, record)
        started = monotonic()
        if getattr(actor, "defer_optimizer_reload", False) is True:
            record("spark_optimizer_reload_deferred", started, rollout_id)
            return
        ranks = actor.phaseswap_reload()
        if any(result is not None for result in ranks):
            record("spark_optimizer_reload", started, rollout_id, ranks=ranks)

    def enter_generation(self, actor, rollout_id, version, native_version, record):
        self._release(rollout_id, record)
        started = monotonic()
        ranks = actor.phaseswap_evict()
        record("spark_optimizer_evict", started, rollout_id, ranks=ranks)
        started = monotonic()
        ray.get(self.controller.rebuild.remote(), timeout=PHASE_TIMEOUT)
        states = self._engine_states("ready")
        self.pools_released = False
        record("spark_kv_rebuild", started, rollout_id, engines=states)

        probe = {
            "input_ids": [16, 17], "return_logprob": True, "return_text_in_logprobs": False,
            "logprob_start_len": -1, "sampling_params": {"max_new_tokens": 1, "temperature": 1.0},
        }
        started = monotonic()
        for state in states:
            if state["max_running_requests"] < self.slots or min(state["max_context_tokens"], state["max_input_tokens"]) <= 0:
                raise RuntimeError(f"CUDA scheduler at {state['url']} has insufficient generation capacity")
            response = self.engine_http.post(f"{state['url']}/generate", json=probe)
            validate_generation(response.raise_for_status().json(), len(probe["input_ids"]), native_version)
        for state in states:
            name = state.get("hostname") or urlsplit(state["url"]).hostname.replace(".", "-")
            self._register(
                name, "cuda", state["url"], self.slots, version, native_version,
                max_context_tokens=state["max_context_tokens"], max_input_tokens=state["max_input_tokens"],
            )
        self.spark_admitted = True
        record("spark_ready", started, rollout_id, native_version=native_version, version=version)
        return {state["url"]: {"version": version, "native_version": native_version, **state} for state in states}

    def _register(self, name, backend, url, slots, version, native_version, *, max_context_tokens=None, max_input_tokens=None):
        response = self.routing.put(f"/hybrid/workers/{name}", json={
            "backend": backend, "url": url, "slots": slots, "version": version, "native_version": native_version,
            "max_context_tokens": max_context_tokens, "max_input_tokens": max_input_tokens,
        })
        response.raise_for_status()

    def drain_mac(self, rollout_id, record):
        if self.mac_admitted:
            started = monotonic()
            result = self._drain("mac")
            self.mac_admitted = False
            record("mac_pool_drain", started, rollout_id, result=result)

    def register_mac(self, version, slots):
        self._register("mac-studio", "mac", os.environ["DIYRL_GENERATION_WORKER"], slots, version, version)
        self.mac_admitted = True

    def close(self):
        self.routing.close()
        self.engine_http.close()
        try:
            ray.get(self.controller.close.remote(), timeout=40)
        except ray.exceptions.RayError:
            logger.warning("Could not stop the Spark generation engines cleanly", exc_info=True)
        finally:
            with suppress(ray.exceptions.RayError):
                ray.kill(self.controller, no_restart=True)
