"""Publish generation receipts and episode-level scores to the trainer's W&B run."""

from contextlib import contextmanager
import logging
from math import isfinite
from queue import Empty, Full, Queue
import re
from threading import Event, Thread


logger = logging.getLogger(__name__)
PHASE_PREFIX = "generation/phase"
PHASE_STEP = f"{PHASE_PREFIX}/rollout_id"
ROLLOUT_TABLE = "hybrid/rollouts"
ROLLOUT_COLUMNS = (
    "rollout_step", "trajectory_id", "backend", "tokens", "mean_abs", "p95_abs", "max_abs",
    "mac_tokens", "dgx_tokens", "lag_0_tokens", "lag_1_tokens",
)
PHASE_FIELDS = {
    "export": ("cuda_ipc",),
    "verify_initial_policy": ("tensors",),
    "joint_admission": ("physical_workers", "endpoints", "open_sessions", "waiting_turns", "max_hold_seconds"),
    "cohort_manifest": ("weight_files", "policy_weights_changed", "previous_policy_available"),
    "save": ("cursor_iteration",),
    "publish": (
        "transferred_bytes", "hash_seconds", "stage_seconds", "activate_seconds", "verify_seconds",
        "drain_seconds", "load_seconds", "child_pid", "scheduler_pid", "reused",
    ),
}
ENGINE_FIELDS = (
    "pid", "kv_bytes", "mem_available_bytes", "max_total_num_tokens", "max_running_requests",
    "max_input_tokens", "max_context_tokens",
)
RANK_FIELDS = ("bytes", "tensors", "seconds", "verified")
_hybrid_axis_run = None


@contextmanager
def primary_run_outcome(run):
    """Let the Slime driver publish its exit status after worker teardown."""
    exit_code = 1
    try:
        yield
    except SystemExit as error:
        if error.code is None or isinstance(error.code, int):
            exit_code = error.code or 0
        raise
    else:
        exit_code = 0
    finally:
        if run is not None:
            try:
                run.finish(exit_code=exit_code)
            except Exception:
                logger.exception("Failed to finish the primary W&B run")


def define_hybrid_axis(run):
    global _hybrid_axis_run
    if run is not None and run is not _hybrid_axis_run:
        run.define_metric("hybrid/*", step_metric="rollout/step")
        _hybrid_axis_run = run


def _numbers(prefix, data, fields):
    metrics = {}
    for field in fields:
        value = data.get(field)
        if type(value) in (int, bool):
            metrics[f"{prefix}/{field}"] = int(value)
        elif type(value) is float and isfinite(value):
            metrics[f"{prefix}/{field}"] = value
    return metrics


def phase_metrics(event):
    phase = event["phase"]
    prefix = f"{PHASE_PREFIX}/{phase}"
    values = {PHASE_STEP: event["rollout_id"]}
    values.update(_numbers(prefix, event, ("seconds", "unix_seconds", *PHASE_FIELDS.get(phase, ()))))
    if phase == "publish" and event.get("load_mode") in ("initial", "in_place"):
        values[f"{prefix}/in_place"] = int(event["load_mode"] == "in_place")
    if phase == "joint_admission":
        holds = event.get("hold_seconds", {})
        values.update(_numbers(f"{prefix}/hold_seconds", holds, holds))
    if phase in ("mac_pool_drain", "spark_drain", "cohort_drain"):
        dispatch = event.get("result", {}).get("first_dispatch_seconds", {})
        values.update(_numbers(f"{prefix}/first_dispatch_seconds", dispatch, dispatch))
        spark = event.get("result", event).get("spark_dispatch", {})
        values.update(_numbers(f"{prefix}/spark_dispatch", spark, (
            "attempted", "read_errors", "fenced_before_dispatch", "unconfirmed",
        )))
        router = event.get("result", event).get("router", {})
        values.update(_numbers(f"{prefix}/router", router, (
            "actor", "auxiliary", "selected", "stale", "capacity_waits", "constrained", "errors",
            "pending", "members", "admission_seconds", "mac_addresses",
            "mac_address_0", "mac_address_1", "mac_address_2", "mac_address_3",
        )))
    if phase in ("mac_pool_drain", "cohort_drain"):
        cleanup = event.get("result", event).get("lease_cleanup", {})
        values.update(_numbers(f"{prefix}/lease_cleanup", cleanup, (
            "retries", "recovered", "unresolved", "pending", "peak_pending", "loop_lag_max_seconds",
            "inline_confirmed", "inline_fallbacks", "reconciled",
        )))
    if phase in ("cohort_publish", "spark_process_release", "spark_cache_release"):
        if studio := event.get("studio"):
            values.update(_numbers(f"{prefix}/studio", studio, ("slots", "routing_slots")))
        for name, receipt in event.get("workers", {}).items():
            if re.fullmatch(r"[A-Za-z0-9_.-]+", name):
                values.update(_numbers(f"{prefix}/worker/{name}", receipt, (
                    "slots", "routing_slots", "child_pid", "max_context_tokens", "max_input_tokens", "released_bytes",
                    "stage_seconds", "load_seconds", "rebuild_seconds", "activate_seconds", "transferred_bytes",
                    "scheduler_pid", "kv_bytes",
                )))
        for name, probe in event.get("data_plane_probes", {}).items():
            if re.fullmatch(r"[A-Za-z0-9_.-]+", name):
                values.update(_numbers(f"{prefix}/worker/{name}/probe", probe, ("token", "logprob")))
    engine_fields = ENGINE_FIELDS
    if phase == "spark_kv_release":
        engine_fields = (*engine_fields, "released_bytes", "mem_available_before_bytes")
    for ordinal, state in enumerate(event.get("engines", ())):
        name = state.get("hostname")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            name = str(ordinal)
        values.update(_numbers(f"{prefix}/engine/{name}", state, engine_fields))
    for ordinal, rank in enumerate(event.get("ranks", ())):
        if rank is not None:
            values.update(_numbers(f"{prefix}/rank/{ordinal}", rank, RANK_FIELDS))
    return values


class GenerationWandB:
    def __init__(self, run):
        self._run = run
        self._axes_defined = False
        self._warned = set()
        self._pending = Queue(maxsize=64)
        self._closing = Event()
        self._abandon = Event()
        self._thread = Thread(target=self._publish, name="generation-wandb", daemon=True)
        try:
            self._thread.start()
        except RuntimeError as error:
            logger.warning("Could not start the W&B generation metrics reporter (%s)", type(error).__name__)

    def _warn(self, kind, error):
        if kind not in self._warned:
            logger.warning("Could not log %s to W&B (%s)", kind, type(error).__name__)
            self._warned.add(kind)

    def _submit(self, kind, callback, *args):
        if self._closing.is_set() or self._thread.ident is None:
            return
        try:
            self._pending.put_nowait((kind, callback, args))
        except Full as error:
            self._warn("generation metrics while the queue is full", error)

    def _publish(self):
        while not self._abandon.is_set():
            if self._closing.is_set() and self._pending.empty():
                return
            try:
                kind, callback, args = self._pending.get(timeout=0.1)
            except Empty:
                continue
            if self._abandon.is_set():
                return
            try:
                callback(*args)
            except Exception as error:
                self._warn(kind, error)

    def close(self):
        self._closing.set()
        if self._thread.ident is not None:
            self._thread.join(timeout=5)
            if self._thread.is_alive():
                self._abandon.set()
                logger.warning("The W&B generation metrics reporter did not finish draining")

    def phase(self, event):
        self._submit("generation phases", self._publish_phase, event)

    def _publish_phase(self, event):
        if not self._axes_defined:
            self._run.define_metric(PHASE_STEP)
            if self._abandon.is_set():
                return
            self._run.define_metric(f"{PHASE_PREFIX}/*", step_metric=PHASE_STEP)
            if self._abandon.is_set():
                return
            define_hybrid_axis(self._run)
            self._axes_defined = True
        row = phase_metrics(event)
        if not self._abandon.is_set():
            self._run.log(row)

    def rollouts(self, step, episodes):
        if episodes:
            self._submit("hybrid rollout tables", self._publish_rollouts, step, episodes)

    def _publish_rollouts(self, step, episodes):
        from wandb import Table

        rows = [[step, *(episode.get(key) for key in ROLLOUT_COLUMNS[1:])] for episode in episodes]
        table = Table(columns=list(ROLLOUT_COLUMNS), data=rows)
        if not self._abandon.is_set():
            self._run.log({"rollout/step": step, ROLLOUT_TABLE: table})
