"""Collect Mac host samples in the learner driver's existing W&B run."""

import logging
from math import isfinite
from pathlib import Path
from threading import Event, Thread
from time import monotonic

from diyrl.mac_metrics import VM_COUNTERS

from .publish import worker_client


logger = logging.getLogger(__name__)
PREFIX = "mac/system"
SAMPLE_TIME = f"{PREFIX}/unix_seconds"
SAMPLE_INTERVAL = 5
READ_TIMEOUT = 8
HOST_FIELDS = (
    *VM_COUNTERS, "gpu_utilization_percent", "ram_total_bytes", "ram_occupied_bytes", "ram_occupied_percent",
    "swap_used_mib",
)
WORKER_COUNTS = ("slots", "in_flight", "active_trajectories")
PRESSURE_LEVELS = {"normal": 1, "warning": 2, "critical": 4}


def _number(value) -> bool:
    return (type(value) is int and value >= 0) or (type(value) is float and isfinite(value) and value >= 0)


def _wandb_row(sample) -> dict:
    if not isinstance(sample, dict):
        raise ValueError("Expected a Mac system sample")
    timestamp = sample.get("unix_seconds")
    if not _number(timestamp) or timestamp <= 0:
        raise ValueError("Mac system sample is missing its timestamp")
    values = {key: sample[key] for key in HOST_FIELDS if _number(sample.get(key))}
    pressure = sample.get("memory_pressure")
    if isinstance(pressure, str) and pressure in PRESSURE_LEVELS:
        values["memory_pressure_level"] = PRESSURE_LEVELS[pressure]
    if isinstance(worker := sample.get("worker"), dict):
        values.update({key: worker[key] for key in WORKER_COUNTS if type(worker.get(key)) is int and worker[key] >= 0})
    if not values:
        return {}
    return {SAMPLE_TIME: timestamp, **{f"{PREFIX}/{key}": value for key, value in values.items()}}


class MacMetricsReporter:
    def __init__(self, run, origin: str, token_file: Path):
        self.run = run
        self.origin = origin
        self.token_file = token_file
        self.stop = Event()
        self.thread = Thread(target=self._run, name="mac-system-metrics", daemon=True)

    def start(self) -> None:
        try:
            self.thread.start()
        except RuntimeError as error:
            logger.warning("Could not start the Mac system metrics reporter (%s)", type(error).__name__)

    def close(self) -> None:
        self.stop.set()
        if self.thread.ident is not None:
            self.thread.join(timeout=READ_TIMEOUT + 1)
            if self.thread.is_alive():
                logger.warning("Mac system metrics reporter is still closing")

    def _run(self) -> None:
        try:
            with worker_client(self.origin, self.token_file) as client:
                self._poll(client)
        except Exception as error:
            logger.warning("Mac system metrics reporter stopped (%s)", type(error).__name__)

    def _poll(self, client) -> None:
        failed = False
        last_sample = None
        while not self.stop.is_set():
            started = monotonic()
            try:
                response = client.get("/system/metrics", timeout=READ_TIMEOUT)
                if response.status_code == 404:
                    logger.info("The Mac generation worker does not expose system metrics")
                    return
                row = _wandb_row(response.raise_for_status().json())
                if row and row[SAMPLE_TIME] != last_sample and not self.stop.is_set():
                    if last_sample is None:
                        self.run.define_metric(SAMPLE_TIME)
                        self.run.define_metric(f"{PREFIX}/*", step_metric=SAMPLE_TIME)
                    if not self.stop.is_set():
                        self.run.log(row)
                        last_sample = row[SAMPLE_TIME]
                failed = False
            except Exception as error:
                if not failed:
                    logger.warning("Mac system metrics sample failed (%s)", type(error).__name__)
                failed = True
            self.stop.wait(max(0, SAMPLE_INTERVAL - (monotonic() - started)))
