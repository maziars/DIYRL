"""Resolve rollout scheduling and Spark transport for new and archived launch manifests."""

import os


SPARK_PHASE_TIMEOUT = 1200


def synchronous_rollouts() -> bool:
    schedule = os.environ.get("DIYRL_ROLLOUT_SCHEDULE")
    if schedule is None:
        # Older run manifests specified only their disk transport and its schedule.
        return os.environ.get("DIYRL_GENERATION_MODE") == "joint-sync"
    if schedule not in {"sync", "async"}:
        raise ValueError(f"Expected DIYRL_ROLLOUT_SCHEDULE to be sync or async, got {schedule!r}")
    return schedule == "sync"


def uses_spark_disk_workers() -> bool:
    adapter = os.environ.get("DIYRL_SPARK_ADAPTER")
    if adapter is None:
        return bool(os.environ.get("DIYRL_SPARK_DISK_WORKERS"))
    if adapter not in {"disk-sidecar", "slime-ipc", "none"}:
        raise ValueError(f"Unknown DIYRL_SPARK_ADAPTER {adapter!r}")
    return adapter == "disk-sidecar"
