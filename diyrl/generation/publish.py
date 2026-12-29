"""Stage a versioned HF export and verify activation before serving rollouts."""

import argparse
from collections.abc import Callable
from contextlib import suppress
import json
from pathlib import Path
import shutil
from time import monotonic

import httpx

from . import PROFILE_CONTEXT_LENGTH
from .pipeline import checkpoint_due
from .protocol import Manifest, checkpoint_manifest, manifest_digest


def remaining(deadline: float) -> float:
    seconds = deadline - monotonic()
    if seconds <= 0:
        raise TimeoutError("Generation activation exceeded its deadline")
    return seconds


def worker_client(origin: str, token_file: Path) -> httpx.Client:
    token = token_file.read_text().strip()
    if not token:
        raise ValueError("The generation worker token file is empty")
    return httpx.Client(
        base_url=origin.rstrip("/"), headers={"Authorization": f"Bearer {token}"},
        timeout=httpx.Timeout(360, connect=5), trust_env=False,
    )


def _matches(status: dict, version: str, identity: str) -> bool:
    return (
        status.get("version") == version and status.get("manifest_sha256") == identity
        and bool(status.get("child_pid"))
    )


def verified_mac_status(client, receipt, serving_check, *, deadline=None):
    options = {"timeout": min(5., remaining(deadline))} if deadline else {}
    status = client.get("/status", **options).raise_for_status().json()
    identity = ("version", "manifest_sha256", "child_pid", "scheduler_pid")
    if (not status.get("worker_id") or status.get("weight_reload") != "in_place" or status.get("reload_failed")
            or any(not receipt.get(k) or status.get(k) != receipt[k] for k in identity)):
        raise RuntimeError("The Studio did not confirm the published manifest and native process")
    if serving_check is not None:
        serving_check("mlx", status["worker_id"], status)
    return status


def publish(
    client: httpx.Client, path: Path, version: str, context_length: int, *,
    activation_timeout: float | None = None,
    before_activate: Callable[[], None] | None = None,
    manifest: Manifest | None = None, deadline: float | None = None, expected_epoch: str | None = None,
) -> dict:
    started = monotonic()
    if manifest is None:
        manifest = checkpoint_manifest(path, version, context_length)
    elif manifest.version != version or manifest.context_length != context_length:
        raise ValueError("Publication manifest and requested policy differ")
    identity = manifest_digest(manifest)
    hashed = monotonic()
    endpoint = f"/policies/{version}"

    def options(limit=None):
        if deadline is not None:
            left = remaining(deadline)
            limit = min(limit, left) if limit else left
        return {} if limit is None else {"timeout": httpx.Timeout(limit, connect=min(5., limit))}

    sent = 0
    for attempt in range(2):
        try:
            missing = client.put(endpoint, json=manifest.model_dump(), **options()).raise_for_status().json()["missing"]
            for name in missing:
                size = manifest.files[name].size
                with (path / name).open("rb") as stream:
                    client.put(f"{endpoint}/files/{name}", content=stream, headers={
                        "Content-Length": str(size),
                    }, **options()).raise_for_status()
                sent += size
        except httpx.TransportError:
            if attempt:
                raise
        else:
            break
    staged = monotonic()
    if before_activate is not None:
        before_activate()
    activating = monotonic()
    condition = {"headers": {"X-DIYRL-Activation-Epoch": expected_epoch}} if expected_epoch else {}
    for attempt in range(2):
        try:
            activation = client.post(f"{endpoint}/activate", **condition, **options(activation_timeout)).raise_for_status().json()
        except httpx.TransportError:
            activation = {}
            with suppress(httpx.TransportError):
                activation = client.get("/status", **options(5)).raise_for_status().json()
            if not _matches(activation, version, identity) and not attempt:
                continue
        if not _matches(activation, version, identity):
            raise RuntimeError(f"The generation worker did not confirm policy {version}")
        break
    return {
        **activation, "hash_seconds": hashed - started, "stage_seconds": staged - hashed,
        "activate_seconds": monotonic() - activating, "transferred_bytes": sent,
    }


def retire_exports(path, iteration, transient, interval, last_iteration, *, save_due=None):
    """Keep cadence/terminal exports and the two most recent source policies after publication."""
    if path.name != f"rollout-{iteration}":
        raise RuntimeError("Unexpected policy retention path")
    is_checkpoint = (save_due(iteration) if save_due is not None else
                     checkpoint_due(iteration, first=1, stop=last_iteration + 1, interval=interval))
    if iteration != last_iteration and not is_checkpoint:
        transient.append((iteration, path))
    while transient and transient[0][0] < iteration - 1:
        _, expired = transient.pop(0)
        if expired.parent != path.parent or expired.is_symlink():
            raise RuntimeError("Refusing to retire a policy outside this job's export root")
        shutil.rmtree(expired)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--worker", required=True)
    parser.add_argument("--token-file", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--context-length", type=int, default=PROFILE_CONTEXT_LENGTH)
    args = parser.parse_args()
    with worker_client(args.worker, args.token_file) as client:
        status = client.get("/status", timeout=5).raise_for_status().json()
        result = publish(
            client, args.checkpoint, args.version, args.context_length,
            activation_timeout=status.get("trajectory_activation_timeout"),
        )
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
