"""Sample Mac GPU and unified memory metrics alongside generation worker status."""

import argparse
from contextlib import closing
from http.client import HTTPConnection, HTTPException, HTTPSConnection
import json
import math
from pathlib import Path
import plistlib
import re
import socket
import subprocess
import sys
from time import monotonic, sleep, time
from urllib.parse import urlsplit
from xml.parsers.expat import ExpatError


VM_COUNTERS = {
    "ram_free_bytes": "Pages free",
    "ram_wired_bytes": "Pages wired down",
    "ram_file_backed_bytes": "File-backed pages",
    "ram_compressed_bytes": "Pages occupied by compressor",
    "swapins_bytes_total": "Swapins",
    "swapouts_bytes_total": "Swapouts",
}
WORKER_FIELDS = {
    "version": (str, type(None)),
    "slots": (int,),
    "active_trajectories": (int,),
    "in_flight": (int,),
    "child_pid": (int, type(None)),
    "scheduler_pid": (int, type(None)),
    "reload_failed": (bool, type(None)),
}


def _gpu_busy(data: bytes) -> float | None:
    devices = plistlib.loads(data) if data else []
    if not isinstance(devices, list):
        return None
    for device in devices:
        if not isinstance(device, dict):
            continue
        stats = device.get("PerformanceStatistics")
        if isinstance(stats, dict):
            value = stats.get("Device Utilization %")
            if type(value) in (int, float) and 0 <= value <= 100:
                return float(value)
    return None


def _memory_metrics(vm_stat: str, sysctl: str) -> dict:
    page_size = re.search(r"page size of (\d+) bytes", vm_stat)
    pages = dict(re.findall(r"^([^:\n]+):[ \t]+(\d+)\.$", vm_stat, re.MULTILINE))
    metrics = {
        metric: int(pages[label]) * int(page_size[1]) if page_size and label in pages else None
        for metric, label in VM_COUNTERS.items()
    }
    properties = dict(line.split(": ", 1) for line in sysctl.splitlines() if ": " in line)
    size = properties.get("hw.memsize", "")
    total = int(size) if size.isdecimal() else None
    free = metrics["ram_free_bytes"]
    occupied = total - free if total and free is not None and free <= total else None
    swap = re.search(r"\bused\s*=\s*(\d+(?:\.\d+)?)M\b", properties.get("vm.swapusage", ""))
    return {
        **metrics,
        "ram_total_bytes": total,
        "ram_occupied_bytes": occupied,
        "ram_occupied_percent": 100 * occupied / total if occupied is not None else None,
        "swap_used_mib": float(swap[1]) if swap else None,
        "memory_pressure": {"1": "normal", "2": "warning", "4": "critical"}.get(
            properties.get("kern.memorystatus_vm_pressure_level"),
        ),
    }


def _read(*command: str, allow_partial: bool = False) -> bytes:
    result = subprocess.run(command, capture_output=True, timeout=2)
    if not (allow_partial and result.stdout):
        result.check_returncode()
    return result.stdout


def _host_metrics() -> dict:
    errors = {}

    def read(source, *command, allow_partial=False):
        try:
            return _read(*command, allow_partial=allow_partial)
        except (OSError, subprocess.SubprocessError) as exc:
            errors[source] = str(exc)
            return b""

    gpu_data = read("ioreg", "/usr/sbin/ioreg", "-a", "-r", "-d", "1", "-c", "IOAccelerator")
    try:
        gpu_busy = _gpu_busy(gpu_data)
    except (ValueError, plistlib.InvalidFileException, ExpatError) as exc:
        errors["ioreg"] = type(exc).__name__
        gpu_busy = None
    vm_stat = read("vm_stat", "/usr/bin/vm_stat").decode(errors="replace")
    sysctl = read(
        "sysctl", "/usr/sbin/sysctl", "hw.memsize", "vm.swapusage", "kern.memorystatus_vm_pressure_level",
        allow_partial=True,
    ).decode(errors="replace")
    metrics = {"gpu_utilization_percent": gpu_busy, **_memory_metrics(vm_stat, sysctl)}
    if errors:
        metrics["host_probe_errors"] = errors
    return metrics


def sample_host() -> dict:
    return {"unix_seconds": time(), "host": socket.gethostname(), **_host_metrics()}


def _worker_metrics(origin, token: str) -> dict:
    transport = HTTPSConnection if origin.scheme == "https" else HTTPConnection
    try:
        with closing(transport(origin.hostname, port=origin.port, timeout=2)) as connection:
            connection.request("GET", "/status", headers={"Authorization": f"Bearer {token}"})
            with connection.getresponse() as response:
                if response.status != 200:
                    return {"worker": None, "worker_status_error": f"HTTP {response.status}"}
                status = json.load(response)
    except (OSError, HTTPException, ValueError) as exc:
        return {"worker": None, "worker_status_error": type(exc).__name__}
    if not isinstance(status, dict) or any(
        type(status.get(field)) not in forms for field, forms in WORKER_FIELDS.items()
    ):
        return {"worker": None, "worker_status_error": "Invalid generation status"}
    return {"worker": {field: status.get(field) for field in WORKER_FIELDS}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Append samples to this JSONL file")
    parser.add_argument("--interval", type=float, default=5, help="Seconds between samples")
    parser.add_argument("--samples", type=int, help="Exit after this many samples")
    parser.add_argument("--worker", help="Optional HTTP origin of the Mac generation worker")
    parser.add_argument("--token-file", type=Path)
    args = parser.parse_args()
    if sys.platform != "darwin":
        parser.error("Mac GPU and unified memory sampling requires macOS")
    if not (0 < args.interval < math.inf) or (args.samples is not None and args.samples < 1):
        parser.error("Provide a positive finite interval and sample count")
    if bool(args.worker) != bool(args.token_file):
        parser.error("--worker and --token-file must be specified together")

    origin = None
    token = ""
    if args.worker:
        try:
            origin = urlsplit(args.worker)
            if (origin.scheme not in {"http", "https"} or not origin.hostname or origin.username is not None
                    or origin.path not in {"", "/"} or origin.query or origin.fragment or origin.port == 0):
                raise ValueError
        except ValueError:
            parser.error("--worker must be an HTTP or HTTPS origin")
        try:
            token = args.token_file.expanduser().read_text().strip()
        except (OSError, UnicodeError):
            parser.error("Could not read the worker token file")
        if not token or any(not 33 <= ord(character) <= 126 for character in token):
            parser.error("The worker token file must contain one nonempty ASCII token")

    path = args.output.expanduser()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", buffering=1, encoding="utf-8") as stream:
        samples = 0
        while args.samples is None or samples < args.samples:
            started = monotonic()
            row = sample_host()
            if origin is not None:
                row.update(_worker_metrics(origin, token))
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            samples += 1
            if samples != args.samples:
                sleep(max(0, args.interval - (monotonic() - started)))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
