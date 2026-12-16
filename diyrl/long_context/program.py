"""Identify a consumed prefix of a JSONL program across native checkpoint resumes."""

import hashlib
import json
from pathlib import Path


def program(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for line in stream:
            if line.strip():
                digest.update(line.rstrip(b"\r\n") + b"\n")
                yield digest.hexdigest(), line


def cursor(root, iteration):
    return Path(root) / "diyrl-cursors" / f"rollout-{iteration}.json"


def verify(path, iteration, resume):
    expected = None
    if iteration:
        record = json.loads(cursor(resume, iteration).read_text())
        if record["iteration"] != iteration:
            raise ValueError("Update cursor belongs to a different checkpoint")
        expected = record["updates_sha256"]
    total = 0
    for total, (digest, line) in enumerate(program(path), 1):
        if total == iteration and digest != expected:
            raise ValueError("The consumed JSONL update prefix does not match this checkpoint")
        if total > iteration:
            item = json.loads(line)
            if not isinstance(item["rows"], list) or item["objective"] not in ("sft", "rl"):
                raise ValueError(f"Invalid update at row {total}")
    if total <= iteration:
        raise ValueError("Supply the complete update file with at least one unconsumed update")
    return total, (total, digest)


def save_cursor(root, iteration, digest):
    path = cursor(root, iteration)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(dict(iteration=iteration, updates_sha256=digest)) + "\n")
    temporary.replace(path)
