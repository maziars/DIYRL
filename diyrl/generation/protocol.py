"""Checkpoint identities and native SGLang response validation."""

import hashlib
import json
import math
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, Field, model_validator


Version = Annotated[str, Field(pattern=r"^[a-f0-9]{32}-[0-9]{6,}$")]
WORKER_ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}"
WorkerID = Annotated[str, Field(pattern=f"^{WORKER_ID_PATTERN}$")]
Filename = Annotated[str, Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,254}$")]


class CheckpointFile(BaseModel):
    size: int = Field(ge=0)
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


class Manifest(BaseModel):
    version: Version
    context_length: int = Field(gt=0)
    files: dict[Filename, CheckpointFile]

    @model_validator(mode="after")
    def require_checkpoint(self):
        if not {"config.json", "tokenizer.json"} <= self.files.keys() or not any(
            name.endswith(".safetensors") for name in self.files
        ):
            raise ValueError("A checkpoint requires model configuration, tokenizer, and safetensors files")
        return self


def turn_key(request_id: str) -> str:
    """Correlate a single generation across hops without logging its session ID or prompt."""
    return hashlib.sha256(request_id.encode()).hexdigest()


def file_identity(path: Path) -> CheckpointFile:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return CheckpointFile(size=path.stat().st_size, sha256=digest)


def checkpoint_manifest(path: Path, version: str, context_length: int) -> Manifest:
    return Manifest(
        version=version, context_length=context_length,
        files={p.name: file_identity(p) for p in sorted(path.iterdir()) if p.is_file() and not p.name.startswith(".")},
    )


def manifest_digest(manifest: Manifest) -> str:
    return hashlib.sha256(json.dumps(manifest.model_dump(), sort_keys=True).encode()).hexdigest()


def validate_generation(data: dict, prompt_length: int, expected_version: str | None = None) -> str:
    meta = data["meta_info"]
    ids = data["output_ids"]
    entries = meta["output_token_logprobs"]
    version = str(meta["weight_version"])
    if version.strip().lower() in {"", "-1", "none", "unknown"} or (
        expected_version is not None and version != expected_version
    ):
        raise ValueError(f"Unexpected SGLang policy version {version!r}")
    if meta["prompt_tokens"] != prompt_length:
        raise ValueError("SGLang reported a different prompt length")
    if not (
        isinstance(ids, list) and ids and isinstance(entries, list) and len(ids) == len(entries)
        and all(
            type(token) is int
            and isinstance(entry, list) and len(entry) >= 2
            and type(entry[1]) is int and entry[1] == token
            and type(entry[0]) in (int, float) and math.isfinite(entry[0])
            for token, entry in zip(ids, entries)
        )
    ):
        raise ValueError("SGLang must return one finite logprob per sampled token ID in order")
    return version


def validate_native_turn(meta: dict, rid: str | None, *, strict: bool = False) -> None:
    """Reject contradictory identity and finish information, even on legacy workers."""
    if (strict or (rid is not None and "id" in meta)) and meta.get("id") != rid:
        raise ValueError("Native generation returned a different request ID")
    if strict or "finish_reason" in meta:
        finish = meta.get("finish_reason")
        if isinstance(finish, dict):
            finish = finish.get("type")
        elif strict:
            raise ValueError("Native generation omitted the structured finish reason")
        if finish not in ("stop", "length"):
            raise ValueError("Native generation did not finish normally")
