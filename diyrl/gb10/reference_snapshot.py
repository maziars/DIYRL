"""Pageable, rank-local snapshot of the first frozen KL-reference load."""

from contextlib import suppress
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryFile

import torch


def _blocks(tensor, limit):
    """Yield logical row-major views without copying large strided parameters."""
    tensor = tensor.detach()
    if not tensor.numel():
        return
    if tensor.nbytes <= limit:
        yield tensor
    elif tensor.is_contiguous():
        yield from tensor.view(-1).split(max(1, limit // tensor.element_size()))
    else:
        for index in range(tensor.shape[0]):
            yield from _blocks(tensor[index], limit)


def _raw_bytes(part):
    return memoryview(part.cpu().contiguous().reshape(-1).view(torch.uint8).numpy())


def _drop_file_cache(stream, start, *, written=False):
    if hasattr(os, "posix_fadvise"):
        if written:
            os.fdatasync(stream.fileno())
        with suppress(OSError):
            os.posix_fadvise(stream.fileno(), start, stream.tell() - start, os.POSIX_FADV_DONTNEED)


_CACHE_WINDOW = 256 * 1024**2


class FrozenReference:
    """Own one private scratch file. The OS releases it when the actor exits."""

    def __init__(self, tensors, directory: Path | None, *, block_bytes=64 * 1024**2):
        if not tensors or block_bytes < max(t.element_size() for t in tensors.values()):
            raise ValueError("A frozen reference needs tensors and room for at least one element")
        self._limit = block_bytes
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)
        self._file = TemporaryFile(dir=directory, buffering=0)
        self.tensors = {}
        try:
            dropped = 0
            for name, tensor in tensors.items():
                digest = hashlib.sha256()
                for part in _blocks(tensor, self._limit):
                    raw = _raw_bytes(part)
                    if self._file.write(raw) != raw.nbytes:
                        raise OSError(f"Short write to frozen reference at {name}")
                    digest.update(raw)
                    if self._file.tell() - dropped >= _CACHE_WINDOW:
                        _drop_file_cache(self._file, dropped, written=True)
                        dropped = self._file.tell()
                self.tensors[name] = {
                    "dtype": str(tensor.dtype), "shape": list(tensor.shape), "sha256": digest.hexdigest(),
                }
            self.size = self._file.tell()
            os.fsync(self._file.fileno())
            _drop_file_cache(self._file, dropped)
        except BaseException:
            self.close()
            raise

    def _check_layout(self, tensors):
        if self.tensors.keys() != tensors.keys():
            delta = sorted(self.tensors.keys() ^ tensors.keys())
            raise RuntimeError(f"Frozen reference parameter names changed: {delta}")
        for name, tensor in tensors.items():
            spec = self.tensors[name]
            if list(tensor.shape) != spec["shape"] or str(tensor.dtype) != spec["dtype"]:
                raise RuntimeError(f"Frozen reference shape or dtype changed at {name}")

    def verify_live(self, tensors):
        self._check_layout(tensors)
        for name, tensor in tensors.items():
            digest = hashlib.sha256()
            for part in _blocks(tensor, self._limit):
                digest.update(_raw_bytes(part))
            if digest.hexdigest() != self.tensors[name]["sha256"]:
                raise RuntimeError(f"Live frozen reference SHA-256 mismatch at {name}")

    @torch.no_grad()
    def restore(self, tensors):
        self._check_layout(tensors)
        if os.fstat(self._file.fileno()).st_size != self.size:
            raise OSError("Frozen reference scratch file changed size")

        self._file.seek(0)
        dropped = 0
        staging = bytearray(min(self.size, self._limit))
        for name, spec in self.tensors.items():
            digest = hashlib.sha256()
            for part in _blocks(tensors[name], self._limit):
                raw = memoryview(staging)[:part.nbytes]
                if self._file.readinto(raw) != raw.nbytes:
                    raise OSError(f"Short read from frozen reference at {name}")
                digest.update(raw)
                source = torch.frombuffer(raw, dtype=part.dtype).view(part.shape)
                # The synchronous copy finishes before staging is reused.
                part.copy_(source)
                if self._file.tell() - dropped >= _CACHE_WINDOW:
                    _drop_file_cache(self._file, dropped)
                    dropped = self._file.tell()
            if digest.hexdigest() != spec["sha256"]:
                raise OSError(f"Frozen reference SHA-256 mismatch at {name}")
        _drop_file_cache(self._file, dropped)
        self.verify_live(tensors)

    def close(self):
        self._file.close()
