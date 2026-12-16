"""Spill a Megatron optimizer's CUDA tensors to rank-local scratch between phases.

The native Megatron checkpoint remains the recovery source. A failed spill or
reload poisons this instance because some tensor storages may have changed.
"""

from contextlib import suppress
import hashlib
import os
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from time import monotonic


def _tensors(optimizer):
    import torch

    # Megatron's distributed optimizer keeps FP32 masters separate from the
    # BF16 model. Adam owns the two moments for each master in its state map.
    for index, part in enumerate(getattr(optimizer, "chained_optimizers", None) or [optimizer]):
        inner = part.optimizer
        for parameter, state in enumerate(inner.state.values()):
            keys = ("exp_avg", "exp_avg_sq")
            if not any(key in state for key in keys):
                continue
            for key in keys:
                tensor = state.get(key)
                if not isinstance(tensor, torch.Tensor):
                    raise RuntimeError(f"Optimizer {index} parameter {parameter} is missing {key}")
                if tensor.numel():
                    yield f"{index}:{parameter}:{key}", tensor
        for group, masters in enumerate(part.shard_fp32_from_float16_groups):
            for parameter, tensor in enumerate(masters):
                if tensor.numel():
                    yield f"{index}:{group}:{parameter}:master", tensor


class OptimizerSwap:
    def __init__(self, directory: Path, *, stage_bytes: int = 64 * 1024**2):
        if stage_bytes <= 0:
            raise ValueError("The optimizer staging buffer must be positive")
        self.directory = Path(directory)
        self.stage_bytes = stage_bytes
        self._state = "resident"
        self._layout = []
        self._file: Path | None = None
        self._digest = ""
        self._device = None

    @property
    def evicted(self) -> bool:
        return self._state == "evicted"

    @property
    def resident(self) -> bool:
        return self._state == "resident"

    def abort(self):
        """After a failed update, only a fresh process and native checkpoint are safe."""
        self._state = "failed"
        self._discard_failed_spill()

    def _discard_failed_spill(self):
        # A partially restored optimizer must never become resident again.
        # The native model checkpoint is the only recovery source.
        if self._state == "failed" and self._file is not None:
            with suppress(OSError):
                self._file.unlink(missing_ok=True)

    def evict(self, optimizer) -> dict:
        try:
            return self._evict(optimizer)
        finally:
            self._discard_failed_spill()

    def _evict(self, optimizer) -> dict:
        import torch

        if not self.resident:
            raise RuntimeError(f"Optimizer spill requires resident tensors, got {self._state}")
        started = monotonic()
        layout = []
        storage_pointers = set()
        device = None
        for name, tensor in _tensors(optimizer):
            storage = tensor.untyped_storage()
            size = tensor.nbytes
            pointer = storage.data_ptr()
            device = tensor.device if device is None else device
            if not (tensor.device == device and tensor.is_contiguous() and tensor.storage_offset() == 0
                    and size == storage.nbytes() and storage.resizable() and pointer not in storage_pointers):
                raise RuntimeError(f"Cannot spill shared or non-owning optimizer storage for {name}")
            storage_pointers.add(pointer)
            layout.append((tensor, size))
        if not layout or device.type not in {"cuda", "cpu"}:
            raise RuntimeError("The optimizer has no supported master or moment tensors to spill")

        total = sum(size for _, size in layout)
        self.directory.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(self.directory).free < total:
            raise RuntimeError(f"Optimizer spill needs {total} free bytes at {self.directory}")

        buffer = torch.empty(
            min(self.stage_bytes, total), dtype=torch.uint8, device="cpu", pin_memory=device.type == "cuda",
        )
        view = memoryview(buffer.numpy())
        digest = hashlib.sha256()
        self._state = "failed"
        with NamedTemporaryFile(
            dir=self.directory, prefix="optimizer-", suffix=".bin", buffering=0, delete=False,
        ) as stream:
            self._file = Path(stream.name)
            for tensor, size in layout:
                raw = tensor.detach().view(-1).view(torch.uint8)
                for offset in range(0, size, len(view)):
                    count = min(len(view), size - offset)
                    buffer[:count].copy_(raw[offset : offset + count])
                    chunk = view[:count]
                    if stream.write(chunk) != count:
                        raise OSError("Short write to optimizer spill")
                    digest.update(chunk)
                tensor.untyped_storage().resize_(0)
            os.fsync(stream.fileno())
            if hasattr(os, "posix_fadvise"):
                with suppress(OSError):
                    os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize(device)
        self._layout = layout
        self._device = device
        self._digest = digest.hexdigest()
        self._state = "evicted"
        return {"bytes": total, "tensors": len(layout), "seconds": monotonic() - started}

    def reload(self) -> dict:
        try:
            return self._reload()
        finally:
            self._discard_failed_spill()

    def _reload(self) -> dict:
        import torch

        if not self.evicted:
            raise RuntimeError(f"Optimizer reload requires a completed spill, got {self._state}")
        started = monotonic()
        total = sum(size for _, size in self._layout)
        tensors = len(self._layout)
        device = self._device
        self._state = "failed"
        buffer = torch.empty(
            min(self.stage_bytes, total), dtype=torch.uint8, device="cpu", pin_memory=device.type == "cuda",
        )
        view = memoryview(buffer.numpy())
        digest = hashlib.sha256()
        with self._file.open("rb", buffering=0) as stream:
            if os.fstat(stream.fileno()).st_size != total:
                raise OSError("Optimizer spill length differs from the saved layout")
            for tensor, size in self._layout:
                storage = tensor.untyped_storage()
                if storage.nbytes() != 0:
                    raise RuntimeError("An evicted optimizer storage changed before reload")
                storage.resize_(size)
                raw = tensor.detach().view(-1).view(torch.uint8)
                for offset in range(0, size, len(view)):
                    count = min(len(view), size - offset)
                    chunk = view[:count]
                    if stream.readinto(chunk) != count:
                        raise OSError("Short read from optimizer spill")
                    digest.update(chunk)
                    raw[offset : offset + count].copy_(buffer[:count])
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if digest.hexdigest() != self._digest:
            raise OSError("Optimizer spill SHA-256 changed before reload")
        self._file.unlink()
        self._file = None
        self._layout = []
        self._state = "resident"
        return {"bytes": total, "tensors": tensors, "seconds": monotonic() - started, "verified": True}
