"""Bound Megatron optimizer checkpoint staging on unified-memory CUDA trainers."""

import hashlib
import inspect
import logging
import os
from functools import partial, wraps
from pathlib import Path
from time import monotonic

logger = logging.getLogger(__name__)

_MEGATRON_REVISION = "1dcf0dafa884ad52ffb243625717a3471643e087"
_WRITER_BLOBS = {
    "b23c4e9893d32d7a4d27968a23fc7ca59a5bc94c",  # Pristine pinned Megatron.
    "be2a50409fd85f2d06c5132dee38646919c7a84b",  # Historical GB10 patch.
}
_ASYNC_UTILS_BLOB = "85941fd1ed60eab8589b7ee99c0589febbf45483"


def _uses_unified_memory(properties) -> bool:
    # Some PyTorch builds omit is_integrated on GB10. The device name is a
    # positive identification, unlike comparing VRAM size with host RAM.
    return bool(getattr(properties, "is_integrated", False) or "gb10" in properties.name.casefold().split())


def _source_blob(module) -> str:
    source = Path(module.__file__).read_bytes()
    return hashlib.sha1(f"blob {len(source)}\0".encode() + source).hexdigest()


def _write_buckets(write_item, write_options, transforms, use_msc, rank, buckets, results_queue):
    started = monotonic()
    results = {}
    copied = 0
    largest_copy = 0
    try:
        if use_msc:
            import multistorageclient as msc

            open_file = msc.open
        else:
            open_file = open
        for index, (path, storage_key, (objects, tensors)) in enumerate(buckets):
            written = []
            with open_file(path, "wb") as stream:
                for item, data in objects:
                    written.append(write_item(*transforms, stream, data, item, storage_key, **write_options))
                for item, tensor in tensors:
                    if tensor.device.type == "cpu":
                        cpu_tensor = tensor
                    else:
                        cpu_tensor = tensor.detach().to("cpu")
                        copied += 1
                        largest_copy = max(largest_copy, cpu_tensor.numel() * cpu_tensor.element_size())
                    written.append(write_item(*transforms, stream, cpu_tensor, item, storage_key, **write_options))
                    del cpu_tensor
                stream.flush()
                if use_msc:
                    stream.fsync()
                else:
                    os.fsync(stream.fileno())
            results[index] = written
    except Exception as exc:
        logger.exception("streaming checkpoint write failed on trainer rank %s", rank)
        # Megatron's finalizer communicates write failures across all ranks.
        results_queue.put(RuntimeError(f"streaming checkpoint write failed on rank {rank}: {exc}"))
        return

    results_queue.put(results)
    logger.info(
        "[CKPT-UNIFIED-STREAM] rank=%s buckets=%s staged_tensors=%s largest_staged_bytes=%s seconds=%.2f",
        rank, len(buckets), copied, largest_copy, monotonic() - started,
    )


def _install_writer() -> None:
    from megatron.core.dist_checkpointing.strategies import async_utils, filesystem_async

    request_type = async_utils.AsyncRequest
    original = request_type.execute_sync
    if getattr(original, "_dressage_streaming_save", False):
        return

    if _source_blob(filesystem_async) not in _WRITER_BLOBS or _source_blob(async_utils) != _ASYNC_UTILS_BLOB:
        raise RuntimeError(f"Dressage streaming checkpoints require the pinned Megatron writer at {_MEGATRON_REVISION}")

    stock_write = filesystem_async.FileSystemWriterAsync.write_preloaded_data_multiproc
    write_item = filesystem_async._write_item
    write_options = {}
    if "serialization_format" in inspect.signature(write_item).parameters:
        from torch.distributed.checkpoint.filesystem import SerializationFormat

        write_options["serialization_format"] = SerializationFormat.TORCH_SAVE

    @wraps(original)
    def execute_sync(request):
        save = request.async_fn
        if isinstance(save, partial) and save.func is stock_write:
            stream = partial(_write_buckets, write_item, write_options, *save.args, **(save.keywords or {}))
            request = request._replace(async_fn=stream, preload_fn=None)
        return original(request)

    execute_sync._dressage_streaming_save = True
    request_type.execute_sync = execute_sync


def configure(args) -> None:
    """Run inside Slime's Megatron init hook, after training ranks select devices."""
    if args.ckpt_format != "torch_dist":
        return

    import torch
    import torch.distributed as dist

    unified = False
    setup_error = None
    try:
        unified = torch.cuda.is_available() and torch.version.hip is None and _uses_unified_memory(
            torch.cuda.get_device_properties(torch.cuda.current_device())
        )
        if unified:
            _install_writer()
            from . import optimizer_restore

            optimizer_restore.configure(args)
    except Exception as exc:
        setup_error = exc

    status = (unified, str(setup_error) if setup_error is not None else None)
    statuses = [status]
    if dist.is_initialized() and dist.get_world_size() > 1:
        from slime.utils.distributed_utils import get_gloo_group

        statuses = [None] * dist.get_world_size()
        dist.all_gather_object(statuses, status, group=get_gloo_group())
    failures = [f"rank {rank}: {error}" for rank, (_, error) in enumerate(statuses) if error is not None]
    if failures:
        raise RuntimeError(f"checkpoint writer setup failed ({'; '.join(failures)})") from setup_error
    if not any(needs_streaming for needs_streaming, _ in statuses):
        return

    args.async_save = False
    args.use_persistent_ckpt_worker = False
    logger.info("[CKPT-UNIFIED] trainer rank=%s synchronous_save=True streaming_writer=%s", args.rank, unified)
