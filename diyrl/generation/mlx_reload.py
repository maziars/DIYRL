"""Disk weight updates for the native MLX runner in SGLang 0.5.23.

Adapted from the Dressage GB10 baseline's native MLX plugin.
"""

from contextlib import contextmanager
from filecmp import cmp
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path

from . import mlx_snapshots


PLUGIN_NAME = "diyrl_mlx"
POOL_WRITES_ENV = "DIYRL_MLX_FINISH_POOL_WRITES"
MODEL_ASSETS = (
    "config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
    "generation_config.json", "vocab.json", "merges.txt", "special_tokens_map.json", "added_tokens.json",
)
REJECTED = "DIYRL rejected MLX reload: "
BUSY = "the scheduler is still draining"
_MANAGERS = "sglang.srt.managers"
_MLX = "sglang.srt.hardware_backend.mlx"
_DISK_UPDATE = f"{_MANAGERS}.scheduler_components.weight_updater.SchedulerWeightUpdaterManager.update_weights_from_disk"
_POOL_WRITE = f"{_MLX}.model_runner.MlxModelRunner._sync_new_kv_to_pool"
_SYNC_RECLAIM = f"{_MANAGERS}.scheduler.Scheduler.process_batch_result"
_RECLAIM_HOOKS = (
    f"{_MLX}.scheduler_mixin.SchedulerMlxOverlapMixin._finalize_mlx_pending_job",
    f"{_MLX}.tp_worker.MlxTpModelWorker.async_forward_batch_generation_mlx",
    f"{_MANAGERS}.scheduler.Scheduler.on_idle",
)

logger = logging.getLogger(__name__)


def _finish_pool_write(_result, self, cache, cache_start, slot_ids):
    """Materialize both prefill and release scatters while their source rows are still owned."""
    pool = self._attention_kv_pool
    if pool is None or not slot_ids:
        return
    import mlx.core as mx

    # A pending scatter can keep the entire private allocation alive via a
    # slice. Evaluating only the private cache leaves the shared write lazy.
    mx.eval(*pool.all_buffers())
    self._diyrl_pool_writes = getattr(self, "_diyrl_pool_writes", 0) + 1


def _idle(scheduler) -> bool:
    return scheduler.is_fully_idle() and not getattr(scheduler, "result_queue", ())


def _report_plugin(_result, controller, state) -> None:
    from sglang.srt.plugins.hook_registry import HookRegistry

    scheduler = controller.scheduler
    runner = getattr(scheduler.tp_worker, "_mlx_runner", None)
    if runner is not None:
        import mlx.core as mx

        hooks = _RECLAIM_HOOKS if scheduler.enable_overlap_mlx else (_SYNC_RECLAIM,)
        state[PLUGIN_NAME] = {
            "snapshots": mlx_snapshots.stats(
                getattr(scheduler.req_to_token_pool, "auxiliary_state_pool", None), HookRegistry._patched
            ),
            "pool_write_barrier": _POOL_WRITE in HookRegistry._patched and os.getenv(POOL_WRITES_ENV) == "1",
            "pool_writes": getattr(runner, "_diyrl_pool_writes", 0),
            "cache_bytes": mx.get_cache_memory(),
            "live_requests": len(runner._req_caches),
            "max_total_tokens": runner.pool_size, "slots": scheduler.max_running_requests,
            "active_bytes": mx.get_active_memory(), "peak_bytes": mx.get_peak_memory(),
            # SGLang 0.5.23 rejects input length >= max_req_input_len. The scheduler
            # clamps generated tokens to max_req_len - input_len - 1.
            "max_input_tokens": scheduler.max_req_input_len - 1,
            "max_context_tokens": scheduler.max_req_len - 1,
            "prefill_block": getattr(runner, "_canonical_step", 0),
            "decode_width": getattr(runner, "_fixed_decode_width", 0),
            "pid": os.getpid(), "reload": _DISK_UPDATE in HookRegistry._patched,
            "reclaim": all(hook in HookRegistry._patched for hook in hooks),
        }


def _remember_finished(_result, scheduler, pending) -> None:
    worker = scheduler.tp_worker
    finished = {req.rid for req in pending.reqs if req.finished() and worker._mlx_runner.has_request(req.rid)}
    if finished:
        if not hasattr(worker, "_diyrl_finished_rids"):
            worker._diyrl_finished_rids = set()
        worker._diyrl_finished_rids.update(finished)


def _reclaim_finished(worker, *_args, **_kwargs) -> None:
    finished = getattr(worker, "_diyrl_finished_rids", None)
    if finished:
        for rid in finished:
            worker._mlx_runner.remove_request(rid)
            worker._mlx_active_rids.discard(rid)
            worker._req_retraction_count.pop(rid, None)
        finished.clear()


def _finish_synchronous(_result, scheduler, batch, result) -> None:
    # The normal loop has no pending job to finalize. Only after processing
    # the result has SGLang published the request's reusable radix state.
    if not scheduler.enable_overlap_mlx and getattr(scheduler.tp_worker, "_mlx_runner", None) is not None:
        _remember_finished(None, scheduler, batch)
        _reclaim_finished(scheduler.tp_worker)


def _reclaim_at_idle(scheduler) -> None:
    if getattr(scheduler, "enable_overlap_mlx", False) and not scheduler.result_queue:
        _reclaim_finished(scheduler.tp_worker)


@contextmanager
def _visible_attention(model):
    from sglang.srt.hardware_backend.mlx.kv_cache import MLXAttentionWrapper, find_attention_layers

    # The serving wrappers keep their inner attention modules outside the parameter tree.
    layers, attributes = find_attention_layers(model)
    wrappers = []
    try:
        for layer, name in zip(layers, attributes):
            attention = getattr(layer, name) if name is not None else None
            if isinstance(attention, MLXAttentionWrapper):
                wrappers.append((layer, name, attention))
                setattr(layer, name, attention._inner)
        yield
    finally:
        for layer, name, attention in wrappers:
            setattr(layer, name, attention)


def _read_candidate(runner, path: Path):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    current = Path(runner.model_path)
    for name in MODEL_ASSETS:
        old, new = current / name, path / name
        if (old.exists() or new.exists()) and (not old.is_file() or not new.is_file() or not cmp(old, new, shallow=False)):
            raise ValueError(f"Reload requires identical {name}")
    config = json.loads((path / "config.json").read_text())
    if config.get("model_type") not in {"qwen3", "qwen3_5"} or runner._quantization is not None or any(
        cfg.get(field) is not None
        for cfg in (config, config.get("text_config") or {})
        for field in ("quantization", "quantization_config", "model_file")
    ) or (path / "hf_quant_config.json").exists():
        raise ValueError("Reload requires a dense, unquantized Qwen3 or Qwen3.5 checkpoint")
    shards = sorted(path.glob("model*.safetensors"))
    if not shards:
        raise ValueError("Checkpoint has no model safetensors")
    weights = {}
    for shard in shards:
        arrays = mx.load(str(shard))
        if weights.keys() & arrays.keys():
            raise ValueError("Checkpoint contains duplicate weight keys")
        weights.update(arrays)
    sanitize = getattr(runner.model, "sanitize", None)
    if callable(sanitize):
        weights = sanitize(weights)
    expected = {name: (array.shape, array.dtype) for name, array in tree_flatten(runner.model.parameters())}
    if expected != {name: (array.shape, array.dtype) for name, array in weights.items()}:
        raise ValueError("Checkpoint parameter names, shapes, or types differ from the resident model")
    mx.eval(weights)
    return list(weights.items())


def _reload_from_disk(original, manager, request):
    worker = manager.tp_worker
    runner = getattr(worker, "_mlx_runner", None)
    if runner is None:
        return original(manager, request)

    import mlx.core as mx
    from sglang.srt.environ import envs
    from sglang.srt.hardware_backend.mlx.kv_cache import clear_context
    from sglang.srt.managers.io_struct import UpdateWeightFromDiskReqOutput
    from sglang.srt.runtime_context import get_parallel, get_serving

    def rejected(message):
        return UpdateWeightFromDiskReqOutput(success=False, message=REJECTED + message, num_paused_requests=0)

    parallel = get_parallel()
    if (parallel.tp_size, parallel.dp_size, parallel.pp_size) != (1, 1, 1) or manager.draft_worker:
        return rejected("reload requires a single native MLX runner")
    if not request.flush_cache or request.abort_all_requests:
        return rejected("reload requires a cache flush and a graceful drain")
    if not _idle(manager.scheduler):
        return rejected(BUSY)
    if not request.weight_version or request.weight_version == get_serving().weight_version:
        return rejected("reload requires a new policy version")
    path = Path(request.model_path)
    if not path.is_absolute() or not path.is_dir():
        return rejected("reload requires a local absolute checkpoint directory")
    if envs.SGLANG_MLX_FUSE_SWIGLU.get():
        return rejected("reload requires the standard parameter layout")

    with manager._observe_weight_load("disk"):
        with _visible_attention(runner.model):
            try:
                mx.synchronize()
                if not manager.flush_cache(empty_cache=False):
                    return rejected(BUSY)
                runner.clear()
                clear_context()
                _reclaim_finished(worker)
                runner._cache_pool.clear()
                worker._mlx_active_rids.clear()
                worker._req_retraction_count.clear()
                mx.clear_cache()
                weights = _read_candidate(runner, path)
            except Exception as exc:
                logger.exception("Could not stage MLX policy parameters")
                return rejected(str(exc))

            # An exception after mutation must fail the native scheduler.
            runner.model.load_weights(weights, strict=True)
        runner.model_path = str(path)
        manager.record_weight_version_after_update(request.weight_version)
    return UpdateWeightFromDiskReqOutput(success=True, message="MLX weights updated", num_paused_requests=0)


def register() -> None:
    if os.getenv("SGLANG_USE_MLX") != "1":
        return
    if version("sglang") != "0.5.23":
        raise RuntimeError("The DIYRL MLX plugin requires SGLang 0.5.23")

    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    if os.getenv(POOL_WRITES_ENV) == "1":
        HookRegistry.register(_POOL_WRITE, _finish_pool_write, HookType.AFTER)
    mlx_snapshots.register(HookRegistry, HookType)
    HookRegistry.register(_DISK_UPDATE, _reload_from_disk, HookType.AROUND)
    HookRegistry.register(
        f"{_MANAGERS}.scheduler_components.internal_state.SchedulerInternalStateController._add_memory_usage",
        _report_plugin, HookType.AFTER,
    )
    HookRegistry.register(_SYNC_RECLAIM, _finish_synchronous, HookType.AFTER)
    HookRegistry.register(_RECLAIM_HOOKS[0], _remember_finished, HookType.AFTER)
    HookRegistry.register(_RECLAIM_HOOKS[1], _reclaim_finished, HookType.BEFORE)
    HookRegistry.register(_RECLAIM_HOOKS[2], _reclaim_at_idle, HookType.BEFORE)
