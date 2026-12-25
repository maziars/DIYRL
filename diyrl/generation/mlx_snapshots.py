"""Recover an MLX prompt snapshot slot through SGLang's own radix eviction."""

import os
import weakref

_COMPONENT = "sglang.srt.hardware_backend.mlx.kv_cache.auxiliary_state.MlxAuxiliaryStateComponent.__init__"
_STORE = "sglang.srt.hardware_backend.mlx.model_runner.MlxModelRunner._store_tracked_auxiliary_state"


def enabled():
    flag = os.environ.get("DIYRL_MLX_SNAPSHOT_RECLAIM", "1")
    if flag not in ("0", "1"):
        raise ValueError("DIYRL_MLX_SNAPSHOT_RECLAIM must be 0 or 1")
    return flag == "1"


def bind(_result, component, cache, params):
    pool = cache.req_to_token_pool.auxiliary_state_pool
    pool._diyrl_radix = weakref.ref(cache)
    pool._diyrl_snapshots = dict(attempts=0, full=0, reclaimed=0, skipped=0)


def stats(pool, patched):
    if pool is None or not hasattr(pool, "_diyrl_radix"):
        return {}
    cache = pool._diyrl_radix()
    return dict(pool._diyrl_snapshots, installed=_STORE in patched and _COMPONENT in patched,
                enabled=enabled(),
                capacity=pool.size, free=pool.available_size(),
                evictable=cache.mamba_evictable_size(), protected=cache.mamba_protected_size())


def track(original, runner, req, cache, track_len):
    if req is None or track_len is None or not runner._canonical_step:
        return original(runner, req, cache, track_len)
    pool = runner._get_auxiliary_state_pool()
    if pool is None or not hasattr(pool, "_diyrl_radix"):
        return original(runner, req, cache, track_len)
    counters = pool._diyrl_snapshots
    counters["attempts"] += 1
    # Check only at the native prompt snapshot allocation site. Never evict
    # during admission, a grouped allocation, or a live buffer overwrite.
    if (req.kv.mamba_ping_pong_track_buffer is None and pool.available_size() == 0
            and pool._alloc_iter is None):
        tree = pool._diyrl_radix()
        counters["full"] += 1
        counters["last_evictable"] = tree.mamba_evictable_size()
        counters["last_protected"] = tree.mamba_protected_size()
        if counters["last_evictable"] > 0 and enabled():
            from sglang.srt.mem_cache.base_prefix_cache import EvictParams

            tree.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))
            if pool.available_size():
                counters["reclaimed"] += 1
    # The original method owns the allocation, copy and publication metadata.
    # If all states are pinned it falls back without publishing a partial key.
    result = original(runner, req, cache, track_len)
    if req.kv.mamba_ping_pong_track_buffer is None:
        counters["skipped"] += 1
    return result


def register(registry, kind):
    registry.register(_COMPONENT, bind, kind.AFTER)
    registry.register(_STORE, track, kind.AROUND)
