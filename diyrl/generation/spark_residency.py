"""Verified native CUDA engine transitions for the disk sidecar."""

from time import monotonic

from diyrl.gb10.cuda_phaseswap import STATE_KEY


def native_phase(inner, *, released=False):
    phase = inner.get(STATE_KEY, {})
    if (phase.get("pid", 0) <= 0 or phase.get("state") != ("released" if released else "ready")
            or (released and (phase.get("kv_bytes") != 0 or phase.get("released_bytes", 0) <= 0))
            or (not released and phase.get("kv_bytes", 0) <= 0)):
        raise RuntimeError("SGLang did not verify the requested GB10 cache transition")
    return phase


async def release_cache(client, url, ready):
    (await client.post(url + "/release_memory_occupation", json={"tags": ["kv_cache"]})).raise_for_status()
    inner, = (await client.get(url + "/server_info")).raise_for_status().json()["internal_states"]
    phase = native_phase(inner, released=True)
    if phase["pid"] != ready["scheduler_pid"] or phase["released_bytes"] != ready["kv_bytes"]:
        raise RuntimeError("SGLang did not release the complete cache of the active scheduler")
    return phase


async def reload_and_resume(client, url, directory, version):
    # There is no accessible cache during publication. Capture the new CUDA
    # graph only after the weights and the new pool addresses are final.
    start = monotonic()
    response = await client.post(url + "/update_weights_from_disk", json={
        "model_path": str(directory), "weight_version": version, "flush_cache": True,
        "abort_all_requests": False, "recapture_cuda_graph": False,
    })
    if response.raise_for_status().json().get("success") is not True:
        raise RuntimeError("SGLang rejected in-place Spark weight publication")
    loaded = monotonic()
    (await client.post(url + "/resume_memory_occupation", json={"tags": ["kv_cache"]})).raise_for_status()
    return {"load_seconds": loaded - start, "rebuild_seconds": monotonic() - loaded}
