"""Keep CUDA SGLang weights resident while releasing its GB10 KV allocations.

This adapter uses the SGLang 0.5.9 scheduler spawn hook and the native memory
RPCs. It applies only to isolated, single-GPU dense MHA and guarded Qwen3.5 engines.
"""

from importlib.metadata import version
from inspect import signature
import logging
import multiprocessing
import os
import socket
from time import monotonic, sleep


STATE_KEY = "diyrl_gb10_phase_swap"
logger = logging.getLogger(__name__)


def _cache_storages(runner):
    from sglang.srt.mem_cache.memory_pool import (
        HybridLinearKVPool, HybridReqToTokenPool, MHATokenToKVPool, ReqToTokenPool,
    )

    pool = runner.token_to_kv_pool
    requests = runner.req_to_token_pool
    tensors = [requests.req_to_token]
    if type(pool) is HybridLinearKVPool and type(requests) is HybridReqToTokenPool:
        mamba = requests.mamba_pool
        if (pool.mamba_pool is not mamba or mamba.enable_custom_mem_pool or pool.use_mla
                or runner.server_args.mamba_scheduler_strategy != "no_buffer"
                or runner.server_args.speculative_algorithm or not runner._diyrl_hybrid):
            raise RuntimeError("Unsupported hybrid serving pool for GB10 phase swap")
        state = mamba.mamba_cache
        tensors.extend([state.temporal, *state.conv, requests.req_index_to_mamba_index_mapping])
        pool = pool.full_kv_pool
    elif type(requests) is not ReqToTokenPool or runner._diyrl_hybrid:
        raise RuntimeError("Unexpected GB10 request pool")
    if type(pool) is not MHATokenToKVPool or pool.enable_custom_mem_pool:
        raise RuntimeError("The GB10 phase swap requires the standard full-attention buffers")
    storages = []
    addresses = set()
    for tensor in (*pool.k_buffer, *pool.v_buffer, *tensors):
        storage = tensor.untyped_storage()
        address = storage.data_ptr()
        if not (tensor.is_cuda and tensor.is_contiguous() and tensor.storage_offset() == 0 and tensor.nbytes
                and storage.nbytes() == tensor.nbytes and storage.resizable() and address not in addresses):
            raise RuntimeError("The CUDA cache contains unsupported or shared storage")
        addresses.add(address)
        storages.append(storage)
    return storages


def _release(scheduler, request):
    import psutil
    from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
    from sglang.srt.managers.io_struct import ReleaseMemoryOccupationReqOutput
    import torch

    if ((request.tags and GPU_MEMORY_TYPE_KV_CACHE not in request.tags)
            or getattr(scheduler, "_diyrl_released", False)):
        return ReleaseMemoryOccupationReqOutput()
    if (not scheduler._is_no_request() or scheduler.waiting_queue
            or scheduler.chunked_req is not None or not scheduler.flush_cache()):
        raise RuntimeError("The Spark scheduler must drain all generation before releasing KV")

    runner = scheduler.tp_worker.model_runner
    storages = _cache_storages(runner)
    bytes_to_release = sum(storage.nbytes() for storage in storages)
    torch.cuda.synchronize()
    scheduler._engine_paused = True
    scheduler.offload_tags.add(GPU_MEMORY_TYPE_KV_CACHE)
    scheduler._diyrl_mem_before = psutil.virtual_memory().available
    allocated = torch.cuda.memory_allocated()
    for storage in storages:
        storage.resize_(0)
    runner.token_to_kv_pool_allocator = None
    runner.token_to_kv_pool = None
    runner.req_to_token_pool = None
    runner.attn_backend = None
    runner.decode_attn_backend = None
    runner.decode_attn_backend_group = []
    scheduler.tree_cache = None
    scheduler.req_to_token_pool = None
    scheduler.token_to_kv_pool_allocator = None
    scheduler.policy = None
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    reclaimed = allocated - torch.cuda.memory_allocated()
    if not bytes_to_release or reclaimed < bytes_to_release:
        raise RuntimeError(f"CUDA allocator reclaimed {reclaimed} bytes for a {bytes_to_release}-byte KV pool")
    scheduler._diyrl_released_bytes = bytes_to_release
    scheduler._diyrl_released = True
    logger.info("GB10 released %d KV/request bytes", bytes_to_release)
    return ReleaseMemoryOccupationReqOutput()


def _rebuild_memory_pool(runner):
    from sglang.srt.utils.common import get_available_gpu_memory
    import torch

    # SGLang expects the free GiB before loading its model. On wake the
    # serving weights are still resident, and the learner's RAM use can have
    # changed. Charge this engine's retained allocations to its share.
    available_gib = get_available_gpu_memory(runner.device, runner.gpu_id)
    resident_gib = torch.cuda.memory_reserved(runner.gpu_id) / (1 << 30)
    if getattr(runner, "_diyrl_hybrid", False) is True:
        # Profiling overwrites this value. Restore the configured limit (including
        # None for automatic sizing) before profiling the next generation phase.
        runner.server_args.max_mamba_cache_size = runner._diyrl_mamba_limit
    runner.init_memory_pool(available_gib + resident_gib)
    logger.info(
        "GB10 KV wake with %.2f GiB available and %.2f GiB reserved by this engine allocated %d tokens",
        available_gib, resident_gib, runner.max_total_num_tokens,
    )


def _resume(scheduler, request):
    from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
    from sglang.srt.managers.io_struct import ResumeMemoryOccupationReqOutput
    from sglang.srt.server_args import get_global_server_args
    import torch

    if ((request.tags and GPU_MEMORY_TYPE_KV_CACHE not in request.tags)
            or not getattr(scheduler, "_diyrl_released", False)):
        return ResumeMemoryOccupationReqOutput()
    if not scheduler._is_no_request() or scheduler.waiting_queue:
        raise RuntimeError("Unexpected requests queued while the Spark KV pool was released")
    worker = scheduler.tp_worker
    runner = worker.model_runner
    _rebuild_memory_pool(runner)
    slots = runner.server_args.max_running_requests or runner.max_total_num_tokens // 2
    runner.max_running_requests = min(slots, runner.req_to_token_pool.size)
    runner.init_attention_backend()
    if runner._diyrl_hybrid:
        # The parked graph refers to the old pools. The scheduler stays paused
        # until capture has bound the graph to the new KV and recurrent storage.
        runner.init_device_graphs()
        if runner.graph_runner is None:
            raise RuntimeError("Failed to restore the guarded CUDA decode graph")
    worker.max_total_num_tokens = runner.max_total_num_tokens
    worker.max_running_requests = runner.max_running_requests
    worker.max_req_len = min(worker.model_config.context_len - 1, runner.max_token_pool_size - 1)
    worker.max_req_input_len = worker.max_req_len - 5
    if worker.max_req_input_len <= 0 or worker.max_running_requests <= 0:
        raise RuntimeError("GB10 rebuilt an empty CUDA generation pool")
    scheduler.max_total_num_tokens = worker.max_total_num_tokens
    scheduler.max_running_requests = worker.max_running_requests
    scheduler.max_req_len = worker.max_req_len
    scheduler.max_req_input_len = worker.max_req_input_len
    get_global_server_args().pp_max_micro_batch_size = worker.max_running_requests

    # This reuses SGLang's cache configuration. Its startup metrics collector
    # already registered the cache gauges in this process.
    enable_metrics = scheduler.enable_metrics
    scheduler.enable_metrics = False
    try:
        scheduler.init_cache_with_memory_pool()
    finally:
        scheduler.enable_metrics = enable_metrics
    scheduler.init_schedule_policy()
    torch.cuda.synchronize()
    scheduler.offload_tags.discard(GPU_MEMORY_TYPE_KV_CACHE)
    scheduler._diyrl_released = False
    scheduler._engine_paused = False
    logger.info("GB10 rebuilt %d KV/request bytes", runner._diyrl_kv_bytes)
    return ResumeMemoryOccupationReqOutput()


def _install_scheduler_hooks(*, hybrid=False) -> None:
    from sglang.srt.managers.io_struct import GetInternalStateReqOutput
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.model_executor.model_runner import ModelRunner

    initialize = ModelRunner.init_memory_pool
    flush = Scheduler.flush_cache
    continue_generation = Scheduler.continue_generation
    get_state = Scheduler.get_internal_state

    def init_memory_pool(runner, total_gpu_memory):
        runner._diyrl_hybrid = hybrid
        if hybrid:
            runner._diyrl_mamba_limit = runner.server_args.max_mamba_cache_size
        initialize(runner, total_gpu_memory)
        runner._diyrl_kv_bytes = sum(storage.nbytes() for storage in _cache_storages(runner))

    def flush_cache(scheduler):
        return True if getattr(scheduler, "_diyrl_released", False) else flush(scheduler)

    def continue_if_resident(scheduler, request):
        # Slime's weight update sends continue before the KV resume RPC.
        if not getattr(scheduler, "_diyrl_released", False):
            return continue_generation(scheduler, request)
        return None

    def get_internal_state(scheduler, request):
        import psutil

        released = getattr(scheduler, "_diyrl_released", False)
        native = {} if released else get_state(scheduler, request).internal_state
        return GetInternalStateReqOutput(internal_state={
            **native,
            STATE_KEY: {
                "pid": os.getpid(), "hostname": socket.gethostname(),
                "state": "released" if released else "ready",
                "kv_bytes": 0 if released else scheduler.tp_worker.model_runner._diyrl_kv_bytes,
                "released_bytes": getattr(scheduler, "_diyrl_released_bytes", 0),
                "mem_available_bytes": psutil.virtual_memory().available,
                "mem_available_before_bytes": getattr(scheduler, "_diyrl_mem_before", None),
                "max_total_num_tokens": 0 if released else scheduler.max_total_num_tokens,
                "max_running_requests": 0 if released else scheduler.max_running_requests,
                # Keep the scheduler's boundary token and its exclusive input limit.
                "max_context_tokens": 0 if released else scheduler.max_req_len - 1,
                "max_input_tokens": 0 if released else scheduler.max_req_input_len - 1,
            },
        })

    ModelRunner.init_memory_pool = init_memory_pool
    Scheduler.flush_cache = flush_cache
    Scheduler.continue_generation = continue_if_resident
    Scheduler.get_internal_state = get_internal_state
    Scheduler.release_memory_occupation = _release
    Scheduler.resume_memory_occupation = _resume


def _run_scheduler(*args, phase_swap=True, **kwargs):
    from sglang.srt.managers.scheduler import Scheduler, run_scheduler_process

    hybrid = os.environ.get("SGLANG_DIYRL_CANONICAL_PREFILL") == "1"
    if phase_swap:
        _install_scheduler_hooks(hybrid=hybrid)
    if hybrid:
        get_state = Scheduler.get_internal_state

        def verified_state(scheduler, request):
            state = get_state(scheduler, request)
            if not getattr(scheduler, "_diyrl_released", False):
                runner = scheduler.tp_worker.model_runner
                backend = runner.attn_backend.full_attn_backend
                state.internal_state.update(
                    diyrl_static_kv_splits=backend.static_kv_splits,
                    diyrl_max_kv_splits=backend.max_kv_splits,
                    diyrl_capture_bs=list(runner.graph_runner.capture_bs) if runner.graph_runner else [],
                )
            return state

        Scheduler.get_internal_state = verified_state
    run_scheduler_process(*args, **kwargs)


def _launch_http(server_args, *, phase_swap=True):
    from functools import partial
    from sglang.srt.entrypoints.http_server import launch_server

    if "run_scheduler_process_func" not in signature(launch_server).parameters:
        raise RuntimeError("CUDA GB10 phase swap requires SGLang's scheduler launch hook")
    # The HTTP worker in turn starts the scheduler and detokenizer.
    multiprocessing.set_start_method("spawn", force=True)
    launch_server(server_args, run_scheduler_process_func=partial(_run_scheduler, phase_swap=phase_swap))


def _launch_server_process(server_args):
    import requests
    from sglang.srt.utils import kill_process_tree

    if ((server_args.nnodes, server_args.dp_size, server_args.tp_size, server_args.pp_size) != (1, 1, 1, 1)
            or server_args.speculative_algorithm or server_args.enable_hierarchical_cache
            or server_args.enable_lmcache or server_args.disaggregation_mode != "null"):
        raise ValueError("GB10 phase swap needs a single-GPU SGLang engine with local MHA caches")
    server_args.enable_memory_saver = False
    server_args.disable_cuda_graph = True
    server_args.enable_piecewise_cuda_graph = False
    server_args.host = server_args.host.strip("[]")
    process = multiprocessing.get_context("spawn").Process(target=_launch_http, args=(server_args,))
    process.start()
    try:
        deadline = monotonic() + 300
        headers = {"Authorization": f"Bearer {server_args.api_key}"} if server_args.api_key else {}
        with requests.Session() as client:
            client.trust_env = False
            while process.is_alive() and monotonic() < deadline:
                try:
                    # Like Slime, warm up a generation before issuing scheduler RPCs.
                    if client.get(f"{server_args.url()}/health_generate", headers=headers, timeout=(2, 30)).status_code == 200:
                        return process
                except requests.RequestException:
                    pass
                sleep(1)
        raise RuntimeError("The GB10 phase-swap SGLang engine failed to start")
    except BaseException:
        if process.is_alive():
            kill_process_tree(process.pid)
        process.join(timeout=5)
        raise


def install_launcher() -> None:
    from sglang.srt.utils import kill_process_tree
    from slime.backends.sglang_utils import sglang_engine

    if version("sglang") != "0.5.9":
        raise RuntimeError("CUDA GB10 phase swap requires SGLang 0.5.9")
    if sglang_engine.launch_server_process is _launch_server_process:
        return
    shutdown = sglang_engine.SGLangEngine.shutdown

    def shutdown_engine(engine):
        if engine.router_port or engine.args.rollout_external:
            return shutdown(engine)
        process = getattr(engine, "process", None)
        if process is not None:
            if process.is_alive():
                kill_process_tree(process.pid)
            process.join(timeout=5)
        return None

    sglang_engine.SGLangEngine.shutdown = shutdown_engine
    sglang_engine.launch_server_process = _launch_server_process
