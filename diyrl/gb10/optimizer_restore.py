"""Restore native FP32 Adam state without copying Megatron's own moment buffers twice."""

from contextlib import ExitStack
from functools import wraps
import hashlib
import inspect
import logging
import sys


logger = logging.getLogger(__name__)
_MOMENTS = {"exp_avg", "exp_avg_sq"}


def _can_reuse(optimizer, state_dict):
    """Return the size of ordinary FP32 moments PyTorch can adopt without a cast."""
    import torch

    if (optimizer.master_weights or optimizer.capturable or optimizer.use_decoupled_grad
            or optimizer.store_param_remainders or optimizer.exp_avg_dtype != torch.float32
            or optimizer.exp_avg_sq_dtype != torch.float32
            or any(optimizer.name_to_dtype_map.get(name) != torch.float32 for name in _MOMENTS)):
        return 0
    if any((optimizer._optimizer_load_state_dict_pre_hooks, optimizer._optimizer_load_state_dict_post_hooks,
            optimizer._optimizer_state_dict_pre_hooks, optimizer._optimizer_state_dict_post_hooks)):
        return 0
    states = state_dict["state"]
    groups = state_dict["param_groups"]
    if len(groups) != len(optimizer.param_groups):
        return 0
    params = [param for group in optimizer.param_groups for param in group["params"]]
    if any(type(param) not in (torch.Tensor, torch.nn.Parameter) or param.dtype != torch.float32
           or param.layout != torch.strided or param.device.type not in ("cuda", "cpu") for param in params):
        return 0
    seen = set()
    storages = {(param.device, param.untyped_storage().data_ptr()) for param in params}
    size = 0
    for saved, live in zip(groups, optimizer.param_groups):
        if len(saved["params"]) != len(live["params"]):
            return 0
        for index, param in zip(saved["params"], live["params"]):
            moments = states.get(index, {})
            if index in seen or set(moments) != _MOMENTS:
                return 0
            seen.add(index)
            for name, tensor in moments.items():
                if (type(tensor) is not torch.Tensor or tensor.dtype != torch.float32
                        or tensor.device != param.device or tensor.shape != param.shape
                        or tensor.layout != torch.strided or not tensor.is_contiguous() or tensor.requires_grad):
                    return 0
                storage = tensor.untyped_storage()
                identity = (tensor.device, storage.data_ptr())
                if (identity in storages or not storage.resizable() or tensor.storage_offset() != 0
                        or tensor.nbytes != storage.nbytes()):
                    return 0
                storages.add(identity)
                # During the first pass MCore owns fresh empty destinations. On the
                # second pass the only acceptable source is the optimizer's live state.
                if optimizer.state and optimizer.state.get(param, {}).get(name) is not tensor:
                    return 0
                size += tensor.nbytes
    return size if len(seen) == len(states) else 0


def _scope_optimizer(stack, part, distributed_type, fused_type):
    import torch

    inner = part.optimizer
    if (type(inner) is not fused_type or part.ddp_config.use_megatron_fsdp
            or part.config.use_precision_aware_optimizer or "sharded_state_dict" in vars(part)
            or "load_state_dict" in vars(inner) or "load_state_dict" in vars(part)):
        return

    native_layout = False
    build_shards = part.sharded_state_dict
    stock_load = inner.load_state_dict
    caller = distributed_type.load_state_dict.__code__

    @wraps(build_shards)
    def sharded_state_dict(*args, **kwargs):
        nonlocal native_layout
        metadata = kwargs.get("metadata") or {}
        is_loading = kwargs.get("is_loading", args[1] if len(args) > 1 else False)
        native_layout = (is_loading is True and len(args) <= 2 and kwargs.get("sharding_type") is None
                         and metadata.get("distrib_optim_sharding_type") == "dp_reshardable")
        return build_shards(*args, **kwargs)

    @wraps(stock_load)
    def load_state_dict(state_dict):
        # Only the pinned non-FSDP MCore method constructs this dictionary
        # from its own buffers. A caller's independent TE state must stay independent.
        if native_layout and sys._getframe(1).f_code is caller:
            size = _can_reuse(inner, state_dict)
            if size:
                result = torch.optim.Optimizer.load_state_dict(inner, state_dict)
                logger.info("[CKPT-UNIFIED-RESTORE] reused_fp32_moment_bytes=%d", size)
                return result
        return stock_load(state_dict)

    part.sharded_state_dict = sharded_state_dict
    stack.callback(delattr, part, "sharded_state_dict")
    inner.load_state_dict = load_state_dict
    stack.callback(delattr, inner, "load_state_dict")


def _install_for_load(model_module, distributed_type, fused_type):
    # Slime uses this module binding only for the initial model/optimizer load.
    # The actor's later reference-policy load has its own, independent binding.
    stock_load = model_module.load_checkpoint
    if getattr(stock_load, "_diyrl_owned_moments", False):
        return

    @wraps(stock_load)
    def load_checkpoint(ddp_model, optimizer, *args, **kwargs):
        parts = getattr(optimizer, "chained_optimizers", None) or (optimizer,)
        with ExitStack() as stack:
            for part in parts:
                if type(part) is distributed_type:
                    _scope_optimizer(stack, part, distributed_type, fused_type)
            return stock_load(ddp_model, optimizer, *args, **kwargs)

    load_checkpoint._diyrl_owned_moments = True
    model_module.load_checkpoint = load_checkpoint


def _matches_source_pins(distributed_type, fused_type):
    import torch

    try:
        methods = (
            (distributed_type.load_state_dict, "15f257b4c4f9a7ef6d6660e829de088d39997615c2a4e52ec5e7e1306b465f04"),
            (fused_type.load_state_dict, "21fe6fceb22d701787979703a7d8f743e5b93ad0066e5b5691d37a04b8c4fcc6"),
            (fused_type.set_scaled_state, "1e0fe22cb42eda97c01e807bf4c2f842b6a77d03de3989a8be6f985466ed1e3b"),
            (torch.optim.Optimizer.load_state_dict, "5dde9ce00a3726255215ee2a9ebcfd494689cc608e95a3eda30b10f1886031fc"),
        )
        return all(hashlib.sha256(inspect.getsource(fn).encode()).hexdigest() == expected
                   for fn, expected in methods)
    except (AttributeError, OSError, TypeError):
        return False


def configure(args):
    """Called on unified-memory ranks after Megatron selects the CUDA device."""
    if not (getattr(args, "use_checkpoint_opt_param_scheduler", False)
            and getattr(args, "use_distributed_optimizer", False) and getattr(args, "optimizer", None) == "adam"
            and not getattr(args, "no_load_optim", True) and not getattr(args, "optimizer_cpu_offload", True)):
        return
    import torch

    if "gb10" not in torch.cuda.get_device_name().casefold().split():
        return
    try:
        from megatron.core.optimizer.distrib_optimizer import DistributedOptimizer
        from slime.backends.megatron_utils import model
        from transformer_engine.pytorch.optimizers import FusedAdam
    except ImportError:
        return
    if FusedAdam.__bases__ != (torch.optim.Optimizer,) or not _matches_source_pins(DistributedOptimizer, FusedAdam):
        logger.warning("Using the installed optimizer restore path because the GB10 source pins differ")
        return
    _install_for_load(model, DistributedOptimizer, FusedAdam)
