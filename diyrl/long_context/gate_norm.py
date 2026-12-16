"""A stable FLA gated RMSNorm reduction for the static GB10 learner."""

from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

# The FLA revision in the ARM64 trainer wraps each JIT kernel with a
# Heuristics object and an Autotuner. Both ranks must use the same tile.
_FLA_SHA256 = "109de719d6f9b4e692e3fd504eda4a6e897156c8dc9ac464a6f94193fa94d677"


def _select(kernel, warps):
    tuner = getattr(kernel, "fn", None)
    choices = [
        cfg
        for cfg in getattr(tuner, "configs", ())
        if getattr(cfg, "kwargs", None) == {"BT": 16} and getattr(cfg, "num_warps", None) == warps
    ]
    if len(choices) != 1:
        raise RuntimeError(f"Expected one FLA gated norm launch with BT=16, num_warps={warps}")
    return tuner, choices


def bindings():
    from fla.modules import fused_norm_gate as gate

    if sha256(Path(gate.__file__).read_bytes()).hexdigest() != _FLA_SHA256:
        raise RuntimeError("Unsupported FLA gated norm. Verify the trainer pin and review kernel selection.")
    return (
        _select(gate.layer_norm_gated_fwd_kernel, 16),
        _select(gate.layer_norm_gated_bwd_kernel, 4),
    )


@contextmanager
def fixed_gates(bindings):
    """Restrict Triton to one existing launch per direction inside one learner update.

    A learner process has a single Megatron actor and no concurrent model
    execution. With a single choice Triton bypasses host-specific timing
    and cached winners. Retain the upstream forward and backward kernels.
    """
    previous = []
    try:
        for tuner, choices in bindings:
            previous.append((tuner, tuner.configs))
            tuner.configs = choices
        yield
    finally:
        for tuner, configs in reversed(previous):
            tuner.configs = configs
