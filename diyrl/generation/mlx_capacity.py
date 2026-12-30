"""Capacity and request admission for the pinned BF16 Qwen3.5-4B MLX runner."""

import asyncio
import json
import subprocess
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path

from fastapi import HTTPException

_GIB = 1 << 30
# K and V in eight full-attention layers. The other 24 layers each hold
# a live FP32 recurrent state and BF16 short-convolution history.
_KV_BYTES = 8 * 2 * 4 * 256 * 2
_STATE_BYTES = 24 * (32 * 128 * 128 * 4 + 3 * (2 * 16 + 32) * 128 * 2)
_LAYOUT = {
    "num_hidden_layers": 32, "full_attention_interval": 4, "num_key_value_heads": 4, "head_dim": 256,
    "linear_num_value_heads": 32, "linear_num_key_heads": 16, "linear_key_head_dim": 128,
    "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
}


def private_tokens(length: int) -> int:
    """ContiguousAttentionKVCache starts at 4096 and doubles on overflow, even for shared prefixes."""
    return max(4096, 1 << (length - 1).bit_length())


def validate_cap(limit: int, context: int) -> None:
    if type(limit) is not int or limit <= 0 or limit % 512:
        raise ValueError("The automatic KV cap must be a positive multiple of 512 positions")
    if limit < private_tokens(context):
        raise ValueError("The automatic KV cap cannot fit one full context and its rounded private buffer")


def gib_bytes(value: str | float, option: str) -> int:
    """Match the pinned MLX runner's binary GiB conversion for the recycle limit."""
    try:
        amount = float(value)
    except (ValueError, OverflowError, TypeError) as exc:
        raise ValueError(f"{option} must be a finite number of GiB") from exc
    if isinstance(value, bool) or not 0 <= amount * _GIB < 2**63:
        raise ValueError(f"{option} must be finite, nonnegative and fit in a signed byte count")
    return int(amount * _GIB)


@dataclass(frozen=True)
class MemoryBudget:
    """Opt in to a single total-memory preflight for an explicit KV pair, in bytes."""

    reserve: int = 24 * _GIB
    limit: int | None = None

    @classmethod
    def from_gib(cls, reserve: float | None, limit: float | None):
        return cls(reserve=cls.reserve if reserve is None else gib_bytes(reserve, "--kv-reserve-gib"),
                   limit=None if limit is None else gib_bytes(limit, "--kv-budget-gib"))

    def __post_init__(self):
        if type(self.reserve) is not int or self.reserve < 0:
            raise ValueError("The memory reserve must be a nonnegative byte count")
        if self.limit is not None and (type(self.limit) is not int or self.limit <= 0):
            raise ValueError("The memory budget must be a positive byte count")


@dataclass(frozen=True)
class MemoryEstimate:
    available_bytes: int
    metal_bytes: int
    limit_bytes: int | None
    usable_bytes: int
    weight_copies_bytes: int
    recurrent_bytes: int
    recycle_bytes: int
    shared_bytes: int
    private_bytes: int
    transient_bytes: int
    reserve_bytes: int
    required_bytes: int


@dataclass(frozen=True)
class Capacity:
    shared: int
    private: int
    estimate: MemoryEstimate | None = field(default=None, compare=False, repr=False)

    def validate(self, context: int, slots: int) -> None:
        if type(self.shared) is not int or self.shared % 512 or not context <= self.shared <= context * slots:
            raise ValueError("Shared KV must be 512-aligned and fit between one context and all serving slots")
        if type(self.private) is not int or not private_tokens(context) <= self.private <= slots * private_tokens(context):
            raise ValueError("Private KV must fit at least one full rounded context and at most all serving slots")

    def capped(self, limit: int, context: int) -> "Capacity":
        """Limit each pool independently while preserving automatic admission."""
        validate_cap(limit, context)
        return Capacity(min(self.shared, limit), min(self.private, limit))


def plan(*, available: int, metal: int, weights: int, recycle: int, context: int, slots: int,
         recurrent_slots: int | None = None, requested: Capacity | None = None,
         memory_budget: MemoryBudget | None = None) -> Capacity:
    """Plan once at startup. The default keeps a quarter free. Explicit pools must pass preflight."""
    if (any(type(x) is not int or x <= 0 for x in (available, metal, weights, context, slots))
            or type(recycle) is not int or recycle < 0):
        raise ValueError("Invalid MLX memory or model size")
    # Reserve two model copies, every shared snapshot, and one live state per request.
    snapshots = slots * 4 if recurrent_slots is None else recurrent_slots
    if type(snapshots) is not int or snapshots < slots * 4:
        raise ValueError("MLX requires at least four recurrent slots per request")
    budget = min(available, metal)
    recurrent = (slots + snapshots) * _STATE_BYTES
    fixed = 2 * weights + recycle + recurrent
    if requested is not None:
        requested.validate(context, slots)
    if memory_budget is not None:
        if requested is None:
            raise ValueError("A combined memory budget requires explicit shared and private KV pools")
        if memory_budget.limit is not None:
            budget = min(budget, memory_budget.limit)
        # The write barrier bounds pending pool operations. Allow two private-sized
        # transients for cache growth and copy work, even for a small shared pool.
        shared_bytes = requested.shared * _KV_BYTES
        private_bytes = requested.private * _KV_BYTES
        needed = fixed + shared_bytes + 3 * private_bytes + memory_budget.reserve
        estimate = MemoryEstimate(
            available_bytes=available, metal_bytes=metal, limit_bytes=memory_budget.limit, usable_bytes=budget,
            weight_copies_bytes=2 * weights, recurrent_bytes=recurrent, recycle_bytes=recycle,
            shared_bytes=shared_bytes, private_bytes=private_bytes, transient_bytes=2 * private_bytes,
            reserve_bytes=memory_budget.reserve, required_bytes=needed,
        )
        if needed > budget:
            raise ValueError(f"Insufficient MLX memory (shortfall_bytes={needed - budget}) {estimate}")
        return replace(requested, estimate=estimate)

    # Preserve the original automatic and conservative explicit plans unless a
    # caller supplies a combined budget or reserve.
    remaining = budget * 3 // 4 - fixed
    # Shared KV, private KV, transient radix writes and contiguous-cache growth.
    positions = remaining // (4 * _KV_BYTES)
    shared = min(context * slots, positions // 512 * 512)
    if shared < context or positions < private_tokens(context):
        raise ValueError("Insufficient MLX memory for one full context. Free memory or reduce context length or slots.")
    automatic = Capacity(shared, min(positions, slots * private_tokens(context)))
    if requested is None:
        return automatic
    if requested.private > automatic.private:
        raise ValueError("Requested private KV exceeds the automatic admission budget")
    if requested.shared > automatic.shared:
        # Opt-in profile with evaluated writes. Budget the actual shared pool
        # and two private-sized transients for growth and copy work. This is
        # a startup estimate, not a guarantee against subsequent RAM pressure.
        needed = fixed + (requested.shared + 3 * requested.private) * _KV_BYTES + 24 * _GIB
        if needed > budget:
            raise ValueError(f"Insufficient memory for requested KV pools: need {needed} bytes, have {budget}")
    return requested


def profile(python: Path, path: Path, context: int, slots: int, recycle_gib: str,
            recurrent_slots: int | None = None, *, requested: Capacity | None = None,
            memory_budget: MemoryBudget | None = None) -> Capacity:
    """Query Metal in the serving environment, which may differ from the controller's environment."""
    config = json.loads((path / "config.json").read_text())
    text = config.get("text_config", config)
    if any(text.get(k) != v for k, v in _LAYOUT.items()) or (
        "layer_types" in text and text["layer_types"] != (["linear_attention"] * 3 + ["full_attention"]) * 8
    ):
        raise ValueError("Automatic MLX sizing requires the Qwen3.5-4B cache layout")
    recycle = gib_bytes(recycle_gib, "SGLANG_MLX_CACHE_LIMIT_GB")
    query = ("import mlx.core as mx, psutil; "
             "print(psutil.virtual_memory().available, mx.device_info()['max_recommended_working_set_size'])")
    available, metal = map(int, subprocess.check_output([str(python), "-c", query], text=True, timeout=15).split())
    weights = sum(p.stat().st_size for p in path.glob("*.safetensors"))
    return plan(available=available, metal=metal, weights=weights, recycle=recycle,
                context=context, slots=slots,
                recurrent_slots=recurrent_slots, requested=requested, memory_budget=memory_budget)


class Admission:
    """FIFO reservations for private KV, including the requested continuation. Single event loop."""

    def __init__(self, capacity: Capacity, slots: int, max_input: int, context: int):
        self.capacity = capacity
        self.slots = slots
        self.max_input = max_input
        self.context = context
        self._active: dict[str, int] = {}
        self._waiting: dict[str, asyncio.Event] = {}
        self.unconfirmed: set[str] = set()

    def _wake_next(self):
        if self._waiting:
            next(iter(self._waiting.values())).set()

    def cancel_waiter(self, rid: str) -> bool:
        if wake := self._waiting.pop(rid, None):
            wake.set()
            self._wake_next()
            return True
        return False

    @asynccontextmanager
    async def reserve(self, payload: dict):
        rid = payload["rid"]
        ids, params = payload.get("input_ids"), payload.get("sampling_params", {})
        if (payload.get("stream") or not isinstance(ids, list) or not ids or not all(type(i) is int for i in ids)
                or not isinstance(params, dict) or params.get("n", 1) != 1):
            raise HTTPException(422, "Automatic MLX sizing requires one token-ID prompt per request")
        new = params.get("max_new_tokens")
        if new is not None and (type(new) is not int or new < 1):
            raise HTTPException(422, "Invalid max_new_tokens")
        length = self.context if new is None else len(ids) + new
        if len(ids) > self.max_input or length > self.context:
            raise HTTPException(422, "Request exceeds the MLX context")
        cost = private_tokens(length)
        if rid in self._active or rid in self._waiting:
            raise HTTPException(409, "Duplicate generation request ID")
        wake = self._waiting[rid] = asyncio.Event()
        try:
            while True:
                if self._waiting.get(rid) is not wake:
                    raise HTTPException(409, "Generation was aborted before admission")
                if (next(iter(self._waiting)) == rid and len(self._active) < self.slots
                        and cost + sum(self._active.values()) <= self.capacity.private):
                    break
                wake.clear()
                await wake.wait()
            del self._waiting[rid]
            self._active[rid] = cost
            self._wake_next()
        finally:
            if self._waiting.get(rid) is wake:
                self.cancel_waiter(rid)
        try:
            yield
        finally:
            # Native abort is asynchronous. A transport failure cannot prove
            # cleanup, so retain the charge until the next verified policy drain.
            if rid not in self.unconfirmed:
                del self._active[rid]
            self._wake_next()
