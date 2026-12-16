"""Plan a complete optimizer update, in *padded* positions per rank."""

from collections import Counter
from dataclasses import dataclass
from types import SimpleNamespace

ALIGNMENT = 256
CONTEXT = 262144


def padded(length: int) -> int:
    if not 2 <= length <= CONTEXT:
        raise ValueError(f"Expected 2..{CONTEXT} tokens, received {length}. No examples were truncated.")
    return (length + ALIGNMENT - 1) // ALIGNMENT * ALIGNMENT


@dataclass(frozen=True)
class Budgets:
    resident: int = 65536
    evicted: int = 131072
    policy: str = "auto"

    def __post_init__(self):
        if self.policy not in {"auto", "never", "always"}:
            raise ValueError("Expected optimizer policy auto, never or always")
        if not 0 < self.resident <= self.evicted <= CONTEXT // 2:
            raise ValueError("Expected 0 < resident <= evicted <= 131072 local positions")

    @property
    def pack_limit(self):
        # Prefer another resident microbatch to an extra SSD round trip.
        return self.evicted if self.policy == "always" else self.resident

    def requires_eviction(self, lengths, cp_size=2):
        if cp_size not in (1, 2):
            raise ValueError("Expected a CP=1 control or a static CP=2 run")
        sizes = [padded(n) for n in lengths]
        local = sum(sizes) // cp_size
        limit = self.resident if self.policy == "never" else self.evicted
        if not sizes or local > limit:
            raise ValueError(
                f"Microbatch needs {local} padded positions per GPU, limit {limit} ({self.policy})"
            )
        return self.policy == "always" or local > self.resident

    def plan(self, lengths, rollout_ids, update_size, cp_size=2):
        from slime.utils.dp_schedule import build_dp_schedule

        if len(lengths) != len(rollout_ids) or not lengths or len(set(rollout_ids)) != update_size:
            raise ValueError("Expected exactly one complete logical update, with one rollout ID per row")
        for length in lengths:
            self.requires_eviction([length], cp_size)
        args = SimpleNamespace(
            use_dynamic_batch_size=True,
            max_tokens_per_gpu=self.pack_limit,
            balance_data=False,
            balance_by_flops=False,
        )
        topology = dict(dp_size=1, cp_size=cp_size, vpp_size=1, microbatch_group_size_per_vp_stage=1)
        parts, indices, _, sizes = build_dp_schedule(
            args,
            topology,
            list(map(padded, lengths)),
            global_batch_size=update_size,
            rollout_indices=rollout_ids,
        )
        packs = [[parts[0][i] for i in pack] for pack in indices[0]]
        if sizes != [update_size] or Counter(i for pack in packs for i in pack) != Counter(
            range(len(lengths))
        ):
            raise RuntimeError("Incompatible Slime schedule changed update membership")
        for pack in packs:
            self.requires_eviction([lengths[i] for i in pack], cp_size)
        return packs
