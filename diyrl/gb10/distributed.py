"""Ray placement and native checkpoint preflight for Mac-backed Spark training."""

from ipaddress import IPv4Address
import hashlib
import json
import logging
from pathlib import Path

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from slime.ray.rollout import RolloutManager
from slime.ray.utils import add_default_ray_env_vars


logger = logging.getLogger(__name__)


def _preflight_node(load, save, *, resume):
    root = Path(load)
    if not root.is_dir():
        raise ValueError(f"Training checkpoint directory is missing on this Spark: {root}")
    if resume:
        from torch.distributed.checkpoint import FileSystemReader

        iteration = int((root / "latest_checkpointed_iteration.txt").read_text().strip())
        checkpoint = root / f"iter_{iteration:07d}"
        common_state = checkpoint / "common.pt"
        if not common_state.is_file() or not common_state.stat().st_size:
            raise ValueError(f"Missing Megatron common state in {checkpoint}")
        format_marker = checkpoint / "metadata.json"
        try:
            marker = format_marker.read_bytes()
            checkpoint_format = json.loads(marker)
        except (OSError, ValueError) as error:
            raise ValueError(f"Missing or unreadable Megatron format marker in {checkpoint}") from error
        if not isinstance(checkpoint_format, dict) or checkpoint_format.get("sharded_backend") != "torch_dist":
            raise ValueError(f"Expected a native Megatron torch_dist checkpoint in {checkpoint}")
        metadata = FileSystemReader(checkpoint).read_metadata()
        if not any(key.startswith("optimizer") for key in metadata.state_dict_metadata):
            raise ValueError(f"No native optimizer state in {checkpoint}")
        minimum_sizes = {}
        for info in metadata.storage_data.values():
            size = info.offset + info.length
            name = info.relative_path
            minimum_sizes[name] = max(size, minimum_sizes.get(name, 0))
        if not minimum_sizes:
            raise ValueError(f"No native optimizer shard files in {checkpoint}")
        for name, size in minimum_sizes.items():
            shard = checkpoint / name
            if Path(name).name != name or not shard.is_file() or shard.stat().st_size < size:
                raise ValueError(f"Incomplete Megatron shard on this Spark: {shard}")
        checkpoint_identity = (
            iteration, hashlib.sha256((checkpoint / ".metadata").read_bytes()).hexdigest(),
            hashlib.sha256(common_state.read_bytes()).hexdigest(),
            hashlib.sha256(marker).hexdigest(),
        )
    else:
        checkpoint_identity = None
    output = Path(save)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Choose a fresh checkpoint output directory on both Sparks: {output}")
    return checkpoint_identity


def check_two_sparks(args, *, resume: bool) -> None:
    nodes = sorted(
        (node for node in ray.nodes() if node["Alive"] and node["Resources"].get("GPU", 0) > 0),
        key=lambda node: IPv4Address(node["NodeManagerAddress"]),
    )
    if len(nodes) != 2 or any(node["Resources"]["GPU"] != 1 for node in nodes):
        raise ValueError("The two-Spark profile needs two Ray nodes with one GPU each")
    if nodes[0]["NodeID"] != ray.get_runtime_context().get_node_id():
        raise ValueError(f"Run the trainer on the rank-zero Spark at {nodes[0]['NodeManagerAddress']}")
    if ray.available_resources().get("GPU", 0) < 2:
        raise RuntimeError("The two-Spark trainer needs both Spark GPUs available")
    check = ray.remote(num_cpus=1)(_preflight_node)
    restored = ray.get([
        check.options(scheduling_strategy=NodeAffinitySchedulingStrategy(node["NodeID"], soft=False)).remote(
            args.load, args.save, resume=resume,
        )
        for node in nodes
    ])
    if restored[0] != restored[1]:
        raise ValueError("Both Sparks must load the same optimizer iteration")
    if resume:
        logger.info("Verified complete native optimizer iteration %s on both Sparks", restored[0][0])


def create_local_rollout_manager(args, pg):
    # The manager reads driver-local receipts and connects to the loopback Dressage proxy.
    return RolloutManager.options(
        num_cpus=1, num_gpus=0,
        scheduling_strategy=NodeAffinitySchedulingStrategy(ray.get_runtime_context().get_node_id(), soft=False),
        runtime_env={"env_vars": add_default_ray_env_vars()},
    ).remote(args, pg)
