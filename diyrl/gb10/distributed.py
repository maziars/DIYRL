"""Ray placement and native checkpoint preflight for Mac-backed Spark training."""

from ipaddress import IPv4Address
import logging

import ray
from ray.util.scheduling_strategies import NodeAffinitySchedulingStrategy
from slime.ray.rollout import RolloutManager
from slime.ray.utils import add_default_ray_env_vars


from .checkpoint import preflight as _preflight_node

logger = logging.getLogger(__name__)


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
    manager_cls = RolloutManager
    if getattr(args, "diyrl_dp_dispatch", False):
        from .sparse_manager import manager
        manager_cls = manager()
    transport = {"enable_tensor_transport": True} if getattr(args, "rollout_data_transport", None) == "nixl" else {}
    return manager_cls.options(
        **transport,
        num_cpus=1, num_gpus=0,
        scheduling_strategy=NodeAffinitySchedulingStrategy(ray.get_runtime_context().get_node_id(), soft=False),
        runtime_env={"env_vars": add_default_ray_env_vars()},
    ).remote(args, pg)
