"""Drive Slime training with optional Mac inference and colocated Spark generation."""

from contextlib import ExitStack, suppress
from copy import copy
import json
import logging
import os
from pathlib import Path
import sys
from time import monotonic, time
from uuid import uuid4

import ray
import torch
from dressage.rollout.data_source import DressageDataSource
from diyrl.gb10.actor import SparkActor
from slime.backends.megatron_utils.hf_checkpoint_saver import save_hf_model_to_path
from slime.ray.placement_group import create_placement_groups, create_training_models
from slime.utils.arguments import parse_args
from slime.utils.logging_utils import configure_logger, init_tracking
from slime.utils.misc import load_function
from slime.utils.memory_utils import clear_memory

from diyrl.gb10.distributed import check_two_sparks, create_local_rollout_manager
from diyrl.profiles import PROFILES
from .mac_wandb import MacMetricsReporter
from .pipeline import checkpoint_due, run_pipelined
from .publish import publish, retire_exports, verified_mac_status, worker_client
from .config import synchronous_rollouts, uses_spark_disk_workers
from .wandb_metrics import GenerationWandB, primary_run_outcome


logger = logging.getLogger(__name__)


class PhaseGroup:
    """Expose only DIYRL's two phase operations in addition to the upstream group."""

    def __init__(self, group):
        self.group = group
        if not getattr(group, "_actor_handlers", None):
            raise RuntimeError("Expected a populated Slime RayTrainGroup for phase swap")

    def __getattr__(self, name):
        return getattr(self.group, name)

    def phaseswap_evict(self):
        return ray.get([a.phaseswap_evict_optimizer.remote() for a in self.group._actor_handlers])

    def phaseswap_reload(self):
        return ray.get([a.phaseswap_reload_optimizer.remote() for a in self.group._actor_handlers])


class PublishingActor(SparkActor):
    def init(self, args, *positional, **kwargs):
        self.next_rollout = super().init(args, *positional, **kwargs)
        return self.next_rollout

    def _require_resident(self):
        if hasattr(self, "phase_swap") and not self.phase_swap.resident:
            raise RuntimeError("Cannot publish or checkpoint with missing optimizer state")

    @torch.no_grad()
    def update_weights(self):
        self._require_resident()
        path = Path(os.environ["LOG_DIR"]) / "policies" / f"rollout-{self.next_rollout - 1}"
        self._switch_model("actor")
        export_args = copy(self.args)
        # Keep the learner's process group and write HF shards together on rank zero.
        export_args.actor_num_nodes = 1
        save_hf_model_to_path(export_args, path, self.model)
        self.next_rollout += 1
        return path if torch.distributed.get_rank() == 0 else None

    def save_model(self, rollout_id, force_sync=False):
        self._require_resident()
        if self.args.actor_num_nodes > 1:
            clear_memory(clear_host_memory=True)
        return super().save_model(rollout_id, force_sync=force_sync)


class SparkPublishingActor(PublishingActor):
    def init(self, args, *positional, **kwargs):
        from diyrl.gb10.optimizer_swap import OptimizerSwap
        from .hybrid_metrics import install

        if args.context_parallel_size not in (1, 2) or args.recompute_loss_function:
            raise ValueError("Hybrid logprob metrics require CP=1 or static CP=2 without loss recomputation")
        install()
        start = super().init(args, *positional, **kwargs)
        rank = torch.distributed.get_rank()
        if not hasattr(self, "phase_swap"):
            self.phase_swap = OptimizerSwap(Path(os.environ["LOG_DIR"]) / "phase-swap" / f"rank-{rank}")
        return start

    def phaseswap_evict_optimizer(self):
        return self.phase_swap.evict(self.optimizer)

    def phaseswap_reload_optimizer(self):
        if self.phase_swap.evicted:
            return self.phase_swap.reload()
        if not self.phase_swap.resident:
            raise RuntimeError("A failed optimizer swap requires native checkpoint recovery")
        return None

    def update_weights(self):
        self._require_resident()
        SparkActor.update_weights(self)
        return super().update_weights()

    def train(self, rollout_id, rollout_data_ref, external_data=None):
        from .hybrid_metrics import record_gaps

        with record_gaps() as gaps:
            super().train(rollout_id, rollout_data_ref, external_data)
        return gaps.arrays()


class JointPublishingActor(SparkPublishingActor):
    # Disk-published sidecars have their own authenticated lifecycle, separate from Slime CUDA IPC.
    update_weights = PublishingActor.update_weights


def validate_placement(args, spark_slots: int, disk_workers: bool) -> None:
    hybrid = spark_slots > 0
    if disk_workers and (not hybrid or args.actor_num_nodes not in (1, 2) or not args.rollout_global_dataset
                         or args.rollout_function_path != "diyrl.generation.hybrid_rollout.collect"):
        raise ValueError("Spark sidecars need one or two colocated learner ranks and the fixed-group collector")
    slime_serves_cuda = hybrid and not disk_workers
    required_gpus = args.actor_num_nodes * args.actor_num_gpus_per_node if slime_serves_cuda else 0
    if (args.offload_train or args.use_critic or args.rollout_num_gpus != required_gpus
            or bool(args.offload_rollout) != slime_serves_cuda
            or (hybrid and (bool(args.colocate) != slime_serves_cuda or args.use_fault_tolerance or args.release_train))):
        raise ValueError("Expected a resident GRPO trainer with the configured CUDA rollout placement")


def train(args) -> None:
    from diyrl.long_context.online import configure

    configure(args)
    spark_slots = int(os.environ.get("DIYRL_SPARK_GENERATION_SLOTS", "0"))
    hybrid = spark_slots > 0
    disk_workers = uses_spark_disk_workers()
    serving_check = PROFILES[os.environ["DIYRL_MODEL"]].serving_check
    validate_placement(args, spark_slots, disk_workers)
    # Slime uses the logical engine count for its HTTP semaphore, separately from GPU placement.
    args.rollout_num_engines = 1
    asynchronous = not synchronous_rollouts() and (hybrid or args.rollout_function_path == "diyrl.generation.rollout.collect")
    atomic_cohort = disk_workers and not asynchronous
    cadence = os.environ.get("DIYRL_CHECKPOINT_CADENCE", "completed-iteration")
    # Replay-only sources inherit the upstream no-op. A real cursor must be saved before lookahead.
    save_dataset = args.rollout_global_dataset and load_function(args.data_source_path).save is not DressageDataSource.save
    # Archived run commands passed the trajectory cap through Ray's environment.
    legacy_slots = os.environ.get("DIYRL_TRAJECTORY_SLOTS")
    if legacy_slots and not any(arg.split("=", 1)[0] == "--sglang-server-concurrency" for arg in sys.argv[1:]):
        args.sglang_server_concurrency = int(legacy_slots)
    args.sglang_router_ip = "127.0.0.1"
    args.save_hf = None
    root = Path(os.environ["LOG_DIR"])
    run = uuid4().hex
    receipt = root / "generation-training.jsonl"
    wandb_metrics = None

    def record(phase: str, started: float, rollout_id: int, **fields) -> None:
        event = {"phase": phase, "rollout_id": rollout_id, "unix_seconds": time(), "seconds": monotonic() - started, **fields}
        with receipt.open("a") as stream:
            stream.write(json.dumps(event) + "\n")
        if wandb_metrics is not None:
            wandb_metrics.phase(event)

    configure_logger()
    ray.init(address="auto")
    if args.actor_num_nodes > 1:
        check_two_sparks(args, resume=os.environ.get("DIYRL_RESUMING") == "1")
    placements = create_placement_groups(args)
    args.diyrl_model = os.environ["DIYRL_MODEL"]
    args.diyrl_rollout_mode = "async" if asynchronous else "sync"
    args.diyrl_spark_adapter = os.environ.get("DIYRL_SPARK_ADAPTER", "disk-sidecar" if disk_workers else "slime-ipc")
    if not hybrid:
        args.diyrl_spark_adapter = "none"
    args.diyrl_spark_slots_per_worker = spark_slots
    args.diyrl_generation_admission = os.environ.get("DIYRL_GENERATION_ADMISSION", "immediate")
    if mac_slots := os.environ.get("DIYRL_MAC_GENERATION_SLOTS"):
        args.diyrl_mac_generation_slots = int(mac_slots)
    args.diyrl_checkpoint_cadence = cadence
    init_tracking(args)
    tracking_run = None
    if args.use_wandb:
        import wandb

        tracking_run = wandb.run
    sparks = None
    joint = None
    completed_joint_actor = None
    metrics = None
    with primary_run_outcome(tracking_run), ExitStack() as resources:
        collector_args = copy(args)
        collector_args.rollout_num_gpus = 0
        manager = create_local_rollout_manager(collector_args, placements["rollout"])

        @resources.callback
        def close_reporters():
            try:
                if metrics:
                    metrics.close()
            finally:
                if wandb_metrics is not None:
                    wandb_metrics.close()

        @resources.callback
        def close_generation():
            if joint:
                joint.close(completed_actor=completed_joint_actor, rollout_id=args.num_rollout, record=record,
                            asynchronous=asynchronous)
            if sparks:
                sparks.close()

        @resources.callback
        def close_rollout_manager():
            try:
                ray.get(manager.dispose.remote(), timeout=30)
            except ray.exceptions.RayError:
                logger.warning("Could not stop the rollout manager cleanly", exc_info=True)
                with suppress(ray.exceptions.RayError):
                    ray.kill(manager, no_restart=True)

        worker_origin = os.environ.get("DIYRL_GENERATION_WORKER")
        token_file = Path(os.environ["DIYRL_GENERATION_TOKEN_FILE"])
        if tracking_run is not None:
            wandb_metrics = GenerationWandB(tracking_run)
            if worker_origin:
                metrics = MacMetricsReporter(tracking_run, worker_origin, token_file)
                metrics.start()
        training_manager = manager
        actor_cls = PublishingActor
        if disk_workers:
            from .joint import JointPhaseSwap

            if serving_check is None:
                raise ValueError("The selected model profile needs a verified disk-sidecar serving setup")
            joint = JointPhaseSwap.from_env(verify_serving_profile=serving_check)
            if len(joint.sparks.origins) != args.actor_num_nodes:
                raise ValueError("Configure one physical generation sidecar for each colocated Spark learner")
            joint.require_idle(0, record)
            actor_cls = JointPublishingActor
        elif hybrid:
            from .spark_pool import SparkPhaseSwap

            sparks = SparkPhaseSwap(spark_slots, manager)
            sparks.start(args, placements["rollout"], record)
            training_manager = sparks.controller
            actor_cls = SparkPublishingActor
        actor, _ = create_training_models(args, placements, training_manager, actor_cls=actor_cls)
        if hybrid:
            actor = PhaseGroup(actor)
            actor.defer_optimizer_reload = (
                (getattr(args, "diyrl_static_context", False) and args.diyrl_budgets.policy != "never")
                or (getattr(args, "diyrl_dp_limits", None) is not None and args.diyrl_dp_limits.policy != "never")
            )
        if args.num_rollout <= args.start_rollout_id:
            raise ValueError("The run must include an iteration after the initialized checkpoint")
        with worker_client(worker_origin or os.environ["DRESSAGE_PROXY_URL"], token_file) as http:
            activation_timeout = float(os.environ["DIYRL_GENERATION_ACTIVATION_TIMEOUT"])
            reference_policy = os.environ.get("DIYRL_EXPECTED_INITIAL_POLICY")
            child_pid = None
            transient_exports = []

            def save_due(rollout_id):
                return checkpoint_due(rollout_id, first=args.start_rollout_id, stop=args.num_rollout,
                                      interval=args.save_interval, cadence=cadence)

            def activate_policy(path, rollout_id, pending):
                version = f"{run}-{rollout_id:06d}"
                more_batches = rollout_id < args.num_rollout
                needs_sparks = more_batches and (pending is None or not ray.wait([pending], timeout=0)[0])
                if joint:
                    return joint.activate(actor, http, path, version, args.sglang_context_length,
                                          activation_timeout, rollout_id, record, asynchronous=asynchronous,
                                          use_sparks=atomic_cohort or needs_sparks, admit=atomic_cohort or more_batches)
                workers = {}
                if sparks and needs_sparks:
                    native_version = str(rollout_id - args.start_rollout_id + 1)
                    workers = sparks.enter_generation(actor, rollout_id, version, native_version, record)
                if not worker_origin:
                    return {"version": version, "workers": workers}
                result = publish(http, path, version, context_length=args.sglang_context_length,
                                 activation_timeout=activation_timeout,
                                 before_activate=(lambda: sparks.drain_mac(rollout_id, record)) if sparks else None)
                verified_mac_status(http, result, serving_check)
                return result

            def publish_policy(rollout_id: int, pending=None) -> None:
                nonlocal child_pid
                start = monotonic()
                path, = (export for export in actor.update_weights() if export is not None)
                if path.name != f"rollout-{rollout_id - 1}":
                    raise RuntimeError("The loaded actor checkpoint disagrees with the rollout cursor")
                record("export", start, rollout_id, path=str(path), cuda_ipc=bool(sparks))
                if rollout_id == args.start_rollout_id and reference_policy:
                    from diyrl.compare import weights

                    start = monotonic()
                    exported = weights(path)
                    if exported != weights(Path(reference_policy)):
                        raise RuntimeError("The loaded policy differs from the reference HF export")
                    record("verify_initial_policy", start, rollout_id, tensors=len(exported), reference=reference_policy)
                # After the last CUDA-only batch, keep the trained export on disk.
                # There is no next learner batch to consume a rebuilt serving pool.
                if worker_origin or rollout_id < args.num_rollout:
                    start = monotonic()
                    result = activate_policy(path, rollout_id, pending)
                    if worker_origin:
                        if child_pid is not None and result["child_pid"] != child_pid:
                            raise RuntimeError("The SGLang process changed during policy publication")
                        child_pid = result["child_pid"]
                    record("publish", start, rollout_id, **result)
                    ready = root / ".published-policy.pending"
                    ready.write_text(json.dumps(result) + "\n")
                    ready.replace(root / "published-policy.json")
                if rollout_id != args.start_rollout_id and os.environ.get("DIYRL_KEEP_ALL_POLICY_EXPORTS") != "1":
                    retire_exports(path, rollout_id - 1, transient_exports, args.save_interval, args.num_rollout - 1,
                                   save_due=save_due)
                if sparks and worker_origin and rollout_id < args.num_rollout:
                    sparks.register_mac(result["version"], int(os.environ["DIYRL_MAC_GENERATION_SLOTS"]))

            def optimize(rollout_id, data):
                start = monotonic()
                rank_metrics = ray.get(actor.async_train(rollout_id, data))
                record("train", start, rollout_id)
                if hybrid:
                    from slime.utils.logging_utils import log
                    from slime.utils.metric_utils import compute_rollout_step

                    from .hybrid_metrics import summarize

                    start = monotonic()
                    gaps, episodes = summarize(rank_metrics)
                    record("hybrid_logprob_gap", start, rollout_id, gaps=gaps, episodes=episodes)
                    step = compute_rollout_step(args, rollout_id)
                    log(args, {"rollout/step": step, **{
                        f"hybrid/logprob_gap/{group}/{statistic}": value
                        for group, result in gaps.items() for statistic, value in result.items()
                    }}, step_key="rollout/step")
                    if wandb_metrics is not None:
                        wandb_metrics.rollouts(step, episodes)

            def save_model(rollout_id):
                start = monotonic()
                actor.save_model(rollout_id, force_sync=save_dataset or rollout_id == args.num_rollout - 1)
                record("save", start, rollout_id, **({"cursor_iteration": rollout_id} if save_dataset else {}))

            def save_cursor(rollout_id):
                ray.get(manager.save.remote(rollout_id))

            def wait(rollout_id, pending):
                start = monotonic()
                data = ray.get(pending)
                record("rollout_wait" if asynchronous else "rollout", start, rollout_id)
                return data

            def prepare_next(rollout_id):
                if not atomic_cohort and (pool := joint or sparks):
                    pool.drain_sparks(rollout_id, record)

            def enter_training(rollout_id):
                if atomic_cohort:
                    joint.enter_training(actor, rollout_id, record)
                elif joint:
                    joint.enter_training_after_drain(actor, rollout_id, record)
                elif sparks:
                    sparks.enter_training(actor, rollout_id, record)

            run_pipelined(
                args.start_rollout_id, args.num_rollout, generate=manager.generate.remote, wait=wait,
                prepare_next=prepare_next, enter_training=enter_training, train_step=optimize, save_due=save_due,
                save_cursor=save_cursor if save_dataset else None, save_model=save_model,
                clear_memory=actor.clear_memory, publish_policy=publish_policy, cancel=ray.cancel,
                prefetch=asynchronous,
            )
            if joint:
                completed_joint_actor = actor


if __name__ == "__main__":
    train(parse_args())
