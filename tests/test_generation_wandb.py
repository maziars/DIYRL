from contextlib import ExitStack, nullcontext
from importlib.util import find_spec
import os
import sys
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, call, patch

from diyrl.generation.wandb_metrics import GenerationWandB, phase_metrics, primary_run_outcome


class GenerationWandBTest(unittest.TestCase):
    def test_primary_reports_outcome_after_teardown(self):
        for failure in (None, "training", "teardown"):
            with self.subTest(failure=failure):
                order = Mock()
                if failure == "teardown":
                    order.release.side_effect = RuntimeError(failure)
                with self.assertRaisesRegex(RuntimeError, failure) if failure else nullcontext():
                    with primary_run_outcome(order.run), ExitStack() as resources:
                        resources.callback(order.release)
                        if failure == "training":
                            raise RuntimeError(failure)
                self.assertEqual(order.mock_calls, [call.release(), call.run.finish(exit_code=int(bool(failure)))])

    def test_wandb_failure_during_close_preserves_training_exception(self):
        run = Mock()
        run.finish.side_effect = OSError("tracking failure")
        error = RuntimeError("training failure")
        with self.assertLogs("diyrl.generation.wandb_metrics", level="ERROR"):
            with self.assertRaises(RuntimeError) as raised:
                with primary_run_outcome(run):
                    raise error
        self.assertIs(raised.exception, error)
        run.finish.assert_called_once_with(exit_code=1)

    def test_primary_explicit_exit_and_disabled_tracking(self):
        for code, expected in ((None, 0), (0, 0), (7, 7), ("startup failed", 1)):
            with self.subTest(code=code):
                run = Mock()
                with self.assertRaises(SystemExit):
                    with primary_run_outcome(run):
                        raise SystemExit(code)
                run.finish.assert_called_once_with(exit_code=expected)
        with self.assertRaises(KeyboardInterrupt):
            with primary_run_outcome(None):
                raise KeyboardInterrupt()

    @unittest.skipUnless(find_spec("megatron") and find_spec("ray"), "requires the Spark trainer's Megatron and Ray")
    def test_driver_reports_failure_during_manager_startup(self):
        import wandb
        from diyrl.generation import trainer
        from diyrl.profiles import QWEN3

        args = SimpleNamespace(actor_num_nodes=1, context_parallel_size=1, use_wandb=True, rollout_global_dataset=False,
                               rollout_function_path="diyrl.generation.rollout.collect")
        env = {"DIYRL_MODEL": QWEN3, "DIYRL_SPARK_GENERATION_SLOTS": "0", "DIYRL_ROLLOUT_SCHEDULE": "sync",
               "DIYRL_SPARK_ADAPTER": "none", "LOG_DIR": "."}
        with ExitStack() as setup:
            setup.enter_context(patch.dict(os.environ, env))
            run = setup.enter_context(patch.object(wandb, "run"))
            for target in ("validate_placement", "configure_logger", "init_tracking"):
                setup.enter_context(patch.object(trainer, target))
            setup.enter_context(patch.object(trainer.ray, "init"))
            setup.enter_context(patch.object(trainer, "create_placement_groups", return_value={"rollout": None}))
            setup.enter_context(patch.object(trainer, "create_local_rollout_manager", side_effect=RuntimeError("setup")))
            with self.assertRaisesRegex(RuntimeError, "setup"):
                trainer.train(args)
            run.finish.assert_called_once_with(exit_code=1)

    def test_phase_mirrors_numeric_diagnostics(self):
        row = phase_metrics({
            "phase": "spark_kv_release", "rollout_id": 61, "seconds": 0.4, "unix_seconds": 10,
            "engines": [{"hostname": "spark-a", "pid": 21, "kv_bytes": 0, "released_bytes": 512,
                         "mem_available_before_bytes": 1024, "mem_available_bytes": 1536,
                         "url": "http://private", "value": 9}],
            "path": "/private/weights",
        })
        prefix = "generation/phase/spark_kv_release"
        self.assertEqual(row, {
            "generation/phase/rollout_id": 61, f"{prefix}/seconds": 0.4, f"{prefix}/unix_seconds": 10,
            f"{prefix}/engine/spark-a/pid": 21, f"{prefix}/engine/spark-a/kv_bytes": 0,
            f"{prefix}/engine/spark-a/released_bytes": 512, f"{prefix}/engine/spark-a/mem_available_before_bytes": 1024,
            f"{prefix}/engine/spark-a/mem_available_bytes": 1536,
        })

    def test_published_slots_distinguish_routing_limits_from_native_capacity(self):
        event = {"phase": "cohort_publish", "rollout_id": 11, "studio": {"routing_slots": 16},
                 "workers": {"spark-a": {"slots": 16, "routing_slots": 4}}}
        row = phase_metrics(event)
        prefix = "generation/phase/cohort_publish"
        self.assertEqual(row[f"{prefix}/studio/routing_slots"], 16)
        self.assertEqual(row[f"{prefix}/worker/spark-a/slots"], 16)
        self.assertEqual(row[f"{prefix}/worker/spark-a/routing_slots"], 4)

    def test_router_status_keeps_routing_counts_out_of_private_fields(self):
        for phase in ("cohort_drain", "spark_drain", "mac_pool_drain"):
            payload = {"router": {"actor": 24, "capacity_waits": 3, "admission_seconds": 2.5, "private": 9}}
            fields = payload if phase == "cohort_drain" else {"result": payload}
            metrics = phase_metrics({"phase": phase, "rollout_id": 12, **fields})
            prefix = f"generation/phase/{phase}/router"
            self.assertEqual(metrics[f"{prefix}/actor"], 24)
            self.assertEqual(metrics[f"{prefix}/capacity_waits"], 3)
            self.assertEqual(metrics[f"{prefix}/admission_seconds"], 2.5)
            self.assertNotIn(f"{prefix}/private", metrics)

    def test_drain_reports_only_numeric_lease_metrics_for_both_schedules(self):
        cleanup = {"retries": 2, "recovered": 1, "unresolved": 0, "pending": 0,
                   "peak_pending": 3, "loop_lag_max_seconds": 5.2,
                   "inline_confirmed": 16, "inline_fallbacks": 2, "reconciled": 1}
        payload = {"lease_cleanup": {**cleanup, "session": "private", "request_id": 123}}
        for phase, fields in (("cohort_drain", payload), ("mac_pool_drain", {"result": payload})):
            row = phase_metrics({"phase": phase, "rollout_id": 12, **fields})
            prefix = f"generation/phase/{phase}/lease_cleanup"
            self.assertEqual(row, {"generation/phase/rollout_id": 12,
                                   **{f"{prefix}/{key}": value for key, value in cleanup.items()}})

    def test_new_episode_table_per_update_uses_existing_run(self):
        run, table = Mock(), Mock(side_effect=[object(), object()])
        tracking = GenerationWandB(run)
        tracking.phase({"phase": "train", "rollout_id": 101, "seconds": 3})
        with patch.dict(sys.modules, {"wandb": SimpleNamespace(Table=table)}):
            tracking.rollouts(101, [{"trajectory_id": 9, "backend": "mac", "tokens": 0}])
            tracking.rollouts(102, [{"trajectory_id": 10, "backend": "dgx", "tokens": 2, "mean_abs": 0.1}])
            tracking.close()
        self.assertEqual(run.define_metric.call_args_list, [
            call("generation/phase/rollout_id"),
            call("generation/phase/*", step_metric="generation/phase/rollout_id"),
            call("hybrid/*", step_metric="rollout/step"),
        ])
        self.assertEqual(table.call_count, 2)
        self.assertEqual(table.call_args_list[0].kwargs["data"][0][:5], [101, 9, "mac", 0, None])
        self.assertEqual(table.call_args_list[1].kwargs["data"][0][:5], [102, 10, "dgx", 2, 0.1])
        self.assertEqual([entry.args[0].get("rollout/step") for entry in run.log.call_args_list], [None, 101, 102])
        self.assertTrue(all(not entry.kwargs for entry in run.log.call_args_list))

    def test_logging_failure_does_not_interrupt_the_driver(self):
        run = Mock()
        run.log.side_effect = RuntimeError("diagnostic details")
        tracking = GenerationWandB(run)
        event = {"phase": "train", "rollout_id": 1, "seconds": 1}
        with self.assertLogs("diyrl.generation.wandb_metrics", level="WARNING") as logs:
            tracking.phase(event)
            tracking.phase(event)
            tracking.close()
        self.assertEqual(len(logs.output), 1)
        self.assertNotIn("diagnostic details", logs.output[0])

    def test_next_phase_can_proceed_while_wandb_is_busy(self):
        entered, release = Event(), Event()

        def log(_row):
            entered.set()
            if not release.wait(timeout=3):
                raise TimeoutError("Unreleased test logger")

        run = Mock()
        run.log.side_effect = log
        tracking = GenerationWandB(run)
        try:
            tracking.phase({"phase": "export", "rollout_id": 101, "seconds": 1})
            self.assertTrue(entered.wait(timeout=2))
            tracking.phase({"phase": "train", "rollout_id": 101, "seconds": 2})
            self.assertEqual(run.log.call_count, 1)
        finally:
            release.set()
            tracking.close()
        self.assertEqual(run.log.call_count, 2)
