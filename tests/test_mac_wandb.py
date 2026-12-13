from pathlib import Path
from threading import Event
import unittest
from unittest.mock import Mock, call, patch

import httpx

from diyrl.generation.mac_wandb import MacMetricsReporter, _wandb_row


class MacWandBTests(unittest.TestCase):
    def test_reports_only_finite_system_and_worker_metrics(self):
        row = _wandb_row({
            "unix_seconds": 101, "gpu_utilization_percent": float("nan"), "ram_occupied_percent": 80,
            "swap_used_mib": float("inf"), "ram_free_bytes": -20, "memory_pressure": "warning",
            "worker": {"in_flight": 7, "slots": 16, "active_trajectories": True, "version": "policy"},
            "host_probe_errors": {"ioreg": "probe error"}, "host": "studio",
        })
        self.assertEqual(row, {
            "mac/system/unix_seconds": 101, "mac/system/ram_occupied_percent": 80,
            "mac/system/memory_pressure_level": 2, "mac/system/in_flight": 7, "mac/system/slots": 16,
        })

    def test_recovers_from_failed_poll_and_skips_repeated_or_late_samples(self):
        run = Mock()
        reporter = MacMetricsReporter(run, "http://mac", Path("token"))
        done = Event()
        calls = []

        def reply(request):
            calls.append(request.url.path)
            if len(calls) == 1:
                raise httpx.ReadTimeout("sensitive detail", request=request)
            if len(calls) == 2:
                return httpx.Response(200, json=[])
            if len(calls) == 5:
                reporter.stop.set()
                done.set()
            return httpx.Response(200, json={
                "unix_seconds": 11 if len(calls) == 5 else 10,
                "gpu_utilization_percent": 42.5,
            })

        client = httpx.Client(transport=httpx.MockTransport(reply), base_url="http://mac")
        with (
            patch("diyrl.generation.mac_wandb.worker_client", return_value=client),
            patch("diyrl.generation.mac_wandb.SAMPLE_INTERVAL", 0),
            self.assertLogs("diyrl.generation.mac_wandb", level="WARNING") as logs,
        ):
            reporter.start()
            try:
                self.assertTrue(done.wait(2))
            finally:
                reporter.close()
        self.assertEqual(calls, ["/system/metrics"] * 5)
        self.assertNotIn("sensitive detail", "\n".join(logs.output))
        self.assertEqual(run.define_metric.call_args_list, [
            call("mac/system/unix_seconds"), call("mac/system/*", step_metric="mac/system/unix_seconds"),
        ])
        run.log.assert_called_once_with({"mac/system/unix_seconds": 10, "mac/system/gpu_utilization_percent": 42.5})

    def test_old_worker_disables_sampling(self):
        run = Mock()
        reporter = MacMetricsReporter(run, "http://mac", Path("token"))
        transport = Mock(return_value=httpx.Response(404))
        with httpx.Client(transport=httpx.MockTransport(transport), base_url="http://mac") as client:
            reporter._poll(client)
        transport.assert_called_once()
        run.define_metric.assert_not_called()
        run.log.assert_not_called()
