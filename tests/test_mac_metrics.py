import plistlib
import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

from diyrl.mac_metrics import _host_metrics, _worker_metrics


class MacMetricsTests(unittest.TestCase):
    def test_unavailable_gpu_preserves_ram_metrics(self):
        vm_stat = (
            b"Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
            b"Pages free: 100.\nPages occupied by compressor: 10.\nSwapouts: 11.\n"
        )
        sysctl = (
            b"hw.memsize: 16384000\nvm.swapusage: total = 4096.00M  used = 120.50M  free = 3975.50M\n"
            b"kern.memorystatus_vm_pressure_level: 2\n"
        )
        for malformed in (b'<?xml version="1.0"?><plist>', plistlib.dumps([{"PerformanceStatistics": 42}])):
            with self.subTest(malformed=malformed), patch(
                "diyrl.mac_metrics._read", side_effect=[malformed, vm_stat, sysctl],
            ):
                metrics = _host_metrics()
            self.assertIsNone(metrics["gpu_utilization_percent"])
            self.assertEqual(metrics["ram_occupied_percent"], 90)
            self.assertEqual(metrics["ram_compressed_bytes"], 163840)
            self.assertEqual(metrics["swapouts_bytes_total"], 180224)
            self.assertEqual(metrics["swap_used_mib"], 120.50)
            self.assertEqual(metrics["memory_pressure"], "warning")

    def test_worker_header_error_does_not_include_token(self):
        # http.client can include the malformed header in the exception text.
        result = _worker_metrics(urlsplit("http://localhost"), "sample\ncredential")
        self.assertEqual(result, {"worker": None, "worker_status_error": "ValueError"})
