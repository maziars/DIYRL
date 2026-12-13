import sys
import unittest
from unittest.mock import Mock, call, patch

from diyrl.gb10.cuda_phaseswap import _rebuild_memory_pool


class GB10KVWakeTests(unittest.TestCase):
    def test_each_wake_uses_current_available_and_resident_memory(self):
        common = Mock()
        common.get_available_gpu_memory.side_effect = [64.5, 48.0]
        torch = Mock()
        torch.cuda.memory_reserved.side_effect = [8 << 30, 9 << 30]
        runner = Mock(device="cuda", gpu_id=0, max_total_num_tokens=8192)
        with patch.dict(sys.modules, {"sglang.srt.utils.common": common, "torch": torch}):
            _rebuild_memory_pool(runner)
            _rebuild_memory_pool(runner)
        self.assertEqual(common.get_available_gpu_memory.call_args_list, [call("cuda", 0)] * 2)
        self.assertEqual(torch.cuda.memory_reserved.call_args_list, [call(0)] * 2)
        self.assertEqual(runner.init_memory_pool.call_args_list, [call(72.5), call(57.0)])

    def test_native_allocation_failure_propagates(self):
        common = Mock()
        common.get_available_gpu_memory.return_value = 1.0
        torch = Mock()
        torch.cuda.memory_reserved.return_value = 8 << 30
        runner = Mock(device="cuda", gpu_id=0)
        runner.init_memory_pool.side_effect = RuntimeError("Not enough memory")
        with patch.dict(sys.modules, {"sglang.srt.utils.common": common, "torch": torch}):
            with self.assertRaisesRegex(RuntimeError, "Not enough memory"):
                _rebuild_memory_pool(runner)
        runner.init_memory_pool.assert_called_once_with(9.0)
