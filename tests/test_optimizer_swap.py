from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from diyrl.gb10.optimizer_swap import OptimizerSwap


def _optimizer(master, first, second):
    return SimpleNamespace(
        optimizer=SimpleNamespace(state={master: {"exp_avg": first, "exp_avg_sq": second}}),
        shard_fp32_from_float16_groups=[[master]],
    )


class OptimizerSwapTests(unittest.TestCase):
    def test_round_trip_preserves_tensor_bytes_and_identity(self):
        master = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        first = torch.arange(6, dtype=torch.bfloat16)
        second = torch.linspace(0.125, 0.75, 6)
        originals = [tensor.clone() for tensor in (master, first, second)]
        optimizer = _optimizer(master, first, second)
        with TemporaryDirectory() as directory:
            swap = OptimizerSwap(Path(directory), stage_bytes=7)
            spilled = swap.evict(optimizer)
            self.assertTrue(swap.evicted)
            self.assertEqual(spilled["bytes"], sum(tensor.nbytes for tensor in originals))
            self.assertTrue(all(tensor.untyped_storage().nbytes() == 0 for tensor in (master, first, second)))

            self.assertTrue(swap.reload()["verified"])
            self.assertTrue(swap.resident)
            self.assertIs(optimizer.shard_fp32_from_float16_groups[0][0], master)
            self.assertFalse(list(Path(directory).iterdir()))
            for restored, original in zip((master, first, second), originals, strict=True):
                self.assertTrue(torch.equal(restored, original))

    def test_disk_capacity_is_checked_before_releasing_any_tensor(self):
        with TemporaryDirectory() as directory:
            master = torch.ones(8)
            swap = OptimizerSwap(Path(directory))
            with patch("diyrl.gb10.optimizer_swap.shutil.disk_usage", return_value=SimpleNamespace(free=0)):
                with self.assertRaisesRegex(RuntimeError, "free bytes"):
                    swap.evict(_optimizer(master, master.clone(), master.clone()))
            self.assertTrue(swap.resident)
            self.assertEqual(master.sum().item(), 8)
            self.assertFalse(list(Path(directory).iterdir()))

    def test_shared_storage_is_rejected_before_mutation(self):
        master, second = torch.zeros(4), torch.zeros(4)
        with TemporaryDirectory() as directory:
            swap = OptimizerSwap(Path(directory))
            with self.assertRaisesRegex(RuntimeError, "shared or non-owning"):
                swap.evict(_optimizer(master, master.view_as(master), second))
            self.assertTrue(swap.resident)
            self.assertEqual(master.untyped_storage().nbytes(), master.nbytes)
            self.assertFalse(list(Path(directory).iterdir()))

    def test_corrupted_spill_cannot_restore_resident_status(self):
        master, first, second = torch.zeros(4), torch.zeros(4), torch.zeros(4)
        with TemporaryDirectory() as directory:
            swap = OptimizerSwap(Path(directory))
            swap.evict(_optimizer(master, first, second))
            spill, = Path(directory).iterdir()
            with spill.open("r+b") as stream:
                stream.write(b"\xff")
            with self.assertRaisesRegex(OSError, "SHA-256"):
                swap.reload()
            self.assertFalse(swap.resident)
            self.assertFalse(spill.exists())
            with self.assertRaisesRegex(RuntimeError, "completed spill"):
                swap.reload()


if __name__ == "__main__":
    unittest.main()
