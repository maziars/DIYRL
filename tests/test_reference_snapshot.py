from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from diyrl.gb10.reference_snapshot import FrozenReference


class ReferenceSnapshotTests(unittest.TestCase):
    def test_restore_preserves_views_and_raw_bf16_across_switches(self):
        storage = torch.arange(24, dtype=torch.float32).to(torch.bfloat16).view(4, 6)
        weights = {"strided": storage.t()[:, 1:], "empty": torch.empty(0),
                   "scalar": torch.tensor(-0.0), "odd": torch.arange(5, dtype=torch.int8)}
        originals = {k: v.clone() for k, v in weights.items()}
        with TemporaryDirectory() as d:
            ref = FrozenReference(weights, Path(d), block_bytes=5)
            self.addCleanup(ref.close)
            self.assertEqual(ref.size, sum(t.nbytes for t in weights.values()))
            for fill in (19, 27):
                for tensor in weights.values():
                    tensor.fill_(fill)
                ref.restore(dict(reversed(weights.items())))
                for key, original in originals.items():
                    self.assertTrue(torch.equal(weights[key], original), key)
                self.assertTrue(torch.signbit(weights["scalar"]).item())
                self.assertEqual(storage[0, 0].item(), 0)

    def test_layout_change_is_rejected_before_any_copy(self):
        tensors = {"a": torch.ones(2), "b": torch.ones(2)}
        with TemporaryDirectory() as d:
            ref = FrozenReference(tensors, Path(d))
            self.addCleanup(ref.close)
            tensors["a"].zero_()
            with self.assertRaisesRegex(RuntimeError, "names changed"):
                ref.restore({"a": tensors["a"]})
            with self.assertRaisesRegex(RuntimeError, "shape or dtype changed at b"):
                ref.restore({**tensors, "b": tensors["b"].double()})
            self.assertEqual(tensors["a"].sum().item(), 0)

    def test_corruption_prevents_reference_scoring(self):
        tensor = torch.arange(8)
        with TemporaryDirectory() as d:
            ref = FrozenReference({"layer": tensor}, Path(d))
            self.addCleanup(ref.close)
            ref._file.seek(0)
            ref._file.write(b"x")
            with self.assertRaisesRegex(OSError, "SHA-256 mismatch at layer"):
                ref.restore({"layer": tensor})
            ref._file.truncate(8)
            with self.assertRaisesRegex(OSError, "changed size"):
                ref.restore({"layer": tensor})

    def test_live_weights_are_checked_even_if_their_sum_is_unchanged(self):
        tensor = torch.tensor([7, 9], dtype=torch.int32)
        with TemporaryDirectory() as d:
            ref = FrozenReference({"layer": tensor}, Path(d))
            self.addCleanup(ref.close)
            tensor.copy_(tensor.flip(0))
            with self.assertRaisesRegex(RuntimeError, "Live frozen reference SHA-256 mismatch at layer"):
                ref.verify_live({"layer": tensor})
            ref.restore({"layer": tensor})
            self.assertEqual(tensor.tolist(), [7, 9])


class StagedActorTests(unittest.TestCase):
    def test_staged_actor_across_reference_switch_without_masters(self):
        from unittest.mock import Mock
        from diyrl.gb10.virtual_ref import ActorBackup

        backup = ActorBackup.__new__(ActorBackup)
        backup._staged_actor = None
        backup._actor = Mock()
        backup._restore_masters = Mock(side_effect=AssertionError("read evicted FP32 masters"))
        live = torch.tensor([1., -2., 0.25], dtype=torch.bfloat16)
        original = live.clone()
        backup._source_getter = lambda: {"layer": live}
        with TemporaryDirectory() as tmp:
            backup.stage_actor(Path(tmp))
            try:
                live.zero_()
                backup.restore("actor")
                self.assertTrue(torch.equal(live, original))
                backup._actor.restore.assert_called_once_with("actor")
                backup._staged_actor._file.truncate(1)
                with self.assertRaises(OSError):
                    backup.restore("actor")
            finally:
                backup.discard_staged_actor()
            self.assertIsNone(backup._staged_actor)
