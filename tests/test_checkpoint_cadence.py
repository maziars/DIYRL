from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from diyrl.generation.pipeline import CHECKPOINT_CADENCES, checkpoint_due, run_pipelined


class CheckpointCadenceTests(unittest.TestCase):
    def test_numbering_after_resume_off_the_save_boundary(self):
        first, stop = 15, 35
        expected = {"completed-iteration": [20, 30, 34], "job-local": [24, 34],
                    "slime-zero-based": [19, 29, 34]}
        for convention in CHECKPOINT_CADENCES:
            with self.subTest(convention=convention):
                due = partial(checkpoint_due, first=first, stop=stop, interval=10, cadence=convention)
                self.assertEqual([i for i in range(first, stop) if due(i)], expected[convention])

    def test_historical_aligned_job_continues_on_absolute_cadence(self):
        for restored in (10, 100):
            first, stop = restored + 1, restored + 25
            for cadence in ("completed-iteration", "job-local"):
                due = partial(checkpoint_due, first=first, stop=stop, interval=10, cadence=cadence)
                self.assertEqual([i for i in range(first, stop) if due(i)],
                                 [restored + 10, restored + 20, stop - 1])
        self.assertFalse(checkpoint_due(5, first=4, stop=6, interval=None))
        with self.assertRaisesRegex(ValueError, "checkpoint cadence"):
            checkpoint_due(5, first=4, stop=6, interval=2, cadence="invalid")

    def test_sync_native_checkpoints_and_retained_exports_share_convention(self):
        from diyrl.generation.publish import retire_exports

        first, stop = 15, 35
        due = partial(checkpoint_due, first=first, stop=stop, interval=10, cadence="slime-zero-based")
        checkpoints = []
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            transient = []

            def publish(next_iteration, pending):
                self.assertIsNone(pending)
                i = next_iteration - 1
                path = root / f"rollout-{i}"
                path.mkdir()
                retire_exports(path, i, transient, 10, stop - 1, save_due=due)

            run_pipelined(first, stop, prefetch=False, generate=lambda i: i, wait=lambda i, future: future,
                          prepare_next=lambda i: None, enter_training=lambda i: None, train_step=self.assertEqual,
                          save_model=checkpoints.append, save_due=due, publish_policy=publish, cancel=self.fail)
            self.assertEqual(checkpoints, [19, 29, 34])
            self.assertEqual({p.name for p in root.iterdir()}, {"rollout-19", "rollout-29", "rollout-33", "rollout-34"})
