import unittest

from diyrl.generation.pipeline import run_pipelined


class GenerationPipelineTests(unittest.TestCase):
    def setUp(self):
        self.events = []

    def record(self, name):
        def callback(*args):
            self.events.append((name, *args))
        return callback

    def run_updates(self, first, stop, **overrides):
        def generate(i):
            self.events.append(("generate", i))
            return f"rollout-{i}"

        def wait(i, future):
            self.assertEqual(future, f"rollout-{i}")
            self.events.append(("wait", i))
            return f"batch-{i}"

        run_pipelined(first, stop, **{
            "generate": generate, "wait": wait, "prepare_next": self.record("drain"),
            "enter_training": self.record("restore"), "train_step": self.record("train"),
            "save_due": lambda i: i % 10 == 0 or i == stop - 1,
            "save_cursor": self.record("cursor"), "save_model": self.record("save"),
            "clear_memory": self.record("clear"), "publish_policy": self.record("publish"),
            "cancel": self.record("cancel"), **overrides,
        })

    def test_checkpoint_cursor_precedes_prefetch_and_native_save_follows_training(self):
        self.run_updates(19, 22)
        self.assertEqual(self.events, [
            ("publish", 19, None), ("generate", 19), ("wait", 19), ("drain", 19),
            ("generate", 20), ("restore", 19), ("train", 19, "batch-19"),
            ("clear",), ("publish", 20, "rollout-20"),
            ("wait", 20), ("cursor", 20), ("drain", 20), ("generate", 21),
            ("restore", 20), ("train", 20, "batch-20"), ("save", 20),
            ("clear",), ("publish", 21, "rollout-21"),
            ("wait", 21), ("cursor", 21), ("drain", 21), ("restore", 21),
            ("train", 21, "batch-21"), ("save", 21), ("clear",), ("publish", 22, None),
        ])

    def test_sync_does_not_prefetch_even_over_a_checkpoint(self):
        self.run_updates(20, 22, save_cursor=None, prefetch=False)
        self.assertLess(self.events.index(("publish", 21, None)), self.events.index(("generate", 21)))
        self.assertNotIn(("cursor", 20), self.events)
        self.assertNotIn(("generate", 22), self.events)

    def test_failure_cancels_only_the_outstanding_rollout(self):
        def fail(*args):
            raise RuntimeError("failed stage")

        for stage, expected in (("wait", "rollout-19"), ("train_step", "rollout-20")):
            with self.subTest(stage=stage):
                self.events.clear()
                with self.assertRaisesRegex(RuntimeError, "failed stage"):
                    self.run_updates(19, 22, **{stage: fail})
                self.assertEqual(self.events[-1], ("cancel", expected))
                self.assertFalse(any(event[0] == "save" for event in self.events))

    def test_invalid_range_never_publishes_or_generates(self):
        with self.assertRaisesRegex(ValueError, "learner update"):
            self.run_updates(11, 11)
        self.assertEqual(self.events, [])


if __name__ == "__main__":
    unittest.main()
