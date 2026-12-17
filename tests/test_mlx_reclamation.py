from types import SimpleNamespace
import unittest

from diyrl.generation.mlx_reload import _finish_synchronous


class ReclamationTests(unittest.TestCase):
    def test_cleanup_only_after_synchronous_completion(self):
        live = {"finished", "decoding", "other"}
        runner = SimpleNamespace(has_request=live.__contains__, remove_request=live.remove)
        worker = SimpleNamespace(_mlx_runner=runner, _mlx_active_rids=live.copy(),
                                 _req_retraction_count=dict.fromkeys(live, 0))
        scheduler = SimpleNamespace(enable_overlap_mlx=True, tp_worker=worker)
        batch = SimpleNamespace(reqs=[
            SimpleNamespace(rid="finished", finished=lambda: True),
            SimpleNamespace(rid="decoding", finished=lambda: False),
            SimpleNamespace(rid="already_removed", finished=lambda: True),
        ])
        _finish_synchronous(None, scheduler, batch, None)
        self.assertIn("finished", live)
        scheduler.enable_overlap_mlx = False
        for _ in range(2):
            _finish_synchronous(None, scheduler, batch, None)
            self.assertEqual(live, {"decoding", "other"})
            self.assertEqual(worker._mlx_active_rids, live)
            self.assertEqual(set(worker._req_retraction_count), live)
