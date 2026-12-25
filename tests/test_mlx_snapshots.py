import os
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from diyrl.generation.mlx_capacity import plan
from diyrl.generation.mlx_snapshots import bind, enabled, stats, track


class Radix:
    def __init__(self, evictable):
        self.pool = SimpleNamespace(size=128, available_size=lambda: self.free, _alloc_iter=None)
        self.req_to_token_pool = SimpleNamespace(auxiliary_state_pool=self.pool)
        self.free, self.evictable, self.calls = 0, evictable, []
        bind(None, None, self, None)

    def mamba_evictable_size(self):
        return self.evictable

    def mamba_protected_size(self):
        return self.pool.size - self.free - self.evictable

    def evict_for_alloc(self, params):
        self.calls.append((params.num_tokens, params.mamba_num))
        if self.evictable:
            self.evictable -= 1
            self.free += 1


class SnapshotTest(unittest.TestCase):
    def exercise(self, tree, buffer=None):
        request = SimpleNamespace(kv=SimpleNamespace(mamba_ping_pong_track_buffer=buffer))
        runner = SimpleNamespace(_canonical_step=512, _get_auxiliary_state_pool=lambda: tree.pool)

        def store(_, req, cache, length):
            if req.kv.mamba_ping_pong_track_buffer is None and tree.free:
                tree.free -= 1
                req.kv.mamba_ping_pong_track_buffer = [length]

        module = SimpleNamespace(EvictParams=SimpleNamespace)
        with patch.dict(sys.modules, {"sglang.srt.mem_cache.base_prefix_cache": module}):
            track(store, runner, request, [], 512)
        return request.kv.mamba_ping_pong_track_buffer

    def test_reject_unknown_reclamation_setting(self):
        with patch.dict(os.environ, DIYRL_MLX_SNAPSHOT_RECLAIM="typo"), self.assertRaises(ValueError):
            enabled()

    def test_reclaim_only_the_shortfall(self):
        tree = Radix(7)
        self.assertEqual(self.exercise(tree), [512])
        self.assertEqual(tree.calls, [(0, 1)])
        self.assertEqual(stats(tree.pool, set())["reclaimed"], 1)
        self.assertEqual(stats(tree.pool, set())["protected"], 122)
        self.assertEqual(self.exercise(tree, [3]), [3])
        self.assertEqual(len(tree.calls), 1)

    def test_no_victim_no_publication(self):
        tree = Radix(0)
        self.assertIsNone(self.exercise(tree))
        self.assertEqual(stats(tree.pool, set())["skipped"], 1)
        self.assertEqual(tree.calls, [])
        tree.pool._alloc_iter = iter([])
        tree.evictable = 4
        self.assertIsNone(self.exercise(tree))
        self.assertEqual(tree.calls, [])

    def test_extra_slots_are_charged_to_automatic_capacity(self):
        params = dict(available=206 << 30, metal=240 << 30, weights=9 << 30, recycle=4 << 30,
                      context=262144, slots=32)
        self.assertEqual(plan(**params), plan(**params, recurrent_slots=128))
        large = plan(**params, recurrent_slots=256)
        self.assertLess(large.private, plan(**params).private)
        self.assertLess(large.shared, plan(**params).shared)
        with self.assertRaises(ValueError):
            plan(**params, recurrent_slots=64)
