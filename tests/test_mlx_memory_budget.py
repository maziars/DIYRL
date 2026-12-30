"""CPU-only checks of the explicit combined plan and worker-reported startup sizing."""

import asyncio
from contextlib import AsyncExitStack
from dataclasses import asdict
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from diyrl.generation import mlx_capacity as mc
from diyrl.generation import worker as api
from diyrl.generation.protocol import checkpoint_manifest


GIB = 1 << 30
POOLS = mc.Capacity(2_097_152, 1_055_750)
PROFILE = dict(available=int(218.94*GIB), metal=240*GIB, weights=8_411_557_504,
               recycle=8*GIB, slots=64, context=66_560)
RESERVE = 16*GIB
REQUIRED = 231_580_458_240
FLAGS = dict(qwen35_prefill_block=512, finish_pool_writes=True,
             shared_kv_tokens=POOLS.shared, private_kv_tokens=POOLS.private)


def combined(*, limit=None, reserve=RESERVE, **overrides):
    return mc.plan(**{**PROFILE, "requested": POOLS, **overrides}, memory_budget=mc.MemoryBudget(reserve, limit))


class CombinedMemoryTests(unittest.TestCase):
    def test_total_check_replaces_only_the_explicit_auto_ceiling(self):
        auto = mc.plan(**PROFILE)
        self.assertEqual(auto.private, 1_025_521)
        self.assertIsNone(auto.estimate)
        with self.assertRaisesRegex(ValueError, "private KV exceeds"):
            mc.plan(**PROFILE, requested=POOLS)
        chosen = combined()
        self.assertEqual(chosen, POOLS)
        self.assertEqual(chosen.estimate.required_bytes, REQUIRED)
        self.assertEqual(chosen.estimate.recurrent_bytes, 320*51_511_296)
        self.assertEqual(chosen.estimate.weight_copies_bytes, 2*PROFILE["weights"])
        self.assertEqual(chosen.estimate.shared_bytes, 64*GIB)
        self.assertEqual(chosen.estimate.private_bytes, POOLS.private * 32768)
        self.assertEqual(chosen.estimate.transient_bytes, 2*POOLS.private * 32768)
        self.assertEqual(chosen.estimate.reserve_bytes, RESERVE)
        self.assertEqual(chosen.estimate.recycle_bytes, 8*GIB)
        self.assertEqual(chosen.estimate.usable_bytes, PROFILE["available"])

    def test_exact_boundary_of_each_independent_ceiling(self):
        for key in ("available", "metal", "limit"):
            for delta in (-1, 0, 1):
                with self.subTest(key=key, delta=delta):
                    knobs = {key: REQUIRED+delta}
                    if delta < 0:
                        with self.assertRaisesRegex(ValueError, "shortfall_bytes=1"):
                            combined(**knobs)
                    else:
                        profile = combined(**knobs)
                        self.assertEqual(profile.estimate.usable_bytes, REQUIRED+delta)
                        self.assertEqual(profile, POOLS)

    def test_all_reservations_are_charged_even_with_small_pools(self):
        for field, change, expected in (
            ("weights", 1, 2), ("recurrent_slots", 257, 51_511_296), ("recycle", 9*GIB, GIB),
            ("reserve", RESERVE + 1, 1), ("requested", mc.Capacity(POOLS.shared, POOLS.private+1), 3*32768),
            ("requested", mc.Capacity(POOLS.shared+512, POOLS.private), 512*32768),
        ):
            with self.subTest(field=field):
                if field == "weights":
                    change += PROFILE["weights"]
                result = combined(available=235*GIB, **{field: change})
                self.assertEqual(result.estimate.required_bytes, REQUIRED+expected)
        with self.assertRaisesRegex(ValueError, "Insufficient MLX memory"):
            combined(requested=mc.Capacity(131072, 131072), reserve=210*GIB)
        with self.assertRaisesRegex(ValueError, "four recurrent"):
            combined(recurrent_slots=255)

    def test_invalid_or_incompatible_options_never_reach_native_startup(self):
        for value in (-.01, "-1e-10", float("nan"), "inf", 1e300, True, "unknown"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                mc.gib_bytes(value, "test")
        self.assertEqual(mc.gib_bytes(".5", "test"), GIB//2)
        self.assertEqual(mc.gib_bytes("0", "test"), 0)
        self.assertEqual(mc.MemoryBudget().reserve, 24*GIB)
        for reserve, limit in ((-1, 1), (False, 1), (0, 0), (0, -1), (1, 1.5)):
            with self.assertRaises(ValueError):
                mc.MemoryBudget(reserve, limit)
        with self.assertRaisesRegex(ValueError, "explicit"):
            combined(requested=None)
        for pair in (mc.Capacity(2_097_151, POOLS.private), mc.Capacity(65_536, POOLS.private),
                     mc.Capacity(POOLS.shared, 65536), mc.Capacity(POOLS.shared, 9_000_000)):
            with self.assertRaises(ValueError):
                combined(requested=pair)
        with TemporaryDirectory() as d:
            for invalid in (dict(shared_kv_tokens=None), dict(private_kv_tokens=None),
                            dict(shared_kv_tokens=None, private_kv_tokens=None), dict(qwen35_prefill_block=None),
                            dict(auto_kv_token_cap=655360), dict(max_total_tokens=POOLS.shared),
                            dict(finish_pool_writes=False), dict(kv_budget_gib=0), dict(kv_reserve_gib=float("nan"))):
                with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                    api.MacSGLang(api.CheckpointCache(Path(d)), Path("python"), 64, 66560, 1200,
                                  **{**FLAGS, "kv_reserve_gib": 16, **invalid})


class WorkerBudgetTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "v1"
        self.path.mkdir()
        (self.path / "model.safetensors").write_bytes(b"test")
        (self.path / "tokenizer.json").write_text("{}")
        self.config = dict(mc._LAYOUT, model_type="qwen3_5_text", hidden_size=2560, dtype="bfloat16")
        (self.path / "config.json").write_text(json.dumps(self.config))
        self.worker = api.MacSGLang(api.CheckpointCache(self.root), Path("python"), 64, 66560, 1200,
                                    kv_budget_gib=220, kv_reserve_gib=16, **FLAGS)
        self.addAsyncCleanup(self.worker.http.aclose)
        self.manifest = SimpleNamespace(version="v1", context_length=66560)
        self.query = patch("diyrl.generation.mlx_capacity.subprocess.check_output",
                           return_value=f"{230*GIB} {240*GIB}")
        self.launch = AsyncMock(side_effect=OSError("stop before launch"))

    async def test_cli_selects_joint_preflight_only_with_explicit_flags(self):
        args = ["diyrl.generation.worker", "--checkpoint-cache", str(self.root),
                "--token-file", str(self.path / "tokenizer.json"), "--sglang-python", "python",
                "--max-total-tokens", "auto", "--slots", "64", "--context-length", "66560",
                "--qwen35-prefill-block", "512", "--finish-pool-writes",
                "--shared-kv-tokens", "2097152", "--private-kv-tokens", "1055750"]
        for extra, expected in (([], None), (["--kv-reserve-gib", "16"], mc.MemoryBudget(RESERVE)),
                                (["--kv-budget-gib", "219.5"], mc.MemoryBudget(limit=int(219.5*GIB)))):
            with (patch.object(sys, "argv", args + extra), patch.object(api.uvicorn, "run"),
                  patch.object(api, "create_app") as make, patch.object(api, "logger")):
                api.main()
            controller = make.call_args.args[0]
            try:
                self.assertEqual(controller.requested_capacity, POOLS)
                self.assertEqual(controller.memory_budget, expected)
                self.assertTrue(controller.finish_pool_writes)
            finally:
                await controller.http.aclose()

    async def test_profile_shape_recycle_and_smaller_manifest(self):
        with self.query, patch("asyncio.create_subprocess_exec", self.launch):
            for changes in (dict(dtype="float32"), dict(num_hidden_layers=28), dict(quantization_config={})):
                (self.path/"config.json").write_text(json.dumps({**self.config, **changes}))
                with self.assertRaises(ValueError):
                    await self.worker._start(self.manifest)
            (self.path/"config.json").write_text(json.dumps(self.config))
            with patch.dict(os.environ, SGLANG_MLX_CACHE_LIMIT_GB="nan"), self.assertRaisesRegex(
                    ValueError, "SGLANG_MLX_CACHE_LIMIT_GB"):
                await self.worker._start(self.manifest)
            with self.assertRaisesRegex(ValueError, "Shared KV"):
                await self.worker._start(SimpleNamespace(version="v1", context_length=8192))
            self.launch.assert_not_called()

    async def test_live_capacity_is_checked_and_reported_and_private_fifo_still_applies(self):
        with (self.query, patch("asyncio.create_subprocess_exec", self.launch),
              patch.dict(os.environ, SGLANG_MLX_CACHE_LIMIT_GB="8"), self.assertLogs(api.logger, "INFO") as log):
            with self.assertRaisesRegex(OSError, "stop before launch"):
                await self.worker._start(self.manifest)
        self.assertEqual(self.launch.call_args.kwargs["env"]["SGLANG_MLX_CACHE_LIMIT_GB"], "8")
        self.assertIn("required_bytes", " ".join(log.output))
        probe = dict(pid=7, reload=True, reclaim=True, prefill_block=512, decode_width=64, slots=64,
                     max_input_tokens=66554, max_context_tokens=66559, max_total_tokens=POOLS.shared,
                     pool_write_barrier=True, snapshots=dict(installed=True, enabled=True, capacity=256))
        with patch.object(self.worker.http, "get", AsyncMock(return_value=httpx.Response(
             200, request=httpx.Request("GET", "http://test"), json={"internal_states": [{"diyrl_mlx":probe}]}))):
            await self.worker._plugin_pid()
        self.worker.process = SimpleNamespace(returncode=None, pid=1)
        self.worker.active = checkpoint_manifest(self.path, "a"*32+"-000001", 66560)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api.create_app(self.worker, "fixture")),
                                     base_url="http://test", headers={"Authorization":"Bearer fixture"}) as http:
            data = (await http.get("/status")).raise_for_status().json()
        self.assertEqual(data["startup_memory"], asdict(self.worker.capacity.estimate))
        self.assertEqual(data["startup_memory"]["usable_bytes"], 220*GIB)
        self.assertEqual(data["startup_memory"]["recycle_bytes"], 8*GIB)
        self.assertEqual(data["active_token_budget"], POOLS.private)
        self.assertEqual(data["max_total_tokens"], POOLS.shared)
        self.assertTrue(data["pool_write_barrier"])
        queue = self.worker.admission
        def turn(i, length):
            return dict(rid=str(i), input_ids=[1], sampling_params=dict(max_new_tokens=length-1))
        order = []
        async def enter(i, length):
            async with queue.reserve(turn(i, length)):
                order.append(i)
        async with AsyncExitStack() as stack:
            for i in range(8):
                await stack.enter_async_context(queue.reserve(turn(i, 65537)))
            big = asyncio.create_task(enter(8, 65537))
            await asyncio.sleep(0)
            small = asyncio.create_task(enter(9, 4096))
            await asyncio.sleep(0)
            self.assertFalse(big.done() or small.done())
        await asyncio.wait_for(asyncio.gather(big, small), 1)
        self.assertEqual(order, [8, 9])
