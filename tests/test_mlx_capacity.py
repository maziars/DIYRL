import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from fastapi import HTTPException

from diyrl.generation.mlx_capacity import Admission, Capacity, plan, private_tokens
from diyrl.generation.worker import CheckpointCache, MacSGLang

GIB = 1 << 30


def turn(rid, length=4096):
    return {"rid": rid, "input_ids": [1, 2], "sampling_params": {"max_new_tokens": length - 2}}


class CapacityTests(unittest.TestCase):
    def test_cap_is_per_pool_and_never_increases_either_budget(self):
        for profile, expected in (
            (Capacity(1_124_352, 1_124_718), Capacity(655360, 655360)),
            (Capacity(589824, 701234), Capacity(589824, 655360)),
            (Capacity(655360, 570000), Capacity(655360, 570000)),
        ):
            self.assertEqual(profile.capped(655360, 66560), expected)
        for cap in (0, -512, 65536, 66560, 131071, 655360.0, True):
            with self.subTest(cap=cap), self.assertRaises(ValueError):
                Capacity(1_124_352, 1_124_718).capped(cap, 66560)
        # A 65,536-token window fits in the smaller private allocation.
        self.assertEqual(Capacity(131072, 131072).capped(65536, 65536), Capacity(65536, 65536))

    def test_cap_requires_the_automatic_hybrid_profile(self):
        with TemporaryDirectory() as root:
            for block, fixed in ((None, None), (512, 655360)):
                with self.assertRaisesRegex(ValueError, "automatic KV cap requires"):
                    MacSGLang(CheckpointCache(Path(root)), Path("python"), 32, 66560, 1200,
                              qwen35_prefill_block=block, max_total_tokens=fixed, auto_kv_token_cap=655360)

    def test_memory_accounts_for_hardware_reload_and_per_request_buffers(self):
        params = {"available": 206*GIB, "metal": 240*GIB, "weights": 9*GIB, "recycle": 4*GIB, "context": 262144, "slots": 32}
        large = plan(**params)
        self.assertEqual(large.shared % 512, 0)
        self.assertGreaterEqual(large.private, 32*16384)
        self.assertLess(large.private, 32*32768)
        self.assertLess(large.private, 32*262144)
        for key, value in [("available", 128), ("metal", 128), ("weights", 11), ("recycle", 8)]:
            self.assertLess(plan(**{**params, key: value*GIB}).shared, large.shared)
        self.assertGreater(plan(**{**params, "slots": 16}).shared, large.shared)
        self.assertEqual(plan(**{**params, "context": 8192}).shared, 8192*32)
        with self.assertRaisesRegex(ValueError, "one full context"):
            plan(**{**params, "available": 48*GIB})
        self.assertEqual([private_tokens(n) for n in (1, 4096, 4097, 36864)], [4096, 4096, 8192, 65536])


class AdmissionTests(unittest.IsolatedAsyncioTestCase):
    async def test_capped_worker_launch_readback_and_private_admission(self):
        from diyrl.generation.mlx_reload import POOL_WRITES_ENV

        with TemporaryDirectory() as root:
            worker = MacSGLang(CheckpointCache(Path(root)), Path("python"), 64, 66560, 1200,
                               qwen35_prefill_block=512, finish_pool_writes=True, auto_kv_token_cap=655360)
            self.addAsyncCleanup(worker.http.aclose)
            manifest = SimpleNamespace(version="v1", context_length=66560)
            (Path(root) / manifest.version).mkdir()
            # Stop before spawning anything. Capture only the calculated server settings.
            launch = AsyncMock(side_effect=OSError("stop before launch"))
            with (patch("diyrl.generation.worker.check_model"),
                  patch("diyrl.generation.mlx_capacity.profile", return_value=Capacity(1124352,1124718)),
                  patch("asyncio.create_subprocess_exec", launch)):
                with self.assertRaisesRegex(OSError, "stop before launch"):
                    await worker._start(manifest)
            flags = launch.call_args.args
            self.assertEqual(flags[flags.index("--max-total-tokens") + 1], "655360")
            self.assertEqual(launch.call_args.kwargs["env"][POOL_WRITES_ENV], "1")
            self.assertEqual(worker.capacity, Capacity(655360, 655360))
            status = dict(pid=2, reload=True, reclaim=True, max_input_tokens=66558, max_context_tokens=66559,
                          prefill_block=512, decode_width=64, pool_write_barrier=True, slots=64,
                          snapshots=dict(installed=True, enabled=True, capacity=256), max_total_tokens=655360)
            with patch.object(worker.http, "get", AsyncMock(return_value=httpx.Response(
                200, request=httpx.Request("GET", "http://native.test"),
                json={"internal_states": [{"diyrl_mlx": status}]},
            ))):
                self.assertEqual(await worker._plugin_pid(), 2)
            self.assertEqual(worker.admission.capacity.private, 655360)
            self.assertEqual(worker.native_profile["active_token_budget"], 655360)
            self.assertTrue(worker.native_profile["pool_write_barrier"])

    async def test_explicit_shared_pool_and_private_limit_reach_different_owners(self):
        with TemporaryDirectory() as root:
            worker = MacSGLang(CheckpointCache(Path(root)), Path("python"), 64, 66560, 1200,
                               qwen35_prefill_block=512, finish_pool_writes=True,
                               shared_kv_tokens=2_097_152, private_kv_tokens=1_055_750)
            self.addAsyncCleanup(worker.http.aclose)
            manifest = SimpleNamespace(version="v1", context_length=66560)
            (Path(root) / manifest.version).mkdir()
            launch = AsyncMock(side_effect=OSError("stop before launch"))
            with (patch("diyrl.generation.worker.check_model"),
                  patch("diyrl.generation.mlx_capacity.profile", side_effect=lambda *a, requested, memory_budget: requested),
                  patch("asyncio.create_subprocess_exec", launch)):
                with self.assertRaisesRegex(OSError, "stop before launch"):
                    await worker._start(manifest)
            args = launch.call_args.args
            self.assertEqual(args[args.index("--max-total-tokens")+1], "2097152")
            plugin = dict(pid=7, reload=True, reclaim=True, prefill_block=512, decode_width=64, slots=64,
                          max_input_tokens=66554, max_context_tokens=66559, max_total_tokens=2_097_152,
                          pool_write_barrier=True, snapshots=dict(installed=True, enabled=True, capacity=256))
            with patch.object(worker.http, "get", AsyncMock(return_value=httpx.Response(
                200, request=httpx.Request("GET", "http://native.test"),
                json={"internal_states": [{"diyrl_mlx": plugin}]},
            ))):
                await worker._plugin_pid()
            self.assertEqual(worker.admission.capacity, Capacity(2_097_152, 1_055_750))
            self.assertEqual(worker.native_profile["active_token_budget"], 1_055_750)

    async def test_real_lengths_control_admission_and_waiter_cancellation(self):
        gate = Admission(Capacity(8192, 8192), 4, 8185, 8190)
        entered = []

        async def run(payload):
            async with gate.reserve(payload):
                entered.append(payload["rid"])

        async with gate.reserve(turn("a")):
            await run(turn("b"))
            long = asyncio.create_task(run(turn("long", 4097)))
            short = asyncio.create_task(run(turn("short")))
            await asyncio.sleep(0)
            self.assertEqual(entered, ["b"])
            self.assertTrue(gate.cancel_waiter("long"))
            with self.assertRaisesRegex(HTTPException, "aborted"):
                await long
            await asyncio.wait_for(short, 1)
            self.assertEqual(entered, ["b", "short"])
            pending = asyncio.create_task(run(turn("cancelled", 4097)))
            await asyncio.sleep(0)
            pending.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await pending
            with self.assertRaisesRegex(HTTPException, "Duplicate"):
                await run(turn("a"))
        await asyncio.wait_for(run(turn("long", 8190)), 1)
        for invalid in (turn("x", 8191), {**turn("x"), "input_ids": [1]*8186, "sampling_params": {}},
                        {**turn("x"), "stream": True}, {**turn("x"), "input_ids": [[1], [2]]},
                        {**turn("x"), "sampling_params": {"n": 2}}):
            with self.assertRaises(HTTPException):
                await run(invalid)

    async def test_failed_connection_does_not_consume_private_cache(self):
        with TemporaryDirectory() as tmp:
            w = MacSGLang(CheckpointCache(Path(tmp)), Path("python"), 1, 8192, 1, qwen35_prefill_block=512)
            await w.http.aclose()
            w.process = SimpleNamespace(returncode=None)
            w.active = SimpleNamespace(version="policy")
            w.admission = Admission(Capacity(8192, 8192), 1, 8185, 8190)
            w.url = "http://native"
            for failure in (httpx.ConnectError, httpx.ConnectTimeout, httpx.PoolTimeout):
                def refuse(request, error=failure):
                    self.assertEqual(request.url.path, "/generate")
                    raise error("test connection failure")

                async with httpx.AsyncClient(transport=httpx.MockTransport(refuse)) as w.http:
                    with self.assertRaises(HTTPException) as caught:
                        await w.generate("policy", turn("retry", 8190))
                    self.assertEqual(caught.exception.status_code, 502)
                    self.assertFalse(w.admission.unconfirmed)
                    self.assertTrue(w.idle.is_set())

    async def test_timeout_retains_only_dispatched_work_and_counts_queue_toward_drain(self):
        with TemporaryDirectory() as tmp:
            w = MacSGLang(CheckpointCache(Path(tmp)), Path("python"), 2, 8192, .1, qwen35_prefill_block=512)
            await w.http.aclose()
            w.process = SimpleNamespace(returncode=None)
            w.active = SimpleNamespace(version="policy")
            w.admission = Admission(Capacity(8192, 8192), 2, 8185, 8190)
            w.url = "http://native"
            calls = []

            async def handler(request):
                calls.append(request.url.path)
                if request.url.path == "/generate":
                    await asyncio.Event().wait()
                return httpx.Response(200, json={})

            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as w.http:
                dispatched = asyncio.create_task(w.generate("policy", turn("dispatched", 8190)))
                queued = asyncio.create_task(w.generate("policy", turn("queued")))
                await asyncio.sleep(0)
                self.assertFalse(w.idle.is_set())
                self.assertEqual(w.in_flight, 2)
                for task in (dispatched, queued):
                    with self.assertRaises(HTTPException) as error:
                        await task
                    self.assertEqual(error.exception.status_code, 504)
                self.assertTrue(w.idle.is_set())
                self.assertEqual(calls, ["/generate", "/abort_request"])
                self.assertEqual(w.admission.unconfirmed, {"dispatched"})


class AsymmetricBudgetTests(unittest.TestCase):
    def test_asymmetric_shared_growth_keeps_private_admission_and_checks_memory(self):
        parameters = dict(available=232*GIB, metal=240*GIB, weights=8_411_557_504, recycle=4*GIB,
                          slots=64, context=66560)
        requested = Capacity(2_097_152, 1_055_750)
        self.assertLess(plan(**parameters).shared, requested.shared)
        self.assertEqual(plan(**parameters, requested=requested), requested)
        self.assertEqual(plan(**parameters, requested=Capacity(655360, 655360)), Capacity(655360, 655360))
        for field in ("available", "metal"):
            with self.assertRaisesRegex(ValueError, "Insufficient memory"):
                plan(**{**parameters, field: 219*GIB}, requested=requested)
        with self.assertRaisesRegex(ValueError, "private KV exceeds"):
            plan(**parameters, requested=Capacity(2_097_152, 2_097_152))
        for invalid in (Capacity(2_097_153, 1_055_750), Capacity(2_097_152, 65536),
                        Capacity(64000, 1_055_750), Capacity(2_097_152, True)):
            with self.assertRaises(ValueError):
                plan(**parameters, requested=invalid)

    def test_unsafe_or_partial_overrides_rejected(self):
        with TemporaryDirectory() as root:
            cache = CheckpointCache(Path(root))
            settings = dict(qwen35_prefill_block=512, finish_pool_writes=True, shared_kv_tokens=2_097_152,
                            private_kv_tokens=1_055_750)
            for invalid in (dict(finish_pool_writes=False), dict(shared_kv_tokens=None), dict(private_kv_tokens=None),
                            dict(auto_kv_token_cap=655360), dict(max_total_tokens=2_097_152)):
                with self.assertRaises(ValueError):
                    MacSGLang(cache, Path("python"), 64, 66560, 1200, **{**settings, **invalid})
