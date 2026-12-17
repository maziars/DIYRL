import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import httpx
from fastapi import HTTPException

from diyrl.generation.mlx_capacity import Admission, Capacity, plan, private_tokens
from diyrl.generation.worker import CheckpointCache, MacSGLang

GIB = 1 << 30


def turn(rid, length=4096):
    return {"rid": rid, "input_ids": [1, 2], "sampling_params": {"max_new_tokens": length - 2}}


class CapacityTests(unittest.TestCase):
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
