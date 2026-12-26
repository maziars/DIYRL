import asyncio
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch, AsyncMock, Mock

import httpx

from diyrl.generation.protocol import checkpoint_manifest
from diyrl.generation.joint import JointPhaseSwap
from diyrl.generation.spark_disk_pool import SparkDiskPool
from diyrl.generation.spark_worker import SparkWorker, create_app
from diyrl.generation.worker import CheckpointCache


def version(index):
    return f"{'a' * 32}-{index:06d}"


class SparkDiskWorkerTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.worker = SparkWorker("spark-a", CheckpointCache(self.root / "cache"), 512, 16, 80000, 1)
        self.addAsyncCleanup(self.worker.client.aclose)
        self.http = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(self.worker, "test")),
                                      base_url="http://worker", headers={"Authorization": "Bearer test"})
        self.addAsyncCleanup(self.http.aclose)

    async def test_local_native_requests_never_reuse_an_idle_connection(self):
        connections = []

        async def serve(reader, writer):
            connections.append(writer.get_extra_info("peername"))
            try:
                while await reader.readline():
                    while await reader.readline() not in (b"\r\n", b""):
                        pass
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: keep-alive\r\n\r\nOK")
                    await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        async with await asyncio.start_server(serve, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            for _ in range(2):
                response = await self.worker.client.post(f"http://127.0.0.1:{port}/generate")
                self.assertEqual(response.text, "OK")
        self.assertEqual(len(set(connections)), 2)

    def ready(self, index):
        self.worker.version = version(index)
        self.worker.process = SimpleNamespace(pid=123, returncode=None)
        self.worker.receipt = {"version": version(index), "max_context_tokens": 42, "max_input_tokens": 37}

    async def test_old_release_and_replay_cannot_interrupt_new_policy(self):
        self.ready(2)
        stale = await self.http.post("/release", params={"version": version(1)})
        self.assertEqual(stale.status_code, 409)
        self.assertEqual((await self.http.post(f"/policies/{version(1)}/activate")).status_code, 409)
        self.assertEqual((await self.http.get("/status")).json()["version"], version(2))
        self.assertFalse((self.worker.cache.root / version(2) / ".released").exists())

    async def test_second_trainer_cannot_release_an_active_worker(self):
        self.ready(1)
        self.worker.receipt.update(worker_id="spark-a", state="ready", child_pid=123)
        incumbent = (await self.http.get("/status")).json()
        self.assertEqual((await self.http.post("/release")).status_code, 422)
        self.assertEqual((await self.http.get("/status")).json(), incumbent)

        requests = []
        def serve(request):
            requests.append((request.method, request.url.path))
            if request.url.path == "/hybrid/status":
                return httpx.Response(200, json={"workers": {}, "trajectories": 0})
            self.assertEqual(request.url.path, "/status")
            return httpx.Response(200, json=incumbent)

        def client(origin, _token=None):
            return httpx.Client(base_url=origin, transport=httpx.MockTransport(serve))

        pool = SparkDiskPool({"spark-a": "http://spark"}, self.root / "token", 2)
        joint = JointPhaseSwap(pool, client("http://proxy"), "studio", "http://studio", 16, 16,
                               verify_serving_profile=Mock())
        with patch("diyrl.generation.spark_disk_pool.worker_client", client):
            with self.assertRaisesRegex(RuntimeError, "not idle"):
                joint.require_idle(0, Mock())
            joint.close()
            with self.assertRaisesRegex(RuntimeError, "not idle"):
                pool.release()
        self.assertEqual(requests, [("GET", "/hybrid/status"), ("GET", "/status"), ("GET", "/status")])
        self.assertEqual((await self.http.get("/status")).json(), incumbent)

    async def test_worker_verifying_a_checkpoint_is_not_idle(self):
        async with self.worker.lock:
            self.assertEqual((await self.http.get("/status")).json()["state"], "unavailable")
        self.assertEqual((await self.http.get("/status")).json()["state"], "released")

    async def test_cancelled_generation_keeps_slot_until_native_abort(self):
        self.ready(1)
        self.worker.url = "http://native"
        payload = {"rid": "cancelled", "return_logprob": True, "input_ids": [1],
                   "sampling_params": {"max_new_tokens": 1}}
        started, aborting, finish_abort = asyncio.Event(), asyncio.Event(), asyncio.Event()
        async def native(url, *, json):
            if url == "http://native/generate":
                started.set()
                await asyncio.Event().wait()
            self.assertEqual(url, "http://native/abort_request")
            self.assertEqual(json, {"rid": "cancelled"})
            aborting.set()
            await finish_abort.wait()
            return httpx.Response(200, request=httpx.Request("POST", url))

        route = f"/policies/{version(1)}/generate"
        with patch.object(self.worker.client, "post", native):
            request = asyncio.create_task(self.http.post(route, json=payload))
            await asyncio.wait_for(started.wait(), 1)
            request.cancel()
            await asyncio.wait_for(aborting.wait(), 1)
            self.assertEqual((await self.http.post(route, json=payload)).status_code, 409)
            self.assertFalse(self.worker.idle.is_set())
            finish_abort.set()
            with self.assertRaises(asyncio.CancelledError):
                await request
        self.assertTrue(self.worker.idle.is_set())
        self.assertFalse(self.worker.in_flight)

    async def test_timeout_bounds_native_abort_and_preserves_original_error(self):
        self.ready(1)
        self.worker.url = "http://native"
        self.worker.timeout = .025
        payload = {"rid": "timeout", "return_logprob": True, "input_ids": [1],
                   "sampling_params": {"max_new_tokens": 1}}
        aborted = []
        async def native(url, *, json):
            if url.endswith("/abort_request"):
                self.assertIn("timeout", self.worker.in_flight)
                aborted.append(json)
            await asyncio.Event().wait()

        with patch.object(self.worker.client, "post", native), self.assertLogs("diyrl.generation.spark_worker", "WARNING"):
            request = asyncio.create_task(self.worker.generate(version(1), payload))
            done, _ = await asyncio.wait({request}, timeout=1)
            self.assertIn(request, done, "Native abort exceeded the cleanup deadline")
            with self.assertRaises(TimeoutError):
                await request
        self.assertEqual(aborted, [{"rid": "timeout"}])
        self.assertTrue(self.worker.idle.is_set())

    async def test_draining_turn_cannot_late_publish_or_hold_the_next_phase(self):
        self.ready(1)
        self.worker.url = "http://native"
        started, resumed = asyncio.Event(), asyncio.Event()
        async def running(*args, **kwargs):
            started.set()
            await resumed.wait()
            return httpx.Response(200, json={"output_ids": [9], "meta_info": {
                "id": "r", "total_retractions": 0, "finish_reason": {"type": "length"},
                "weight_version": version(1), "prompt_tokens": 1, "output_token_logprobs": [[-.5, 9]]}})
        async def stop():
            self.worker.process = None
            return {"released": True}
        payload = {"rid": "r", "input_ids": [1], "return_logprob": True, "sampling_params": {"max_new_tokens": 1}}
        with patch.object(self.worker.client, "post", running), patch.object(self.worker, "stop", stop):
            request = asyncio.create_task(self.http.post(f"/policies/{version(1)}/generate", json=payload))
            await asyncio.wait_for(started.wait(), 1)
            release = asyncio.create_task(self.http.post("/release", params={"version": version(1)}))
            while not (self.worker.cache.root / version(1) / ".released").exists():
                await asyncio.sleep(0)
            self.assertFalse(release.done())
            resumed.set()
            self.assertEqual((await request).status_code, 409)
            self.assertTrue((await release).json()["released"])
            self.assertFalse(self.worker.in_flight)

    async def test_retention_only_prunes_retired_manifest_files(self):
        source = self.root / "source"
        source.mkdir()
        for name in ["config.json", "tokenizer.json", "model.safetensors"]:
            (source / name).write_text(name)
        for i in range(3):
            manifest = checkpoint_manifest(source, version(i), 262144)
            route = f"/policies/{version(i)}"
            self.assertEqual((await self.http.put(route, json=manifest.model_dump())).status_code, 200)
            for name in manifest.files:
                self.assertEqual((await self.http.put(f"{route}/files/{name}", content=(source / name).read_bytes())).status_code, 204)
            (self.worker.cache.root / version(i) / "user-note").touch()
            result = (await self.http.post("/release", params={"version": version(i)})).json()
            self.assertTrue(result["released"])
            self.assertEqual(result["after"]["serving_process_count"], 0)
        first = self.worker.cache.root / version(0)
        self.assertTrue((first / "user-note").exists())
        self.assertTrue((first / ".released").exists())
        self.assertFalse((first / "model.safetensors").exists())
        for i in (1, 2):
            self.assertTrue((self.worker.cache.root / version(i) / "model.safetensors").exists())
        self.assertEqual((await self.http.put(f"/policies/{version(0)}/files/model.safetensors", content=b"old")).status_code, 409)

    async def test_capacity_rejected_before_native_dispatch(self):
        self.ready(1)
        route = f"/policies/{version(1)}/generate"
        payload = {"rid": "r", "return_logprob": True, "input_ids": [1] * 38, "sampling_params": {"max_new_tokens": 1}}
        with patch.object(self.worker.client, "post", new_callable=AsyncMock) as native:
            self.assertEqual((await self.http.post(route, json=payload)).status_code, 422)
            payload.update(input_ids=[1] * 37, sampling_params={"max_new_tokens": 6})
            self.assertEqual((await self.http.post(route, json=payload)).status_code, 422)
            native.assert_not_awaited()

    async def test_corrupt_checkpoint_fails_closed(self):
        source = self.root / "source"
        source.mkdir()
        for name in ["config.json", "tokenizer.json", "model.safetensors"]:
            (source / name).write_text(name)
        manifest = checkpoint_manifest(source, version(0), 262144)
        await self.http.put(f"/policies/{version(0)}", json=manifest.model_dump())
        with patch("asyncio.create_subprocess_exec", new_callable=AsyncMock) as process:
            self.assertEqual((await self.http.post(f"/policies/{version(0)}/activate")).status_code, 409)
            process.assert_not_awaited()
        self.assertEqual((await self.http.get("/status")).json()["state"], "released")

    def test_controller_rejects_duplicate_origins(self):
        with self.assertRaisesRegex(ValueError, "distinct"):
            SparkDiskPool({"one": "http://spark", "two": "http://spark/"}, self.root / "test-token", 30)
