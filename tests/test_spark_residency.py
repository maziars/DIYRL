"""Persistent CUDA engine safety at both sides of the training boundary."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, Mock, patch

from fastapi import HTTPException
import httpx

from diyrl.gb10.cuda_phaseswap import STATE_KEY
from diyrl.generation.joint import JointPhaseSwap
from diyrl.generation.protocol import checkpoint_manifest
from diyrl.generation.spark_disk_pool import SparkDiskPool
from diyrl.generation.spark_worker import SparkWorker
from diyrl.generation.worker import CheckpointCache


FIRST = "a"*32 + "-000001"
NEXT = "a"*32 + "-000002"


class ResidentWorkerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cache = CheckpointCache(Path(tmp.name))
        self.worker = w = SparkWorker("a", cache, 512, 16, 80000, 5, keep_alive=True)
        await w.client.aclose()
        w.url = "http://native"
        w.process = SimpleNamespace(pid=12, returncode=None)
        w.version = FIRST
        w.receipt = dict(version=FIRST, scheduler_pid=15, kv_bytes=1024, native_settings={"context_length": 4096})
        self.calls = []
        self.released = 1024
        self.pid = 15
        self.success = True
        self.restored = False
        w.client = httpx.AsyncClient(transport=httpx.MockTransport(self.serve))
        self.addAsyncCleanup(w.client.aclose)
        self.before = patch("diyrl.generation.spark_worker.memory", return_value={"serving_process_count": 2})
        self.before.start()
        self.addCleanup(self.before.stop)
        w.stop = AsyncMock()
        directory = cache.root / NEXT
        directory.mkdir()
        for file in ("model.safetensors", "config.json", "tokenizer.json"):
            (directory / file).write_bytes(b"test")
        cache.begin(checkpoint_manifest(directory, NEXT, 4096))

    def serve(self, req):
        import json

        path = req.url.path
        self.calls.append(path)
        if path == "/server_info":
            phase = dict(state="released", pid=15, released_bytes=self.released, kv_bytes=0)
            if self.restored:
                phase.update(state="ready", pid=self.pid, kv_bytes=2048)
            return httpx.Response(200, json=dict(
                weight_version=NEXT, version="0.5.9", device="cuda", dtype="bfloat16",
                attention_backend="triton", enable_deterministic_inference=False, cuda_graph_bs=[16],
                disable_cuda_graph_padding=False, disable_cuda_graph=False, disable_radix_cache=False,
                weight_loader_disable_mmap=True, chunked_prefill_size=512, prefill_max_requests=1,
                mamba_scheduler_strategy="no_buffer", enable_multimodal=False, context_length=4096,
                triton_attention_num_kv_splits=8, max_total_tokens=80000,
                internal_states=[{STATE_KEY: phase, "diyrl_static_kv_splits": True, "diyrl_capture_bs": [16],
                                  "diyrl_max_kv_splits": 8, "effective_max_running_requests_per_dp": 16,
                                                       "memory_usage": {"token_capacity": 80000}}]))
        if path == "/update_weights_from_disk":
            args = json.loads(req.content)
            self.assertTrue(args["flush_cache"])
            self.assertEqual(args["weight_version"], NEXT)
            return httpx.Response(200, json={"success": self.success})
        if path == "/resume_memory_occupation":
            self.restored = True
        elif path == "/model_info":
            return httpx.Response(200, json={"weight_version": NEXT, "model_path": str(self.worker.cache.root / NEXT)})
        elif path == "/generate":
            return httpx.Response(200, json={"output_ids": [5, 6], "meta_info": {"weight_version": NEXT,
                "prompt_tokens": 2, "total_retractions": 0, "output_token_logprobs": [[-1., 5, None], [-2., 6, None]]}})
        else:
            self.assertEqual(path, "/release_memory_occupation")
        return httpx.Response(200, json={})

    async def test_park_fences_old_policy_and_resume_verifies_new_one(self):
        w = self.worker
        receipt = await w.park(FIRST)
        self.assertEqual(receipt["released_bytes"], 1024)
        self.assertEqual(w.status()["state"], "parked")
        self.assertEqual(await w.park(FIRST), receipt)
        with self.assertRaises(HTTPException):
            await w.generate(FIRST, {})
        with self.assertRaises(HTTPException):
            await w.activate(FIRST)
        with self.assertRaises(HTTPException):
            await w.activate("b"*32 + "-000003")
        result = await w.activate(NEXT)
        self.assertEqual((result["child_pid"], result["scheduler_pid"], result["load_mode"]), (12, 15, "in_place"))
        self.assertEqual(self.calls, ["/release_memory_occupation", "/server_info", "/update_weights_from_disk",
                                      "/resume_memory_occupation", "/model_info", "/generate", "/server_info"])
        with self.assertRaises(HTTPException):
            await w.release(FIRST)
        self.assertEqual(w.status()["version"], NEXT)
        w.stop.assert_not_awaited()

    async def test_reject_inflight_or_incomplete_release(self):
        self.worker.in_flight.add("turn")
        with self.assertRaises(HTTPException):
            await self.worker.park(FIRST)
        self.assertFalse(self.calls)
        self.worker.in_flight.clear()
        self.released -= 1
        with self.assertRaisesRegex(RuntimeError, "complete cache"):
            await self.worker.park(FIRST)
        self.worker.stop.assert_awaited_once()

    async def test_failed_reload_never_wakes(self):
        await self.worker.park(FIRST)
        self.success = False
        with self.assertRaisesRegex(RuntimeError, "rejected"):
            await self.worker.activate(NEXT)
        self.assertNotIn("/resume_memory_occupation", self.calls)
        self.worker.stop.assert_awaited_once()

    async def test_changed_scheduler_is_rejected(self):
        await self.worker.park(FIRST)
        self.pid += 1
        with self.assertRaisesRegex(RuntimeError, "scheduler identity"):
            await self.worker.activate(NEXT)
        self.worker.stop.assert_awaited_once()


class TrainingBoundaryTests(unittest.TestCase):
    def test_no_optimizer_restore_on_partial_park(self):
        pool = SparkDiskPool({"a": "http://a", "b": "http://b"}, Path("token"), 10)
        pool.target, pool.keep_alive = FIRST, True
        pool.engines = {"a": (1, 2), "b": (1, 2)}

        def post(request):
            self.assertEqual(request.url.path, "/park")
            return httpx.Response(200, json=dict(worker_id=request.url.host, state="parked",
                in_flight=0, kv_bytes=0, released_bytes=123 if request.url.host == "a" else 0,
                child_pid=1, scheduler_pid=2, retired_version=FIRST))

        def client(origin, _token):
            return httpx.Client(base_url=origin, transport=httpx.MockTransport(post))

        actor = Mock(defer_optimizer_reload=False)
        joint = JointPhaseSwap(pool, Mock(), None, None, 0, 16, verify_serving_profile=Mock())
        with patch("diyrl.generation.spark_disk_pool.worker_client", client), self.assertRaisesRegex(RuntimeError, "cache release"):
            joint.enter_training_after_drain(actor, 1, Mock())
        actor.phaseswap_reload.assert_not_called()
        self.assertEqual(pool.target, FIRST)

    def test_mixed_lifecycles_fail_before_first_publication(self):
        pool = SparkDiskPool({"a": "http://a", "b": "http://b"}, Path("token"), 10)

        def status(request):
            self.assertEqual((request.method, request.url.path), ("GET", "/status"))
            return httpx.Response(200, json=dict(worker_id=request.url.host, state="released",
                child_pid=None, version=None, in_flight=0, keep_alive=request.url.host == "a"))

        with patch("diyrl.generation.spark_disk_pool.worker_client",
                   lambda url, _: httpx.Client(base_url=url, transport=httpx.MockTransport(status))):
            with self.assertRaisesRegex(RuntimeError, "same engine lifecycle"):
                pool.require_idle()
        self.assertIsNone(pool.target)

    def test_terminal_close_stops_parked_engines_on_both_schedules(self):
        for asynchronous in (False, True):
            with self.subTest(asynchronous=asynchronous):
                pool = Mock(origins={"a": "http://a"}, target=None, parked=FIRST, keep_alive=True)
                pool.release.return_value = {
                    "a": dict(worker_id="a", state="released", child_pid=None, after={"serving_process_count": 0})
                }
                routing, record, actor = Mock(), Mock(), Mock()
                joint = JointPhaseSwap(pool, routing, "studio", "http://studio", 16, 16, verify_serving_profile=Mock())
                joint.close(completed_actor=actor, rollout_id=1, record=record, asynchronous=asynchronous)
                pool.release.assert_called_once_with()
                actor.phaseswap_reload.assert_not_called()
                routing.close.assert_called_once_with()
                self.assertEqual(record.call_args.args[0], "spark_process_release")
                self.assertTrue(record.call_args.kwargs["terminal"])

    def test_failed_partial_wake_only_releases_owned_versions(self):
        pool = SparkDiskPool({"a": "http://a", "b": "http://b"}, Path("token"), 10)
        pool.keep_alive, pool.target, pool.parked = True, NEXT, FIRST
        attempts = {"a": [], "b": []}

        def release(request):
            host = request.url.host
            self.assertEqual(request.url.path, "/release")
            version = request.url.params["version"]
            attempts[host].append(version)
            if host == "b" and version == NEXT:
                return httpx.Response(409)
            return httpx.Response(200, json=dict(worker_id=host, state="released",
                child_pid=None, after={"serving_process_count": 0}))

        with patch("diyrl.generation.spark_disk_pool.worker_client",
                   lambda url, _: httpx.Client(base_url=url, transport=httpx.MockTransport(release))):
            pool.close()
        self.assertEqual(attempts, {"a": [NEXT], "b": [NEXT, FIRST]})
        self.assertIsNone(pool.target)
        self.assertIsNone(pool.parked)
