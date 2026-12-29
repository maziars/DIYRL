import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

from fastapi import HTTPException
import httpx

from diyrl.generation.protocol import checkpoint_manifest, manifest_digest
from diyrl.generation.publish import publish
from diyrl.generation.scheduler import RolloutTarget, TrajectoryScheduler
from diyrl.generation.worker import CheckpointCache, MacSGLang, create_app


RUN = "1" * 32
FIRST = f"{RUN}-000001"
SECOND = f"{RUN}-000002"


def write_checkpoint(root: Path) -> None:
    root.mkdir()
    for name in ("config.json", "tokenizer.json", "model.safetensors"):
        (root / name).write_text(name)


class GenerationWorkerTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.cache = CheckpointCache(self.root / "policies")
        self.worker = MacSGLang(self.cache, Path("python"), 1, 128, 2)
        self.addAsyncCleanup(self.worker.http.aclose)

    def _cached(self, version):
        path = self.cache.root / version
        write_checkpoint(path)
        manifest = checkpoint_manifest(path, version, 128)
        self.cache.begin(manifest)
        return manifest

    async def test_upload_rejects_wrong_bytes_and_conflicting_manifest(self):
        path = self.root / "source"
        write_checkpoint(path)
        manifest = checkpoint_manifest(path, FIRST, 128)
        app = create_app(self.worker, "test-token")
        endpoint = f"/policies/{FIRST}"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://worker",
            headers={"Authorization": "Bearer test-token"},
        ) as http:
            response = await http.put(endpoint, json=manifest.model_dump())
            self.assertEqual(set(response.json()["missing"]), set(manifest.files))
            weight = f"{endpoint}/files/model.safetensors"
            self.assertEqual((await http.put(weight, content=b"X" * 17)).status_code, 422)
            self.assertFalse((self.cache.root / FIRST / "model.safetensors").exists())
            self.assertEqual((await http.put(weight, content=(path / "model.safetensors").read_bytes())).status_code, 204)
            self.assertNotIn("model.safetensors", (await http.put(endpoint, json=manifest.model_dump())).json()["missing"])
            different = manifest.model_dump()
            different["context_length"] = 64
            self.assertEqual((await http.put(endpoint, json=different)).status_code, 409)
            self.assertFalse(list((self.cache.root / FIRST).glob(".upload-*")))

    async def test_stale_cross_run_activation_is_rejected_under_worker_lock(self):
        old, next_run = self._cached(FIRST), self._cached("b"*32 + "-000001")
        self.worker.active = old
        self.worker.process = SimpleNamespace(returncode=None, pid=10)
        self.worker.scheduler_pid = 11
        app = create_app(self.worker, "test-token")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://worker",
                                     headers={"Authorization": "Bearer test-token"}) as http:
            epoch = (await http.get("/status")).json()["activation_epoch"]
            guard = {"X-DIYRL-Activation-Epoch": epoch}
            path = f"/policies/{next_run.version}/activate"
            with patch.object(self.worker, "_reload") as reload:
                result = (await http.post(path, headers=guard)).raise_for_status().json()
                self.assertNotEqual(result["activation_epoch"], epoch)
                same = (await http.post(path, headers=guard)).raise_for_status().json()
                self.assertTrue(same["reused"])
                self.assertEqual(result["activation_epoch"], same["activation_epoch"])
                late = await http.post(f"/policies/{FIRST}/activate", headers=guard)
                self.assertEqual(late.status_code, 409)
                self.assertEqual(self.worker.active, next_run)
                reload.assert_awaited_once()

    async def test_drain_and_cancelled_activation_still_finish_cutover(self):
        old, new = self._cached(FIRST), self._cached(SECOND)
        self.worker.active = old
        self.worker.process = SimpleNamespace(returncode=None, pid=1)
        self.worker.in_flight = 1
        self.worker.idle.clear()
        reloaded = []
        entered, allow = asyncio.Event(), asyncio.Event()

        async def reload(manifest):
            reloaded.append(manifest.version)
            entered.set()
            await allow.wait()

        with (
            patch.object(self.worker, "_reload", reload),
            patch.object(self.worker, "_start") as start,
            patch.object(self.worker, "_stop") as stop,
        ):
            activation = asyncio.create_task(self.worker.activate(new))
            try:
                while not self.worker.activation.locked():
                    await asyncio.sleep(0)
                self.assertFalse(entered.is_set())
                self.worker.in_flight = 0
                self.worker.idle.set()
                await asyncio.wait_for(entered.wait(), 2)
                activation.cancel()
                await asyncio.sleep(0)
                self.assertTrue(self.worker.activation.locked())
                self.assertFalse(activation.done())
            finally:
                allow.set()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(activation, 2)
            self.assertTrue(self.worker.ready)
            self.assertEqual(self.worker.active, new)
            self.assertTrue((await self.worker.activate(new))["reused"])
            self.assertEqual(reloaded, [SECOND])
            self.assertEqual(self.worker.process.pid, 1)
            start.assert_not_awaited()
            stop.assert_not_awaited()

    async def test_ambiguous_reload_fails_closed_without_restarting(self):
        old, new = self._cached(FIRST), self._cached(SECOND)
        self.worker.active = old
        self.worker.process = SimpleNamespace(returncode=None, pid=1)

        with (
            patch.object(self.worker, "_reload", side_effect=httpx.ReadTimeout("lost reload acknowledgement")),
            patch.object(self.worker, "_start") as start,
            patch.object(self.worker, "_stop") as stop,
        ):
            with self.assertLogs("diyrl.generation.worker", level="ERROR"):
                with self.assertRaisesRegex(Exception, "503"):
                    await self.worker.activate(new)
            with self.assertRaisesRegex(Exception, "needs recovery"):
                await self.worker.activate(new)
            start.assert_not_awaited()
            stop.assert_not_awaited()
        self.assertFalse(self.worker.ready)
        self.assertEqual(self.worker.process.pid, 1)

    async def test_refill_and_drain_across_trajectory_policy_versions(self):
        old, new = self._cached(FIRST), self._cached(SECOND)
        self.worker.active = old
        self.worker.process = SimpleNamespace(returncode=None, pid=1)
        self.worker.slots = 2
        self.worker.trajectories = TrajectoryScheduler(2)
        paths = ["/trajectories/alf-" + str(i) * 32 for i in range(4)]
        target = {"run": RUN, "rollout_id": 2}
        native_entered, finish_turn = asyncio.Event(), asyncio.Event()

        async def native(request):
            native_entered.set()
            await finish_turn.wait()
            return httpx.Response(200, json={
                "output_ids": [22],
                "meta_info": {"prompt_tokens": 2, "weight_version": FIRST, "output_token_logprobs": [[-0.25, 22]]},
            })

        async with (
            httpx.AsyncClient(transport=httpx.MockTransport(native)) as native_http,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(app=create_app(self.worker, "test-token")),
                base_url="http://worker", headers={"Authorization": "Bearer test-token"},
            ) as client,
        ):
            self.worker.url = "http://sglang"
            with patch.object(self.worker, "http", native_http), patch.object(self.worker, "_reload") as reload:
                for path in paths[:2]:
                    self.assertEqual((await client.put(path, json=target)).json(), {"version": FIRST})
                self.assertEqual((await client.put(paths[2], json=target)).status_code, 429)
                await client.delete(paths[0])
                self.assertEqual((await client.put(paths[2], json=target)).json(), {"version": FIRST})
                activation = asyncio.create_task(self.worker.activate(new))
                async with asyncio.timeout(2):
                    while not self.worker.activation.locked():
                        await asyncio.sleep(0)
                try:
                    self.assertEqual((await client.put(paths[3], json=target)).status_code, 503)
                    self.assertEqual((await client.put(paths[1], json=target)).json(), {"version": FIRST})
                    turn = asyncio.create_task(client.post(
                        paths[1] + "/generate", json={"rid": "turn-1", "input_ids": [16, 17]},
                    ))
                    await asyncio.wait_for(native_entered.wait(), 2)
                    await client.delete(paths[1])
                    await client.delete(paths[2])
                    self.assertEqual((await client.get("/status")).json()["active_trajectories"], 1)
                    reload.assert_not_awaited()
                finally:
                    finish_turn.set()
                self.assertEqual((await turn).json()["meta_info"]["weight_version"], FIRST)
                result = await asyncio.wait_for(activation, 2)
                self.assertEqual(result["child_pid"], 1)
                self.assertEqual(result["load_mode"], "in_place")
                reload.assert_awaited_once_with(new)
                self.assertEqual((await client.put(paths[3], json=target)).json(), {"version": SECOND})
                self.assertEqual((await client.put(paths[0], json={**target, "rollout_id": 4})).status_code, 409)

    async def test_qwen35_leased_turn_requires_matching_completed_native_response(self):
        self.worker.qwen35_prefill_block = 64
        self.worker.active = self._cached(FIRST)
        self.worker.process = SimpleNamespace(returncode=None)
        self.worker.url = "http://native"
        self.worker.trajectories.acquire("session", RolloutTarget(run=RUN, rollout_id=1), FIRST)
        payload = {"input_ids": [16, 17], "rid": "turn-1"}
        meta = {"prompt_tokens": 2, "weight_version": FIRST, "output_token_logprobs": [[-0.25, 22]]}

        async with httpx.AsyncClient(transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"output_ids": [22], "meta_info": meta})
        )) as native:
            with patch.object(self.worker, "http", native):
                for rid, finish in (("turn-2", {"type": "stop"}), (None, {"type": "length"}),
                                    ("turn-1", {"type": "abort"}), ("turn-1", None)):
                    with self.subTest(rid=rid, finish=finish):
                        meta.update(id=rid, finish_reason=finish)
                        with self.assertLogs("diyrl.generation.worker", "WARNING"), self.assertRaises(HTTPException) as exc:
                            await self.worker.generate_trajectory("session", payload)
                        self.assertEqual(exc.exception.status_code, 502)
                for reason in ("stop", "length"):
                    meta.update(id="turn-1", finish_reason={"type": reason})
                    result = await self.worker.generate_trajectory("session", payload)
                    self.assertEqual(result["meta_info"], meta)
                self.assertTrue(self.worker.idle.is_set())

    async def test_qwen35_policy_scoring_assigns_an_id_when_client_omits_it(self):
        self.worker.qwen35_prefill_block = 64
        self.worker.active = self._cached(FIRST)
        self.worker.process = SimpleNamespace(returncode=None)
        self.worker.url = "http://native"
        payload = {"input_ids": [16, 17]}

        def native_reply(request):
            rid = json.loads(request.content)["rid"]
            return httpx.Response(200, json={"output_ids": [22], "meta_info": {
                "id": rid, "finish_reason": {"type": "stop"}, "prompt_tokens": 2,
                "weight_version": FIRST, "output_token_logprobs": [[-0.25, 22]],
            }})

        async with httpx.AsyncClient(transport=httpx.MockTransport(native_reply)) as native:
            with patch.object(self.worker, "http", native):
                scores = [await self.worker.generate(FIRST, payload) for _ in range(2)]
        ids = [row["meta_info"]["id"] for row in scores]
        self.assertTrue(all(isinstance(rid, str) and rid for rid in ids))
        self.assertNotEqual(*ids)
        self.assertNotIn("rid", payload)

    async def test_abandoned_lease_expires_even_without_http_traffic(self):
        scheduler = TrajectoryScheduler(1, timeout=0.02)
        target = RolloutTarget(run=RUN, rollout_id=1)
        scheduler.acquire("test-session", target, FIRST)
        await asyncio.wait_for(scheduler.wait_idle(), 2)
        self.assertEqual(scheduler.occupied, 0)

    async def test_system_metrics_share_auth_and_keep_status_responsive(self):
        started, release = Event(), Event()

        def sample():
            started.set()
            if not release.wait(timeout=3):
                raise TimeoutError("Sample was not released")
            return {"unix_seconds": 59, "gpu_utilization_percent": None, "ram_occupied_percent": 73}

        app = create_app(self.worker, "test-token")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://mac") as http:
            with patch("diyrl.generation.worker.sample_host", side_effect=sample) as probe:
                self.assertEqual((await http.get("/system/metrics")).status_code, 401)
                probe.assert_not_called()
                http.headers["Authorization"] = "Bearer test-token"
                requests = [asyncio.create_task(http.get("/system/metrics")) for _ in range(2)]
                try:
                    self.assertTrue(await asyncio.to_thread(started.wait, 2))
                    self.assertEqual((await asyncio.wait_for(http.get("/status"), 2)).status_code, 200)
                    self.assertTrue(all(not request.done() for request in requests))
                finally:
                    release.set()
                    results = await asyncio.gather(*requests)
                probe.assert_called_once()
                self.assertEqual(results[0].json(), results[1].json())
                self.assertEqual(results[0].json()["ram_occupied_percent"], 73)
                self.assertEqual(results[0].json()["worker"]["slots"], 1)


class PublicationTest(unittest.TestCase):
    def test_reconciles_lost_prepare_and_activation_replies(self):
        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "files"
            write_checkpoint(path)
            manifest = checkpoint_manifest(path, FIRST, 128)
            calls = []

            def respond(request):
                route = (request.method, request.url.path)
                calls.append(route)
                if route == ("PUT", f"/policies/{FIRST}") and calls.count(route) == 1:
                    raise httpx.ReadError("manifest reply lost", request=request)
                if request.method == "PUT":
                    return httpx.Response(200, json={"missing": []})
                if request.method == "GET":
                    raise httpx.ReadError("status reply lost", request=request)
                if calls.count(route) == 1:
                    raise httpx.ReadError("activation reply lost", request=request)
                return httpx.Response(200, json={
                    "version": FIRST, "manifest_sha256": manifest_digest(manifest), "child_pid": 17,
                })

            with httpx.Client(base_url="http://worker", transport=httpx.MockTransport(respond)) as client:
                result = publish(client, path, FIRST, 128)
            self.assertEqual(result["child_pid"], 17)
            self.assertEqual([method for method, _ in calls], ["PUT", "PUT", "POST", "GET", "POST"])
