"""Drive the synchronous publisher through the real ASGI proxy on a separate event loop."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import unittest
from unittest.mock import Mock

from fastapi import FastAPI
import httpx

from diyrl.generation.hybrid_pool import HybridRouterClient, add_hybrid_routes
from diyrl.generation.joint import JointPhaseSwap
from diyrl.generation.protocol import Manifest, manifest_digest
from diyrl.generation.wandb_metrics import phase_metrics


RUN = "e"*32


class JointPublicationTests(unittest.IsolatedAsyncioTestCase):
    async def setup_phase(self, nodes=2):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = Path(scratch.name)
        for file in ("config.json", "tokenizer.json", "weights.safetensors"):
            (self.path / file).write_text("fixture")
        self.pause = None
        self.busy = threading.Event()
        self.unblock = threading.Event()
        self.addCleanup(self.unblock.set)
        self.events = []
        self.probes = []
        self.sent = []
        self.lose_acks = 0
        self.bad_probe = None
        self.wait_for_spark = False
        self.studio = "http://studio.test"
        self.epoch = "initial"
        self.sparks = Mock(origins={name: f"http://{name}.test" for name in ("a", "b")[:nodes]}, target=None)
        self.sparks.require_idle.return_value = {name: {"slots": 16} for name in self.sparks.origins}
        self.sparks.begin_activation.side_effect = lambda manifest: setattr(self.sparks, "target", manifest.version)
        self.sparks.prepare_worker.side_effect = self.activate_spark
        self.sparks.release.side_effect = self.release
        self.actor = Mock()
        self.actor.phaseswap_evict.return_value = [{}]*nodes
        self.actor.phaseswap_reload.return_value = [{}]*nodes
        self.pool = HybridRouterClient(self.studio, "test", individual_admission=True,
                                       cohort_origins={**self.sparks.origins, "studio": self.studio},
                                       joint_slots={"mac": 9, "cuda": 3})
        self.addAsyncCleanup(self.pool.close)
        app = FastAPI()
        add_hybrid_routes(app, self.pool)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app))
        self.addAsyncCleanup(self.client.aclose)
        self.loop = asyncio.get_running_loop()
        self.http = httpx.Client(base_url=self.studio, transport=httpx.MockTransport(self.worker_request))
        self.addCleanup(self.http.close)
        proxy = httpx.Client(base_url="http://proxy.test", transport=httpx.MockTransport(self.proxy_request))
        self.addCleanup(proxy.close)
        self.driver = JointPhaseSwap(self.sparks, proxy, "studio", self.studio, 9, 3,
                                     verify_serving_profile=lambda *_: None, joint_admission=True)
        await asyncio.to_thread(self.driver.require_idle, 0, self.record)

    def record(self, phase, started, rollout_id, **fields):
        self.events.append(dict(phase=phase, rollout_id=rollout_id, **fields))

    def proxy_request(self, req):
        future = asyncio.run_coroutine_threadsafe(self.client.request(
            req.method, str(req.url), content=req.content, headers={"Authorization": "Bearer test",
                                                                    "Content-Type": "application/json"}), self.loop)
        response = future.result(6)
        if req.method == "PUT":
            self.assertEqual(req.url.path, "/hybrid/publication")
            self.sent.append(req.content)
            self.assertEqual(response.status_code, 200, response.text)
            if self.lose_acks:
                self.lose_acks -= 1
                raise httpx.ReadError("lost response", request=req)
        return httpx.Response(response.status_code, content=response.content)

    def activate_spark(self, name, path, manifest, deadline):
        return dict(worker_id=name, native_version=manifest.version, version=manifest.version, slots=16,
                    manifest_sha256=manifest_digest(manifest), url=self.sparks.origins[name], child_pid=70,
                    max_context_tokens=1022, max_input_tokens=1017)

    def release(self):
        self.sparks.target = None
        return {name: dict(worker_id=name, state="released", child_pid=None, after={"serving_process_count": 0})
                for name in self.sparks.origins}

    def worker_request(self, req):
        path = req.url.path
        if req.method == "PUT":
            self.manifest = Manifest.model_validate_json(req.content)
            return httpx.Response(200, json={"missing": []})
        if path == "/status" and self.epoch == "initial":
            return httpx.Response(200, json={"worker_id":"studio","activation_epoch":self.epoch})
        if path == "/status" or path.endswith("/activate"):
            if path.endswith("/activate"):
                self.assertEqual(req.headers["X-DIYRL-Activation-Epoch"], self.epoch)
                self.epoch = self.manifest.version
            return httpx.Response(200, json=dict(worker_id="studio", version=self.manifest.version, child_pid=31,
                activation_epoch=self.epoch,
                scheduler_pid=32, slots=16, weight_reload="in_place", context_length=2048, max_input_tokens=2041,
                max_context_tokens=2046, manifest_sha256=manifest_digest(self.manifest)))
        self.assertTrue(path.endswith("/generate"))
        name = req.url.host.split(".")[0]
        self.probes.append(name)
        if name == "studio" and self.wait_for_spark:
            self.assertTrue(self.busy.wait(2), "Expected a Spark activation in progress")
        if name == self.pause:
            self.busy.set()
            self.unblock.wait(5)
        policy = "wrong" if name == self.bad_probe else path.split("/")[2]
        return httpx.Response(200, json={"output_ids": [17], "meta_info": {
            "weight_version": policy, "prompt_tokens": 2, "output_token_logprobs": [[-0.5, 17, None]]}})

    async def activate(self, step=32, *, timeout=5, **options):
        return await asyncio.to_thread(self.driver.activate, self.actor, self.http, self.path,
                                        f"{RUN}-{step:06d}", 2048, timeout, step, self.record,
                                        asynchronous=True, **options)

    async def check_order(self, pause, nodes):
        await self.setup_phase(nodes)
        self.pause = pause
        self.lose_acks = 1
        task = asyncio.create_task(self.activate())
        try:
            self.assertTrue(await asyncio.to_thread(self.busy.wait, 2))
            async with asyncio.timeout(2):
                while len(self.probes) < nodes+1:
                    await asyncio.sleep(.01)
            self.assertFalse(self.pool.workers or self.sent)
        finally:
            self.unblock.set()
        await task
        self.assertEqual(len(self.sent), 2)
        self.assertEqual(self.sent[0], self.sent[1])
        self.assertCountEqual(self.probes, self.pool.workers)
        event, = (e for e in self.events if e["phase"] == "joint_admission")
        self.assertEqual(event["physical_workers"], nodes+1)
        self.assertEqual(set(event["hold_seconds"]), set(self.pool.workers))
        self.assertIn("generation/phase/joint_admission/max_hold_seconds", phase_metrics(event))
        await asyncio.to_thread(self.driver.drain_sparks, 32, self.record)
        self.assertTrue(self.pool.workers["studio"].accepting)
        self.driver.enter_training_after_drain(self.actor, 32, self.record)
        self.actor.phaseswap_reload.assert_called_once()

    async def test_sparks_ready_first_and_retry_lost_success(self):
        await self.check_order("studio", 2)

    async def test_studio_ready_first_with_one_spark(self):
        await self.check_order("a", 1)

    async def test_only_caller_decides_whether_completed_prefetch_needs_sparks(self):
        await self.setup_phase()
        await self.activate(use_sparks=False)
        self.assertEqual(list(self.pool.workers), ["studio"])
        self.actor.phaseswap_evict.assert_not_called()
        self.sparks.prepare_worker.assert_not_called()
        # A separate exact-version consumer can still request the whole fleet.
        await self.activate(33, use_sparks=True, admit=True)
        self.assertEqual(set(self.pool.workers), {"studio", "a", "b"})
        await asyncio.to_thread(self.driver.drain_sparks, 33, self.record)
        self.driver.enter_training_after_drain(self.actor, 33, self.record)
        await self.activate(34, use_sparks=False, admit=False)
        self.assertEqual(len(self.sent), 2)
        self.assertFalse(any(w.accepting for w in self.pool.workers.values()))
        self.actor.phaseswap_evict.assert_called_once()

    async def test_wrong_probe_never_opens_a_partial_set(self):
        await self.setup_phase()
        self.bad_probe = "b"
        with self.assertRaisesRegex(ValueError, "Unexpected SGLang"):
            await self.activate()
        self.assertFalse(self.sent or self.pool.workers)
        self.assertIn("b", self.events[-1]["missing"])

    async def test_probe_deadline_cannot_publish_after_caller_gives_up(self):
        await self.setup_phase()
        self.pause = "a"
        try:
            with self.assertRaises(TimeoutError):
                await asyncio.wait_for(self.activate(timeout=.12), 1)
        finally:
            self.unblock.set()
        await asyncio.sleep(.05)
        self.assertFalse(self.sent or self.pool.workers)

    async def test_reconcile_two_lost_acknowledgements_without_republishing(self):
        await self.setup_phase(1)
        self.lose_acks = 2
        await self.activate()
        self.assertEqual(len(self.sent), 2)
        self.assertEqual(self.sent[0], self.sent[1])
        self.assertEqual(len(self.probes), 2)
        self.assertEqual(self.driver.publication_id, self.pool.publications.receipt["publication_id"])

    async def test_failed_studio_cannot_lose_ownership_of_delayed_spark(self):
        await self.setup_phase(1)
        original = self.activate_spark
        def delay(*args):
            self.busy.set()
            self.unblock.wait(3)
            return original(*args)
        self.sparks.prepare_worker.side_effect = delay
        self.wait_for_spark = True
        self.bad_probe = "studio"
        try:
            with self.assertRaises(ValueError):
                await self.activate()
            self.assertTrue(self.busy.is_set())
            await asyncio.to_thread(self.driver.close, asynchronous=True)
            self.sparks.release.assert_called_once()
        finally:
            self.unblock.set()
        await asyncio.sleep(.05)
        self.assertFalse(self.sent or self.pool.workers or self.sparks.target)
        self.sparks.confirm_activation.assert_not_called()

    async def test_expected_router_layout_checked_before_eviction(self):
        await self.setup_phase()
        self.driver.smg_mac_addresses = 4
        with self.assertRaisesRegex(RuntimeError, "address count"):
            await asyncio.to_thread(self.driver.require_idle, 1, self.record)
        self.actor.phaseswap_evict.assert_not_called()

    async def test_proxy_adopts_the_verified_sidecar_dispatch_epoch(self):
        await self.setup_phase(1)
        def guarded(name, path, manifest, deadline):
            return {**self.activate_spark(name, path, manifest, deadline), "dispatch_epoch": "d"*32}
        self.sparks.prepare_worker.side_effect = guarded
        await self.activate()
        self.assertEqual(self.pool.workers["a"].ready.dispatch_epoch, "d"*32)
        self.assertIsNone(self.pool.workers["studio"].ready.dispatch_epoch)
        self.assertEqual(self.pool.status()["workers"]["a"]["dispatch_epoch"], "d"*32)
        await asyncio.to_thread(self.driver.drain_sparks, 32, self.record)
        drained = next(e for e in self.events if e["phase"]=="spark_drain")
        self.assertEqual(phase_metrics(drained)["generation/phase/spark_drain/spark_dispatch/fenced_before_dispatch"], 0)
        for field in ("attempted", "read_errors"):
            self.assertEqual(
                phase_metrics(drained)[f"generation/phase/spark_drain/spark_dispatch/{field}"],
                drained["result"]["spark_dispatch"][field],
            )
