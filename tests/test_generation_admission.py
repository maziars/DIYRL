"""Async publication controls, including a paused real SMG registry with live TITO sessions."""

import asyncio
from importlib.metadata import PackageNotFoundError, version
import json
import socket
from time import time
from types import SimpleNamespace
import unittest

from fastapi import FastAPI, HTTPException
import httpx

from diyrl.generation.admission import Publication
from diyrl.generation.hybrid_pool import HybridRouterClient, add_hybrid_routes
from diyrl.generation.scheduler import RolloutTarget
from diyrl.generation.smg import SharedRouter


RUN = "a" * 32
SLOTS = {"cuda": 2, "mac": 1}
try:
    HAS_ROUTER = version("sglang-router") == "0.3.2"
except PackageNotFoundError:
    HAS_ROUTER = False


class PublicationTests(unittest.IsolatedAsyncioTestCase):
    async def setup_pool(self, sparks=2, *, smg=False, addresses=1):
        self.calls = []
        self.leases = set()
        self.entered = asyncio.Event()
        self.resume = asyncio.Event()
        self.resume.set()
        self.origins = {name: f"http://{name}.test" for name in ("mac", "a", "b")[:sparks + 1]}
        self.router = None
        if smg:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                self.router = SharedRouter(SimpleNamespace(
                    router_port=sock.getsockname()[1], router_cache_threshold=.75, router_balance_abs_threshold=8,
                    router_balance_rel_threshold=1.25, trajectory_timeout=60, smg_mac_addresses=addresses,
                ))
            await self.router.start()
        self.pool = HybridRouterClient(
            self.origins["mac"], "fixture", cohort_origins=self.origins, individual_admission=True,
            shared_router=self.router, joint_slots=SLOTS, transport=httpx.MockTransport(self.controller),
            admission_timeout=4, release_after_turn=True,
        )
        self.addAsyncCleanup(self.pool.close)
        app = FastAPI()
        add_hybrid_routes(app, self.pool)
        self.http = httpx.AsyncClient(base_url="http://test/hybrid/", transport=httpx.ASGITransport(app=app),
                                      headers={"Authorization": "Bearer fixture"})
        self.addAsyncCleanup(self.http.aclose)

    async def controller(self, request):
        path = request.url.path
        if request.method == "PUT":
            self.assertNotIn(path, self.leases)
            self.leases.add(path)
            return httpx.Response(200, json={"version": self.pool.publications.receipt["version"]})
        if request.method == "DELETE":
            self.leases.remove(path)
            return httpx.Response(204)
        self.assertTrue(path.endswith("/generate"))
        params = json.loads(request.content)
        rid = params["rid"]
        self.assertNotIn(rid, [row[0] for row in self.calls])
        host = request.url.host.split(".")[0]
        policy = self.pool.workers[host].ready.version
        if host == "mac":
            self.assertIn(path.removesuffix("/generate"), self.leases)
        self.calls.append((rid, host, policy))
        self.entered.set()
        await self.resume.wait()
        return httpx.Response(200, json={"text": "x", "output_ids": [9], "meta_info": {
            "id": rid, "weight_version": policy, "prompt_tokens": len(params["input_ids"]),
            "output_token_logprobs": [[-.125, 9, None]], "cached_tokens": 0,
            "finish_reason": {"type": "length", "length": 1}}})

    def plan(self, step=10, *, sparks=True):
        current = self.pool.publications.receipt
        policy = f"{RUN}-{step:06d}"
        workers = {}
        for i, (name, origin) in enumerate(self.origins.items()):
            if sparks or name == "mac":
                backend = "mac" if name == "mac" else "cuda"
                workers[name] = dict(backend=backend, url=origin, slots=SLOTS[backend], version=policy,
                                     native_version=policy, max_input_tokens=2 if name == "mac" else 10,
                                     max_context_tokens=12, manifest_sha256="b"*64, child_pid=10+i, scheduler_pid=20+i)
        return dict(version=policy, manifest_sha256="b"*64, proxy_epoch=self.pool.publications.epoch,
                    previous_id=current and current["publication_id"], expires_at=time()+30,
                    smg_mac_addresses=self.router.mac_addresses if self.router else 0,
                    use_sparks=sparks, workers=workers)

    async def commit(self, plan):
        response = await self.http.put("publication", json=plan)
        self.assertEqual(response.status_code, 200, response.text)
        receipt = response.json()
        self.assertEqual(receipt["publication_id"], Publication(**plan).publication_id)
        return receipt

    async def drain(self, receipt, *roles):
        for role in roles:
            response = await self.http.post("drain", json={"backend": role, "timeout": 2,
                                             "publication_id": receipt["publication_id"]})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["publication_id"], receipt["publication_id"])

    async def turn(self, name, *, length=5, auxiliary=False, label="first", token=7):
        return await self.pool.generate([token]*length, {"max_new_tokens": 1}, routing_key=name,
                                        request_id=f"dressage-{name}-{label}-0", auxiliary=auxiliary)

    async def test_authenticated_plan_and_no_individual_bypass(self):
        await self.setup_pool()
        plan = self.plan()
        self.assertEqual((await self.http.put("publication", json=plan, headers={"Authorization": ""})).status_code, 401)
        for name, item in plan["workers"].items():
            self.assertEqual((await self.http.put("workers/"+name, json=item)).status_code, 409)
        for field, bad in (("native_version", "old"), ("url", "http://wrong.test"),
                           ("slots", 9), ("manifest_sha256", "f"*64), ("max_input_tokens", 20)):
            corrupt = self.plan()
            corrupt["workers"]["a"][field] = bad
            self.assertEqual((await self.http.put("publication", json=corrupt)).status_code, 409)
        partial = self.plan()
        partial["workers"].pop("b")
        for bad in (partial, {**plan, "proxy_epoch": "0"*32}, {**plan, "expires_at": time()-1},
                    {**plan, "use_sparks": False}):
            self.assertEqual((await self.http.put("publication", json=bad)).status_code, 409)
        self.assertFalse(self.pool.workers or self.calls)

    async def test_retry_high_water_and_late_drain_with_an_inflight_owner(self):
        await self.setup_pool(1)
        plan = self.plan()
        receipt = await self.commit(plan)
        original = dict(self.pool.workers)
        self.assertEqual(await self.commit(plan), receipt)
        self.assertTrue(all(self.pool.workers[k] is v for k, v in original.items()))
        self.assertEqual((await self.http.get("status")).json()["publication"], receipt)
        self.assertEqual((await self.http.post("drain", json={"backend": "cuda"})).status_code, 409)
        await self.drain(receipt, "cuda", "cuda", "mac")
        for bad in (plan, self.plan(9), self.plan(10), self.plan(12), {**self.plan(11), "previous_id": None}):
            self.assertEqual((await self.http.put("publication", json=bad)).status_code, 409)
        current = await self.commit(self.plan(11))
        self.pool.register("actor", RolloutTarget(run=RUN, rollout_id=11))
        self.resume.clear()
        call = asyncio.create_task(self.turn("actor"))
        try:
            await asyncio.wait_for(self.entered.wait(), 2)
            response = await self.http.post("drain", json={"backend": "cuda",
                                             "publication_id": receipt["publication_id"]})
            self.assertEqual(response.status_code, 409)
            self.assertTrue(self.pool.workers["a"].accepting)
            self.assertEqual(self.pool.workers["a"].reserved, 1)
        finally:
            self.resume.set()
            await call
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(len((await self.pool.drop("actor", finish=True))["turns"]), 1)
        await self.drain(current, "cuda", "mac")

    async def test_live_session_survives_studio_only_to_all_and_back(self):
        await self.setup_pool()
        self.pool.register("actor", RolloutTarget(run=RUN, rollout_id=11))
        before = await self.commit(self.plan(10, sparks=False))
        await self.turn("actor", length=1)
        await self.drain(before, "mac")
        helper = asyncio.create_task(self.turn("actor", auxiliary=True, label="helper"))
        await asyncio.sleep(.01)
        self.assertFalse(helper.done())
        current = await self.commit(self.plan(11))
        self.assertEqual(current["waiting_turns"], 1)
        self.assertEqual((await helper).weight_version, current["version"])
        await self.turn("actor", label="second")
        receipt = await self.pool.drop("actor", finish=True)
        self.assertEqual([t["version"] for t in receipt["turns"]], [before["version"], current["version"]])
        self.assertEqual(len(self.calls), 3)
        await self.drain(current, "cuda", "mac")
        again = await self.commit(self.plan(12, sparks=False))
        self.assertEqual(again["workers"], ["mac"])
        self.assertFalse(self.leases)

    async def test_early_cancel_and_expired_waiters_cannot_reappear(self):
        await self.setup_pool()
        plan = self.plan()
        key = Publication(**plan).publication_id
        await self.http.delete("publication/"+key)
        self.assertEqual((await self.http.put("publication", json=plan)).status_code, 409)
        self.pool.admission_timeout = .08
        for sid in ("cancel", "expiry"):
            self.pool.register(sid, RolloutTarget(run=RUN, rollout_id=10))
        cancelled = asyncio.create_task(self.turn("cancel"))
        await asyncio.sleep(.01)
        cancelled.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await cancelled
        with self.assertRaises(HTTPException) as timeout:
            await self.turn("expiry")
        self.assertEqual(timeout.exception.status_code, 504)
        await self.commit(self.plan())
        self.assertFalse(self.calls or self.leases)

    @unittest.skipUnless(HAS_ROUTER, "Requires pinned loopback SMG")
    async def test_pending_registry_hides_constrained_actors_and_helpers(self):
        await self.setup_pool(smg=True)
        await self.paused_registry()

    async def paused_registry(self):
        paused, proceed = asyncio.Event(), asyncio.Event()

        async def stall(req):
            if req.method == "POST":
                paused.set()
                await proceed.wait()

        self.router.admin.event_hooks["request"].append(stall)
        plan = self.plan()
        workers = self.pool.workers
        publication = asyncio.create_task(self.commit(plan))
        await asyncio.wait_for(paused.wait(), 3)
        jobs = []
        try:
            for sid in ("actor", "helper", "ordinary"):
                self.pool.register(sid, RolloutTarget(run=RUN, rollout_id=10))
                jobs.append(asyncio.create_task(self.turn(sid, length=1 if sid == "ordinary" else 5,
                                                           auxiliary=sid == "helper")))
            sync = asyncio.create_task(self.router.sync(workers))
            self.pool.changed.set()
            await asyncio.sleep(.08)
            self.assertFalse(self.calls or self.leases or self.pool.workers or self.router.tickets)
            self.assertFalse(await self.pool.get_weight_versions())
            self.assertEqual(self.router.counters["selected"], 0)
            self.assertEqual(self.router.counters["constrained"], 0)
            self.assertEqual(len(await self.router._rows()), 0)
        finally:
            proceed.set()
        receipt = await publication
        await sync
        await asyncio.wait_for(asyncio.gather(*jobs), 5)
        self.assertEqual(len(self.calls), 3)
        self.assertEqual(self.router.counters["constrained"], 2)
        self.assertEqual(self.router.counters["selected"], 1)
        self.assertIs(workers, self.pool.workers)
        self.assertEqual(len(await self.router._rows()), receipt["endpoints"])
        self.assertEqual(receipt["open_sessions"], 3)
        for sid in ("actor", "helper", "ordinary"):
            result = await self.pool.drop(sid, finish=True)
            self.assertEqual(len(result["turns"]), int(sid != "helper"))
        await self.drain(receipt, "cuda", "mac")
        self.assertFalse(self.router.adapters or self.leases)

    @unittest.skipUnless(HAS_ROUTER, "Requires pinned loopback SMG")
    async def test_cancel_during_registration_prevents_commit(self):
        await self.setup_pool(smg=True)
        plan = self.plan()
        key = Publication(**plan).publication_id
        async def cancel(req):
            if req.method == "POST":
                self.pool.publications.cancel(key)
        self.router.admin.event_hooks["request"].append(cancel)
        result = await self.http.put("publication", json=plan)
        self.assertEqual(result.status_code, 409)
        self.assertTrue(self.router.registry_failed)
        self.assertFalse(self.pool.workers or self.pool.publications.receipt or self.calls)

    async def test_noncanonical_version_never_becomes_an_alias_for_exact_policy(self):
        await self.setup_pool()
        bad = self.plan()
        bad["version"] = RUN+"-0000010"
        for member in bad["workers"].values():
            member["version"] = member["native_version"] = bad["version"]
        self.assertEqual((await self.http.put("publication", json=bad)).status_code, 422)
        self.assertFalse(self.pool.workers)

    async def test_drain_deadline_includes_waiting_for_control_lock(self):
        await self.setup_pool()
        receipt = await self.commit(self.plan())
        async with self.pool.publications.lock:
            response = await asyncio.wait_for(self.http.post(
                "drain", json={"backend": "mac", "timeout": .02, "publication_id": receipt["publication_id"]}), 1)
            self.assertEqual(response.status_code, 504)
        self.assertTrue(self.pool.workers["mac"].accepting)

    async def test_shutdown_closes_admission_before_waiting_for_control_lock(self):
        await self.setup_pool()
        await self.commit(self.plan())
        async with self.pool.publications.lock:
            close = asyncio.create_task(self.pool.close())
            await asyncio.sleep(0)
            self.assertFalse(await self.pool.get_weight_versions())
            with self.assertRaises(HTTPException):
                self.pool.register("late", RolloutTarget(run=RUN, rollout_id=10))
        await close
        self.assertFalse(self.calls or self.leases)

    @unittest.skipUnless(HAS_ROUTER, "Requires pinned loopback SMG")
    async def test_failed_second_registry_post_exposes_nothing(self):
        await self.setup_pool(smg=True)
        async def fail(req):
            if req.method == "POST" and len(self.router.adapters) == 2:
                raise httpx.ReadError("lost registry update")
        self.router.admin.event_hooks["request"].append(fail)
        with self.assertRaises(httpx.ReadError):
            await self.commit(self.plan())
        self.assertFalse(self.pool.workers or self.pool.publications.receipt)
        self.assertEqual(self.router.status()["members"], 0)
        self.assertTrue(self.router.registry_failed)
        self.pool.register("test", RolloutTarget(run=RUN, rollout_id=10))
        with self.assertRaisesRegex(RuntimeError, "registry"):
            await self.turn("test")
        self.assertFalse(self.calls)

    @unittest.skipUnless(HAS_ROUTER, "Requires pinned loopback SMG")
    async def test_four_addresses_are_one_physical_owner_across_replacement(self):
        await self.setup_pool(1, smg=True, addresses=4)
        first = await self.commit(self.plan(sparks=False))
        self.assertEqual(first["endpoints"], 4)
        old = self.pool.workers["mac"]
        self.assertTrue(all(a.worker is old for a in self.router.adapters.values()))
        self.resume.clear()
        turns = []
        for i in range(8):
            self.pool.register(f"s{i}", RolloutTarget(run=RUN, rollout_id=11))
            turns.append(asyncio.create_task(self.turn(f"s{i}", length=1, token=10+i)))
        try:
            async with asyncio.timeout(5):
                while self.router.counters["selected"] < 8:
                    await asyncio.sleep(.01)
            self.assertEqual((old.reserved, len(self.leases), len(self.calls)), (1, 1, 1))
            self.assertEqual(sum(self.router.counters[f"mac_address_{i}"] for i in range(4)), 8)
            self.assertTrue(all(self.router.counters[f"mac_address_{i}"] > 0 for i in range(4)))
            draining = asyncio.create_task(self.drain(first, "mac"))
            async with asyncio.timeout(3):
                while old.accepting:
                    await asyncio.sleep(.01)
            self.assertFalse(draining.done())
            self.resume.set()
            await draining
            self.assertFalse(self.leases or self.router.adapters)
            second = await self.commit(self.plan(11))
            self.assertEqual(second["endpoints"], 5)
            self.assertIsNot(self.pool.workers["mac"], old)
            self.assertTrue(all(a.worker is not old for a in self.router.adapters.values()))
            await asyncio.gather(*turns)
            self.assertEqual(sum(c[-1] == first["version"] for c in self.calls), 1)
            self.assertEqual(sum(c[-1] == second["version"] for c in self.calls), 7)
            for i in range(8):
                result = await self.pool.drop(f"s{i}", finish=True)
                self.assertEqual(len(result["turns"]), 1)
            await self.drain(second, "mac", "cuda")
            self.assertFalse(self.router.adapters or self.router.tickets or self.leases)
        finally:
            self.resume.set()
            for task in turns:
                task.cancel()
            await asyncio.gather(*turns, return_exceptions=True)
