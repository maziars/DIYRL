"""Force handoffs at specific awaits in the real router and admission state machines."""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from fastapi import HTTPException

from diyrl.generation.hybrid_pool import DrainRequest, HybridRouterClient, WorkerReady
from diyrl.generation.scheduler import RolloutTarget
from diyrl.generation.smg import Adapter, SelectionUnavailable, SharedRouter

RUN = "a" * 32
OLD, NEW = f"{RUN}-000009", f"{RUN}-000010"
ORIGINS = {"studio": "http://studio.test", "spark": "http://spark.test"}


class RouterRaceTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.router = SharedRouter(SimpleNamespace(
            router_port=31000, router_cache_threshold=.75, router_balance_abs_threshold=8,
            router_balance_rel_threshold=1.25, trajectory_timeout=60,
        ))
        self.router.process = SimpleNamespace(returncode=None)
        await self.router.admin.aclose()
        await self.router.http.aclose()
        self.router.admin = httpx.AsyncClient(
            base_url="http://registry.test", transport=httpx.MockTransport(self.admin),
        )
        self.router.http = httpx.AsyncClient(
            base_url="http://selector.test", transport=httpx.MockTransport(self.route),
        )
        self.router._bind = AsyncMock(side_effect=self.bind)
        self.pool = HybridRouterClient(
            ORIGINS["studio"], "fixture", cohort_origins=ORIGINS, individual_admission=True,
            shared_router=self.router, transport=httpx.MockTransport(self.controller), admission_timeout=.5,
        )
        self.addAsyncCleanup(self.shutdown)
        self.pool.register("actor", RolloutTarget(run=RUN, rollout_id=10))
        self.registry = {}
        self.calls, self.deletes, self.aborts, self.choices = [], [], [], []
        self.selecting, self.registering, self.sampling = (asyncio.Event() for _ in range(3))
        self.allow_choice, self.allow_lease, self.allow_sample = (asyncio.Event() for _ in range(3))
        for gate in (self.allow_choice, self.allow_lease, self.allow_sample):
            gate.set()
        self.lose_decision = self.reject_registration = False

    async def shutdown(self):
        self.router.process = None
        await self.pool.close()
        self.assertFalse(self.router.tickets or self.router.tasks)
        self.assertFalse(any(w.reserved for w in self.pool.workers.values()))
        self.assertTrue(all(t.complete.is_set() for _, t in self.choices))

    def admit(self, name, version):
        self.pool.open_worker(name, WorkerReady(
            backend="mac" if name == "studio" else "cuda", url=ORIGINS[name], slots=1,
            version=version, native_version=version, max_input_tokens=1023, max_context_tokens=1024,
        ))
        return self.pool.workers[name]

    async def bind(self, worker):
        return Adapter(worker, f"http://adapter-{worker.worker_id}.test", SimpleNamespace(cleanup=AsyncMock()))

    async def admin(self, request):
        if request.method == "POST":
            row = json.loads(request.content)
            self.registry[row["url"]] = dict(row, id=row["url"].split("//")[1], is_healthy=True)
        if request.method == "DELETE":
            del self.registry["http://" + request.url.path.split("/")[-1]]
        return httpx.Response(200, json={"workers": list(self.registry.values())})

    async def route(self, request):
        body = json.loads(request.content)
        ticket = self.router.tickets[body["rid"]]
        worker = next(a.worker for a in self.router.adapters.values() if a.worker.ready.version == body["model"])
        self.choices.append((worker, ticket))
        self.selecting.set()
        await self.allow_choice.wait()
        if self.lose_decision:
            self.lose_decision = False
            return httpx.Response(503)
        ticket.selected.set_result(worker)
        await ticket.complete.wait()
        return httpx.Response(200)

    async def controller(self, request):
        worker = request.url.host.split(".")[0]
        policy = self.pool.workers[worker].ready.version
        if request.method == "PUT":
            self.registering.set()
            await self.allow_lease.wait()
            if self.reject_registration:
                return httpx.Response(429)
            return httpx.Response(200, json={"version": policy})
        if request.method == "DELETE":
            self.deletes.append(request.url.path)
            return httpx.Response(204)
        rid = json.loads(request.content)["rid"]
        if request.url.path.endswith("/abort_request"):
            self.aborts.append((worker, rid))
            return httpx.Response(204)
        self.calls.append((worker, rid))
        self.sampling.set()
        await self.allow_sample.wait()
        return httpx.Response(200, json={
            "text": "x", "output_ids": [42],
            "meta_info": {"id": rid, "weight_version": policy, "prompt_tokens": 1, "cached_tokens": 0,
                          "output_token_logprobs": [[-.25, 42, None]], "finish_reason": {"type": "stop"}},
        })

    async def turn(self, label="next", auxiliary=False):
        return await self.pool.generate([5], {"max_new_tokens": 2}, routing_key="actor",
                                        request_id=f"dressage-actor-{label}-0", auxiliary=auxiliary)

    async def drain(self, backend):
        await self.pool.drain(DrainRequest(backend=backend, timeout=2))

    async def test_late_selection_rejects_same_url_same_version_replacement(self):
        old = self.admit("spark", NEW)
        self.allow_choice.clear()
        turn = asyncio.create_task(self.turn())
        await asyncio.wait_for(self.selecting.wait(), 2)
        await self.drain("cuda")
        current = self.admit("spark", NEW)
        self.allow_choice.set()
        await turn
        self.assertIs(self.choices[0][0], old)
        self.assertIs(self.choices[1][0], current)
        self.assertEqual(self.calls, [("spark", "dressage-actor-next-0")])

    async def test_policy_retired_before_callback_reselects_without_sampling_twice(self):
        self.admit("studio", OLD)
        self.allow_choice.clear()
        self.lose_decision = True
        turn = asyncio.create_task(self.turn())
        await asyncio.wait_for(self.selecting.wait(), 2)
        await self.drain("mac")
        self.admit("spark", NEW)
        self.allow_choice.set()
        await turn
        self.assertEqual([w.ready.version for w, _ in self.choices], [OLD, NEW])
        self.assertEqual(self.calls, [("spark", "dressage-actor-next-0")])

    async def test_full_worker_drains_while_waiting_for_capacity(self):
        selected = self.admit("spark", OLD)
        self.admit("studio", OLD)
        selected.reserved = 1
        queued = asyncio.Event()
        wait = self.pool.changed.wait

        async def observed_wait():
            if self.router.counters["capacity_waits"]:
                queued.set()
            return await wait()

        self.pool.changed.wait = observed_wait
        turn = asyncio.create_task(self.turn())
        try:
            await asyncio.wait_for(queued.wait(), 2)
            self.assertFalse(self.calls)
            drain = asyncio.create_task(self.drain("cuda"))
            await asyncio.sleep(0)
            self.assertFalse(selected.accepting)
        finally:
            selected.reserved = 0
            self.pool.changed.set()
        await drain
        await turn
        self.assertEqual(self.calls, [("studio", "dressage-actor-next-0")])
        self.assertTrue(self.choices[0][1].complete.is_set())

    async def test_pre_dispatch_rejection_uses_other_worker_and_releases_original_lease(self):
        self.admit("studio", NEW)
        self.admit("spark", NEW)
        self.reject_registration = True
        await self.turn()
        self.assertEqual(len(self.deletes), 1)
        self.assertEqual(self.calls, [("spark", "dressage-actor-next-0")])
        self.assertEqual(len(self.pool.episodes["actor"].turns), 1)

    async def test_failed_selector_without_membership_change_cannot_bypass_admission(self):
        self.admit("spark", NEW)
        self.admit("studio", NEW)
        self.lose_decision = True
        with self.assertRaises(SelectionUnavailable):
            await self.turn()
        self.assertEqual(len(self.choices), 1)
        self.assertFalse(self.registering.is_set() or self.calls)

    async def test_abort_while_the_router_selects_cannot_sample_on_a_late_callback(self):
        self.admit("spark", NEW)
        self.allow_choice.clear()
        task = asyncio.create_task(self.turn())
        await asyncio.wait_for(self.selecting.wait(), 2)
        await self.pool.abort_request("dressage-actor-next-0", routing_key="actor")
        self.allow_choice.set()
        with self.assertRaises(HTTPException) as aborted:
            await task
        self.assertEqual(aborted.exception.status_code, 409)
        self.assertFalse(self.calls or self.aborts)
        self.assertTrue(self.choices[0][1].complete.is_set())

    async def test_newer_policy_during_registration_releases_old_lease_before_dispatch(self):
        self.admit("studio", OLD)
        self.allow_lease.clear()
        turn = asyncio.create_task(self.turn())
        await asyncio.wait_for(self.registering.wait(), 2)
        self.admit("spark", NEW)
        self.allow_lease.set()
        await turn
        self.assertEqual(len(self.deletes), 1)
        self.assertEqual(self.calls, [("spark", "dressage-actor-next-0")])

    async def test_cancel_before_selection_reaps_ticket_without_controller_traffic(self):
        self.admit("studio", NEW)
        self.allow_choice.clear()
        task = asyncio.create_task(self.turn())
        await asyncio.wait_for(self.selecting.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(self.router.tickets or self.router.tasks)
        self.assertFalse(self.registering.is_set() or self.calls or self.aborts)
        self.assertTrue(self.choices[0][1].selected.cancelled())
        await self.drain("mac")

    async def test_cancel_after_selection_releases_pending_mac_lease(self):
        self.admit("studio", NEW)
        self.allow_lease.clear()
        task = asyncio.create_task(self.turn())
        await asyncio.wait_for(self.registering.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await self.drain("mac")
        self.assertEqual(len(self.deletes), 1)
        self.assertFalse(self.calls or self.aborts)

    async def test_cancel_after_dispatch_aborts_only_owner_and_blocks_publication(self):
        self.admit("spark", NEW)
        self.allow_sample.clear()
        task = asyncio.create_task(self.turn())
        await asyncio.wait_for(self.sampling.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        with self.assertRaises(HTTPException) as error:
            await self.drain("cuda")
        self.assertEqual(error.exception.status_code, 503)
        self.assertEqual(self.aborts, [("spark", "dressage-actor-next-0")])
        self.assertEqual(self.calls, self.aborts)

    async def test_auxiliary_response_advances_policy_floor_without_an_actor_receipt(self):
        self.admit("studio", OLD)
        await self.turn("before")
        self.admit("spark", NEW)
        await self.turn("helper", auxiliary=True)
        await self.drain("cuda")
        self.pool.admission_timeout = .025
        with self.assertRaises(HTTPException) as failed:
            await self.turn("regression")
        self.assertEqual(failed.exception.status_code, 504)
        self.assertEqual([t["turn_id"] for t in self.pool.episodes["actor"].turns], ["before"])
        self.assertEqual(self.calls, [("studio", "dressage-actor-before-0"), ("spark", "dressage-actor-helper-0")])

    async def test_unconfirmed_registry_mutation_blocks_followup_calls(self):
        self.admit("spark", NEW)
        with patch.object(self.router.admin, "post", side_effect=httpx.ReadTimeout("lost")):
            with self.assertRaises(httpx.ReadTimeout):
                await self.pool.sync_router()
        with self.assertRaisesRegex(RuntimeError, "registry"):
            await self.turn()
        self.assertFalse(self.calls or self.choices)

    async def test_raw_registry_must_have_distinct_identifiable_healthy_rows(self):
        item = dict(url="http://127.0.0.1:1", id="worker", model_id=NEW, is_healthy=True)
        for rows in ([{**item, "id": ""}], [{**item, "is_healthy": "false"}],
                     [item, {**item, "id": "new"}], [item, {**item, "url": "http://127.0.0.1:2"}]):
            response = httpx.Response(200, request=httpx.Request("GET", "http://test"), json={"workers": rows})
            with self.subTest(rows=rows), patch.object(self.router.admin, "get", return_value=response):
                with self.assertRaises(RuntimeError):
                    await self.router._rows()
