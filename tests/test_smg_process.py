"""Local HTTP integration with the pinned router. Only the generation controllers are simulated."""

import asyncio
from collections import Counter
from importlib.metadata import PackageNotFoundError, version
import json
import secrets
import socket
from types import SimpleNamespace
import unittest

from fastapi import HTTPException
import httpx

from diyrl.generation.hybrid_pool import DrainRequest, HybridRouterClient, WorkerReady
from diyrl.generation.scheduler import RolloutTarget
from diyrl.generation.smg import SharedRouter


try:
    PINNED_ROUTER = version("sglang-router") == "0.3.2"
except PackageNotFoundError:
    PINNED_ROUTER = False

RUN = "b" * 32
OLD = f"{RUN}-000009"
NEW = f"{RUN}-000010"
ORIGINS = {name: f"http://{name}.test" for name in ("studio", "spark-a", "spark-b")}
PARAMS = {"temperature": 0.8, "max_new_tokens": 3, "sampling_seed": 103, "native_extension": [10, 11]}
OUTPUT = [42, 100, 42]
SCORES = [-0.25, -0.125, -2.125]


@unittest.skipUnless(PINNED_ROUTER, "Requires the native sglang-router==0.3.2 process")
class SharedRouterProcessTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.router = SharedRouter(SimpleNamespace(
            router_port=port, router_cache_threshold=.75, router_balance_abs_threshold=8,
            router_balance_rel_threshold=1.25, trajectory_timeout=60,
        ))
        self.token = secrets.token_urlsafe()
        self.calls, self.leases, self.selections = {}, {}, []
        self.blocked, self.resume = asyncio.Event(), asyncio.Event()
        self.pool = HybridRouterClient(
            ORIGINS["studio"], self.token, cohort_origins=ORIGINS, individual_admission=True,
            shared_router=self.router, release_after_turn=True,
            transport=httpx.MockTransport(self.controller),
        )
        self.addAsyncCleanup(self.shutdown)
        self.router.admin.event_hooks["request"].append(self.inspect_wire)
        self.router.http.event_hooks["request"].append(self.inspect_wire)
        await self.router.start()

    async def shutdown(self):
        self.resume.set()
        await self.pool.close()
        self.assertFalse(self.router.status()["running"])
        self.assertFalse(self.router.tickets)
        self.assertFalse(self.leases)
        self.assertFalse(any(w.reserved for w in self.pool.workers.values()))

    async def inspect_wire(self, request):
        self.assertEqual(request.url.host, "127.0.0.1")
        self.assertFalse(self.token in str(request.headers.raw) or self.token.encode() in request.content)
        if request.url.path == "/generate":
            body = json.loads(request.content)
            self.assertNotIn("native_extension", body["sampling_params"])
            self.selections.append(body["rid"])

    async def controller(self, request):
        self.assertTrue(request.headers["authorization"] == "Bearer " + self.token)
        name = request.url.host.removesuffix(".test")
        policy = self.pool.workers[name].ready.version
        path = request.url.path
        if request.method == "PUT":
            self.assertEqual(name, "studio")
            self.assertRegex(path, r"^/trajectories/acq-[0-9a-f]{32}-")
            self.assertNotIn(path, self.leases)
            self.assertEqual(json.loads(request.content), {
                "run": RUN, "rollout_id": int(policy.split("-")[1]), "max_lag": 0,
            })
            self.leases[path] = policy
            return httpx.Response(200, json={"version": policy})
        if request.method == "DELETE":
            self.assertEqual(self.leases.pop(path), policy)
            return httpx.Response(204)
        self.assertEqual(request.method, "POST")
        self.assertTrue(path.endswith("/generate"))
        if name == "studio":
            self.assertEqual(self.leases[path.removesuffix("/generate")], policy)
        else:
            self.assertEqual(path, f"/policies/{policy}/generate")
        body = json.loads(request.content)
        rid = body["rid"]
        self.assertNotIn(rid, self.calls)
        self.assertEqual(body["sampling_params"], PARAMS)
        self.assertTrue(body["return_logprob"])
        self.assertFalse(body["return_text_in_logprobs"])
        self.assertEqual(body["logprob_start_len"], -1)
        self.calls[rid] = (name, policy, body["input_ids"])
        if rid == "dressage-actor-blocked-0":
            self.blocked.set()
            await self.resume.wait()
        return httpx.Response(200, json={
            "text": "synthetic", "output_ids": OUTPUT,
            "meta_info": {"id": rid, "weight_version": policy, "prompt_tokens": len(body["input_ids"]),
                          "output_token_logprobs": [[p, t, None] for p, t in zip(SCORES, OUTPUT, strict=True)],
                          "cached_tokens": 0, "finish_reason": {"type": "stop"}},
        })

    def admit(self, names, policy):
        for name in names:
            self.pool.open_worker(name, WorkerReady(
                backend="mac" if name == "studio" else "cuda", url=ORIGINS[name], slots=2,
                version=policy, native_version=policy, max_input_tokens=65535, max_context_tokens=65536,
            ))

    async def registry(self, expected):
        await self.router.sync(self.pool.workers)
        rows = await self.router._rows()
        self.assertEqual(Counter(r["model_id"] for r in rows.values()), expected)
        self.assertTrue(all(url.startswith("http://127.0.0.1:") for url in rows))

    async def turn(self, label, prompt, expected, *, auxiliary=False):
        rid = f"helper-{label}" if auxiliary else f"dressage-actor-{label}-0"
        reply = await self.pool.generate(
            prompt, dict(PARAMS), routing_key="actor", request_id=rid,
            logprob_start_len=-1, auxiliary=auxiliary,
        )
        self.assertEqual(self.calls[rid][1:], (expected, prompt))
        self.assertEqual(reply.input_token_ids, prompt)
        self.assertEqual(reply.output_ids, OUTPUT)
        self.assertEqual(reply.output_token_logprobs, SCORES)
        self.assertEqual(reply.output_versions, [expected] * len(OUTPUT))
        self.assertEqual(reply.meta_info["id"], rid)
        return self.calls[rid][0]

    async def test_authenticated_registry_and_model_isolation(self):
        self.admit(["studio"], OLD)
        self.admit(["spark-a", "spark-b"], NEW)
        await self.registry({OLD: 1, NEW: 2})
        async with httpx.AsyncClient(trust_env=False) as client:
            self.assertEqual((await client.get(self.router.admin.base_url.join("/workers"))).status_code, 401)
            for adapter in self.router.adapters.values():
                bare = await client.post(adapter.url + "/generate", json={})
                self.assertEqual(bare.status_code, 401)
        for policy in (OLD, NEW, OLD, NEW):
            worker, complete = await self.router.select(self.pool.workers, policy, [9, 7, 8], auxiliary=False)
            complete.set()
            self.assertEqual(worker.ready.version, policy)
        self.assertEqual(len(set(self.selections)), 4)
        async with httpx.AsyncClient(trust_env=False, headers=self.router.admin.headers) as client:
            # Even an authenticated callback cannot reuse an already claimed ticket.
            replay = await client.post(self.router.adapters[worker.worker_id].url + "/generate", json={
                "rid": self.selections[-1], "model": NEW, "input_ids": [9, 7, 8],
            })
            self.assertEqual(replay.status_code, 409)
        self.assertFalse(self.calls)
        self.assertFalse(self.token in json.dumps(self.pool.status()))

    async def test_three_to_one_to_three_refresh_and_auxiliary_fidelity(self):
        self.admit(ORIGINS, OLD)
        await self.registry({OLD: 3})
        self.pool.register("actor", RolloutTarget(run=RUN, rollout_id=10))
        prefix = [151644, 543, 500] * 1024
        await self.turn("initial", prefix, OLD)
        await self.pool.drain(DrainRequest(backend="cuda", timeout=10))
        await self.registry({OLD: 1})
        self.assertEqual(await self.turn("side", [71, 31], OLD, auxiliary=True), "studio")
        prefix = prefix + OUTPUT + [19, 77]
        self.assertEqual(await self.turn("solo", prefix, OLD), "studio")
        self.admit(["spark-a", "spark-b"], NEW)
        await self.registry({OLD: 1, NEW: 2})
        prefix = prefix + OUTPUT + [15, 10]
        self.assertIn(await self.turn("returned", prefix, NEW), ("spark-a", "spark-b"))
        await self.pool.drain(DrainRequest(backend="mac", timeout=10))
        self.admit(["studio"], NEW)
        await self.registry({NEW: 3})
        await self.turn("final", prefix + OUTPUT + [28], NEW)
        with self.assertRaises(HTTPException) as failed:
            await self.turn("final", prefix, NEW)
        self.assertEqual(failed.exception.status_code, 409)
        receipt = await self.pool.drop("actor", finish=True)
        turns = receipt["turns"]
        self.assertEqual([t["turn_id"] for t in turns], ["initial", "solo", "returned", "final"])
        self.assertEqual([t["version"] for t in turns], [OLD, OLD, NEW, NEW])
        self.assertTrue(all(t["output_ids"] == OUTPUT and t["output_logprobs"] == SCORES for t in turns))
        self.assertEqual(len(self.calls), 5)
        self.assertGreaterEqual(len(self.selections), 2)
        self.assertTrue(set(self.selections).isdisjoint(self.calls))

    async def test_drain_waits_for_confirmed_native_completion(self):
        self.admit(["studio"], OLD)
        self.admit(["spark-a", "spark-b"], NEW)
        await self.registry({OLD: 1, NEW: 2})
        self.pool.register("actor", RolloutTarget(run=RUN, rollout_id=10, max_lag=0))
        turn = asyncio.create_task(self.turn("blocked", [9, 7, 8], NEW))
        try:
            await asyncio.wait_for(self.blocked.wait(), 5)
            drain = asyncio.create_task(self.pool.drain(DrainRequest(backend="cuda", timeout=10)))
            await asyncio.sleep(0)
            self.assertFalse(drain.done())
            self.assertEqual(sum(w.reserved for w in self.pool.workers.values()), 1)
        finally:
            self.resume.set()
            await turn
        await asyncio.wait_for(drain, 10)
        await self.registry({OLD: 1})
        self.assertEqual(len(self.calls), 1)

    async def test_selector_process_loss_does_not_replay_or_erase_a_dispatched_turn(self):
        self.admit(["spark-a", "spark-b"], NEW)
        await self.registry({NEW: 2})
        self.pool.register("actor", RolloutTarget(run=RUN, rollout_id=10, max_lag=0))
        turn = asyncio.create_task(self.turn("blocked", [13, 6, 44], NEW))
        try:
            await asyncio.wait_for(self.blocked.wait(), 5)
            self.router.process.terminate()
            await asyncio.wait_for(self.router.process.wait(), 8)
        finally:
            self.resume.set()
            await turn
        with self.assertRaisesRegex(RuntimeError, "Router stopped"):
            await self.turn("next", [13, 6, 44, *OUTPUT, 8], NEW)
        receipt = await self.pool.drop("actor", finish=True)
        self.assertEqual([t["turn_id"] for t in receipt["turns"]], ["blocked"])
        self.assertEqual(list(self.calls), ["dressage-actor-blocked-0"])
