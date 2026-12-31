"""Force transport loss on either side of a real Spark sidecar's dispatch point."""

import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from fastapi import HTTPException
import httpx

from diyrl.generation.hybrid_pool import HybridRouterClient, DrainRequest, WorkerReady
from diyrl.generation.protocol import turn_key
from diyrl.generation.scheduler import RolloutTarget
from diyrl.generation.spark_dispatch import DispatchLedger, Turn
from diyrl.generation.spark_worker import SparkWorker, create_app
from diyrl.generation.worker import CheckpointCache


RUN = "a" * 32
POLICY = RUN + "-000164"
ORIGIN = "http://spark.test"
TOKEN = "unit-test"


class SparkDispatchTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.worker = SparkWorker("spark", CheckpointCache(Path(scratch.name)), 512, 16, 8192, 3)
        await self.worker.client.aclose()
        self.worker.client = httpx.AsyncClient(transport=httpx.MockTransport(self.native))
        self.addAsyncCleanup(self.worker.client.aclose)
        self.worker.url = "http://native.test"
        self.worker.process = SimpleNamespace(pid=7, returncode=None)
        self.activate()
        self.transport = httpx.ASGITransport(app=create_app(self.worker, TOKEN))
        self.direct = httpx.AsyncClient(
            base_url=ORIGIN, headers={"Authorization": f"Bearer {TOKEN}"}, transport=self.transport
        )
        self.addAsyncCleanup(self.direct.aclose)
        self.pool = HybridRouterClient(
            "http://studio.test",
            TOKEN,
            individual_admission=True,
            cohort_origins={"spark": ORIGIN, "studio": "http://studio.test"},
            transport=httpx.MockTransport(self.wire),
            release_after_turn=True,
        )
        self.addAsyncCleanup(self.pool.close)
        self.pool.open_worker(
            "spark",
            WorkerReady(
                backend="cuda",
                slots=1,
                url=ORIGIN,
                version=POLICY,
                native_version=POLICY,
                dispatch_epoch=self.worker.dispatch.epoch,
                max_input_tokens=8185,
                max_context_tokens=8190,
            ),
        )
        self.pool.register("actor", RolloutTarget(run=RUN, rollout_id=164, max_lag=0))
        self.entered, self.finish = asyncio.Event(), asyncio.Event()
        self.finish.set()
        self.sampled, self.sent, self.fences, self.aborts = [], [], [], []
        self.failure = None
        self.proof = None

    def activate(self):
        self.worker.version = POLICY
        self.worker.dispatch = DispatchLedger()
        self.worker.receipt = dict(
            version=POLICY,
            max_input_tokens=8185,
            max_context_tokens=8190,
            dispatch_epoch=self.worker.dispatch.epoch,
        )

    async def native(self, req):
        body = json.loads(req.content)
        if req.url.path == "/abort_request":
            self.aborts.append(body["rid"])
            return httpx.Response(200, json={"ok": True})
        self.sampled.append(body["rid"])
        self.entered.set()
        await self.finish.wait()
        return httpx.Response(
            200,
            json={
                "output_ids": [42],
                "text": "ok",
                "meta_info": {
                    "weight_version": POLICY,
                    "prompt_tokens": len(body["input_ids"]),
                    "id": body["rid"],
                    "total_retractions": 0,
                    "finish_reason": {"type": "length"},
                    "output_token_logprobs": [[-0.125, 42, None]],
                },
            },
        )

    async def wire(self, req):
        self.assertEqual(req.headers["authorization"], f"Bearer {TOKEN}")
        if req.url.path.endswith("/fence"):
            self.fences.append(req)
            if self.proof is not None:
                return await self.proof(req)
        if req.url.path.endswith("/generate"):
            self.sent.append(req)
            if self.failure == "before":
                raise httpx.ReadError("no response", request=req)
            if self.failure == "after":
                response = await self.transport.handle_async_request(req)
                await response.aread()
                self.assertEqual(response.status_code, 200)
                raise httpx.ReadError("lost sampled response", request=req)
        return await self.transport.handle_async_request(req)

    async def turn(self, rid="request-80", *, helper=False):
        return await self.pool.generate(
            [4] * 2051,
            {"max_new_tokens": 8},
            request_id=rid,
            routing_key="actor",
            auxiliary=helper,
            logprob_start_len=-1,
        )

    async def drain(self):
        return await self.pool.drain(DrainRequest(backend="cuda", timeout=2))

    def ticket(self, rid="request-80"):
        return Turn("spark", POLICY, self.worker.dispatch.epoch, turn_key(rid))

    async def test_definitive_non_dispatch_is_one_503_and_a_safe_drain(self):
        self.failure = "before"
        with self.assertRaises(HTTPException) as rejected:
            await self.turn()
        self.assertEqual(rejected.exception.status_code, 503)
        self.assertEqual(
            rejected.exception.detail,
            {"error": "spark_turn_not_dispatched", "retryable": False, **self.ticket().proof()},
        )
        self.assertEqual((len(self.sent), len(self.fences), len(self.sampled)), (1, 1, 0))
        # The lost POST was delayed, not absent. A 204/409 status or a read
        # of an empty in-flight set alone cannot provide this guarantee.
        self.assertEqual((await self.transport.handle_async_request(self.sent[0])).status_code, 409)
        self.assertEqual((await self.transport.handle_async_request(self.fences[0])).status_code, 200)
        self.assertEqual(
            (
                await self.direct.post(f"/policies/{POLICY}/generate", json=json.loads(self.sent[0].content))
            ).status_code,
            409,
        )
        with self.assertRaises(HTTPException) as duplicate:
            await self.turn()
        self.assertEqual(duplicate.exception.status_code, 409)
        self.assertFalse(self.sampled or self.pool.episodes["actor"].turns)
        self.failure = None
        result = await self.turn("different-turn")
        self.assertEqual(result.output_ids, [42])
        self.assertEqual(result.output_token_logprobs, [-0.125])
        self.assertEqual(self.sampled, ["different-turn"])
        self.assertEqual(
            (await self.drain())["spark_dispatch"],
            {"attempted": 2, "read_errors": 1, "fenced_before_dispatch": 1, "unconfirmed": 0},
        )

    async def test_helper_uses_the_same_fence_and_cannot_create_actor_tokens(self):
        self.failure = "before"
        with self.assertRaises(HTTPException) as failed:
            await self.turn(helper=True)
        self.assertEqual(failed.exception.detail["stage"], "before_native_dispatch")
        self.assertEqual(self.pool.status()["spark_dispatch"]["attempted"], 1)
        self.assertEqual((await self.pool.drop("actor", finish=True))["turns"], [])
        await self.drain()

    async def test_lost_completed_reply_and_abort_conflict_block_publication(self):
        self.failure = "after"
        with self.assertLogs("diyrl.generation", "WARNING") as logs, self.assertRaises(httpx.ReadError):
            await self.turn()
        messages = "\n".join(logs.output)
        self.assertIn("attempted=1 read_errors=1", messages)
        self.assertIn("turn=" + turn_key("request-80"), messages)
        self.assertRegex(messages, r"Spark fence unconfirmed .*status=409")
        self.assertRegex(messages, r"Native abort unconfirmed .*status=409")
        self.assertNotIn("request-80", messages)
        self.assertNotIn(TOKEN, messages)
        self.assertEqual((len(self.sampled), len(self.sent), len(self.fences)), (1, 1, 1))
        self.assertEqual((await self.transport.handle_async_request(self.sent[0])).status_code, 409)
        self.assertEqual((await self.transport.handle_async_request(self.fences[0])).status_code, 409)
        self.assertEqual(self.sampled, ["request-80"])
        self.assertFalse(self.pool.episodes["actor"].turns)
        with self.assertRaises(HTTPException) as blocked:
            await self.drain()
        self.assertEqual(blocked.exception.status_code, 503)
        self.assertEqual(self.pool.status()["spark_dispatch"]["unconfirmed"], 1)

    async def test_cannot_fence_during_or_after_native_execution(self):
        self.finish.clear()
        task = asyncio.create_task(self.turn())
        try:
            await asyncio.wait_for(self.entered.wait(), 2)
            path = f"/policies/{POLICY}/{self.ticket().path}/fence"
            self.assertEqual((await self.direct.put(path)).status_code, 409)
        finally:
            self.finish.set()
            await task
        self.assertEqual((await self.direct.put(path)).status_code, 409)
        self.assertEqual(self.sampled, ["request-80"])
        await self.drain()

    async def test_proxy_rejects_wrong_proof_even_when_nothing_was_dispatched(self):
        async def wrong(req):
            return httpx.Response(200, json={**self.ticket().proof(), "epoch": "b" * 32})

        self.failure = "before"
        self.proof = wrong
        with self.assertRaises(httpx.ReadError):
            await self.turn()
        with self.assertRaises(HTTPException):
            await self.drain()
        self.assertFalse(self.sampled)
        self.assertEqual(len(self.sent), 1)

    async def test_failed_fence_cannot_turn_uncertainty_into_success(self):
        async def unavailable(req):
            raise httpx.ReadTimeout("lost proof", request=req)

        self.failure = "before"
        self.proof = unavailable
        with self.assertRaises(httpx.ReadError):
            await self.turn()
        self.assertTrue(self.pool.workers["spark"].failed)
        self.assertEqual(len(self.sent), 1)
        self.assertFalse(self.sampled)
        with self.assertRaises(HTTPException):
            await self.drain()

    async def test_restart_same_policy_cannot_issue_proof_or_accept_late_old_post(self):
        old = self.ticket()

        async def restart(req):
            self.activate()
            return await self.transport.handle_async_request(req)

        self.failure = "before"
        self.proof = restart
        with self.assertRaises(httpx.ReadError):
            await self.turn()
        self.assertNotEqual(old.epoch, self.worker.dispatch.epoch)
        self.assertEqual((await self.transport.handle_async_request(self.sent[0])).status_code, 409)
        self.assertFalse(self.sampled)
        with self.assertRaises(HTTPException):
            await self.drain()

    async def test_reject_wrong_payload_retired_owner_and_unauthenticated_proof(self):
        base = f"/policies/{POLICY}/{self.ticket().path}"
        payload = {
            "input_ids": [42],
            "rid": "different",
            "sampling_params": {"max_new_tokens": 1},
            "return_logprob": True,
        }
        self.assertEqual((await self.direct.post(base + "/generate", json=payload)).status_code, 409)
        self.assertEqual(
            (await self.direct.put(base + "/fence", headers={"Authorization": ""})).status_code, 401
        )
        self.assertFalse(self.worker.dispatch.fenced)
        self.worker.receipt = None
        self.assertEqual((await self.direct.put(base + "/fence")).status_code, 409)
        self.assertFalse(self.worker.dispatch.fenced or self.sampled)

    async def test_http_failure_is_typed_and_disables_client_retries(self):
        from fastapi import FastAPI

        app = FastAPI()
        self.failure = "before"

        @app.post("/v1/chat/completions")
        async def actor():
            return await self.turn()

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy.test"
        ) as client:
            response = await client.post("/v1/chat/completions")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers["x-should-retry"], "false")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.json()["detail"]["turn"], self.ticket().key)
        self.assertEqual(len(self.sent), 1)
        self.assertFalse(self.sampled)

    async def test_concurrent_upload_is_fenced_before_body_completes(self):
        started, finish = asyncio.Event(), asyncio.Event()
        raw = json.dumps(
            {
                "input_ids": [77],
                "rid": "request-80",
                "sampling_params": {"max_new_tokens": 1},
                "return_logprob": True,
            }
        ).encode()

        async def stream():
            yield raw[:24]
            started.set()
            await finish.wait()
            yield raw[24:]

        path = f"/policies/{POLICY}/{self.ticket().path}"
        job = asyncio.create_task(self.direct.post(path + "/generate", content=stream()))
        try:
            await asyncio.wait_for(started.wait(), 2)
            reply = await self.direct.put(path + "/fence")
            self.assertEqual(reply.json(), self.ticket().proof())
        finally:
            finish.set()
            result = await job
        self.assertEqual(result.status_code, 409)
        self.assertFalse(self.sampled)

    async def test_interrupted_proof_leaves_the_worker_faulted(self):
        pending = asyncio.Event()

        async def blocked(req):
            pending.set()
            await asyncio.Event().wait()

        self.failure = "before"
        self.proof = blocked
        task = asyncio.create_task(self.turn())
        await asyncio.wait_for(pending.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        with self.assertRaises(HTTPException):
            await self.drain()
        self.assertFalse(self.sampled)
        self.assertTrue(self.pool.workers["spark"].failed)
        self.assertEqual(len(self.sent), 1)

    async def test_closed_client_cannot_clear_original_failure(self):
        self.failure = "before"

        async def close(req):
            await self.pool.spark_api.http.aclose()
            raise RuntimeError("client closed")

        self.proof = close
        with self.assertRaises(httpx.ReadError):
            await self.turn()
        with self.assertRaises(HTTPException):
            await self.drain()
        self.assertTrue(self.pool.workers["spark"].failed)
        self.assertFalse(self.sampled)
        self.assertEqual(self.pool.spark_unconfirmed, 1)

    async def test_old_abort_cannot_cancel_same_id_on_restarted_worker(self):
        old = self.pool.workers["spark"]
        self.activate()
        self.finish.clear()
        path = f"/policies/{POLICY}/{self.ticket().path}"
        body = {
            "input_ids": [11],
            "rid": "request-80",
            "sampling_params": {"max_new_tokens": 1},
            "return_logprob": True,
        }
        job = asyncio.create_task(self.direct.post(path + "/generate", json=body))
        try:
            await asyncio.wait_for(self.entered.wait(), 2)
            with self.assertRaises(httpx.HTTPStatusError) as conflict:
                await self.pool._abort_native("actor", old, "request-80")
            self.assertEqual(conflict.exception.response.status_code, 409)
            self.assertFalse(self.aborts)
        finally:
            self.finish.set()
            result = await job
        self.assertEqual(result.status_code, 200)
