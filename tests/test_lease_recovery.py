"""CPU integration of the hybrid proxy, Studio lease API and policy publisher."""

import asyncio
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from fastapi import FastAPI, HTTPException
import httpx

from diyrl.generation.hybrid_pool import DrainRequest, HybridRouterClient, WorkerReady, add_hybrid_routes
from diyrl.generation.joint import JointPhaseSwap
from diyrl.generation.protocol import checkpoint_manifest
from diyrl.generation.publish import publish
from diyrl.generation.scheduler import RolloutTarget, acquisition_id
from diyrl.generation.worker import CheckpointCache, MacSGLang, create_app


RUN = "a" * 32
OLD, NEW = f"{RUN}-000011", f"{RUN}-000012"
TARGET = RolloutTarget(run=RUN, rollout_id=12)
ORIGIN = "http://studio.test"
HEADERS = {"Authorization": "Bearer fixture-token"}


class LeaseRecoveryTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        cache = CheckpointCache(root / "cache")
        self.source = root / "source"
        self.source.mkdir()
        for name in ("config.json", "tokenizer.json", "model.safetensors"):
            (self.source / name).write_text(name)
        worker = self.worker = MacSGLang(cache, Path("python"), 1, 128, 2)
        self.addAsyncCleanup(worker.http.aclose)
        worker.active = checkpoint_manifest(self.source, OLD, 128)
        (self.source / "model.safetensors").write_text("new weights")
        worker.process = SimpleNamespace(returncode=None, pid=7)
        worker.url = "http://native.test"
        worker._reload = AsyncMock()
        self.generated = []

        def native(request):
            body = json.loads(request.content)
            self.generated.append((body["rid"], worker.active.version))
            return httpx.Response(200, json={"output_ids": [10], "text": "ok", "meta_info": {
                "prompt_tokens": 1, "weight_version": worker.active.version,
                "output_token_logprobs": [[-0.25, 10, None]], "finish_reason": {"type": "stop"},
            }})

        worker.http = httpx.AsyncClient(transport=httpx.MockTransport(native))
        self.addAsyncCleanup(worker.http.aclose)
        self.app = create_app(worker, "fixture-token")
        self.transport = httpx.ASGITransport(app=self.app)
        self.api = httpx.AsyncClient(base_url=ORIGIN, transport=self.transport, headers=HEADERS)
        self.addAsyncCleanup(self.api.aclose)
        self.requests = []
        self.fault = None

        async def send(request):
            self.assertEqual(request.headers["authorization"], HEADERS["Authorization"])
            self.requests.append(request)
            if self.fault:
                return await self.fault(request)
            return await self.transport.handle_async_request(request)

        self.pool = HybridRouterClient(ORIGIN, "fixture-token", transport=httpx.MockTransport(send))
        self.addAsyncCleanup(self.pool.close)
        self.ready = WorkerReady(backend="mac", url=ORIGIN, slots=1, version=OLD, native_version=OLD)
        self.pool.open_worker("studio", self.ready)
        self.pool.register("episode", TARGET)

    def turn(self, rid="first"):
        return self.pool.generate([3], {}, routing_key="episode", request_id=rid, logprob_start_len=-1)

    def release(self):
        return self.pool._start_release("episode", self.pool.episodes["episode"])

    def drain(self):
        return self.pool.drain(DrainRequest(backend="mac", timeout=2))

    def paths(self, method):
        return [r.url.path for r in self.requests if r.method == method]

    def status(self):
        return self.pool.status()["workers"]["studio"]

    async def publish_next(self):
        # The actual trainer calls publish synchronously. Marshal its HTTP
        # requests back to the same loop as the proxy and worker.
        loop = asyncio.get_running_loop()
        proxy = FastAPI()
        add_hybrid_routes(proxy, self.pool)
        routing = httpx.AsyncClient(base_url="http://proxy.test", transport=httpx.ASGITransport(app=proxy),
                                    headers=HEADERS)

        def bridge(request):
            client = routing if request.url.host == "proxy.test" else self.api
            rpc = client.request(request.method, request.url.path, content=request.content, headers=request.headers)
            response = asyncio.run_coroutine_threadsafe(rpc, loop).result(timeout=4)
            return httpx.Response(response.status_code, content=response.content)

        def update():
            with (httpx.Client(base_url=ORIGIN, transport=httpx.MockTransport(bridge)) as api,
                  httpx.Client(base_url="http://proxy.test", transport=httpx.MockTransport(bridge)) as control):
                joint = JointPhaseSwap(SimpleNamespace(origins={"spark": "http://spark.test"}), control,
                                       "studio", ORIGIN, 1, 1, verify_serving_profile=None)
                joint.admitted_backends.add("mac")
                return publish(api, self.source, NEW, 128, before_activate=lambda: joint._drain_backend("mac"))

        async with routing:
            return await asyncio.to_thread(update)

    async def test_disconnect_before_delete_then_real_drain_publish_and_next_turn(self):
        await self.turn()

        async def disconnect(request):
            self.fault = None
            raise httpx.RemoteProtocolError("fixture-token and payload must not leak", request=request)

        self.fault = disconnect
        with self.assertLogs("diyrl.generation", "WARNING") as messages:
            receipt = await self.publish_next()
        self.assertEqual(receipt["version"], NEW)
        self.worker._reload.assert_awaited_once()
        self.assertEqual(self.paths("DELETE"), self.paths("PUT") * 2)
        self.assertEqual(self.worker.trajectories.occupied, 0)
        self.assertEqual(self.status()["active_trajectories"], 0)
        self.assertEqual(self.status()["pending_releases"], 0)
        self.assertFalse(self.status()["failed"])
        metrics = self.pool.status()["lease_cleanup"]
        self.assertEqual((metrics["retries"], metrics["recovered"], metrics["unresolved"]), (1, 1, 0))
        report = " ".join(messages.output)
        for field in ("worker=studio", "session=episode", "acquisition=acq-", f"policy={OLD}", "attempt=2",
                      "elapsed_s=", "RemoteProtocolError", "disposition=recovered"):
            self.assertIn(field, report)
        self.assertNotIn("fixture-token", report)
        self.pool.open_worker("studio", self.ready.model_copy(update={"version": NEW, "native_version": NEW}))
        await self.turn("second")
        # The old target allowed lag one, but its delayed PUT was pinned to OLD.
        first = self.requests[0]
        self.assertEqual((await self.api.put(first.url.path, json=json.loads(first.content))).status_code, 409)
        turns = (await self.pool.drop("episode", finish=True))["turns"]
        self.assertEqual([turn["version"] for turn in turns], [OLD, NEW])
        self.assertEqual([turn["output_logprobs"] for turn in turns], [[-0.25], [-0.25]])
        self.assertEqual(self.generated, [("first", OLD), ("second", NEW)])

    async def test_single_turn_actor_and_helper_return_receipts_without_delete(self):
        self.pool.release_after_turn = True
        reply = await self.turn()
        self.assertNotIn("diyrl_release", reply.meta_info)
        self.assertEqual(reply.output_token_logprobs, [-0.25])
        self.assertEqual(self.worker.trajectories.occupied, 0)
        self.assertEqual(self.status()["active_trajectories"], 0)
        await self.pool.generate([3], {}, routing_key="episode", request_id="helper",
                                 auxiliary=True, logprob_start_len=-1)
        self.assertEqual(self.paths("DELETE"), [])
        self.assertEqual(self.pool.status()["lease_cleanup"]["inline_confirmed"], 2)
        self.assertEqual(len(self.pool.episodes["episode"].turns), 1)
        self.assertEqual((await self.publish_next())["version"], NEW)
        self.pool.open_worker("studio", self.ready.model_copy(update={"version": NEW, "native_version": NEW}))
        await self.turn("second")
        self.assertEqual(len(set(self.paths("PUT"))), 3)
        self.assertEqual(self.paths("DELETE"), [])
        self.assertEqual(self.generated, [("first", OLD), ("helper", OLD), ("second", NEW)])
        self.assertEqual([t["version"] for t in (await self.pool.drop("episode", finish=True))["turns"]],
                         [OLD, NEW])

    async def test_lost_all_three_delete_responses_reconciles_and_allows_next_policy(self):
        # Reproduce the incident even if the optional inline receipt was stripped.
        self.pool.release_after_turn = True
        async def lost(request):
            if request.method == "PUT":
                del request.headers["X-DIYRL-Release-After-Turn"]
            res = await self.transport.handle_async_request(request)
            if request.method == "DELETE":
                await res.aread()
                self.assertEqual(res.status_code, 204)
                raise httpx.ReadTimeout("lost acknowledgement", request=request)
            return res
        self.fault = lost
        await self.turn()
        receipt = await self.publish_next()
        self.assertEqual(receipt["version"], NEW)
        lease, = self.paths("PUT")
        self.assertEqual(self.paths("GET"), [lease + "/release"])
        self.assertEqual(self.paths("DELETE"), [lease] * 3)
        self.assertEqual(self.worker.trajectories.occupied, 0)
        self.assertFalse(self.status()["failed"])
        m = self.pool.status()["lease_cleanup"]
        self.assertEqual((m["inline_fallbacks"], m["reconciled"], m["unresolved"]), (1, 1, 0))
        self.assertEqual(self.generated, [("first", OLD)])
        self.assertEqual((await self.api.get(lease + "/release")).status_code, 409)

    async def test_busy_policy_drain_waits_for_all_inline_receipts_including_helpers(self):
        await self.drain()
        self.pool.release_after_turn = True
        self.worker.slots = self.worker.trajectories.slots = 64
        self.pool.open_worker("studio", self.ready.model_copy(update={"slots": 64}))
        arrived, proceed = asyncio.Event(), asyncio.Event()
        count = 0

        async def hold_replies(request):
            nonlocal count
            response = await self.transport.handle_async_request(request)
            if request.method == "POST":
                count += 1
                if count == 64:
                    arrived.set()
                await proceed.wait()
            return response

        self.fault = hold_replies
        async with asyncio.timeout(10), asyncio.TaskGroup() as group:
            for i in range(64):
                self.pool.register(f"session-{i}", TARGET)
                group.create_task(self.pool.generate([3], {}, routing_key=f"session-{i}",
                                                      request_id=f"rid-{i}", auxiliary=bool(i % 2),
                                                      logprob_start_len=-1))
            await arrived.wait()
            draining = group.create_task(self.drain())
            await asyncio.sleep(0)
            self.assertFalse(draining.done())
            self.assertEqual(self.status()["active_trajectories"], 64)
            self.assertEqual(self.worker.trajectories.occupied, 0)
            proceed.set()
        self.assertEqual(draining.result()["lease_cleanup"]["inline_confirmed"], 64)
        self.assertEqual(self.status()["active_trajectories"], 0)
        self.assertEqual(self.paths("DELETE"), [])
        self.assertEqual(len(set(self.generated)), 64)
        self.assertEqual(len(self.generated), 64)
        self.assertEqual(sum(len(ep.turns) for ep in self.pool.episodes.values()), 32)

    async def test_stale_inline_receipt_keeps_reservation_until_confirmed_delete(self):
        self.pool.release_after_turn = True
        entered, allow = asyncio.Event(), asyncio.Event()

        async def corrupt(request):
            if request.method == "DELETE":
                entered.set()
                await asyncio.wait_for(allow.wait(), 2)
            res = await self.transport.handle_async_request(request)
            if request.method == "POST":
                await res.aread()
                data = res.json()
                data["meta_info"]["diyrl_release"]["rid"] = "earlier"
                return httpx.Response(200, json=data)
            return res
        self.fault = corrupt
        await self.turn()
        await asyncio.wait_for(entered.wait(), 2)
        draining = asyncio.create_task(self.drain())
        await asyncio.sleep(0)
        self.assertEqual(self.status()["active_trajectories"], 1)
        self.assertFalse(draining.done())
        allow.set()
        await draining
        self.assertEqual(self.status()["active_trajectories"], 0)
        self.assertEqual(self.generated, [("first", OLD)])

    async def test_retired_proof_requires_auth_and_no_inflight_turn(self):
        lease = acquisition_id("example")
        url = "/trajectories/" + lease
        target = RolloutTarget(run=RUN, rollout_id=11, max_lag=0).model_dump()
        header = {"X-DIYRL-Release-After-Turn": "1"}
        self.assertEqual((await self.api.put("/trajectories/plain", json=target, headers=header)).status_code, 409)
        self.assertEqual((await self.api.get(url + "/release")).status_code, 409)
        for _ in range(2):
            self.assertEqual((await self.api.put(url, json=target, headers=header)).status_code, 200)
        self.assertEqual((await self.api.put(url, json=target)).status_code, 409)
        with self.worker.trajectories.turn(lease, "a"):
            self.assertEqual((await self.api.delete(url)).status_code, 202)
            self.assertEqual((await self.api.get(url + "/release")).status_code, 409)
        self.assertEqual((await self.api.get(url + "/release", headers={"Authorization": ""})).status_code, 401)
        status = await self.api.get(url + "/release")
        self.assertEqual(status.json(), {"acquisition": lease, "policy": OLD, "state": "retired"})
        self.assertEqual(status.headers["Cache-Control"], "no-store")

    async def test_unverified_reconciliation_cannot_reopen_worker(self):
        await self.turn()
        async def wrong_version(request):
            if request.method == "GET":
                return httpx.Response(200, json={"acquisition": self.paths("PUT")[0].split("/")[-1],
                                                 "state": "retired", "policy": NEW})
            raise httpx.ReadTimeout("no DELETE acknowledged", request=request)
        self.fault = wrong_version
        with self.assertRaises(HTTPException) as failed:
            await self.drain()
        self.assertIn("ReceiptMismatch", failed.exception.detail)
        self.assertTrue(self.status()["failed"])
        self.assertEqual(self.status()["active_trajectories"], 1)
        self.assertEqual(self.worker.trajectories.occupied, 1)
        self.assertEqual(self.generated, [("first", OLD)])

    async def test_lost_delete_ack_then_same_session_reacquisition_and_old_duplicates(self):
        await self.turn()
        applied, allow = asyncio.Event(), asyncio.Event()

        async def lose_ack(request):
            self.fault = None
            response = await self.transport.handle_async_request(request)
            await response.aread()
            self.assertEqual(response.status_code, 204)
            applied.set()
            await asyncio.wait_for(allow.wait(), 2)
            raise httpx.ReadTimeout("lost ack", request=request)

        self.fault = lose_ack
        cleanup = self.release()
        await asyncio.wait_for(applied.wait(), 2)
        self.assertIs(cleanup, self.release())
        next_turn = asyncio.create_task(self.turn("second"))
        await asyncio.sleep(0)
        self.assertEqual(self.status()["pending_releases"], 1)
        self.assertEqual(self.status()["active_trajectories"], 1)
        self.assertEqual(self.worker.trajectories.occupied, 0)
        self.assertEqual(len(self.paths("PUT")), 1)
        allow.set()
        await asyncio.wait_for(next_turn, 2)
        old, current = self.paths("PUT")
        self.assertNotEqual(old, current)
        self.assertEqual(self.paths("DELETE"), [old, old])
        self.assertEqual(self.paths("POST"), [old + "/generate", current + "/generate"])
        for _ in range(2):
            self.assertEqual((await self.api.delete(old)).status_code, 204)
        self.assertEqual((await self.api.put(old, json=json.loads(self.requests[0].content))).status_code, 409)
        self.assertEqual((await self.api.post(old + "/generate", json={"rid": "first"})).status_code, 409)
        self.assertEqual((await self.api.post(current + "/generate", json={"rid": "second"})).status_code, 409)
        self.assertEqual(self.worker.trajectories.occupied, 1)
        with self.assertRaises(HTTPException):
            await self.turn("first")
        await self.turn("third")
        await self.pool.drop("episode")
        self.assertEqual(self.status()["active_trajectories"], 0)
        self.assertEqual(self.worker.trajectories.occupied, 0)
        self.assertEqual(self.generated, [("first", OLD), ("second", OLD), ("third", OLD)])

    async def test_duplicate_registration_and_delete_overtaking_put(self):
        async def lose_registration(request):
            self.fault = None
            result = await self.transport.handle_async_request(request)
            await result.aread()
            raise httpx.ReadError("lost PUT", request=request)

        self.fault = lose_registration
        await self.turn()
        self.assertEqual(self.paths("PUT"), [self.paths("PUT")[0]] * 2)
        self.assertEqual(len(self.generated), 1)
        await self.pool.drop("episode")
        path = "/trajectories/" + acquisition_id("x" * 96)
        self.assertEqual(len(path.split("/")[-1]), 96)
        self.assertEqual((await self.api.delete(path)).status_code, 204)
        self.assertEqual((await self.api.put(path, json=json.loads(self.requests[0].content))).status_code, 409)
        self.assertEqual(self.worker.trajectories.occupied, 0)

    async def test_cancelled_close_and_simultaneous_drain_share_one_release(self):
        await self.turn()
        entered, allow = asyncio.Event(), asyncio.Event()

        async def slow(request):
            entered.set()
            await asyncio.wait_for(allow.wait(), 2)
            return await self.transport.handle_async_request(request)

        self.fault = slow
        closing = asyncio.create_task(self.pool.drop("episode", finish=True))
        await asyncio.wait_for(entered.wait(), 2)
        draining = asyncio.create_task(self.drain())
        closing.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await closing
        self.assertFalse(draining.done())
        self.assertEqual(self.status()["pending_releases"], 1)
        with self.assertRaises(HTTPException):
            self.pool.open_worker("studio", self.ready)
        allow.set()
        await draining
        self.assertEqual(len(self.paths("DELETE")), 1)
        self.assertEqual(self.pool.status()["trajectories"], 0)
        self.assertEqual(self.worker.trajectories.occupied, 0)

    async def test_stock_finish_retries_pending_and_temporary_http_errors(self):
        await self.turn()
        results = iter([202, 503])

        async def delayed(request):
            status = next(results, None)
            if status:
                self.assertEqual(self.status()["active_trajectories"], 1)
                return httpx.Response(status)
            return await self.transport.handle_async_request(request)

        self.fault = delayed
        receipt = await self.pool.drop("episode", finish=True)
        self.assertEqual(len(receipt["turns"]), 1)
        self.assertEqual(self.paths("DELETE"), self.paths("PUT") * 3)
        self.assertEqual(self.generated, [("first", OLD)])
        self.assertEqual(self.worker.trajectories.occupied, 0)
        metrics = (await self.drain())["lease_cleanup"]
        self.assertEqual((metrics["retries"], metrics["recovered"]), (2, 1))
        self.assertEqual((metrics["pending"], metrics["peak_pending"]), (0, 1))

    async def test_wrong_registered_version_blocks_generation_and_drain(self):
        async def mismatch(request):
            self.fault = None
            return httpx.Response(200, json={"version": NEW})

        self.fault = mismatch
        with self.assertRaises(HTTPException):
            await self.turn()
        await self.pool.drop("episode")
        self.assertEqual(self.generated, [])
        with self.assertRaises(HTTPException) as failed:
            await self.drain()
        self.assertIn("different policy", failed.exception.detail)

    async def test_cancelled_turn_aborts_same_acquisition_and_blocks_publication(self):
        started = asyncio.Event()

        async def pause(request):
            if request.url.path.endswith("/generate"):
                started.set()
                await asyncio.Event().wait()
            return await self.transport.handle_async_request(request)

        self.fault = pause
        task = asyncio.create_task(self.turn())
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        await self.pool.drop("episode")
        lease, = self.paths("PUT")
        self.assertEqual(self.paths("POST"), [lease + "/generate", lease + "/abort_request"])
        self.assertEqual(self.paths("DELETE"), [lease])
        self.assertEqual(self.worker.trajectories.occupied, 0)
        with self.assertRaises(HTTPException) as failed:
            await self.drain()
        self.assertIn("CancelledError", failed.exception.detail)

    async def test_delete_during_active_turn_is_not_a_free_slot(self):
        path = "/trajectories/" + acquisition_id("active")
        exact = RolloutTarget(run=RUN, rollout_id=11, max_lag=0).model_dump()
        self.assertEqual((await self.api.put(path, json=TARGET.model_dump())).status_code, 409)
        self.assertEqual((await self.api.put(path, json=exact)).status_code, 200)
        with self.worker.trajectories.turn(path.split("/")[-1], "active"):
            self.assertEqual((await self.api.delete(path)).status_code, 202)
            self.assertEqual((await self.api.delete(path)).status_code, 202)
            self.assertEqual(self.worker.trajectories.occupied, 1)
            self.assertEqual((await self.api.put(path, json=exact)).status_code, 409)
        self.assertEqual((await self.api.delete(path)).status_code, 204)
        self.assertEqual(self.worker.trajectories.occupied, 0)

    async def test_unreachable_release_is_bounded_and_prevents_publication(self):
        await self.turn()

        async def offline(request):
            raise httpx.ConnectError("fixture-token", request=request)

        self.fault = offline
        with self.assertRaises(httpx.HTTPStatusError) as failure:
            await asyncio.wait_for(self.publish_next(), 3)
        self.assertEqual(failure.exception.response.status_code, 503)
        self.assertIn("first=ConnectError", failure.exception.__notes__[0])
        self.assertEqual(self.worker.active.version, OLD)
        self.worker._reload.assert_not_awaited()
        self.assertEqual(self.status()["active_trajectories"], 1)
        self.assertTrue(self.status()["failed"])
        self.assertEqual(self.pool.status()["lease_cleanup"]["unresolved"], 1)
        with self.assertRaises(HTTPException):
            await self.turn("second")
        with self.assertRaises(HTTPException):
            await self.drain()
        self.assertEqual(len(self.paths("DELETE")), 3)
        self.assertEqual(len(self.generated), 1)

    async def test_auth_failure_is_terminal_and_does_not_discard_completed_turn(self):
        await self.turn()

        async def forbidden(request):
            return httpx.Response(401, text="fixture-token")

        self.fault = forbidden
        self.assertEqual(len((await self.pool.drop("episode", finish=True))["turns"]), 1)
        with self.assertRaises(HTTPException) as failed:
            await self.drain()
        self.assertIn("HTTP-401", failed.exception.detail)
        self.assertNotIn("fixture-token", failed.exception.detail)
        self.assertEqual(len(self.paths("DELETE")), 1)
        self.assertEqual(self.status()["active_trajectories"], 1)

    async def test_slow_cleanup_times_out_and_records_loop_lag(self):
        await self.turn()

        async def stalled(request):
            await asyncio.Event().wait()

        self.fault = stalled
        with patch("diyrl.generation.lease_cleanup._DEADLINE", 0.05):
            await asyncio.wait_for(self.release(), 1)
        self.assertEqual(len(self.paths("DELETE")), 1)
        self.assertIn("TimeoutError", self.status()["first_failure"])
        self.assertGreater(self.pool.status()["lease_cleanup"]["loop_lag_max_seconds"], 0)

    async def test_lost_generation_response_is_never_retried_or_repaired_by_delete(self):
        async def lose_generation(request):
            response = await self.transport.handle_async_request(request)
            if request.url.path.endswith("/generate"):
                await response.aread()
                raise httpx.RemoteProtocolError("ambiguous generation", request=request)
            return response

        self.fault = lose_generation
        with self.assertRaises(httpx.RemoteProtocolError):
            await self.turn()
        await self.pool.drop("episode")
        self.assertEqual(self.generated, [("first", OLD)])
        self.assertEqual(self.worker.trajectories.occupied, 0)
        with self.assertRaises(HTTPException) as failed:
            await self.drain()
        self.assertIn("uncertain", failed.exception.detail)

    async def test_abort_while_queued_does_not_dispatch(self):
        self.pool.register("busy", TARGET)
        await self.pool.generate([3], {}, routing_key="busy", request_id="busy", logprob_start_len=-1)
        queued = asyncio.create_task(self.turn())
        await asyncio.sleep(0)
        self.assertFalse(queued.done())
        await self.pool.abort_request("first", routing_key="episode")
        with self.assertRaises(HTTPException):
            await asyncio.wait_for(queued, 1)
        self.assertEqual(self.generated, [("busy", OLD)])
        self.assertEqual(len(self.paths("POST")), 1)

    async def test_abort_during_put_releases_without_sampling(self):
        started, allow = asyncio.Event(), asyncio.Event()

        async def slow_put(request):
            response = await self.transport.handle_async_request(request)
            if request.method == "PUT":
                started.set()
                await asyncio.wait_for(allow.wait(), 2)
            return response

        self.fault = slow_put
        task = asyncio.create_task(self.turn())
        await asyncio.wait_for(started.wait(), 2)
        await self.pool.abort_request("first", routing_key="episode")
        allow.set()
        with self.assertRaises(HTTPException):
            await task
        await self.drain()
        self.assertEqual(self.paths("POST"), [])
        self.assertEqual(self.paths("DELETE"), self.paths("PUT"))
        self.assertEqual(self.worker.trajectories.occupied, 0)

    async def test_unknown_delete_fences_put_without_proving_retirement(self):
        url = "/trajectories/" + acquisition_id("never-acquired")
        self.assertEqual((await self.api.delete(url)).status_code, 204)
        self.assertEqual((await self.api.get(url + "/release")).status_code, 409)
        target = dict(run=RUN, rollout_id=11, max_lag=0)
        self.assertEqual((await self.api.put(url, json=target)).status_code, 409)

    async def test_late_delete_after_activation_does_not_relabel_an_old_proof(self):
        await self.turn()
        url, = self.paths("PUT")
        await self.release()
        for _ in range(2):
            self.assertEqual((await self.api.delete(url)).status_code, 204)
            self.assertEqual((await self.api.get(url + "/release")).json()["policy"], OLD)
        await self.publish_next()
        self.assertEqual((await self.api.delete(url)).status_code, 204)
        self.assertEqual((await self.api.get(url + "/release")).status_code, 409)
        self.assertEqual(self.generated, [("first", OLD)])

    async def test_failed_single_turn_cannot_be_resampled_with_new_request_id(self):
        url = "/trajectories/" + acquisition_id("failed")
        await self.api.put(url, json=dict(run=RUN, rollout_id=11, max_lag=0),
                           headers={"X-DIYRL-Release-After-Turn": "1"})
        sampled = AsyncMock(side_effect=HTTPException(502, "lost native reply"))
        with patch.object(self.worker, "_generate", sampled):
            for rid, expected in (("first", 502), ("first", 409), ("second", 409)):
                response = await self.api.post(url + "/generate", json={"rid": rid, "input_ids": [3]})
                self.assertEqual(response.status_code, expected)
        sampled.assert_awaited_once()
        self.assertEqual((await self.api.get(url + "/release")).status_code, 409)
        self.assertEqual((await self.api.delete(url)).status_code, 204)

    async def test_dense_native_contradictions_cannot_issue_a_release_receipt(self):
        for i, changed in enumerate((dict(id="different"), dict(finish_reason={"type": "abort"}))):
            url = "/trajectories/" + acquisition_id(f"turn{i}")
            target = dict(run=RUN, rollout_id=11, max_lag=0)
            (await self.api.put(url, json=target, headers={"X-DIYRL-Release-After-Turn": "1"})).raise_for_status()
            meta = {"id": "first", "finish_reason": {"type": "stop"}, "weight_version": OLD,
                    "prompt_tokens": 1, "output_token_logprobs": [[-0.25, 10, None]], **changed}
            bad = httpx.Response(200, request=httpx.Request("POST", ORIGIN),
                                 json={"output_ids": [10], "meta_info": meta})
            with patch.object(self.worker.http, "post", return_value=bad), self.subTest(changed=changed):
                response = await self.api.post(url + "/generate", json={"rid": "first", "input_ids": [3]})
                self.assertEqual(response.status_code, 502)
                self.assertEqual((await self.api.get(url + "/release")).status_code, 409)
            self.assertEqual((await self.api.delete(url)).status_code, 204)

    async def test_malformed_controller_reply_cannot_be_cleared_by_cleanup(self):
        self.pool.release_after_turn = True

        async def malformed(request):
            response = await self.transport.handle_async_request(request)
            if request.method == "POST":
                await response.aread()
                data = response.json()
                data["meta_info"]["input_token_logprobs"] = 0.125
                return httpx.Response(200, request=request, json=data)
            return response
        self.fault = malformed
        with self.assertRaises(httpx.DecodingError):
            await self.turn()
        with self.assertRaises(HTTPException) as blocked:
            await self.drain()
        self.assertEqual(blocked.exception.status_code, 503)
        self.assertEqual(self.generated, [("first", OLD)])
        self.assertEqual(self.pool.release_metrics.inline_confirmed, 0)
