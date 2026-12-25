import asyncio
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from fastapi import FastAPI, HTTPException
import httpx

from diyrl.generation.hybrid_pool import Cohort, DrainRequest, HybridRouterClient, WorkerReady, add_hybrid_routes, main
from diyrl.generation.scheduler import RolloutTarget


RUN = "2" * 32
OLD = f"{RUN}-000041"
NEW = f"{RUN}-000042"
TARGET = RolloutTarget(run=RUN, rollout_id=42)
DISK_ORIGINS = {"studio": "http://mac.test", "spark": "http://spark.test"}


def disk_worker(name, version, limit=12):
    return WorkerReady(backend="mac" if name == "studio" else "cuda", url=DISK_ORIGINS[name],
                       slots=1, version=version, native_version=version,
                       max_input_tokens=limit - 1, max_context_tokens=limit)


def output(version: str, output_id: int = 17, *, prompt_tokens: int = 1) -> httpx.Response:
    return httpx.Response(200, json={
        "text": "run",
        "output_ids": [output_id],
        "meta_info": {
            "prompt_tokens": prompt_tokens, "cached_tokens": 0, "weight_version": version,
            "output_token_logprobs": [[-0.25, output_id, None]], "finish_reason": {"type": "stop"},
        },
    })


class HybridPoolTests(unittest.IsolatedAsyncioTestCase):
    def pool(self, dispatch, **kwargs):
        pool = HybridRouterClient("http://mac.test", "secret", transport=httpx.MockTransport(dispatch), **kwargs)
        self.addAsyncCleanup(pool.close)
        return pool

    def test_proxy_configures_tito_preemption_from_schedule_for_both_transports(self):
        with TemporaryDirectory() as directory:
            token = Path(directory) / "token"
            token.write_text("test")
            argv = ["hybrid-proxy", "--token-file", str(token), "--worker", DISK_ORIGINS["studio"],
                    "--port", "38000", "--checkpoint", directory]
            for schedule in ("sync", "async"):
                for adapter in ("disk-sidecar", "slime-ipc"):
                    env = {"DIYRL_ROLLOUT_SCHEDULE": schedule, "DIYRL_SPARK_ADAPTER": adapter,
                           "DIYRL_MAC_WORKER_ID": "studio", "DIYRL_SPARK_DISK_WORKERS": '{"spark":"http://spark.test"}'}
                    with (self.subTest(schedule=schedule, adapter=adapter), patch.dict(os.environ, env, clear=True),
                          patch.object(sys, "argv", argv), patch("diyrl.generation.hybrid_pool.HybridRouterClient") as pool,
                          patch("diyrl.generation.hybrid_pool.tito_app") as app,
                          patch("diyrl.generation.hybrid_pool.add_hybrid_routes"), patch("uvicorn.run")):
                        main()
                        self.assertEqual(pool.call_args.kwargs["cohort_origins"],
                                         DISK_ORIGINS if adapter == "disk-sidecar" else None)
                        self.assertEqual(pool.call_args.kwargs["require_exact_policy"], schedule == "sync")
                        self.assertEqual(app.call_args.kwargs["partial_rollout"], schedule == "async")
                        self.assertEqual(app.call_args.kwargs["max_partial_rollout_preempts"], 1 if schedule == "async" else None)

    def test_spark_only_proxy_cli_accepts_a_cuda_inventory_without_a_mac(self):
        with TemporaryDirectory() as directory:
            token = Path(directory) / "token"
            token.write_text("test")
            argv = ["hybrid-proxy", "--token-file", str(token), "--port", "38000", "--checkpoint", directory]
            env = {"DIYRL_SPARK_ADAPTER": "disk-sidecar", "DIYRL_ROLLOUT_SCHEDULE": "sync",
                   "DIYRL_SPARK_DISK_WORKERS": '{"a":"http://a.test","b":"http://b.test"}'}
            with (patch.dict(os.environ, env, clear=True), patch.object(sys, "argv", argv),
                  patch("diyrl.generation.hybrid_pool.HybridRouterClient") as factory,
                  patch("diyrl.generation.hybrid_pool.tito_app") as app,
                  patch("diyrl.generation.hybrid_pool.add_hybrid_routes"), patch("uvicorn.run")):
                main()
        self.assertIsNone(factory.call_args.args[0])
        self.assertEqual(factory.call_args.kwargs["cohort_origins"], {"a": "http://a.test", "b": "http://b.test"})
        self.assertTrue(factory.call_args.kwargs["require_exact_policy"])
        self.assertEqual(app.call_args.args[0], "http://127.0.0.1:38000")
        self.assertFalse(app.call_args.kwargs["partial_rollout"])

    def active_spark(self, dispatch):
        pool = HybridRouterClient(None, "test", cohort_origins={"spark": DISK_ORIGINS["spark"]},
                                  transport=httpx.MockTransport(dispatch))
        self.addAsyncCleanup(pool.close)
        pool.open_cohort(Cohort(version=NEW, manifest_sha256="a"*64, workers={"spark": disk_worker("spark", NEW)}))
        pool.register("episode", RolloutTarget(run=RUN, rollout_id=42, max_lag=0))
        return pool

    async def test_pre_dispatch_timeout_retries_same_turn_once_on_the_same_lease(self):
        calls = []

        def dispatch(request):
            calls.append((request.url, request.content))
            self.assertEqual(pool.workers["spark"].reserved, 1)
            if len(calls) == 1:
                raise httpx.ConnectTimeout("connect", request=request)
            return output(NEW)

        pool = self.active_spark(dispatch)
        with self.assertLogs("diyrl.generation.hybrid_pool", "WARNING"):
            reply = await pool.generate([3], {"max_new_tokens": 1}, routing_key="episode", request_id="turn")
        self.assertEqual(reply.output_ids, [17])
        self.assertEqual(calls, [calls[0], calls[0]])
        self.assertEqual(json.loads(calls[0][1])["rid"], "turn")
        receipt = await pool.drop("episode", finish=True)
        self.assertEqual(len(receipt["turns"]), 1)
        self.assertEqual(pool.workers["spark"].reserved, 0)
        self.assertIsNotNone(pool.cohort)

    async def test_persistent_connection_error_stops_after_two_attempts_without_native_abort(self):
        calls = []

        def dispatch(request):
            calls.append(request.url.path.rsplit("/", 1)[-1])
            raise httpx.ConnectError("offline", request=request)

        pool = self.active_spark(dispatch)
        with self.assertLogs("diyrl.generation.hybrid_pool", "ERROR"), self.assertRaises(httpx.ConnectError):
            await pool.generate([3], {}, routing_key="episode", request_id="turn")
        self.assertEqual(calls, ["generate", "generate"])
        self.assertIsNone(pool.cohort)
        await pool.drop("episode")
        self.assertEqual(pool.workers["spark"].reserved, 0)

    async def test_abort_during_connect_prevents_redispatch(self):
        calls = []

        async def dispatch(request):
            calls.append(request.url.path.rsplit("/", 1)[-1])
            if calls[-1] == "generate":
                await pool.abort_request("turn", routing_key="episode")
                raise httpx.ConnectTimeout("connect", request=request)
            return httpx.Response(200)

        pool = self.active_spark(dispatch)
        with self.assertLogs("diyrl.generation.hybrid_pool", "ERROR"), self.assertRaises(httpx.ConnectTimeout):
            await pool.generate([3], {}, routing_key="episode", request_id="turn")
        self.assertEqual(calls, ["generate", "abort_request"])
        await pool.drop("episode")

    async def test_uncertain_generation_logs_transport_type_and_closes_cohort_without_retry(self):
        for error in (httpx.RemoteProtocolError, httpx.ReadTimeout, httpx.WriteTimeout):
            with self.subTest(error=error):
                calls = []

                def dispatch(request):
                    calls.append(request.url.path.rsplit("/", 1)[-1])
                    if calls[-1] == "generate":
                        raise error("uncertain completion", request=request)
                    return httpx.Response(409)

                pool = self.active_spark(dispatch)
                with self.assertLogs("diyrl.generation.hybrid_pool", "ERROR") as messages:
                    with self.assertRaises(error):
                        await pool.generate([3], {"max_new_tokens": 1}, routing_key="episode", request_id="turn")
                self.assertIn(error.__name__, messages.output[0])
                self.assertEqual(calls, ["generate", "abort_request"])
                self.assertIsNone(pool.cohort)
                self.assertTrue(pool.workers["spark"].failed)
                await pool.drop("episode")

    async def test_cuda_only_sync_checks_versions_and_limits_on_each_transport(self):
        origins = {"a": "http://a.test", "b": "http://b.test"}
        exact = RolloutTarget(run=RUN, rollout_id=42, max_lag=0)
        for adapter in ("disk-sidecar", "slime-ipc"):
            with self.subTest(adapter=adapter):
                disk = adapter == "disk-sidecar"
                native_version = NEW if disk else "1"
                calls = []

                def dispatch(request):
                    calls.append((request.url.host, request.url.path, request.headers.get("Authorization")))
                    return output(native_version)

                pool = HybridRouterClient(None, "test", cohort_origins=origins if disk else None,
                                          transport=httpx.MockTransport(dispatch))
                self.addAsyncCleanup(pool.close)
                workers = {name: WorkerReady(backend="cuda", url=url, slots=1, version=NEW,
                                             native_version=native_version, max_input_tokens=3, max_context_tokens=4)
                           for name, url in origins.items()}
                if disk:
                    cohort = Cohort(version=NEW, manifest_sha256="a" * 64, workers=workers)
                    unconfigured = workers["a"].model_copy(update={"url": "http://other.test"})
                    with self.assertRaises(HTTPException) as wrong_origin:
                        pool.open_cohort(cohort.model_copy(update={"workers": {**workers, "a": unconfigured}}))
                    self.assertEqual(wrong_origin.exception.status_code, 409)
                    pool.open_cohort(cohort)
                else:
                    with self.assertRaises(HTTPException) as wrong_backend:
                        pool.open_worker("studio", WorkerReady(backend="mac", url="http://other.test", slots=1,
                                                              version=NEW, native_version=NEW))
                    self.assertEqual(wrong_backend.exception.status_code, 409)
                    for name, ready in workers.items():
                        pool.open_worker(name, ready)
                with self.assertRaises(HTTPException) as stale:
                    pool.register("stale", TARGET)
                self.assertEqual(stale.exception.status_code, 409)
                for session in ("first", "second"):
                    pool.register(session, exact)
                    result = await pool.generate([3], {"max_new_tokens": 1}, routing_key=session, request_id=session)
                    self.assertEqual(result.output_versions, [NEW])
                pool.register("overlong", exact)
                with self.assertRaises(HTTPException) as too_long:
                    await asyncio.wait_for(pool.generate([1, 2, 3, 4], {"max_new_tokens": 2},
                                                         routing_key="overlong", request_id="long"), timeout=1)
                self.assertEqual(too_long.exception.status_code, 422)
                await pool.drop("overlong")
                for session, name in (("first", "a"), ("second", "b")):
                    turn, = (await pool.drop(session, finish=True))["turns"]
                    self.assertEqual((turn["backend"], turn["worker_id"], turn["version"]), ("cuda", name, NEW))
                path = f"/policies/{NEW}/generate" if disk else "/generate"
                auth = "Bearer test" if disk else None
                self.assertEqual(calls, [("a.test", path, auth), ("b.test", path, auth)])

    async def test_spark_only_turn_uses_remaining_native_context(self):
        received = []

        def dispatch(request):
            payload = json.loads(request.content)
            received.append(payload["sampling_params"]["max_new_tokens"])
            return output(NEW, prompt_tokens=len(payload["input_ids"]))

        origin = "http://spark.test"
        pool = HybridRouterClient(None, "test", cohort_origins={"spark": origin},
                                  transport=httpx.MockTransport(dispatch))
        self.addAsyncCleanup(pool.close)
        ready = WorkerReady(backend="cuda", url=origin, slots=1, version=NEW, native_version=NEW,
                            max_input_tokens=36857, max_context_tokens=36862)
        pool.open_cohort(Cohort(version=NEW, manifest_sha256="0" * 64, workers={"spark": ready}))
        pool.register("episode", RolloutTarget(run=RUN, rollout_id=42, max_lag=0))
        params = {"max_new_tokens": 4096}
        for length in (32766, 32767, 35000, 36857):
            reply = await pool.generate([1] * length, params, routing_key="episode", request_id=f"turn-{length}")
            self.assertEqual(reply.output_versions, [NEW])
        self.assertEqual(received, [4096, 4095, 1862, 5])
        self.assertEqual(params, {"max_new_tokens": 4096})
        with self.assertRaisesRegex(HTTPException, "fit this prompt"):
            await pool.generate([1] * 36858, params, routing_key="episode", request_id="too-long")
        self.assertEqual(len(received), 4)

    async def test_spark_only_turn_waits_for_largest_current_policy_window(self):
        received = []

        def dispatch(request):
            payload = json.loads(request.content)
            received.append((request.url.host, payload["sampling_params"]["max_new_tokens"]))
            return output("2", prompt_tokens=len(payload["input_ids"]))

        pool = HybridRouterClient(None, "test", transport=httpx.MockTransport(dispatch))
        self.addAsyncCleanup(pool.close)
        for name, limit, version in (("a", 8, NEW), ("b", 12, NEW), ("old", 20, OLD)):
            pool.open_worker(name, WorkerReady(backend="cuda", url=f"http://{name}.test", slots=1,
                                              version=version, native_version="2" if version == NEW else "1",
                                              max_input_tokens=limit - 1, max_context_tokens=limit))
        for session in ("first", "second"):
            pool.register(session, RolloutTarget(run=RUN, rollout_id=42, max_lag=0))
        params = {"max_new_tokens": 10}
        await pool.generate([1] * 7, params, routing_key="first", request_id="hold")
        pending = asyncio.create_task(pool.generate([1] * 7, params, routing_key="second", request_id="wait"))
        await asyncio.sleep(0)
        self.assertFalse(pending.done())
        await pool.drop("first")
        await asyncio.wait_for(pending, timeout=2)
        self.assertEqual(received, [("b.test", 5), ("b.test", 5)])

    async def test_sync_ipc_requires_an_exact_ready_policy_and_rejects_a_looser_http_target(self):
        pool = self.pool(lambda request: output("native-42"), require_exact_policy=True)
        app = FastAPI()
        add_hybrid_routes(app, pool)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test",
                                     headers={"Authorization": "Bearer secret"}) as proxy:
            endpoint = "/hybrid/trajectories/episode"
            exact = TARGET.model_dump() | {"max_lag": 0}
            pool.open_worker("older", WorkerReady(backend="cuda", url="http://old.test", slots=1,
                                                  version=OLD, native_version="native-41"))
            self.assertEqual((await proxy.put(endpoint, json=exact)).status_code, 409)
            pool.open_worker("current", WorkerReady(backend="cuda", url="http://current.test", slots=1,
                                                    version=NEW, native_version="native-42"))
            self.assertEqual((await proxy.put(endpoint, json=TARGET.model_dump())).status_code, 409)
            self.assertEqual((await proxy.put(endpoint, json=exact)).status_code, 200)
            reply = await pool.generate([3], {}, routing_key="episode", request_id="turn")
            self.assertEqual(reply.weight_version, NEW)
            self.assertEqual((await pool.drop("episode", finish=True))["turns"][0]["worker_id"], "current")

    async def test_drain_waits_for_turn_then_hands_off_existing_tito_session(self):
        launched = asyncio.Event()
        resolve = asyncio.Event()
        requests = []

        async def dispatch(request):
            host, path = request.url.host, request.url.path
            requests.append((request.method, host, path))
            self.assertEqual(request.headers.get("authorization"), "Bearer secret" if host == "mac.test" else None)
            if request.method == "PUT":
                return httpx.Response(200, json={"version": OLD})
            if request.method == "DELETE":
                return httpx.Response(204)
            if host == "mac.test":
                launched.set()
                await resolve.wait()
                return output(OLD)
            return output("11", 18)

        pool = self.pool(dispatch)
        pool.open_worker("mac", WorkerReady(backend="mac", url="http://mac.test", slots=1, version=OLD, native_version=OLD))
        pool.register("test", TARGET)
        active = asyncio.create_task(pool.generate([3], {}, routing_key="test", request_id="dressage-test-alf-step0-rid"))
        draining = None
        try:
            await asyncio.wait_for(launched.wait(), 2)
            pool.open_worker("spark", WorkerReady(backend="cuda", url="http://spark.test", slots=1, version=NEW, native_version="11"))
            draining = asyncio.create_task(pool.drain(DrainRequest(backend="mac", timeout=2)))
            await asyncio.sleep(0)
            self.assertFalse(pool.status()["workers"]["mac"]["accepting"])
            self.assertEqual(pool.status()["workers"]["mac"]["in_flight"], 1)
            self.assertFalse(draining.done())
        finally:
            resolve.set()
            old = await asyncio.wait_for(active, 2)
            if draining is not None:
                await draining
        self.assertEqual(old.output_versions, [OLD])
        self.assertEqual(pool.status()["workers"]["mac"]["active_trajectories"], 0)

        newer = await pool.generate([4], {}, routing_key="test", request_id="dressage-test-alf-step1-rid")
        self.assertEqual(newer.weight_version, NEW)
        self.assertEqual(newer.output_ids, [18])
        receipt = await pool.drop("test", finish=True)
        self.assertEqual(
            [(turn["turn_id"], turn["backend"], turn["version"], turn["output_logprobs"]) for turn in receipt["turns"]],
            [("alf-step0", "mac", OLD, [-0.25]), ("alf-step1", "cuda", NEW, [-0.25])],
        )
        lease = requests[0][2]
        self.assertRegex(lease, r"^/trajectories/acq-[0-9a-f]{32}-test$")
        self.assertEqual(requests.count(("DELETE", "mac.test", lease)), 1)
        self.assertEqual(pool.status()["trajectories"], 0)

    async def test_sticky_route_and_no_migration_to_an_older_policy(self):
        async def dispatch(request):
            if request.method == "PUT":
                return httpx.Response(200, json={"version": OLD})
            if request.method == "DELETE":
                return httpx.Response(204)
            return output(OLD if request.url.host == "mac.test" else "11")

        pool = self.pool(dispatch, admission_timeout=0.01)
        pool.open_worker("mac", WorkerReady(backend="mac", url="http://mac.test", slots=1, version=OLD, native_version=OLD))
        pool.register("test", TARGET)
        first = await pool.generate([3], {}, routing_key="test", request_id="one")
        pool.open_worker("spark", WorkerReady(backend="cuda", url="http://spark.test", slots=1, version=NEW, native_version="11"))
        second = await pool.generate([3], {}, routing_key="test", request_id="two")
        self.assertEqual([first.weight_version, second.weight_version], [OLD, OLD])
        await pool.drain(DrainRequest(backend="mac", timeout=1))
        await pool.generate([3], {}, routing_key="test", request_id="three")

        await pool.drain(DrainRequest(backend="cuda", timeout=1))
        pool.open_worker("mac", WorkerReady(backend="mac", url="http://mac.test", slots=1, version=OLD, native_version=OLD))
        with self.assertRaises(HTTPException) as exc:
            await pool.generate([3], {}, routing_key="test", request_id="four")
        self.assertEqual(exc.exception.status_code, 504)

    async def test_disk_spark_uses_versioned_generate_and_abort_then_hands_off_at_turn_boundary(self):
        started, finish = asyncio.Event(), asyncio.Event()
        requests = []

        async def dispatch(request):
            self.assertEqual(request.headers["authorization"], "Bearer secret")
            requests.append((request.url.host, request.url.path))
            if request.url.path == f"/policies/{OLD}/generate":
                started.set()
                await finish.wait()
                return output(OLD)
            if request.url.path == f"/policies/{OLD}/abort_request":
                return httpx.Response(200, json={"success": True})
            if request.method == "PUT":
                return httpx.Response(200, json={"version": NEW})
            if request.method == "DELETE":
                return httpx.Response(204)
            return output(NEW)

        pool = self.pool(dispatch, cohort_origins=DISK_ORIGINS, individual_admission=True)
        pool.open_worker("spark", disk_worker("spark", OLD))
        pool.register("episode", TARGET)
        first = asyncio.create_task(pool.generate([3], {}, routing_key="episode", request_id="turn1"))
        try:
            await asyncio.wait_for(started.wait(), 2)
            pool.open_worker("studio", disk_worker("studio", NEW))
            draining = asyncio.create_task(pool.drain(DrainRequest(backend="cuda", timeout=2)))
            await asyncio.sleep(0)
            self.assertFalse(draining.done())
            self.assertTrue(pool.status()["workers"]["studio"]["accepting"])
            await pool.abort_request("turn1", routing_key="episode")
        finally:
            finish.set()
            await first
        await draining
        await pool.generate([4], {}, routing_key="episode", request_id="turn2")
        receipt = await pool.drop("episode", finish=True)
        self.assertEqual([(t["worker_id"], t["version"]) for t in receipt["turns"]],
                         [("spark", OLD), ("studio", NEW)])
        lease = requests[2][1]
        self.assertRegex(lease, r"^/trajectories/acq-[0-9a-f]{32}-episode$")
        self.assertEqual(requests, [("spark.test", f"/policies/{OLD}/generate"),
                                    ("spark.test", f"/policies/{OLD}/abort_request"),
                                    ("mac.test", lease),
                                    ("mac.test", f"{lease}/generate"),
                                    ("mac.test", lease)])

    async def test_disk_worker_registers_only_its_configured_origin_native_policy_and_limits(self):
        pool = self.pool(lambda _: self.fail("Invalid registration reached a worker"),
                         cohort_origins=DISK_ORIGINS, individual_admission=True)
        valid = disk_worker("spark", NEW)
        for name, changes in (("other", {}), ("spark", {"url": "http://other.test"}),
                              ("spark", {"url": DISK_ORIGINS["studio"]}), ("spark", {"backend": "mac"}),
                              ("spark", {"native_version": OLD}), ("spark", {"max_input_tokens": None})):
            with self.subTest(name=name, changes=changes), self.assertRaises(HTTPException) as rejected:
                pool.open_worker(name, valid.model_copy(update=changes))
            self.assertEqual(rejected.exception.status_code, 409)
        self.assertEqual(pool.status()["workers"], {})

    async def test_disk_capacity_waits_for_returning_spark_and_rejects_impossible_turn(self):
        pool = self.pool(lambda _: output(NEW, prompt_tokens=15), admission_timeout=2,
                         cohort_origins=DISK_ORIGINS, individual_admission=True)
        pool.open_worker("studio", disk_worker("studio", OLD, limit=12))
        pool.open_worker("spark", disk_worker("spark", OLD, limit=12))
        await pool.drain(DrainRequest(backend="cuda"))
        pool.register("episode", TARGET)
        waiting = asyncio.create_task(pool.generate([3] * 15, {"max_new_tokens": 1},
                                                   routing_key="episode", request_id="long"))
        await asyncio.sleep(0)
        self.assertFalse(waiting.done())
        pool.open_worker("spark", disk_worker("spark", NEW, limit=16))
        self.assertEqual((await asyncio.wait_for(waiting, 2)).weight_version, NEW)
        with self.assertRaises(HTTPException) as too_long:
            await pool.generate([3] * 15, {"max_new_tokens": 2}, routing_key="episode", request_id="too-long")
        self.assertEqual(too_long.exception.status_code, 422)

    async def test_turn_that_outgrows_a_spark_keeps_its_session_on_mac(self):
        async def dispatch(request):
            if request.method == "PUT":
                return httpx.Response(200, json={"version": NEW})
            if request.method == "DELETE":
                return httpx.Response(204)
            if request.url.host == "mac.test":
                return output(NEW, 18, prompt_tokens=4)
            return output("11", prompt_tokens=4)

        pool = self.pool(dispatch)
        spark = WorkerReady(
            backend="cuda", url="http://spark.test", slots=1, version=NEW, native_version="11",
            max_input_tokens=4, max_context_tokens=6,
        )
        self.assertFalse(spark.fits(5, 1))
        pool.open_worker("spark", spark)
        pool.register("test", TARGET)
        first = await pool.generate([3] * 4, {"max_new_tokens": 2}, routing_key="test", request_id="one")
        pool.open_worker("mac", WorkerReady(backend="mac", url="http://mac.test", slots=1, version=NEW, native_version=NEW))
        second = await pool.generate([3] * 4, {"max_new_tokens": 3}, routing_key="test", request_id="two")
        self.assertEqual([first.output_ids, second.output_ids], [[17], [18]])
        self.assertEqual(pool.status()["workers"]["spark"]["active_trajectories"], 0)
        receipt = await pool.drop("test", finish=True)
        self.assertEqual([(turn["backend"], turn["version"]) for turn in receipt["turns"]], [("cuda", NEW), ("mac", NEW)])

    async def test_bad_native_version_closes_pool_and_blocks_drain(self):
        pool = self.pool(lambda _: output("9"))
        pool.open_worker("spark", WorkerReady(backend="cuda", url="http://spark.test", slots=1, version=NEW, native_version="11"))
        pool.register("test", TARGET)
        with self.assertRaises(HTTPException) as response:
            await pool.generate([4], {}, routing_key="test", request_id="rid")
        self.assertEqual(response.exception.status_code, 502)
        with self.assertRaises(HTTPException) as response:
            await pool.drain(DrainRequest(backend="cuda", timeout=1))
        self.assertEqual(response.exception.status_code, 503)

    async def test_control_routes_require_a_bearer_token(self):
        pool = self.pool(lambda _: output("11"))
        app = FastAPI()
        add_hybrid_routes(app, pool)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test") as proxy:
            self.assertEqual((await proxy.get("/hybrid/status")).status_code, 401)
            proxy.headers["Authorization"] = "Bearer secret"
            response = await proxy.put("/hybrid/workers/spark", json={
                "backend": "cuda", "url": "http://spark.test", "slots": 1, "version": NEW, "native_version": "11",
            })
            self.assertEqual(response.status_code, 204, response.text)
            endpoint = "/hybrid/trajectories/test"
            self.assertEqual((await proxy.put(endpoint, json=TARGET.model_dump())).status_code, 200)
            self.assertEqual((await proxy.post(f"{endpoint}/finish")).json(), {"turns": []})
            self.assertEqual((await proxy.delete(endpoint)).status_code, 204)

    async def test_individual_disk_admission_uses_physical_studio_hostname(self):
        hostname = "Example-Mac-Studio.local"
        origins = {hostname: "http://mac.test", "spark": "http://spark.test"}
        pool = self.pool(lambda _: output(NEW), cohort_origins=origins, individual_admission=True)
        app = FastAPI()
        add_hybrid_routes(app, pool)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://proxy.test",
                                     headers={"Authorization": "Bearer secret"}) as client:
            response = await client.put(f"/hybrid/workers/{hostname}", json=disk_worker("studio", NEW).model_dump())
            self.assertEqual(response.status_code, 204, response.text)
            self.assertIn(hostname, (await client.get("/hybrid/status")).json()["workers"])
            self.assertEqual((await client.put(f"/hybrid/trajectories/{hostname}", json=TARGET.model_dump())).status_code, 422)
