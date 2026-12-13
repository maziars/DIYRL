import asyncio
from pathlib import Path
import tempfile
from threading import Event
import unittest
from unittest.mock import patch
from uuid import uuid4

import httpx

from diyrl.environments.client import open_episode
from diyrl.environments.native import EnvironmentSpec, fixture_digest
from diyrl.environments.worker import EnvironmentSlots, create_app


class FakeNativeEnvironment:
    instances = []

    def __init__(self, _game, _spec):
        self.actions = []
        self.closed = False
        self.instances.append(self)

    def receive(self):
        pass

    def request(self, action):
        self.actions.append(action)
        result = {"observation": "done" if action else "reset", "infos": {"won": bool(action)}, "seconds": 0.01}
        if action:
            result.update(reward=1.0, done=True)
        return result

    def close(self):
        self.closed = True


class EnvironmentLeaseTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        game = self.root / "test.tw-pddl"
        game.write_bytes(b"fixture")
        self.spec = EnvironmentSpec(revision="test", game=game.name, digest=fixture_digest(game), max_steps=4)
        self.pool = EnvironmentSlots(self.root, "test", 1, 10)
        self.app = create_app(self.pool, "test-token")
        FakeNativeEnvironment.instances.clear()
        native = patch("diyrl.environments.worker.NativeEnvironment", FakeNativeEnvironment)
        native.start()
        self.addCleanup(native.stop)

    async def test_capacity_replay_and_expiry(self):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app), base_url="http://worker",
            headers={"Authorization": "Bearer test-token"},
        ) as client:
            first_id = str(uuid4())
            first = f"/environment/{first_id}"
            second = f"/environment/{uuid4()}"
            wrong = {**self.spec.model_dump(), "digest": "0" * 64}
            self.assertEqual((await client.put(first, json=wrong)).status_code, 422)
            self.assertEqual((await client.put(first, json=self.spec.model_dump())).status_code, 204)
            self.assertEqual((await client.put(second, json=self.spec.model_dump())).status_code, 409)
            action = {"sequence": 1, "command": "test"}
            self.assertEqual((await client.post(f"{first}/step", json=action)).status_code, 409)
            reset = await client.post(f"{first}/reset")
            self.assertEqual((await client.post(f"{first}/reset")).json(), reset.json())
            done = await client.post(f"{first}/step", json=action)
            self.assertEqual((await client.post(f"{first}/step", json=action)).json(), done.json())
            different = {**action, "command": "different"}
            self.assertEqual((await client.post(f"{first}/step", json=different)).status_code, 409)
            self.assertEqual(FakeNativeEnvironment.instances[0].actions, [None, "test"])
            self.pool.leases[first_id].touched -= 20
            await self.pool.reap()
            self.assertEqual(self.pool.available, 1)
            self.assertTrue(FakeNativeEnvironment.instances[0].closed)
            self.assertEqual((await client.post(f"{first}/step", json=action)).status_code, 404)
            self.assertEqual((await client.put(second, json=self.spec.model_dump())).status_code, 204)
            self.assertEqual((await client.post(f"{second}/reset")).json(), reset.json())
            self.assertEqual((await client.delete(second)).status_code, 204)

    async def test_retries_lost_acquire_and_step_replies(self):
        inner = httpx.ASGITransport(app=self.app)
        seen = set()

        class DropReplyOnce(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request):
                response = await inner.handle_async_request(request)
                if request.method in {"PUT", "DELETE"} or request.url.path.endswith("/step"):
                    key = (request.method, request.url.path, request.content)
                    if key not in seen:
                        seen.add(key)
                        await response.aclose()
                        raise httpx.ReadError("Reply lost", request=request)
                return response

        client_type = httpx.AsyncClient

        def client_factory(**kwargs):
            return client_type(transport=DropReplyOnce(), **kwargs)

        with patch("diyrl.environments.client.httpx.AsyncClient", side_effect=client_factory):
            async with open_episode(self.root, self.spec.game, 4, "test", {}, worker_url="http://worker", token="test-token") as episode:
                self.assertEqual((await episode.reset())["observation"], "reset")
                self.assertTrue((await episode.step("test"))["done"])
        self.assertEqual(len(FakeNativeEnvironment.instances), 1)
        self.assertEqual(FakeNativeEnvironment.instances[0].actions, [None, "test"])
        self.assertTrue(FakeNativeEnvironment.instances[0].closed)
        self.assertEqual(self.pool.available, 1)

    async def test_failed_native_step_releases_the_slot(self):
        lease_id = str(uuid4())
        endpoint = f"/environment/{lease_id}"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=self.app, raise_app_exceptions=False), base_url="http://worker",
            headers={"Authorization": "Bearer test-token"},
        ) as client:
            self.assertEqual((await client.put(endpoint, json=self.spec.model_dump())).status_code, 204)
            self.assertEqual((await client.post(f"{endpoint}/reset")).status_code, 200)
            env = FakeNativeEnvironment.instances[0]
            with patch.object(env, "request", side_effect=RuntimeError("native step failed")):
                step = await client.post(f"{endpoint}/step", json={"sequence": 1, "command": "test"})
            self.assertEqual(step.status_code, 500)
            self.assertEqual((await client.post(f"{endpoint}/reset")).status_code, 404)
            self.assertTrue(env.closed)
            self.assertEqual(self.pool.available, 1)

    async def test_repeated_cancellation_waits_for_native_close(self):
        lease_id = str(uuid4())
        await self.pool.acquire(lease_id, self.spec)
        env = FakeNativeEnvironment.instances[0]
        entered, allow_close = Event(), Event()
        close = env.close

        def delayed_close():
            entered.set()
            if not allow_close.wait(2):
                raise TimeoutError("Test did not unblock close")
            close()

        with patch.object(env, "close", side_effect=delayed_close):
            release = asyncio.create_task(self.pool.release(lease_id))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 2))
                for _ in range(2):
                    release.cancel()
                    await asyncio.sleep(0)
                self.assertFalse(release.done())
                self.assertEqual(self.pool.available, 0)
            finally:
                allow_close.set()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(release, timeout=2)
        self.assertTrue(env.closed)
        self.assertEqual(self.pool.available, 1)
