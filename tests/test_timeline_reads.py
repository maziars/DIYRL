"""Compare the pinned Dressage proxy with its disposable timeline-read patch."""

import asyncio
from contextlib import contextmanager
import importlib
import importlib.util
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
import numpy as np

from dressage.proxy import server, trajectory_store
from diyrl.gb10.timeline import patched_dressage


SOURCE = Path(__file__).resolve().parents[1] / "upstream/dressage"
READ = "/trajectory/read"
TIMELINE = {"trajectory_id": "episode", "instance_id": "a", "segment_view": "timeline", "drain": False}


@contextmanager
def isolated_proxy(root):
    """Load a second proxy package, leaving existing Dressage imports untouched."""
    name = "_diyrl_test_timeline_proxy"
    source = root / "dressage/proxy"
    spec = importlib.util.spec_from_file_location(name, source / "__init__.py")
    proxy = importlib.util.module_from_spec(spec)
    sys.modules[name] = proxy
    try:
        spec.loader.exec_module(proxy)
        yield importlib.import_module(name + ".server"), importlib.import_module(name + ".trajectory_store")
    finally:
        for key in tuple(sys.modules):
            if key == name or key.startswith(name + "."):
                del sys.modules[key]


def add_instance(store, instance):
    # The two views share a logical session. Insert timeline records out of order.
    def record(view, index, length):
        return dict(
            uid=f"{instance}-{view}-{index}", trajectory_id="episode", instance_id=instance,
            turn_id=f"turn-{index}", segment_index=index, segment_count=length,
            messages=[{"role": "user", "content": "café 🧭"}],
            tools=[{"type": "function", "function": {"name": "observe", "parameters": {"type": "object"}}}],
            tokens=[71, 37, 17, 9 + index], full_logprobs=[0.0, -0.125, 0.0, -2.12345678912345],
            full_loss_mask=[0, 1, 0, 1], full_versions=["-1", "11", "-1", "12"],
            routed_experts_chunks=[{"data": np.array([0, 1, 255], dtype=np.uint8)}],
            aligned_response_length=2, label={"nested": ["line 1\nline 2", None]},
            extra_info={"segment_view": view, "token_build_mode": "tito",
                        "finalization_id": instance, "finalization_complete": True},
        )

    rows = store.write_many([record("timeline", 1, 2), record("lineage", 0, 1), record("timeline", 0, 2)])
    for i, row in enumerate(rows):
        row.timestamp = 1000.0 + i


class TimelinePatchTests(unittest.TestCase):
    def test_disposable_package_keeps_the_pin_clean_even_on_failure(self):
        files = [Path("dressage/proxy") / name for name in ("server.py", "trajectory_store.py")]
        baseline = [(SOURCE / path).read_bytes() for path in files]
        with self.assertRaisesRegex(RuntimeError, "fixture failure"):
            with patched_dressage(SOURCE) as root:
                self.assertNotEqual(root.resolve(), SOURCE.resolve())
                self.assertNotEqual((root / files[0]).read_bytes(), baseline[0])
                self.assertEqual([(SOURCE / path).read_bytes() for path in files], baseline)
                raise RuntimeError("fixture failure")
        self.assertFalse(root.exists())
        self.assertEqual([(SOURCE / path).read_bytes() for path in files], baseline)

    def test_rejects_source_drift_even_if_patch_context_still_matches(self):
        with TemporaryDirectory() as scratch:
            root = Path(scratch)
            shutil.copytree(SOURCE / "dressage", root / "dressage", ignore=shutil.ignore_patterns("__pycache__"))
            for name in ("server.py", "trajectory_store.py"):
                with self.subTest(source=name):
                    path = root / "dressage/proxy" / name
                    original = path.read_bytes()
                    path.write_bytes(original + b"\n# different pin\n")
                    with self.assertRaises((RuntimeError, ValueError)):
                        with patched_dressage(root):
                            self.fail("unreviewed Dressage source was accepted")
                    path.write_bytes(original)


class TimelineReadTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        root = cls.enterClassContext(patched_dressage(SOURCE))
        cls.candidate = cls.enterClassContext(isolated_proxy(root))

    async def client(self, api, storage):
        store = storage.TrajectoryStore()
        for instance in ("a", "b"):
            add_instance(store, instance)
        app = api.create_app(
            sglang_router_url="http://unused.test", sglang_client=SimpleNamespace(),
            tokenizer=SimpleNamespace(chat_template="", apply_chat_template=lambda *a, **k: [71]),
            trajectory_store=store, token_build_mode="snapshot", record_token_versions=True, api_key="fixture",
        )
        client = await self.enterAsyncContext(httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test",
            headers={"Authorization": "Bearer fixture"},
        ))
        return client, store

    async def test_wire_parity_and_training_drain(self):
        original, baseline = await self.client(server, trajectory_store)
        candidate, patched = await self.client(*self.candidate)
        self.assertIsNot(type(patched), type(baseline))

        async def compare(body, status=200, headers=None):
            expected = await original.post(READ, json=body, headers=headers)
            actual = await candidate.post(READ, json=body, headers=headers)
            self.assertEqual((actual.status_code, expected.status_code), (status, status))
            self.assertEqual(actual.headers["content-type"], expected.headers["content-type"])
            self.assertEqual(actual.content, expected.content)
            self.assertEqual(patched.stats(), baseline.stats())
            return actual.json()

        await compare(TIMELINE, 401, {"Authorization": "Bearer wrong"})
        await compare({**TIMELINE, "segment_view": "invalid"}, 400)
        await compare({**TIMELINE, "trajectory_id": "absent"})
        await compare({**TIMELINE, "instance_id": "absent"})
        await compare({"session_id": "episode", "segment_view": "timeline"})
        await compare({"trajectory_id": "episode", "instance_id": "b"})
        data = (await compare(TIMELINE))["data"]
        self.assertEqual([s["uid"] for s in data], ["a-timeline-0", "a-timeline-1"])
        self.assertEqual(data[0]["routed_experts_chunks"][0]["data"], "AAH/")
        train = {**TIMELINE, "segment_view": "lineage", "drain": True}
        self.assertEqual([s["uid"] for s in (await compare(train))["data"]], ["a-lineage-0"])
        self.assertFalse((await compare(train))["success"])
        self.assertFalse((await compare(TIMELINE))["success"])
        self.assertTrue((await compare({"max_groups": 1}))["success"])
        self.assertEqual(patched.stats()["total_items"], 0)

    @contextmanager
    def paused_conversion(self):
        """Stop one worker inside conversion and observe any second admission."""
        _, storage = self.candidate
        convert = storage.TrajectorySegment.to_dict
        loop = asyncio.get_running_loop()
        owner = threading.get_ident()
        started, second, resume = asyncio.Event(), asyncio.Event(), threading.Event()

        def pause(row):
            if row.uid in ("a-timeline-0", "b-timeline-0"):
                self.assertNotEqual(threading.get_ident(), owner, "timeline conversion blocked the proxy loop")
                loop.call_soon_threadsafe((started if row.instance_id == "a" else second).set)
                if not resume.wait(timeout=5):
                    raise AssertionError("timeline conversion held the store lock or stalled the proxy")
            return convert(row)

        with patch.object(storage.TrajectorySegment, "to_dict", pause):
            try:
                yield started, second
            finally:
                resume.set()

    async def test_snapshot_survives_parallel_write_and_drain(self):
        client, store = await self.client(*self.candidate)
        with self.paused_conversion() as (started, _):
            reading = asyncio.create_task(client.post(READ, json=TIMELINE))
            await asyncio.wait_for(started.wait(), 2)
            await asyncio.wait_for(asyncio.to_thread(add_instance, store, "c"), 2)
            drain = await client.post(READ, json={**TIMELINE, "drain": True, "segment_view": "lineage"})
            self.assertEqual([row["uid"] for row in drain.json()["data"]], ["a-lineage-0"])
            self.assertFalse(reading.done())
        response = (await asyncio.wait_for(reading, 2)).raise_for_status()
        self.assertEqual([row["uid"] for row in response.json()["data"]], ["a-timeline-0", "a-timeline-1"])
        self.assertFalse((await client.post(READ, json=TIMELINE)).json()["success"])

    async def test_cancelled_read_holds_capacity_until_conversion_finishes(self):
        client, store = await self.client(*self.candidate)
        with self.paused_conversion() as (started, second):
            reading = asyncio.create_task(client.post(READ, json=TIMELINE))
            await asyncio.wait_for(started.wait(), 2)
            reading.cancel()
            queued = asyncio.create_task(client.post(READ, json={**TIMELINE, "instance_id": "b"}))
            with self.assertRaises(TimeoutError):
                await asyncio.wait_for(second.wait(), 0.15)
            self.assertFalse(queued.done())
        with self.assertRaises(asyncio.CancelledError):
            await reading
        self.assertEqual((await asyncio.wait_for(queued, 2)).status_code, 200)
        self.assertEqual(store.stats()["total_items"], 6)

    async def test_conversion_error_does_not_consume_data_or_strand_capacity(self):
        client, store = await self.client(*self.candidate)
        _, storage = self.candidate
        with patch.object(storage.TrajectorySegment, "to_dict", side_effect=ValueError("fixture")):
            with self.assertRaisesRegex(ValueError, "fixture"):
                await client.post(READ, json=TIMELINE)
        self.assertEqual(store.stats()["total_items"], 6)
        response = await asyncio.wait_for(client.post(READ, json=TIMELINE), 2)
        self.assertEqual(len(response.json()["data"]), 2)


class ProxyPathTests(unittest.TestCase):
    def test_environment_is_private_and_a_wrong_import_fails(self):
        import os
        from diyrl.gb10.timeline import proxy_env, verify_import

        env = {"PYTHONPATH": str(SOURCE)}
        with proxy_env(env, SOURCE, False) as plain:
            self.assertIs(plain, env)
        with proxy_env(env, SOURCE, True) as patched, patch.dict(os.environ, patched):
            self.assertEqual(env, {"PYTHONPATH": str(SOURCE)})
            with self.assertRaisesRegex(RuntimeError, "verified Dressage"):
                verify_import()
