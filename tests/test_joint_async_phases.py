import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, current_thread
import unittest
from unittest.mock import Mock, patch

import httpx

from diyrl.generation.joint import JointPhaseSwap
from diyrl.generation.qwen35_serving import verify_serving_profile
from diyrl.generation.protocol import manifest_digest


class AsyncDiskPhasesTest(unittest.TestCase):
    def test_training_can_reuse_spill_but_terminal_close_must_reload(self):
        self.actor.defer_optimizer_reload = True
        record = Mock()
        self.joint._restore_optimizer(self.actor, 1, record)
        self.actor.phaseswap_reload.assert_not_called()
        self.joint._restore_optimizer(self.actor, 2, record, terminal=True)
        self.actor.phaseswap_reload.assert_called_once()

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name)
        for filename in ("config.json", "tokenizer.json", "model.safetensors"):
            (self.path / filename).write_text("fixture")
        self.origins = {"spark-a": "http://spark-a.test", "spark-b": "http://spark-b.test"}
        self.sparks = Mock(origins=self.origins, target=None)
        self.sparks.activate.side_effect = self.activate_sparks
        self.sparks.release.side_effect = self.release_sparks
        self.actor = Mock()
        self.actor.phaseswap_evict.return_value = [{}, {}]
        self.actor.phaseswap_reload.return_value = [{}, {}]
        self.owner = current_thread()
        self.events = []
        self.wait_for = None
        self.first_ready = Event()
        self.fail_registration = None
        self.fail_cuda_drain = False
        self.mac = {}
        self.http = httpx.Client(base_url="http://studio.test", transport=httpx.MockTransport(self.request))
        self.addCleanup(self.http.close)
        self.joint = JointPhaseSwap(self.sparks, self.http, "studio", "http://studio.test", 16, 4,
                                    verify_serving_profile=verify_serving_profile)
        mock = patch("diyrl.generation.joint.publish", side_effect=self.publish_mac)
        mock.start()
        self.addCleanup(mock.stop)

    def publish_mac(self, http, path, version, context, *, manifest, before_activate, activation_timeout):
        self.events.append("stage:mac")
        if self.wait_for == "sparks":
            self.assertTrue(self.first_ready.wait(3), "Sparks could not accept traffic during Mac staging")
        before_activate()
        self.events.append("activate:mac")
        self.mac = {"version": version, "manifest_sha256": manifest_digest(manifest), "child_pid": 11,
                    "scheduler_pid": 12}
        return self.mac.copy()

    def activate_sparks(self, path, manifest):
        self.sparks.target = manifest.version
        if self.wait_for == "mac":
            self.assertTrue(self.first_ready.wait(3), "Mac could not accept traffic during Spark activation")
        return {name: {"version": manifest.version, "native_version": manifest.version, "url": origin,
                       "manifest_sha256": manifest_digest(manifest), "worker_id": name, "slots": 16,
                       "max_context_tokens": 1022, "max_input_tokens": 1017, "native_settings": {
                           "chunked_prefill_size": 512, "prefill_max_requests": 1,
                           "enable_deterministic_inference": False, "cuda_graph_bs": [16],
                           "triton_attention_num_kv_splits": 8,
                           "static_kv_splits": True, "max_kv_splits": 8, "captured_widths": [16]}}
                for name, origin in self.origins.items()}

    def release_sparks(self):
        self.events.append("release:cuda")
        self.sparks.target = None
        return {name: {"worker_id": name, "child_pid": None, "state": "released",
                       "after": {"serving_process_count": 0}} for name in self.origins}

    def request(self, request):
        path = request.url.path
        if path == "/status":
            return httpx.Response(200, json={**self.mac, "worker_id": "studio", "weight_reload": "in_place",
                                  "slots": 16, "context_length": 2048, "max_context_tokens": 2046,
                                  "max_input_tokens": 2041, "qwen35_prefill_block": 512, "decode_width": 16})
        if path.endswith("/generate"):
            version = path.split("/")[2]
            self.events.append(f"probe:{request.url.host}")
            return httpx.Response(200, json={"output_ids": [17], "meta_info": {
                "weight_version": version, "prompt_tokens": 2, "output_token_logprobs": [[-0.5, 17, None]]}})
        if path == "/hybrid/drain":
            backend = json.loads(request.content)["backend"]
            self.events.append(f"drain:{backend}")
            if backend == "cuda" and self.fail_cuda_drain:
                return httpx.Response(504)
            return httpx.Response(200, json={"backend": backend})
        self.assertTrue(path.startswith("/hybrid/workers/"))
        name = path.split("/")[-1]
        ready = json.loads(request.content)
        self.assertEqual(ready["slots"], 16 if name == "studio" else 4)
        self.assertIn(f"probe:{name}.test", self.events)
        self.events.append(f"admit:{name}")
        if (name, self.wait_for) in {("studio", "mac"), ("spark-b", "sparks")}:
            self.first_ready.set()
        return httpx.Response(503 if name == self.fail_registration else 204)

    def record(self, phase, started, rollout_id, **fields):
        self.assertIs(current_thread(), self.owner)
        self.events.append(f"record:{phase}")

    def publish(self, iteration, **options):
        version = f"{'a' * 32}-{iteration:06d}"
        return self.joint.activate(self.actor, self.http, self.path, version, 2048, 5, iteration,
                                   self.record, asynchronous=True, **options)

    def test_cuda_only_cohort_proves_each_worker_before_synchronous_admission(self):
        version = f"{'a' * 32}-000010"
        for count in (1, 2):
            with self.subTest(count=count):
                origins = {"spark-a": "http://spark-a.test", "spark-b": "http://spark-b.test"}
                self.origins = dict(list(origins.items())[:count])
                self.sparks.origins = self.origins
                self.actor.phaseswap_evict.return_value = [{} for _ in self.origins]
                admitted = []
                def route(request):
                    if request.url.path == "/hybrid/cohort":
                        admitted.append(json.loads(request.content)["workers"])
                        return httpx.Response(204)
                    self.assertIn(str(request.url).split("/policies/")[0], self.origins.values())
                    return self.request(request)
                with httpx.Client(base_url="http://proxy.test", transport=httpx.MockTransport(route)) as http:
                    owner = JointPhaseSwap(self.sparks, http, None, None, 0, 4,
                                           verify_serving_profile=verify_serving_profile)
                    result = owner.activate(self.actor, http, self.path, version, 2048, 5, 10, self.record)
                self.assertEqual(result["version"], version)
                self.assertEqual(set(result["data_plane_probes"]), set(self.origins))
                self.assertEqual(admitted, [result["workers"]])
                self.assertNotIn("child_pid", result)
                self.assertNotIn("stage:mac", self.events)

    def test_independent_readiness_and_cuda_isolation_during_training(self):
        self.wait_for = "mac"
        self.publish(11)
        self.assertLess(self.events.index("admit:studio"), self.events.index("admit:spark-a"))
        with self.assertRaisesRegex(RuntimeError, "Drain Spark"):
            self.joint.enter_training_after_drain(self.actor, 11, self.record)
        self.joint.drain_sparks(11, self.record)
        self.joint.enter_training_after_drain(self.actor, 11, self.record)
        self.assertNotIn("drain:mac", self.events)
        self.assertLess(self.events.index("release:cuda"), self.events.index("record:spark_optimizer_reload"))
        self.actor.phaseswap_reload.assert_called_once()

        self.events.clear()
        self.first_ready.clear()
        self.wait_for = "sparks"
        receipt = self.publish(12)
        self.assertEqual(set(receipt["data_plane_probes"]), {"studio", *self.origins})
        self.assertLess(self.events.index("admit:spark-b"), self.events.index("drain:mac"))
        self.assertLess(self.events.index("drain:mac"), self.events.index("activate:mac"))
        self.assertEqual(self.joint.pids, (11, 12))

    def test_prefetched_and_terminal_batches_do_not_start_cuda_or_spill_optimizer(self):
        self.publish(11, use_sparks=False)
        self.joint.drain_sparks(11, self.record)
        self.joint.enter_training_after_drain(self.actor, 11, self.record)
        self.events.clear()
        receipt = self.publish(12, use_sparks=False, admit=False)
        self.assertEqual(set(receipt["data_plane_probes"]), {"studio"})
        self.assertIn("drain:mac", self.events)
        self.assertNotIn("admit:studio", self.events)
        self.actor.phaseswap_evict.assert_not_called()
        self.actor.phaseswap_reload.assert_not_called()
        self.sparks.activate.assert_not_called()
        self.sparks.release.assert_not_called()

    def test_shutdown_reclaims_sparks_after_partial_registration_and_failed_drain(self):
        self.fail_registration = "spark-b"
        with self.assertRaises(httpx.HTTPStatusError):
            self.publish(11)
        self.fail_cuda_drain = True
        with self.assertRaises(httpx.HTTPStatusError):
            self.joint.close(asynchronous=True)
        self.assertIn("drain:mac", self.events)
        self.assertIn("drain:cuda", self.events)
        self.sparks.release.assert_called_once()
        self.actor.phaseswap_reload.assert_not_called()
        self.assertTrue(self.http.is_closed)
