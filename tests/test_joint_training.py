import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from fastapi import HTTPException
import httpx

from diyrl.environments.dataset import CheckpointedALFWorldDataSource
from diyrl.generation.hybrid_pool import Cohort, HybridRouterClient, WorkerReady
from diyrl.generation.joint import JointPhaseSwap
from diyrl.generation.publish import retire_exports
from diyrl.generation.pipeline import checkpoint_due, run_pipelined
from diyrl.generation.protocol import manifest_digest
from diyrl.generation.qwen35_serving import verify_serving_profile
from diyrl.generation.scheduler import RolloutTarget, policy_lag


RUN = "4" * 32
VERSION = f"{RUN}-000010"
ORIGINS = {"studio.local": "http://studio.test", "spark-a": "http://a.test", "spark-b": "http://b.test"}


def cohort():
    return Cohort(version=VERSION, manifest_sha256="4" * 64, workers={
        name: WorkerReady(backend="mac" if name == "studio.local" else "cuda", url=url, slots=1,
                          version=VERSION, native_version=VERSION)
        for name, url in ORIGINS.items()
    })


class JointRouterTests(unittest.IsolatedAsyncioTestCase):
    async def test_atomic_admission_and_version_pinned_spark_service(self):
        requests = []
        async def service(request):
            requests.append((request.method, request.url.host, request.url.path, request.headers["authorization"]))
            return httpx.Response(200, json={"output_ids": [9], "meta_info": {
                "prompt_tokens": 1, "weight_version": VERSION, "output_token_logprobs": [[-0.3, 9, None]],
                "finish_reason": {"type": "stop"}}, "text": "x"})
        pool = HybridRouterClient(ORIGINS["studio.local"], "test", cohort_origins=ORIGINS,
                                  transport=httpx.MockTransport(service))
        self.addAsyncCleanup(pool.close)
        target = RolloutTarget(run=RUN, rollout_id=10, max_lag=0)
        with self.assertRaises(HTTPException):
            pool.register("first", target)
        partial = cohort()
        partial.workers.pop("spark-a")
        with self.assertRaises(HTTPException):
            pool.open_cohort(partial)
        self.assertEqual(pool.status()["workers"], {})
        wrong = cohort()
        wrong.workers["spark-a"].url = "http://wrong.example"
        with self.assertRaises(HTTPException):
            pool.open_cohort(wrong)
        pool.open_cohort(cohort())
        for invalid in (RolloutTarget(run=RUN, rollout_id=10), RolloutTarget(run=RUN, rollout_id=11,max_lag=0)):
            with self.assertRaises(HTTPException):
                pool.register("bad", invalid)
        pool.register("first", target)
        await pool.generate([18], {}, routing_key="first", request_id="dressage-first-step-1")
        self.assertEqual(requests, [("POST","a.test",f"/policies/{VERSION}/generate","Bearer test")])
        trace = await pool.drop("first", finish=True)
        self.assertEqual(trace["turns"][0]["version"],VERSION)
        await pool.close_cohort(timeout=1)
        with self.assertRaises(HTTPException):
            pool.register("stale", target)
        with self.assertRaises(ValueError):
            policy_lag(f"{RUN}-000009", target)

    async def test_long_turn_leaves_sticky_spark_and_waits_for_only_capable_mac(self):
        destinations = []

        async def dispatch(request):
            if request.method == "PUT":
                return httpx.Response(200, json={"version": VERSION})
            if request.method == "DELETE":
                return httpx.Response(204)
            payload = json.loads(request.content)
            destinations.append((request.url.host, len(payload["input_ids"])))
            return httpx.Response(200, json={"text": "x", "output_ids": [9], "meta_info": {
                "weight_version": VERSION, "prompt_tokens": len(payload["input_ids"]),
                "finish_reason": {"type": "stop"}, "output_token_logprobs": [[-1., 9, None]]}})

        members = cohort()
        for name, member in members.workers.items():
            member.max_input_tokens = 100 if name == "studio.local" else 12
            member.max_context_tokens = 104 if name == "studio.local" else 16
        pool = HybridRouterClient(ORIGINS["studio.local"], "test", cohort_origins=ORIGINS,
                                  transport=httpx.MockTransport(dispatch), admission_timeout=3)
        self.addAsyncCleanup(pool.close)
        pool.open_cohort(members)
        target = RolloutTarget(run=RUN, rollout_id=10, max_lag=0)
        for name in ("growing", "second", "busy"):
            pool.register(name, target)
            await pool.generate([1], {"max_new_tokens": 4}, routing_key=name, request_id=f"dressage-{name}-0-rid")
        self.assertEqual(destinations, [("a.test", 1), ("b.test", 1), ("studio.test", 1)])
        await pool.drop("second", finish=True)
        next_turn = asyncio.create_task(pool.generate([1] * 100, {"max_new_tokens": 4}, routing_key="growing",
                                                      request_id="dressage-growing-1-rid"))
        async with asyncio.timeout(2):
            while pool.status()["workers"]["spark-a"]["active_trajectories"]:
                await asyncio.sleep(0)
        self.assertFalse(next_turn.done())
        self.assertEqual(len(destinations), 3)
        await pool.drop("busy", finish=True)
        await asyncio.wait_for(next_turn, 2)
        self.assertEqual(destinations[-1], ("studio.test", 100))
        receipt = await pool.drop("growing", finish=True)
        self.assertEqual([r["worker_id"] for r in receipt["turns"]], ["spark-a", "studio.local"])

    async def test_overlong_turn_fails_without_waiting_for_hardware(self):
        members = cohort()
        for ready in members.workers.values():
            ready.max_context_tokens = 16
        pool = HybridRouterClient(ORIGINS["studio.local"], "test", cohort_origins=ORIGINS)
        self.addAsyncCleanup(pool.close)
        pool.open_cohort(members)
        pool.register("long", RolloutTarget(run=RUN, rollout_id=10, max_lag=0))
        with self.assertRaises(HTTPException) as rejected:
            await pool.generate([1] * 15, {"max_new_tokens": 2}, routing_key="long", request_id="turn")
        self.assertEqual(rejected.exception.status_code, 422)


class JointDriverTests(unittest.TestCase):
    def test_no_lookahead_and_absolute_checkpoint_order_after_resume(self):
        events = []
        def event(name):
            return lambda step, *args: events.append((name, step))
        def generate(step):
            events.append(("collect", step))
            return step
        run_pipelined(9, 12, prefetch=False, generate=generate, wait=lambda step, future: future,
                      prepare_next=lambda i: None, enter_training=lambda i: None, train_step=event("train"),
                      save_due=lambda i: checkpoint_due(i, first=9, stop=12, interval=10),
                      save_cursor=event("cursor"), save_model=event("model"), publish_policy=event("publish"),
                      cancel=self.fail)
        self.assertEqual(events, [
            ("publish",9),("collect",9),("train",9),("publish",10),("collect",10),("cursor",10),
            ("train",10),("model",10),("publish",11),("collect",11),("cursor",11),
            ("train",11),("model",11),("publish",12)])

    def test_export_retention_happens_after_ack_and_preserves_cadence(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            transient = []
            for i in range(8, 15):
                path = root / f"rollout-{i}"
                path.mkdir()
                retire_exports(path, i, transient, 10, 14)
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["rollout-10","rollout-13","rollout-14"])

    def test_cursor_replays_shuffled_epochs_with_original_sample_indices(self):
        with TemporaryDirectory() as d:
            p = Path(d)
            prompts = p/"train.jsonl"
            prompts.write_text("".join(json.dumps({"prompt":str(i)})+"\n" for i in range(5)))
            args = SimpleNamespace(prompt_data=str(prompts), rollout_shuffle=True, rollout_seed=11,
                                   n_samples_per_prompt=2, rollout_batch_size=3, save=d, load=d)
            live = CheckpointedALFWorldDataSource(args)
            for _ in range(4):
                live.get_samples(3)
            live.save(4)
            signature = lambda rows: [[(s.prompt,s.group_index,s.index) for s in group] for group in rows]
            expected = signature(live.get_samples(3))
            with patch.dict(os.environ, DIYRL_RESUMING="1"):
                restored = CheckpointedALFWorldDataSource(args)
                restored.load(4)
                self.assertEqual(signature(restored.get_samples(3)), expected)
                args.rollout_seed = 777
                with self.assertRaisesRegex(ValueError,"sampling setup"):
                    CheckpointedALFWorldDataSource(args).load(4)

    def test_optimizer_restore_requires_both_confirmed_process_exits(self):
        spark = Mock(origins={"spark-a":"http://a.test","spark-b":"http://b.test"})
        receipts = {name: {"worker_id":name,"state":"released","child_pid":None,
                           "after":{"serving_process_count":0}} for name in spark.origins}
        spark.release.return_value = receipts
        actor = Mock()
        actor.phaseswap_reload.return_value = [{}, {}]
        def dispatch(request):
            self.assertEqual(request.url.path,"/hybrid/cohort/drain")
            return httpx.Response(200,json={"workers":{},"trajectories":0})
        with httpx.Client(base_url="http://proxy.test",transport=httpx.MockTransport(dispatch)) as client:
            joint = JointPhaseSwap(spark,client,"studio.local",ORIGINS["studio.local"],2,2,
                                   verify_serving_profile=verify_serving_profile)
            joint.enter_training(actor,10,Mock())
            actor.phaseswap_reload.assert_called_once()
            actor.reset_mock()
            receipts["spark-b"]["after"]["serving_process_count"] = 1
            with self.assertRaisesRegex(RuntimeError,"native process exit"):
                joint.enter_training(actor,10,Mock())
            actor.phaseswap_reload.assert_not_called()

    def test_terminal_cleanup_restores_spilled_ranks_after_verified_release(self):
        import torch
        from diyrl.gb10.optimizer_swap import OptimizerSwap

        origins = {name: url for name, url in ORIGINS.items() if name != "studio.local"}
        spark = Mock(origins=origins)
        events = []
        def release():
            events.append("release")
            return {name: {"worker_id": name, "state": "released", "child_pid": None,
                           "after": {"serving_process_count": 0}} for name in origins}
        spark.release.side_effect = release
        def drain(request):
            self.assertEqual(request.url.path, "/hybrid/cohort/drain")
            events.append("drain")
            return httpx.Response(200, json={"workers": {}, "trajectories": 0})

        with TemporaryDirectory() as directory:
            root = Path(directory)
            swaps = []
            for name in origins:
                swap = OptimizerSwap(root / name)
                master = torch.tensor([1., 2.])
                swap.evict(SimpleNamespace(shard_fp32_from_float16_groups=[[master]],
                                           optimizer=SimpleNamespace(state={})))
                swaps.append(swap)
            actor = Mock()
            def restore():
                events.append("restore")
                return [swap.reload() for swap in swaps]
            actor.phaseswap_reload.side_effect = restore
            client = httpx.Client(base_url="http://proxy.test", transport=httpx.MockTransport(drain))
            joint = JointPhaseSwap(spark, client, "studio.local", ORIGINS["studio.local"], 2, 2,
                                   verify_serving_profile=verify_serving_profile)
            recorded = Mock()
            joint.close(completed_actor=actor, rollout_id=11, record=recorded)
            self.assertEqual(events, ["drain", "release", "restore"])
            self.assertTrue(client.is_closed)
            self.assertTrue(all(swap.resident for swap in swaps))
            self.assertFalse([p for p in root.rglob("*") if p.is_file()])
            self.assertEqual([call.args[0] for call in recorded.call_args_list],
                             ["spark_process_release", "spark_optimizer_reload"])

    def test_terminal_cleanup_requires_verified_spark_release(self):
        spark = Mock(origins={"spark-a": ORIGINS["spark-a"]})
        spark.release.return_value = {"spark-a": {"worker_id": "spark-a", "state": "released",
                                                  "child_pid": None, "after": {"serving_process_count": 1}}}
        actor = Mock()
        client = httpx.Client(base_url="http://proxy.test", transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"workers": {}, "trajectories": 0})))
        joint = JointPhaseSwap(spark, client, "studio.local", ORIGINS["studio.local"], 2, 2,
                               verify_serving_profile=verify_serving_profile)
        with self.assertRaisesRegex(RuntimeError, "native process exit"):
            joint.close(completed_actor=actor, rollout_id=11, record=Mock())
        actor.phaseswap_reload.assert_not_called()
        self.assertTrue(client.is_closed)

    def test_hash_one_export_and_require_all_receipts_before_open(self):
        origins = {n:u for n,u in ORIGINS.items() if n!="studio.local"}
        spark = Mock(origins=origins)
        cuda_profile = {"chunked_prefill_size": 512, "prefill_max_requests": 1,
                        "enable_deterministic_inference": False, "cuda_graph_bs": [16], "triton_attention_num_kv_splits": 8,
                           "static_kv_splits": True, "max_kv_splits": 8, "captured_widths": [16]}
        def activate_sparks(path, manifest):
            return {name: {"worker_id":name,"url":url,"version":VERSION,"native_version":VERSION,
                           "manifest_sha256":manifest_digest(manifest),"slots":16,"native_settings":dict(cuda_profile),
                           "max_context_tokens":1000,"max_input_tokens":999} for name,url in origins.items()}
        spark.activate.side_effect = activate_sparks
        mac_receipt = {"version":VERSION,"child_pid":12,"scheduler_pid":13}
        def activate_mac(http, path, version, context, *, activation_timeout, manifest):
            mac_receipt["manifest_sha256"] = manifest_digest(manifest)
            return dict(mac_receipt)
        posts = []
        native_profile = {"qwen35_prefill_block": 512, "decode_width": 16}
        def dispatch(request):
            if request.url.path=="/status":
                return httpx.Response(200,json={**mac_receipt,"worker_id":"studio.local","slots":2,
                                            "weight_reload":"in_place","reload_failed":False,"context_length":1000,
                                            "max_context_tokens":998,"max_input_tokens":994, **native_profile})
            if request.url.path.endswith("/generate"):
                return httpx.Response(200,json={"output_ids":[2],"meta_info":{"weight_version":VERSION,
                                         "prompt_tokens":2,"output_token_logprobs":[[-1,2,None]]}})
            posts.append(str(request.url))
            return httpx.Response(204)
        with TemporaryDirectory() as d, httpx.Client(base_url=ORIGINS["studio.local"],
                transport=httpx.MockTransport(dispatch)) as client, patch("diyrl.generation.joint.publish",
                side_effect=activate_mac) as publish:
            root=Path(d)
            for name in ("model.safetensors","tokenizer.json","config.json"):
                (root/name).write_text("fixture")
            joint=JointPhaseSwap(spark,client,"studio.local",ORIGINS["studio.local"],2,2,
                                 verify_serving_profile=verify_serving_profile)
            actor=Mock()
            actor.phaseswap_evict.return_value=[{},{}]
            joint.activate(actor,client,root,VERSION,1000,60,10,Mock())
            self.assertIs(spark.activate.call_args.args[1],publish.call_args.kwargs["manifest"])
            self.assertEqual(posts,["http://studio.test/hybrid/cohort"])
            posts.clear()
            for key, wrong in (("qwen35_prefill_block", 64), ("decode_width", 4), ("decode_width", None)):
                with self.subTest(key=key, value=wrong), patch.dict(native_profile, {key: wrong}):
                    with self.assertRaisesRegex(RuntimeError, "512-token prefill block and decode width 16"):
                        joint.activate(actor,client,root,VERSION,1000,60,10,Mock())
                    self.assertEqual(posts, [])
            for key, wrong in (("chunked_prefill_size", 256), ("prefill_max_requests", 2),
                               ("enable_deterministic_inference", True), ("cuda_graph_bs", [32]),
                               ("triton_attention_num_kv_splits", 4), ("max_kv_splits", 16),
                               ("static_kv_splits", False), ("static_kv_splits", None), ("captured_widths", [8])):
                with self.subTest(key=key, value=wrong), patch.dict(cuda_profile, {key: wrong}):
                    with self.assertRaisesRegex(RuntimeError, "standard CUDA prefill"):
                        joint.activate(actor,client,root,VERSION,1000,60,10,Mock())
                    self.assertEqual(posts, [])
            # A different serving profile verifies its own native evidence on the same controller.
            alternate = Mock()
            with patch.dict(cuda_profile, clear=True), patch.dict(native_profile, clear=True):
                different = JointPhaseSwap(spark, client, "studio.local", ORIGINS["studio.local"], 2, 2,
                                           verify_serving_profile=alternate)
                different.activate(actor, client, root, VERSION, 1000, 60, 10, Mock())
                self.assertCountEqual([call.args[:2] for call in alternate.call_args_list],
                                      [("mlx", "studio.local"), ("cuda", "spark-a"), ("cuda", "spark-b")])
            posts.clear()
            spark.activate.side_effect=lambda path, m: {"spark-a":activate_sparks(path,m)["spark-a"]}
            with self.assertRaisesRegex(RuntimeError,"Missing or duplicate"):
                joint.activate(actor,client,root,VERSION,1000,60,10,Mock())
            self.assertEqual(posts,[])
