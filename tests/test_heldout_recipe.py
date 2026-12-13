import asyncio
from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import httpx

from recipes import evaluate_alfworld as recipe


def segment(task, task_type, digest, version):
    return SimpleNamespace(status=SimpleNamespace(value="truncated"), response_length=2, loss_mask=[1, 1],
        tokens=[1, 2, 3], metadata={"instance_id": task, "task_type": task_type, "task_success": False,
        "num_steps": 2, "invalid_action_count": 1, "diyrl_environment": {"fixture_digest": digest},
        "full_versions": ["-1", version, version], "dressage_end_token_version": version})


class HeldoutRecipeTests(unittest.TestCase):
    def test_panel_recovers_local_prompts_in_order_and_checks_both_digests(self):
        entries = recipe.panel_entries()
        self.assertEqual(len(entries), 6)
        self.assertTrue(all(set(entry) == {"metadata", "fixture_sha256"} for entry in entries))
        game_hashes = [entry["fixture_sha256"] for entry in entries]
        expected = []
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for i, entry in enumerate(entries):
                metadata = entry["metadata"]
                trajectory = (root / metadata["game_file"]).with_name("traj_data.json")
                trajectory.parent.mkdir(parents=True)
                prompt = f"Synthetic instruction {i}"
                trajectory.write_text(json.dumps({"turk_annotations": {"anns": [{"task_desc": prompt}]}}))
                expected.append({"prompt": prompt, "label": "", "metadata": metadata})
            data = "".join(json.dumps(row) + "\n" for row in expected).encode()
            with (patch.object(recipe, "fixture_digest", side_effect=game_hashes),
                  patch.object(recipe, "PANEL_SHA256", hashlib.sha256(data).hexdigest())):
                samples = recipe.load_panel(root)
            self.assertEqual([{"prompt": s.prompt, "label": s.label, "metadata": s.metadata} for s in samples], expected)
            self.assertEqual([(s.index, s.group_index) for s in samples], [(i, i) for i in range(6)])
            with patch.object(recipe, "fixture_digest", return_value="bad"), self.assertRaisesRegex(ValueError, "simulation fixture"):
                recipe.load_panel(root)
            with patch.object(recipe, "fixture_digest", side_effect=game_hashes), self.assertRaisesRegex(ValueError, "historical panel"):
                recipe.load_panel(root)

    def test_authenticated_request_and_each_observed_policy_are_verified(self):
        observed = []
        health = {"status": "ok", "config": {"context_window": 4096, "dynamic_max_tokens": True}}
        caps = {"token_build_mode": "tito", "record_token_versions": True, "supports_expected_version": True,
                "partial_rollout": False, "weight_version_authoritative": True, "weight_versions_consistent": True,
                "current_weight_version": "one"}
        def respond(request):
            self.assertEqual(request.headers["Authorization"], "Bearer private-for-test")
            self.assertEqual(request.headers["X-Dressage-Expected-Version"], "one")
            observed.append(request.url.path)
            return httpx.Response(200, json={"/health": health, "/integration/capabilities": caps,
                                            "/v1/chat/completions": {}}[request.url.path])
        manifest = recipe.panel_entries()
        entries = [entry["metadata"] for entry in manifest]
        hashes = {entry["metadata"]["instance_id"]: entry["fixture_sha256"] for entry in manifest}
        def make_generate(cls):
            async def generate(args, sample, sampling):
                self.assertEqual(sampling, {"temperature": 0.0, "max_new_tokens": 512})
                task = sample.metadata["instance_id"]
                await cls().proxy.chat_completions({}, session_id=task)
                return segment(task, sample.metadata["task_type"], hashes[task], "one")
            return generate
        factory = httpx.AsyncClient
        with TemporaryDirectory() as directory:
            token = Path(directory) / "token"
            token.write_text("private-for-test")
            args = SimpleNamespace(proxy="http://test.invalid", proxy_token_file=token, policy_version="one", native_capture=None,
                                   model="qwen3.5-0.8B", backend="cuda")
            with (patch.object(httpx, "AsyncClient", side_effect=lambda **kw: factory(transport=httpx.MockTransport(respond), **kw)),
                  patch("dressage.rollout.generate.whitebox_agent.make_generate", side_effect=make_generate)):
                result = asyncio.run(recipe.evaluate(args, [SimpleNamespace(metadata=m) for m in entries]))
        self.assertEqual(observed, ["/health", "/integration/capabilities"] + ["/v1/chat/completions"] * 6)
        self.assertEqual(len(result["episodes"]), 6)
        self.assertEqual(result["wins"], 0)
        self.assertIsNone(result["native_capture_audit"])
        self.assertNotIn("private-for-test", json.dumps(result))
        with self.assertRaisesRegex(ValueError, "requested policy"):
            recipe.check_proxy(health, {**caps, "current_weight_version": "old"}, "one")
        with self.assertRaisesRegex(ValueError, "4,096-token"):
            recipe.check_proxy({"status": "ok", "config": {"context_window": 8192}}, caps, "one")

    def test_rejects_hidden_mixed_policy_missing_policy_and_environment_errors(self):
        inputs = ("game", "heat", "digest", "one")
        for delta in ({"full_versions": ["-1", "old", "one"]}, {"full_versions": ["-1", "-1", "one"]},
                      {"dressage_end_token_version": None}, {"alfworld_error": "no game"},
                      {"diyrl_environment": {"fixture_digest": "wrong"}}):
            item = segment(*inputs)
            item.metadata.update(delta)
            with self.subTest(delta=delta), self.assertRaises(ValueError):
                recipe.episode_result([item], *inputs)

    def test_native_capture_rejects_retractions_stale_policy_and_missing_turns(self):
        turn = "dressage-alf-session-alf-step0"
        meta = {"prompt_tokens": 1, "weight_version": "one", "output_token_logprobs": [[-0.2, 2]], "total_retractions": 0}
        def record(change, rid=turn + "-request"):
            return json.dumps({"request": {"rid": rid, "input_ids": [1]},
                               "response": {"output_ids": [2], "meta_info": {**meta, **change}}}) + "\n"
        with TemporaryDirectory() as directory:
            path = Path(directory) / "native.jsonl"
            path.write_text(record({"total_retractions": 5}, "unrelated-request") + record({"diyrl_retried_retractions": 1}))
            audit = recipe.audit_native_capture(path, {turn}, "one")
            self.assertEqual((audit["verified_turns"], audit["turns_with_reported_retraction_retries"]), (1, 1))
            for payload in (record({"total_retractions": 1}), record({"total_retractions": None}),
                            record({"weight_version": "old"}), "", record({}) * 2):
                path.write_text(payload)
                with self.subTest(payload=payload), self.assertRaises(ValueError):
                    recipe.audit_native_capture(path, {turn}, "one")

    def test_short_valid_truncation_and_interrupted_generation_have_different_outcomes(self):
        identity = ("game", "heat", "digest", "one")
        item = segment(*identity)
        item.metadata["num_steps"] = 0
        self.assertEqual(recipe.episode_result(item, *identity)["status"], "truncated")
        self.assertFalse(recipe.episode_result(item, *identity)["won"])
        item.status.value = "aborted"
        with self.assertRaisesRegex(ValueError, "generation failed"):
            recipe.episode_result(item, *identity)

    def test_standalone_proxy_rejects_native_preemption_and_wrong_version(self):
        from dressage.proxy.generation_controller import GenerationController, GenerationPreempted, GenerationVersionMismatch
        from diyrl.gb10.proxy import GB10RouterClient

        async def run(reason, version):
            def native(request):
                self.assertEqual(request.url.path, "/generate")
                return httpx.Response(200, json={"output_ids": [2], "meta_info": {"weight_version": version,
                    "prompt_tokens": 1, "output_token_logprobs": [[-0.2, 2]], "finish_reason": {"type": reason}}})
            client = GB10RouterClient("http://native.test", transport=httpx.MockTransport(native))
            try:
                return await GenerationController(client, partial_rollout=False).generate_preemptible(
                    [1], {"max_new_tokens": 1}, session_id="episode", instance_id="game", turn_id="alf-step0",
                    expected_version="one", logprob_start_len=-1)
            finally:
                await client.close()

        self.assertEqual(asyncio.run(run("length", "one")).finish_reason, "length")
        with self.assertRaises(GenerationPreempted):
            asyncio.run(run("abort", "one"))
        with self.assertRaises(GenerationVersionMismatch):
            asyncio.run(run("stop", "old"))

    def test_eval_root_output_is_published_once_after_success(self):
        with TemporaryDirectory() as directory, patch.dict(os.environ, {"EVAL_ROOT": directory}):
            args = ["--proxy", "http://test.invalid", "--policy-version", "one", "--environment-root", directory]
            target = Path(directory) / "alfworld-six.json"
            report = {"wins": 1, "episodes": [{}] * 6}
            with (patch.object(recipe, "load_panel", return_value=[]), redirect_stdout(StringIO()),
                  patch.object(recipe, "evaluate", new=AsyncMock(side_effect=[ValueError("failure"), report])) as evaluate):
                with self.assertRaisesRegex(ValueError, "failure"):
                    recipe.main(args)
                self.assertFalse(target.exists())
                recipe.main(args)
                with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                    recipe.main(args)
                self.assertEqual(evaluate.call_count, 2)
            self.assertEqual(json.loads(target.read_text()), report)


if __name__ == "__main__":
    unittest.main()
