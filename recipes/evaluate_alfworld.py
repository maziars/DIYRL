"""Evaluate a frozen policy on the six historical unseen ALFWorld games."""

import argparse
import asyncio
from contextlib import suppress
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace

import httpx

from diyrl.environments.native import fixture_digest, resolve_game
from diyrl.generation.protocol import validate_generation
from diyrl.profiles import PROFILES, QWEN35
from recipes.alfworld import origin


PANEL = Path(__file__).parent / "fixtures/alfworld-six.jsonl"
# Digest of the original ordered JSONL, including the prompts from ALFWorld.
PANEL_SHA256 = "faaa3052d0b83451487ee4b08bb2adc90229f0c944981e3ef4d19a56e6568fd8"


def panel_entries():
    return [json.loads(line) for line in PANEL.read_text().splitlines()]


def load_panel(root):
    from dressage.rollout.data_source import DressageDataSource
    from upstream.dressage.examples.data.alfworld.prepare_alfworld import extract_task_desc

    rows = []
    for entry in panel_entries():
        metadata = entry["metadata"]
        game = resolve_game(root, metadata["game_file"])
        if fixture_digest(game) != entry["fixture_sha256"]:
            raise ValueError(f"The simulation fixture differs from the historical game {game}")
        rows.append(json.dumps({"prompt": extract_task_desc(str(game)), "label": "", "metadata": metadata}))
    prompt_data = ("\n".join(rows) + "\n").encode("utf-8")
    if hashlib.sha256(prompt_data).hexdigest() != PANEL_SHA256:
        raise ValueError("The six game prompts or their order differ from the historical panel")
    with tempfile.NamedTemporaryFile(suffix=".jsonl") as prompts:
        prompts.write(prompt_data)
        prompts.flush()
        source = DressageDataSource(SimpleNamespace(prompt_data=prompts.name, input_key="prompt", label_key="label",
                                    metadata_key="metadata", n_samples_per_prompt=1, rollout_shuffle=False,
                                    rollout_global_dataset=True))
        return [sample for (sample,) in source.get_samples(len(source))]


def check_proxy(health, capabilities, version):
    config = health["config"]
    output_cap = config.get("max_output_tokens")
    if (health.get("status") != "ok" or config.get("context_window") != 4096
            or config.get("dynamic_max_tokens") is not True
            or (output_cap is not None and output_cap < 512)):
        raise ValueError("The evaluation needs a healthy 4,096-token proxy permitting 512 output tokens per turn")
    if (capabilities.get("token_build_mode") != "tito" or capabilities.get("record_token_versions") is not True
            or capabilities.get("supports_expected_version") is not True or capabilities.get("partial_rollout") is not False):
        raise ValueError("Use a frozen Dressage TITO proxy with expected-version checks and per-token version recording")
    # A plain SGLang origin may have no /workers route for the snapshot. In that
    # case the expected-version request and native response ledger still apply.
    if capabilities.get("weight_version_authoritative") and (
            not capabilities.get("weight_versions_consistent") or capabilities.get("current_weight_version") != version):
        raise ValueError(f"The serving workers do not agree on requested policy {version}")


def episode_result(result, task, task_type, digest, version):
    segments = result if isinstance(result, list) else [result]
    if not segments:
        raise ValueError(f"{task}: the proxy returned no trajectory")
    for segment in segments:
        meta = segment.metadata
        status = segment.status.value
        if "alfworld_error" in meta or status not in ("completed", "truncated"):
            raise ValueError(f"{task}: ALFWorld or generation failed (trajectory status {status})")
        versions = meta.get("full_versions") or []
        n = segment.response_length
        mask = segment.loss_mask or []
        if (meta.get("instance_id") != task or meta.get("task_type") != task_type
                or meta.get("diyrl_environment", {}).get("fixture_digest") != digest):
            raise ValueError(f"{task}: trajectory identity or simulation fixture changed")
        if (meta.get("dressage_end_token_version") != version or len(versions) != len(segment.tokens)
                or not 0 < n <= len(versions) or len(mask) != n or not any(mask)
                or any(v not in ("-1", version) for v in versions)
                or any(on and v != version for on, v in zip(mask, versions[-n:]))):
            raise ValueError(f"{task}: missing or mismatched generated-token policy version for {version}")
    if type(meta.get("task_success")) is not bool:
        raise ValueError(f"{task}: missing environment outcome")
    return {"task": task, "task_type": task_type, "won": meta["task_success"], "steps": meta["num_steps"],
            "invalid_actions": meta["invalid_action_count"], "fixture_digest": digest, "status": status, "version": version}


def audit_native_capture(path, expected_turns, version):
    """Match each completed Dressage turn to a single clean native response."""
    seen = set()
    recovered = 0
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            request, reply = row["request"], row["response"]
            turn = request["rid"].rpartition("-")[0]  # The last component is the request UUID.
            if turn not in expected_turns:
                continue
            if turn in seen:
                raise ValueError(f"Multiple native responses for frozen-policy turn {turn}")
            validate_generation(reply, len(request["input_ids"]), expected_version=version)
            count = reply["meta_info"].get("total_retractions")
            if type(count) is not int or count != 0:
                raise ValueError(f"Native turn {turn} did not report zero scheduler retractions")
            if reply["meta_info"].get("diyrl_retried_retractions", 0):
                recovered += 1
            seen.add(turn)
    if not seen or seen != expected_turns:
        raise ValueError(f"Matched {len(seen)} native responses for {len(expected_turns)} expected turns")
    return {"verified_turns": len(seen), "returned_turns_with_retractions": 0,
            "turns_with_reported_retraction_retries": recovered}


async def evaluate(args, samples):
    from dressage.proxy.proxy_client import ProxyClient
    from dressage.rollout.generate.whitebox_agent import make_generate
    from diyrl.environments.alfworld import ALFWorldEpisodeAgent

    headers = {"X-Dressage-Expected-Version": args.policy_version}
    if args.proxy_token_file:
        token = args.proxy_token_file.read_text().strip()
        if not token or not token.isascii() or not token.isprintable() or any(c.isspace() for c in token):
            raise ValueError("The proxy token file must contain a single HTTP bearer token")
        headers["Authorization"] = f"Bearer {token}"
    async with httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(300, connect=10), trust_env=False) as http:
        proxy = ProxyClient(args.proxy, client=http)
        health = (await http.get(f"{args.proxy}/health")).raise_for_status().json()
        capabilities = await proxy.capabilities()
        check_proxy(health, capabilities, args.policy_version)

        class EvaluationAgent(ALFWorldEpisodeAgent):
            @property
            def proxy(self):
                return proxy

        generate = make_generate(EvaluationAgent)
        episodes = []
        native_turns = set()
        for sample, entry in zip(samples, panel_entries(), strict=True):
            digest = entry["fixture_sha256"]
            task, task_type = sample.metadata["instance_id"], sample.metadata["task_type"]
            try:
                result = await generate(SimpleNamespace(rollout_seed=42), sample, {"temperature": 0.0, "max_new_tokens": 512})
                episodes.append(episode_result(result, task, task_type, digest, args.policy_version))
                if args.native_capture:
                    for segment in (result if isinstance(result, list) else [result]):
                        meta = segment.metadata
                        turn_ids = meta.get("proxy_extra_info", {}).get("turn_ids")
                        if not meta.get("session_id") or not turn_ids:
                            raise ValueError(f"{task}: missing Dressage turn IDs for the native audit")
                        native_turns.update(f"dressage-{meta['session_id']}-{turn_id}" for turn_id in turn_ids)
            except (Exception, asyncio.CancelledError):
                if session := getattr(sample, "session_id", None):
                    with suppress(httpx.HTTPError):
                        await proxy.discard_session(session)
                raise
    audit = audit_native_capture(args.native_capture, native_turns, args.policy_version) if args.native_capture else None
    return {"checkpoint": args.policy_version, "model": args.model, "declared_backend": args.backend,
            "native_capture_audit": audit,
            "chat_template_fingerprint": capabilities.get("chat_template_fingerprint"), "dataset_sha256": PANEL_SHA256,
            "temperature": 0.0, "max_new_tokens": 512, "step_limit": 8, "context_length": 4096,
            "wins": sum(row["won"] for row in episodes), "episodes": episodes}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--proxy", required=True, help="HTTP(S) origin of the frozen Dressage TITO proxy")
    parser.add_argument("--policy-version", required=True, help="Exact version returned by the loaded policy")
    parser.add_argument("--environment-root", required=True, type=Path, help="Prepared alfworld/alfworld_data directory")
    parser.add_argument("--model", choices=PROFILES, default=QWEN35, help="ALFWorld parser profile (historical default: Qwen3.5-0.8B)")
    parser.add_argument("--backend", choices=("cuda", "mlx"), help="Serving backend label for the result")
    parser.add_argument("--proxy-token-file", type=Path, help="Bearer token file for an authenticated Dressage proxy")
    parser.add_argument("--native-capture", type=Path, help="Proxy --capture-native JSONL on shared storage to audit CUDA scheduler retractions")
    parser.add_argument("--output", type=Path, help="New result JSON file (default $EVAL_ROOT/alfworld-six.json)")
    args = parser.parse_args(argv)
    try:
        args.proxy = origin(args.proxy)
    except ValueError:
        parser.error("Pass a valid HTTP(S) proxy origin without a path, query or credentials")
    if args.policy_version.strip().lower() in ("", "-1", "unknown", "none") or not args.policy_version.isprintable():
        parser.error("Pass the exact nonempty serving policy version")
    if args.output is None:
        if not os.environ.get("EVAL_ROOT"):
            parser.error("Pass --output or set EVAL_ROOT to your run's evaluation directory")
        args.output = Path(os.environ["EVAL_ROOT"]) / "alfworld-six.json"
    if args.output.exists():
        parser.error(f"Choose a new result filename; {args.output} already exists")
    args.environment_root = args.environment_root.expanduser().resolve()
    os.environ.update(DIYRL_ENVIRONMENT_ROOT=str(args.environment_root), DIYRL_ENVIRONMENT_REVISION="alfworld-2.1.1",
                      DIYRL_ENVIRONMENT_WORKER="", DIYRL_MODEL=args.model, ALFWORLD_MAX_STEPS="8", ALFWORLD_MAX_EPISODE_STEPS="8")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = asyncio.run(evaluate(args, load_panel(args.environment_root)))
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent) as tmp:
        json.dump(report, tmp, indent=2)
        tmp.write("\n")
        tmp.flush()
        os.fsync(tmp.fileno())
        os.link(tmp.name, args.output)
    print(f"{report['wins']} of {len(report['episodes'])} games won. Results in {args.output}")


if __name__ == "__main__":
    main()
