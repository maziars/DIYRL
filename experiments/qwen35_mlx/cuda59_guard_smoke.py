"""Force real CUDA retractions through the native /generate endpoint on a dedicated server."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from urllib.error import HTTPError
import uuid

from http_probe import http, parse_rows, read_prefix_ids
from prefix_matrix import TARGETS, compare, flush, measure


def response(url, route, payload):
    try:
        return 200, http(url, route, payload)
    except HTTPError as error:
        return error.code, error.read().decode()


def payload(prompt, temperature=0, *, batch=False, stream=False):
    rid = "diyrl-batch-matrix-guard-" + uuid.uuid4().hex
    return {
        "rid": [rid, rid + "-peer"] if batch else rid,
        "input_ids": [prompt, [115, 117, 139]] if batch else prompt,
        "stream": stream, "return_logprob": True, "logprob_start_len": -1,
        "token_ids_logprob": TARGETS, "top_logprobs_num": 5,
        "sampling_params": {"temperature": temperature, "sampling_seed": 4919,
                            "top_p": 1, "top_k": -1, "max_new_tokens": 96, "ignore_eos": True},
    }


def scores(reply, rid, version, retry):
    meta = reply["meta_info"]
    ids = reply["output_ids"]
    rows = meta["output_token_logprobs"]
    if (meta["id"] != rid or meta["weight_version"] != version or meta["total_retractions"] != 0
            or meta.get("diyrl_retried_retractions", 0) != retry or len(ids) != 96
            or len(rows) != 96 or [r[1] for r in rows] != ids or meta["finish_reason"]["type"] != "length"):
        raise ValueError("Unexpected request identity, policy, retraction count, or output")
    for token, row in zip(ids, rows, strict=True):
        parse_rows([row], [token])
    requested = [{str(token): value for token, value in parse_rows(row, TARGETS).items()}
                 for row in meta["output_token_ids_logprobs"]]
    tops = [parse_rows(row) for row in meta["output_top_logprobs"]]
    if len(requested) != 96 or len(tops) != 96:
        raise ValueError("Incomplete native logprobs")
    return {"cached": meta["cached_tokens"], "ids": ids, "logprobs": [r[0] for r in rows],
            "requested": requested, "top5": [sorted(row, key=row.get, reverse=True) for row in tops]}


def wait_for_ticks(trace, work, rid, *, after_retry=False):
    deadline = time.monotonic() + 60
    ticks = 0
    while ticks < 8:
        for line in trace.readlines():
            if after_retry:
                if "Retrying retracted hybrid turn" in line and rid in line:
                    after_retry = False
            elif line.startswith("DIYRL_DECODE ") and rid in line:
                ticks += 1
        if ticks >= 8:
            return ticks
        if work.done() or time.monotonic() >= deadline:
            raise RuntimeError("The target did not reach eight native decode ticks")
        time.sleep(.004)


def interrupt(url, log, data, *, repeat=False, check_update=False, abort_after_retract=False):
    rid = data["rid"][0] if isinstance(data["rid"], list) else data["rid"]
    controls = []
    with log.open() as trace, ThreadPoolExecutor(max_workers=1) as pool:
        trace.seek(0, 2)
        work = pool.submit(response, url, "/generate", data)
        for attempt in range(2 if repeat else 1):
            ticks = wait_for_ticks(trace, work, rid, after_retry=bool(attempt))
            if check_update:
                denied, denied_body = response(url, "/update_weights_from_disk", {
                    "model_path": "/models/Qwen3.5-4B", "weight_version": "must-not-publish"})
                if denied != 409 or "Drain active hybrid turns" not in denied_body:
                    raise ValueError("A publisher queued behind a running reader")
            if http(url, "/pause_generation", {"mode": "retract"}).get("status") != "ok":
                raise ValueError("Pause command failed")
            record = {"ticks_before_pause": ticks}
            try:
                if check_update:
                    record["update_before_pause"] = denied
                    status, message = response(url, "/update_weights_from_disk", {
                        "model_path": "/models/Qwen3.5-4B", "weight_version": "must-not-publish",
                        "flush_cache": True, "abort_all_requests": False,
                    })
                    abort_status, abort_error = response(url, "/update_weights_from_disk", {
                        "model_path": "/models/Qwen3.5-4B", "weight_version": "must-not-publish",
                        "flush_cache": True, "abort_all_requests": True,
                    })
                    if abort_status != 409 or "requires a drained server" not in abort_error:
                        raise ValueError("Invalid abort-all publication interrupted an active reader")
                    if status != 409 or "Drain active hybrid turns" not in message:
                        raise ValueError(f"A weight update bypassed a paused active reader: {status} {message}")
                    record["invalid_abort_all_status"] = abort_status
                    record["update_while_paused"] = {"status": status, "body": message}
            finally:
                http(url, "/continue_generation", {})
            controls.append(record)
        if abort_after_retract:
            # Resume the retracted trajectory and let it emit another several tokens
            # before aborting. No later clean retry may turn cancellation into success.
            ticks = wait_for_ticks(trace, work, rid)
            http(url, "/abort_request", {"rid": rid})
            controls.append({"ticks_before_abort": ticks})
        status, result = work.result(timeout=60)
    return status, result, controls


def run(url, log, source):
    cfg = http(url, "/server_info")
    version = cfg["weight_version"]
    size = 8 * cfg["chunked_prefill_size"] - 1
    prompt = (source * ((size + len(source) - 1) // len(source)))[:size]
    report = {"policy": version, "grid": cfg["chunked_prefill_size"], "cuda_graph_bs": cfg["cuda_graph_bs"],
              "deterministic_kernel": cfg["enable_deterministic_inference"], "single": []}
    forbidden = {}
    for label, extra in (("missing_version", {}), ("unchanged_version", {"weight_version": version}),
                         ("keep_old_cache", {"weight_version": "unpublished", "flush_cache": False}),
                         ("async", {"weight_version": "unpublished", "is_async": True})):
        status, error = response(url, "/update_weights_from_disk", {"model_path": "/models/Qwen3.5-4B", **extra})
        if status != 409 or http(url, "/model_info")["weight_version"] != version:
            raise ValueError(f"Unsafe publication accepted: {label}: {status}")
        forbidden[label] = {"status": status, "error": error}
    for method, body in (("tensor", {"serialized_named_tensors": []}),
                         ("distributed", {"names": [], "dtypes": [], "shapes": []}),
                         ("ipc", {"zmq_handles": {}})):
        status, error = response(url, "/update_weights_from_" + method, body)
        if status != 409 or "atomic publication" not in error:
            raise ValueError(f"Unguarded partial-publication interface {method}: {status}: {error}")
        forbidden[method] = {"status": status, "error": error}
    status, error = response(url, "/update_weight_version", {"new_version": "unpublished"})
    if status != 409 or "published with update_weights_from_disk" not in error:
        raise ValueError("Standalone label-only publication bypassed model and cache synchronization")
    forbidden["label_only"] = {"status": status, "error": error}
    report["forbidden_publication"] = forbidden
    for temp in (0, 1):
        flush(url)
        original = payload(prompt, temp)
        ref = scores(http(url, "/generate", original), original["rid"], version, 0)
        flush(url)
        fresh = payload(prompt, temp)
        status, result, controls = interrupt(url, log, fresh, check_update=temp == 0)
        if status != 200:
            raise ValueError((status, result))
        recovered = scores(result, fresh["rid"], version, 1)
        if recovered["cached"] != len(prompt) // report["grid"] * report["grid"]:
            raise ValueError("Whole-turn retry failed to reuse canonical prefill")
        detail = {"temperature": temp, "controls": controls, "cached_tokens": recovered["cached"],
                  "generated": len(recovered["ids"]), "native_retry_count": result["meta_info"]["diyrl_retried_retractions"]}
        if temp == 0 or cfg["enable_deterministic_inference"]:
            quality = compare(ref, recovered, True)
            if not quality["greedy_ids_equal"] or quality["max_abs"] != 0:
                raise ValueError(("Uninterrupted output differs from retry", quality))
            detail["uninterrupted_vs_retry"] = quality
        else:
            detail["first_token_queried_ids"] = TARGETS
            detail["first_token_max_abs_over_four_queried_ids"] = max(abs(ref["requested"][0][str(t)] - recovered["requested"][0][str(t)]) for t in TARGETS)
            if detail["first_token_max_abs_over_four_queried_ids"] != 0:
                raise ValueError("The unseeded retry changed the first-token distribution at identical history")
        report["single"].append(detail)
    for label, options in (("repeat", {"repeat": True}), ("batch", {"batch": True}), ("stream", {"stream": True}),
                           ("retract_then_abort", {"abort_after_retract": True})):
        flush(url)
        fresh = payload(prompt, batch=options.get("batch", False), stream=options.get("stream", False))
        status, result, controls = interrupt(url, log, fresh, repeat=options.get("repeat", False),
                                            abort_after_retract=options.get("abort_after_retract", False))
        detail = {"http_status": status, "controls": controls}
        if label == "stream":
            events = [line[6:] for line in result.splitlines() if line.startswith("data: ")]
            parsed = [json.loads(event) for event in events[:-1]]
            if (status != 200 or events[-1] != "[DONE]" or len(parsed) < 2
                    or "discard the entire turn" not in parsed[-1]["error"]["message"]
                    or any(row["meta_info"]["total_retractions"] != 0 for row in parsed[:-1])):
                raise ValueError("A retracted stream did not terminate in an explicit discard error")
            detail.update(partial_events=len(parsed) - 1, terminal_error=parsed[-1])
        elif status != 503 or "discard the entire turn" not in result:
            raise ValueError(f"Expected HTTP 503 for {label}: {status} {result}")
        else:
            detail["error"] = result
        report[label] = detail
    flush(url)
    sample = measure(url, prompt, 16, "greedy", version, log)
    if 16 not in sample["decode_widths"]:
        raise ValueError("Server failed to resume genuine 16-way decode")
    report["post_guard_native_decode_widths"] = sample["decode_widths"]
    return report


def publish_while_testing_pause(url, log, path_b, version_b, block):
    from cuda59_reload import probe
    version_a = http(url, "/model_info")["weight_version"]
    with ThreadPoolExecutor(max_workers=1) as workers, log.open() as trace:
        trace.seek(0, 2)
        publication = workers.submit(probe, url, path_b, version_b, block)
        deadline = time.monotonic() + 60
        while not any("Update engine weights online from disk begin" in line for line in trace.readlines()):
            if publication.done() or time.monotonic() > deadline:
                raise RuntimeError("Native update did not enter the model loader")
            time.sleep(.02)
        status, message = response(url, "/pause_generation", {"mode": "retract"})
        if status != 409 or "publication is in progress" not in message:
            raise ValueError("A pause interrupted a running hybrid update")
        # This independent branch may queue behind the writer. Its first token must
        # come from B, with no overlap with the A prefix used by probe().
        data = payload([11117, 4242])
        data["sampling_params"]["max_new_tokens"] = 1
        reply = http(url, "/generate", data)
        update = publication.result(timeout=180)
    if reply["meta_info"]["weight_version"] != version_b or reply["meta_info"]["total_retractions"] != 0:
        raise ValueError("A request racing a writer received stale or retracted scores")
    return {"pause_during_publication": status, "reader_version": reply["meta_info"]["weight_version"],
            "update": update, "after_publication": after_publication(url, version_a)}


def after_publication(url, previous):
    current = http(url, "/model_info")["weight_version"]
    if current == previous:
        raise ValueError("The publisher did not change policy")
    reused, body = response(url, "/update_weights_from_disk", {
        "model_path": "/models/Qwen3.5-4B", "weight_version": previous})
    if reused != 409 or "already published" not in body:
        raise ValueError("Accepted a historical policy label")
    # A dummy load format selects a real but unsupported loader, whose rejected
    # completion exercises the post-dispatch path on this disposable server.
    failed, failure = response(url, "/update_weights_from_disk", {
        "model_path": "/models/Qwen3.5-4B", "weight_version": "invalid-loader", "load_format": "dummy"})
    if failed != 400 or "Failed to get model loader" not in failure:
        raise ValueError(f"Expected native loader failure, received {failed}: {failure}")
    blocked, err = response(url, "/generate", payload([93, 94]))
    status, stream = response(url, "/generate", payload([93, 94], stream=True))
    if (blocked != 503 or "Restart hybrid serving" not in err or status != 200
            or "Restart hybrid serving" not in stream or "data: [DONE]" not in stream):
        raise ValueError("A failed loader did not quarantine ordinary and streaming turns")
    return {"active_version_before_failure": current, "historical_version_rejected": reused,
            "native_failed_loader_status": failed, "failed_loader": failure,
            "quarantined_http": blocked, "quarantined_stream": stream}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--prefix-ids", type=Path, help="JSON array of prompt token IDs for the regular smoke")
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--publish", metavar="CHECKPOINT_B", type=Path,
                        help="Publish a real new checkpoint, probe reader/pause races and leave server quarantined")
    parser.add_argument("--after-publication", metavar="PREVIOUS_VERSION",
                        help="Exercise quarantine after an actual successful update; leaves the server unusable")
    args = parser.parse_args()
    if args.publish:
        info = http(args.url, "/server_info")
        report = publish_while_testing_pause(args.url, args.log, args.publish, "guard-hot-B", info["chunked_prefill_size"])
    elif args.after_publication:
        report = after_publication(args.url, args.after_publication)
    else:
        if args.prefix_ids is None:
            parser.error("--prefix-ids is required for the regular smoke")
        report = run(args.url, args.log, read_prefix_ids(args.prefix_ids))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
