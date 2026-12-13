"""Real-weight mlx-lm cache provenance and next-token comparisons on Apple Silicon."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path


# SHA-256 over the original files at the two pinned Hugging Face revisions.
PINNED_FILES = {
    "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a": {
        "config.json": "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
        "tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
        "model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
        "model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
        "tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    },
    "1cfa9a7208912126459214e8b04321603b3df60c": {
        "config.json": "8ba006f74fecfaaeb392872a60f4a480e7ec9860153d2e1b769ec81f9a147f8a",
        "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
        "model-00001-of-00003.safetensors": "328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223",
        "model-00002-of-00003.safetensors": "6cd087b316306a68c562436b5492edbcf6e16c6dba3a1308279caa5a58e21ca5",
        "model-00003-of-00003.safetensors": "e4bf436957184f4eeb86a80e9db394503f1f56446b2e6b7edeac5b81470f4ca1",
        "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
    },
}


def verify_checkpoint(path, revision):
    for name, digest in PINNED_FILES[revision].items():
        with (path / name).open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != digest:
                raise ValueError(f"Wrong checkpoint bytes for {name} at {revision}")


def chunks(length, step):
    if length < 0 or step < 1:
        raise ValueError("nonnegative length and positive step required")
    return [min(step, length - i) for i in range(0, length, step)]


def fixture(tokenizer, length):
    # A synthetic browser observation. No private trajectory or chat template required.
    block = tokenizer.encode(
        "User: Find the train from Boston to Providence.\n"
        "Browser observation: [12] search box [18] timetable [22] next page.\n",
        add_special_tokens=False,
    )
    return (block * (1 + length // len(block)))[:length]


def id_hash(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def describe(values):
    import numpy as np

    x = np.asarray(values, dtype=np.float64)
    return dict(zip(("min", "median", "p95", "p99", "max"),
                    (float(v) for v in np.quantile(x, [0, .5, .95, .99, 1]))))


def compare(reference, candidate, targets):
    import numpy as np

    a, b = np.asarray(reference, dtype=np.float64), np.asarray(candidate, dtype=np.float64)
    if a.ndim != 2 or a.shape != b.shape or len(targets) != len(a):
        raise ValueError("comparison requires identical aligned vocabulary and positions")
    out = {"tokens": len(targets), "nan": int(np.isnan(a).sum() + np.isnan(b).sum()),
           "inf": int(np.isinf(a).sum() + np.isinf(b).sum())}
    if out["nan"] or out["inf"]:
        return out
    la = a - np.logaddexp.reduce(a, axis=1, keepdims=True)
    lb = b - np.logaddexp.reduce(b, axis=1, keepdims=True)
    ix = np.arange(len(a)), targets
    delta = la[ix] - lb[ix]
    ratio = np.exp(delta)
    # Ties break by token ID, consistently for both configurations.
    k = min(5, a.shape[1])
    top_a, top_b = (np.argsort(-x, kind="stable", axis=1)[:, :k] for x in (a, b))
    out.update(
        selected_reference=la[ix].tolist(), selected_candidate=lb[ix].tolist(),
        abs_nats=describe(abs(delta)), mean_abs_nats=float(abs(delta).mean()),
        mean_signed_reference_minus_candidate=float(delta.mean()),
        rmse_nats=float(np.sqrt(np.mean(delta ** 2))),
        max_abs_logit=float(np.max(abs(a - b))),
        mean_kl_reference_to_candidate=float(np.mean(np.sum(np.exp(la) * (la - lb), axis=1))),
        top1_agreement=float(np.mean(top_a[:, 0] == top_b[:, 0])),
        top5_overlap=float(np.mean([len(set(i) & set(j)) / k for i, j in zip(top_a, top_b)])),
        top5_set_agreement=float(np.mean([set(i) == set(j) for i, j in zip(top_a, top_b)])),
        importance_ratio_proxy=describe(ratio),
        ess_fraction_proxy=float(ratio.sum() ** 2 / (len(ratio) * (ratio ** 2).sum())),
        outside_diyrl_ppo_bounds=float(np.mean((ratio < .8) | (ratio > 1.28))),
        sequence_logratio_proxy=float(delta.sum()),
    )
    return out


def sync(cache):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    mx.eval(*(x for layer in cache for _, x in tree_flatten(layer.state)
              if isinstance(x, mx.array)))


def fork_state(cache):
    import mlx.core as mx
    from mlx.utils import tree_map

    # Independent Python cache objects and independent MLX array handles. Native
    # KVCache uses indexed assignment, whereas ArraysCache assigns new handles.
    return [type(layer).from_state(tree_map(
        lambda x: mx.array(x) if isinstance(x, mx.array) else x, layer.state))
            for layer in cache]


def resize_unpadded_batch(cache, size):
    """Duplicate the first sequence and its state, keeping each position unchanged."""
    import mlx.core as mx
    from mlx.utils import tree_map

    def resize(x):
        if not isinstance(x, mx.array):
            return x
        return x[:1] if size == 1 else mx.repeat(x[:1], size, axis=0)

    return [type(layer).from_state(tree_map(resize, layer.state)) for layer in cache]


def checkpoint(cache):
    info = {}
    for layer in cache:
        if hasattr(layer, "keys_and_values"):
            k, v = layer.keys_and_values()
            groups = (("key", k), ("value", v))
        else:
            groups = (("conv", layer[0]), ("recurrent", layer[1]))
        for name, tensor in groups:
            summary = info.setdefault(name, {"dtype": str(tensor.dtype), "bytes": 0, "layers": 0})
            summary["bytes"] += tensor.nbytes
            summary["layers"] += 1
    return info


class Runner:
    def __init__(self, model):
        self.model = model
        self.text = getattr(model, "language_model", model)
        self.head = (self.text.model.embed_tokens.as_linear if self.text.args.tie_word_embeddings
                     else self.text.lm_head)

    def empty(self):
        from mlx_lm.models.cache import make_prompt_cache

        return make_prompt_cache(self.model)

    def feed(self, cache, ids, partitions, *, batch=1):
        import mlx.core as mx

        if not partitions or any(p <= 0 for p in partitions) or sum(partitions) != len(ids):
            raise ValueError("partitions must exactly cover the supplied token history")
        offset = 0
        for width in partitions:
            x = mx.array([ids[offset:offset + width]] * batch, dtype=mx.int32)
            h = self.text.model(x, cache=cache)
            offset += width
            # The head is position-wise. Use the same head shape for both paths.
            last = h[:, -1:, :]
            mx.eval(last)
            sync(cache)
        logits = self.head(last)[0, 0].astype(mx.float32)
        mx.eval(logits)
        return logits

    def rollout(self, cache, logits, count, *, targets=None, batch=1, seed=None):
        import numpy as np

        rng = np.random.default_rng(seed)
        chosen, scores, argmaxes = [], [], []
        for i in range(count):
            row = np.asarray(logits)
            scores.append(row.copy())
            greedy = int(row.argmax())
            argmaxes.append(greedy)
            if targets is not None:
                selected = targets[i]
            elif seed is None:
                selected = greedy
            else:
                probs = np.exp(row.astype(np.float64) - row.max())
                selected = int(rng.choice(len(row), p=probs / probs.sum()))
            chosen.append(selected)
            if i + 1 < count:
                logits = self.feed(cache, [selected], [1], batch=batch)
        return chosen, scores, argmaxes


def compare_at_length(runner, tokenizer, length, step, count, cases):
    import mlx.core as mx

    start = time.perf_counter()
    history = fixture(tokenizer, length)
    observed = tokenizer.encode("\nBrowser observation: [19] departure 10:30. Next action:",
                                add_special_tokens=False)
    base = runner.empty()
    aligned = (length // step) * step
    aligned_state = None
    if aligned and "aligned-prefill" in cases:
        # Materialize the producer checkpoint before action sampling mutates its live state.
        producer_logits = runner.feed(base, history[:aligned], chunks(aligned, step))
        aligned_state = fork_state(base)
        if aligned < length:
            producer_logits = runner.feed(base, history[aligned:], [length - aligned])
    else:
        producer_logits = runner.feed(base, history, chunks(length, step))
    # Produce A with a real greedy rollout. The final sampled token has to be
    # ingested too before publishing a hypothetical decode-produced checkpoint.
    action, _, _ = runner.rollout(base, producer_logits, 6)
    runner.feed(base, action[-1:], [1])
    shared = history + action
    consumer = shared + observed
    cache_info = checkpoint(base)
    fresh = runner.empty()
    reference_start = time.perf_counter()
    ref_logits = runner.feed(fresh, consumer, chunks(len(consumer), step))
    ref_prefill_time = time.perf_counter() - reference_start
    greedy_cache = fork_state(fresh)
    fixed, scores, _ = runner.rollout(fresh, ref_logits, count, seed=732)
    del fresh
    expected_greedy, _, _ = runner.rollout(greedy_cache, ref_logits, count)
    del greedy_cache
    rows = []
    pre_cache = None
    for case in cases:
        if case.startswith("swap-") and "recurrent" not in cache_info:
            continue
        prefill_batch = 2 if case in ("batch-two", "prefill-batch-two") else 1
        batch = 2 if case in ("batch-two", "decode-batch-two") else 1
        split = 0
        if case in ("decode-produced", "swap-recurrent", "swap-conv", "swap-kv"):
            cache = fork_state(base)
            split = len(shared)
            if case.startswith("swap-"):
                if pre_cache is None:
                    pre_cache = runner.empty()
                    runner.feed(pre_cache, shared, chunks(len(shared), step))
                for i, (dst, src) in enumerate(zip(cache, pre_cache)):
                    if hasattr(dst, "keys_and_values") and case == "swap-kv":
                        cache[i] = fork_state([src])[0]
                    elif not hasattr(dst, "keys_and_values") and case != "swap-kv":
                        slot = 1 if case == "swap-recurrent" else 0
                        dst[slot] = mx.array(src[slot])
        elif case == "aligned-prefill" and aligned_state is not None:
            split = aligned
            cache = fork_state(aligned_state)
        else:
            cache = runner.empty()
            if case == "prefill-produced":
                split = len(shared)
            if split:
                runner.feed(cache, consumer[:split], chunks(split, step))
                cache = fork_state(cache)
        tail = consumer[split:]
        widths = chunks(len(tail), step)
        if case == "one-prefill":
            widths = [len(tail)]
        if case == "half-step":
            widths = chunks(len(tail), max(1, step // 2))
        if case == "split-last":
            widths = chunks(len(tail) - 1, step) + [1]
        t = time.perf_counter()
        logits = runner.feed(cache, tail, widths, batch=prefill_batch)
        ttft = time.perf_counter() - t
        if batch != prefill_batch:
            cache = resize_unpadded_batch(cache, batch)
        greedy_cache = fork_state(cache)
        t = time.perf_counter()
        _, test, _ = runner.rollout(cache, logits, count, targets=fixed, batch=batch)
        elapsed = time.perf_counter() - t
        actual_greedy, _, _ = runner.rollout(greedy_cache, logits, count, batch=batch)
        row = compare(scores, test, fixed)
        row.update(case=case, reused_tokens=split, recomputed_prompt_tokens=len(tail),
                   hit_fraction=split / len(consumer), prefill_batch=prefill_batch, decode_batch=batch,
                   greedy_sequence_agrees=actual_greedy == expected_greedy,
                   greedy_ids=actual_greedy, consumer_prefill_seconds=ttft,
                   consumer_prefill_tps=prefill_batch * len(tail) / ttft,
                   decode_scored_tps_per_request=(count - 1) / elapsed if count > 1 else None,
                   decode_scored_tps_aggregate=batch * (count - 1) / elapsed if count > 1 else None)
        rows.append(row)
        del cache, greedy_cache
    return dict(history_tokens=length, consumer_tokens=len(consumer), producer_action=action,
                observation=observed, consumer_sha256=id_hash(consumer), targets=fixed,
                canonical_chunk=step, cache_at_producer_end=cache_info,
                cold_prefill_seconds=ref_prefill_time, greedy_reference=expected_greedy,
                seconds=time.perf_counter() - start, peak_mlx_bytes=mx.get_peak_memory(),
                active_mlx_bytes_at_end=mx.get_active_memory(), comparisons=rows)


ALL_CASES = ("repeat", "aligned-prefill", "prefill-produced", "decode-produced", "one-prefill",
             "half-step", "split-last", "batch-two", "prefill-batch-two", "decode-batch-two", "swap-recurrent", "swap-conv", "swap-kv")


def main():
    import mlx.core as mx
    from mlx_lm import load

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path, help="local original BF16 checkpoint")
    parser.add_argument("--revision", required=True, choices=PINNED_FILES)
    parser.add_argument("--check-canonical", action="store_true",
                        help="fail on threshold breach or lack of an actual aligned prefix hit")
    parser.add_argument("--lengths", type=int, nargs="+", default=[255, 256, 257, 2048])
    parser.add_argument("--step", type=int, default=256)
    parser.add_argument("--scores", type=int, default=8)
    parser.add_argument("--cases", nargs="+", choices=ALL_CASES, default=ALL_CASES)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.step <= 0 or min(args.lengths) < 1 or args.scores < 1:
        parser.error("step, lengths and scores must be positive")
    cfg = json.loads((args.model / "config.json").read_text())
    if cfg.get("quantization") or cfg.get("quantization_config"):
        parser.error("this harness requires unquantized original weights")
    if args.check_canonical and not {"repeat", "aligned-prefill"}.issubset(args.cases):
        parser.error("--check-canonical requires repeat and aligned-prefill cases")
    verify_checkpoint(args.model, args.revision)
    model, tok = load(str(args.model))
    runner = Runner(model)
    if runner.text.model.embed_tokens.weight.dtype != mx.bfloat16:
        parser.error("this harness requires BF16 weights")
    report = dict(
        model_type=cfg["model_type"], model_revision=args.revision,
        hardware=mx.device_info(), macos=platform.mac_ver()[0], python=platform.python_version(),
        versions={p: importlib.metadata.version(p) for p in ("mlx", "mlx-lm", "transformers")},
        verified_files=PINNED_FILES[args.revision],
        cases=[],
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for length in args.lengths:
        mx.clear_cache()
        mx.reset_peak_memory()
        row = compare_at_length(runner, tok, length, args.step, args.scores, args.cases)
        report["cases"].append(row)
        args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(length, [(r["case"], round(r["abs_nats"]["max"], 6))
                       for r in row["comparisons"] if "abs_nats" in r], flush=True)
    if args.check_canonical:
        verify_canonical(report["cases"])


def verify_canonical(cases):
    saw_hit = False
    for case in cases:
        for row in case["comparisons"]:
            if row["case"] not in ("repeat", "aligned-prefill"):
                continue
            saw_hit |= row["case"] == "aligned-prefill" and row["reused_tokens"] > 0
            if (row["nan"] or row["inf"] or not row["greedy_sequence_agrees"]
                    or row["abs_nats"]["max"] >= 1e-3 or row["abs_nats"]["p99"] >= 1e-4):
                raise ValueError(f"Canonical numerical regression: {case['history_tokens']} {row['case']}")
    if not saw_hit:
        raise ValueError("No eligible positive aligned prefill hit")


if __name__ == "__main__":
    main()
