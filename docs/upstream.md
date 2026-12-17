# Trainer dependency boundaries

DIYRL imports [Slime fb42ae4](https://github.com/THUDM/slime/tree/fb42ae456fac8166afb604f13b30d22bb3c75053) and [Dressage 3e3142f](https://github.com/Accio-Lab/Dressage/tree/3e3142fe8ea07e4504c3b20a936a4c201a3de44c) from clean submodules. After updating an old checkout, run `git submodule sync --recursive` and `git submodule update --init`. Mount the checkout with both submodules on every worker. The image supplies the compiled libraries. A worker checks the actual Slime actor source path and hash before creating an optimizer.

## Audit of the previous Slime pin

The parent of the first downstream commit is fb42ae4. The complete delta through 832e501 covers 18 files, 2,404 additions and eight deletions.

| Commits and files | Classification and replacement |
|---|---|
| 46fb5d6, docker/Dockerfile.gb10 | Required. Pass the NVIDIA Megatron-LM revision 1dcf0da through the upstream build argument. Retain Slime's own Megatron patch and Core 0.16.0rc0. |
| 46fb5d6, megatron_utils/actor.py and utils/tensor_backper.py | Required. SparkActor uses the actor_cls extension. The actor constructs its backup inline, so only its local factory binding is replaced during initialization. Upstream single-tag fingerprints guard the live BF16 actor. Restore casts FP32 masters and gathers parameters. DIYRL owns the disk-backed frozen reference and orders restoration before publication. |
| 46fb5d6, megatron_utils/arguments.py | Superseded by DIYRL's custom Megatron init hook. Unified-memory ranks select a synchronous streaming writer before checkpoint use. |
| 46fb5d6, actor.py, loss.py, tensor_backper.py, utils/memory_utils.py and ray/rollout.py | Debug-only allocator snapshots, logit and backup logs, extra host telemetry and replay logging bypass. Drop automatic memory recording and the hardcoded output path. |
| 9f8632d, ray/actor_group.py | Required dispatch only. PhaseGroup calls the existing DIYRL rank methods. The upstream group stays untouched. |
| 9f8632d, train.py, ray/placement_group.py and actor.py | Obsolete experimental lifecycle under PHASE_SWAP_TRAINER. DIYRL uses its own phase controllers. No import from a modified Dressage. |
| 86f5bd8 and 832e501, actor.py and ray/rollout.py | Test-only capture, injected mock rollouts, probes and gradient comparisons. The public fixed-batch option retains fixture loading and step fingerprints via DIYRL replay hooks. |
| 86f5bd8 and 832e501, replay_main.py, dp_equiv_compare.py and six files under tests/dp_equiv | Standalone research drivers, fixture generator and comparison scripts. None are learner dependencies. |

## Other dependencies

Dressage, Slime, SGLang, NVIDIA Megatron-LM, Transformer Engine, Apex and ISEEKYAN/mbridge come from their upstream projects. The HF converter uses mbridge. The old GB10 image also installed a third-party fork of Megatron Bridge. The supported raw HF exporter and torch_dist loader do not require it, so the native build omits that optional package. Existing images may still contain it. The separate SGLang serving patches and the three native compatibility edits in the trainer are versioned in DIYRL. The build script applies its patch only to an archive of the pinned gitlink.

The CP=2 trainer checks the SHA-256 of FLA's `fused_norm_gate.py` and the two Triton launch choices in [gate_norm.py](../diyrl/long_context/gate_norm.py). The pin protects a small runtime override of the autotuners' candidate lists. On an FLA or Triton upgrade, repeat the one- and two-rank gated normalization and head-count controls before accepting a new hash.

When changing a pin, review each changed interface before updating its source check. Run the CPU suite, inspect the Bake plan, replay the same fixed fixtures, and test real one- and two-Spark generation, swapping, checkpoint restore and HF publication. A source build needs a separate check from mounting new Python code over a previous image.

## Migration controls

The baseline was the public checkout at `aa18b5c` with its original Slime gitlink. The candidate used the upstream gitlink and the DIYRL adapter. Both ran the existing GB10 rc3 image, Qwen3.5-0.8B and the same preconverted fixed batches for two updates. A second pair used the same on-disk compilation cache. The comparison streamed every one of the 752,393,024 BF16 values in 320 exported HF tensors after each update. Identical inputs do not produce byte-identical exports across repeats.

| Pair | Update 1 weight relative L2 | Update 2 weight relative L2 | Relative difference in update 2 gradient norm |
|---|---:|---:|---:|
| Fork versus fork | 1.916e−6 | 4.604e−6 | 0.0173% |
| Fork versus upstream, same cache | 4.287e−7 | 3.318e−6 | 0.0137% |
| Upstream versus upstream | 4.478e−7 | 3.377e−6 | 0.1685% |

The same-cache pair had identical first loss (−0.3691132963). The second losses were 0.2638924718 and 0.2638924420. Maximum absolute weight difference was 3.815e−6 after each step. Migration drift was within these BF16 repeat controls. The measured fixed inputs exercise a smaller qualification model. The [4B context tests](long-context-results.md) use separate controls for the new training path.

The mounted runtime check verified all reviewed Slime file hashes and the installed compiled packages. The packed 256-wide BF16 attention forward and backward passed on GB10 with the optional Megatron Bridge import blocked. The candidate repeat also ran with the legacy Bridge package directory hidden. The v0.2.0 release check rebuilt the ARM64 trainer from a clean checkout with an empty BuildKit builder. It preserved Megatron 1dcf0da and passed the GB10 packed attention forward and backward check and the FLA gated normalization checks. [Build and verify the image](../release/runtime/README.md)

## Live checks of the migrated stack

* One Spark, Qwen3.5-0.8B. The fixed-batch learner restored iteration 2 from the merged training checkpoint, loaded its frozen reference, completed update 3 with loss 0.13390069, checkpointed again and refreshed SGLang via the tensor update endpoint. The fixed inputs bypass live episode sampling.
* One Spark, Qwen3-4B-Instruct-2507. Two live ALFWorld batches exercised colocated IPC generation, KV release and optimizer restore. The second phase took 38.85 s to evict and 62.55 s to restore the entire optimizer on one Spark. Both reloads verified. The run exported policies 0, 1 and 2, and the shared checkpoint tracker reached 2. Both short batches had zero policy loss.
* Two Sparks, Qwen3-4B-Instruct-2507, CP=1 and DP=2. Two live ALFWorld updates used colocated Slime IPC engines. On resume the publisher compared all 398 tensors with the previous HF export before admitting requests. Both Sparks generated another batch, released their serving memory, verified the optimizer restore and saved iteration 3. This is a lifecycle check. The short resumed batch had zero policy loss.
* The separate [Qwen3.5-4B CP=2 check](long-context-results.md#online-alfworld-lifecycle) exercised disk-based SGLang workers and verified deferred optimizer reload.
