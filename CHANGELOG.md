# DIYRL release notes

## [v0.3.3](https://github.com/maziars/DIYRL/releases/tag/v0.3.3) (2026-12-31)

- [Trace lost Spark replies](docs/training-reference.md#diagnosing-a-lost-spark-response) across the proxy and controller. Count attempts and read errors, avoid idle connection reuse and isolate a failed turn only when the controller can rule out native dispatch.
- Reduce proxy stalls during [large timeline reads](docs/training-reference.md#large-timeline-reads). With `--offload-timeline-reads`, verified token, mask, logprob and policy-version arrays can go directly to the JSON response encoder. The wire format and training reads stay unchanged.
- Confirm [per-turn Mac releases](docs/turn-release.md) in the sampled response. If the proof is missing, retain the original release path and reconcile lost acknowledgements against the exact retired acquisition and policy. Unknown IDs, delayed releases from an old policy and ambiguous generations cannot authorize publication.
- Add `inline_confirmed`, `inline_fallbacks` and `reconciled` to lease diagnostics and W&B drain metrics.
- Add [combined MLX sizing](docs/mlx-memory-budget.md) with `--kv-reserve-gib` and an optional `--kv-budget-gib` cap. This opt-in check preserves completed pool writes, per-request admission and in-place reload. The authenticated worker reports the initial estimate under `startup_memory`.

Upgrade the trainer checkout, proxy and all generation controllers together between runs. Keep the existing trainer image, upstream pins, checkpoint format and learning objective. Remove any downstream backport of single-turn release before building your runtime.

[Hardware checks](docs/turn-release.md#hardware-checks-in-v033) covered two ALFWorld training updates and a separate 12,102-call generation stress test. A lost reply can still block a drain if the controller cannot rule out execution. The exact cause of the original Spark read failure remains unknown.

## [v0.3.2](https://github.com/maziars/DIYRL/releases/tag/v0.3.2) (2026-12-29)

- Add opt-in joint admission for asynchronous Spark disk sidecars with a Mac. Workers load concurrently and begin accepting the new policy together. The default remains immediate admission.
- Scope activation, retries and drains to the verified worker generation. Preserve open TITO sessions while replacing physical serving workers.
- Allow one to four SMG addresses for one physical Mac. Keep the controller, cache and lease limits shared.
- Add opt-in MLX shared-write completion and separate shared and private budgets with automatic admission.

Use the same checkout on the head, sidecars and Mac. The trainer image, dependencies and checkpoint format are unchanged. [Configuration and qualification status](docs/joint-admission.md)

## [v0.3.1](https://github.com/maziars/DIYRL/releases/tag/v0.3.1) (2026-12-26)

- Add one optional SGLang Router for verified disk-sidecar workers. Tune prefix matching and the absolute and relative load thresholds independently. The local selector is still the default.
- Release physical generation slots between agent calls with `--release-after-turn`. SMG mode enables this automatically. Mark auxiliary requests with `auxiliary=True` to keep them out of the trained timeline.
- Separate same-policy movements from policy changes in W&B. The target-policy view also excludes lookahead on the previous policy.
- Use fresh controller-to-engine loopback connections to avoid stale idle sockets between request bursts. Engine processes, cached model state and controller authentication are unchanged.

Reuse the existing trainer image. Mount the new checkout and restart the proxy and generation controllers together between jobs. The checkpoint format and learning objective are unchanged. [Setup, measurements and rollback](docs/shared-router.md)

## [v0.3.0](https://github.com/maziars/DIYRL/releases/tag/v0.3.0) (2026-12-25)

### Mac generation during policy updates

The hybrid router can recover when a Mac completes a turn but the request to free its slot or the acknowledgement gets lost. It retries only the release, using a fresh connection. Each acquisition has a unique ID tied to the selected policy. A delayed request for an old slot cannot free its replacement.

The router keeps the slot reserved until the worker confirms release. An unresolved release, uncertain generation or policy mismatch still blocks publication. The trainer now reports the first failure at the policy barrier.

In a CPU loopback test with three replies and a 5.23-second proxy stall, v0.2.0 left one lease open and returned HTTP 503 on drain. The updated router recovered on its second release attempt and drained all three slots. A separate CPU test exercised checkpoint transfer, activation and the next turn with a simulated model. The live 32-slot Studio worker passed two in-place reloads and recovered both a dropped release and a lost acknowledgement. [Tests](tests/test_lease_recovery.py) · [Diagnostics](docs/training-reference.md#studio-lease-recovery)

### Serving and training controls

- The Qwen3.5 MLX plugin reclaims eligible recurrent snapshots through the radix cache. With 128 slots, a 320-request pressure test went from 217 missed snapshots to zero. The Qwen3.5 Studio starter stays at 32. Mac workers support experimental widths 48 and 64 with automatic memory admission. Spark limits are unchanged.
- The optional `--offload-timeline-reads` proxy patch keeps large non-draining timeline copies and JSON conversion off the event loop. It leaves the pinned submodule untouched.
- The 4B CP=1 recipes can size an individual training segment independently of the padded pack on each GPU. Both DP ranks coordinate optimizer residency. The historical 24,576-token defaults are unchanged.
- In single-update RL, `--skip-zero-gradient` works on one Spark and on two Sparks in either DP=2 or CP=2. Set `--kl-loss-coef 0 --entropy-coef 0` for a pure policy objective. Requesting skipping never changes the loss by itself. DP=2 balances contributing segments across both learners. New policy reductions include per-rollout means, fixed divisors and a global token mean. The native reduction remains the default.

### Upgrading from v0.2.0

[Upgrade instructions](docs/v0.3.0-upgrade.md) · [Measurements and limits](docs/v0.3.0-results.md) · [Validation checklist](docs/v0.3.0-plan.md)

| If you maintain… | What to do |
| --- | --- |
| A starter recipe | Keep the same inventory, concurrency, training settings and checkpoint format. Upgrade the proxy and Mac worker together between runs. |
| A pinned integration | Update the submodule and any launcher revision checks to the same tested commit. Reapply local patches in order and verify the imported checkout on both hosts. |
| A per-turn scheduler | Keep the logical session and its token history across turns. Let DIYRL manage physical acquisition IDs and cleanup. Retain your release timing policy. Remove any workaround that repeats generation to recover a slot. |
| Direct worker calls or access-log parsing | Hybrid worker paths now use a distinct `acq-<uuid>-<session suffix>` for each acquisition. Treat HTTP 202 as pending and 204 as released. The proxy's logical session routes remain unchanged. |
| A custom loss or pack planner | Review the [reduction contract](experiments/static_context/zero-gradient-packing.md). Keep custom advantages and rewards in the caller. Remove a local scheduling override before trying the new scheduler. Verify both paths on a fixed update. |

Before resuming a long run, exercise a dropped release and an in-place policy refresh. Check the next turn's version, zero pending and unresolved releases, and one native generation per request. The router exposes `lease_cleanup` on authenticated `/hybrid/status`. Successful drains also report numeric counters and maximum observed event-loop lag in the phase log and W&B.

To roll back the lease change, stop the test between runs, restore the previous proxy and worker revisions together and resume from the last complete optimizer checkpoint. The old router can still fail on an unconfirmed release.

## v0.2.0 (2026-12-17)

- Added opt-in static CP=2 for Qwen3.5-4B on two DGX Sparks, with head-sharded linear attention, packed sequences and conditional optimizer eviction to SSD.
- Added prepared SFT and RL updates with masked labels and a custom policy-loss reducer. The shorter-context starter recipes still use data parallelism on two Sparks.
- Moved GB10 adaptations into DIYRL and pinned upstream Slime and Dressage. Kept the Megatron revision unchanged.
- Added automatic Qwen3.5 cache sizing, support for up to 32 serving slots and optional persistent Spark servers between training phases.

[GitHub release and build details](https://github.com/maziars/DIYRL/releases/tag/v0.2.0) · [Training and resume checks](docs/qualification.md#v020-trainer-and-resume-checks) · [Earlier releases](https://github.com/maziars/DIYRL/releases)
