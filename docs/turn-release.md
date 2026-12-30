# Confirming single-turn Studio releases

The proxy and Studio controller can confirm a completed turn in its generation response. This applies when the hybrid router uses per-turn release, including SMG. The logical episode and its TITO history remain open.

## Protocol

1. The proxy requests single-turn ownership in its authenticated acquisition PUT with `X-DIYRL-Release-After-Turn: 1`. Only unique physical acquisition IDs and exact policies qualify. Retrying the PUT must use the same lifetime.
2. The controller completes native sampling and validates the result. After leaving the scheduler's turn, it retires the acquisition before returning the result. It strips any engine-supplied `diyrl_release` and supplies its own receipt with acquisition ID, policy and request ID. No extra API call is needed on this path.
3. The proxy verifies the native version and token scores, consumes the private receipt and frees the physical reservation exactly once. Helpers follow the same rules and never add trained actor turns.
4. If an older controller omits the receipt or it fails to match, the proxy keeps the reservation and uses the existing idempotent DELETE path. It also uses DELETE for cancellation or failures before a result. After transient failures, time remaining in the original 12-second budget can be used to query the authenticated `GET /trajectories/{acquisition}/release` endpoint over a fresh connection. Only an exact retired ID without a live lease on the same active policy confirms cleanup. An idle count, an unknown ID, a pending turn, or a tombstone cleared during reload cannot establish this.
5. A missing generation response, mismatched native policy or request ID, abnormal finish, or unverifiable token receipt remains a generation fault. A failed single-turn acquisition also rejects a second attempt with a different request ID. Cleanup cannot erase such a fault. No recovery path resamples a turn or resets the policy gate.

A DELETE that arrives before the PUT blocks that acquisition from ever opening on this policy. Only a lease actually held and retired by this worker can produce a positive status proof. The controller records its policy at retirement. A late duplicate DELETE after a reload cannot turn an old acquisition into proof for the new policy.

## Regression and monitoring

The original failure was a successful Studio generation followed by three client timeouts on DELETE. The controller logged successful responses, but the proxy permanently withheld the slot and refused the next publication. The transport cause of the lost confirmations remains uncertain.

In a CPU reproduction with three lost DELETE acknowledgements, the v0.3.2 proxy blocked publication with HTTP 503. The new proxy and controller verified retirement with one authenticated GET and then published the next policy. With the inline proof available, the same turn required zero cleanup calls. Each test executed the model stand-in once. A separate 64-session test held the responses after retirement and verified that the proxy waited for every receipt before publishing.

A mixed-version deployment falls back to DELETE when inline confirmation is unavailable. An older controller may also lack the reconciliation endpoint. An unverified release still blocks the next policy. Upgrade the proxy and controller together between jobs.

Run `python -m pytest tests/test_lease_recovery.py tests/test_generation_admission.py tests/test_smg_process.py tests/test_generation_wandb.py` with the pinned Dressage and Slime packages. The lease suite includes a 64-session delayed reply test and lost DELETE acknowledgments across a policy transition.

Inspect `lease_cleanup` on the authenticated hybrid status and drain receipts. `inline_confirmed` counts successful per-turn releases. `inline_fallbacks` counts absent or mismatched receipts. `reconciled` counts confirmed retirements after ambiguous DELETEs and is included in `recovered`. A nonzero `unresolved` remains a publication failure. Upgrade both processes together to use the fast path.
