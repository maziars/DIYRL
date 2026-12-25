# Static context checks on GB10

These are disposable, full-parameter updates. Use the [long-context guide](../../docs/long-context.md) for container setup, model conversion and rank environment. Use a fresh learner for each case. Both nodes need the same mounted checkout and plan. Set `CHECKPOINT_ROOT` to a host-local SSD path and `RUN_RANK_DIR` to a **different** log directory per host. Never use a training output path for a probe. In a nas-artifacts deployment, the wrapper sets both variables.

## Frozen input and next-update checks

Mount the BF16 model at `/model`, the converted torch_dist release at `/release` and the selected JSON object at `/plan.json`. The script also accepts `HF`, `MEGATRON` and `PLAN` as path overrides. From the checkout, run the following on each rank.

```bash
python3 -u experiments/static_context/verify_update.py > "$RUN_RANK_DIR/console.log" 2>&1
```

| Case | Plan | Ranks |
|---|---|---:|
| Baseline, native save after SFT and uninterrupted RL step | `{"save":1}` | 2 |
| Repeated BF16 run with both boundary probes | `{"check_boundary":true}` | 2 |
| Gather with summed adjoint | `{"gdn":"gather"}` | 2 |
| One Spark with unmodified Slime attention | `{}` | 1 |
| One Spark with PyTorch Flash SDPA, no head redistribution | `{"match_flash":true,"objectives":["sft"]}` | 1 |
| One Spark, two groups of eight Flash heads with the CP=2 gated norm configuration | `{"match_flash_groups":true,"objectives":["rl"]}` | 1 |
| Real masked row from `/input.jsonl` | `{"trajectory":29511,"objectives":["sft"]}` | 1 or 2 |
| Two real masked rows with distinct padded sizes | `{"trajectory":[29511,29002],"objectives":["sft"]}` | 2 |
| RL at the same initial weights using the previous row’s saved scores | `{"trajectory":[29511,29002],"objectives":["rl"],"frozen_scores":"/logs/realpack/update-1.pt"}` | 1 or 2 |
| Separate microbatches within the same update | `{"limits":{"resident":384,"policy":"never"}}` | 2 |
| Only rank one owns targets | `{"one_shard":true}` | 2 |
| No optimizer transfer | `{"limits":{"policy":"never"}}` | 2 |
| Forced optimizer transfer | `{"limits":{"policy":"always"}}` | 2 |
| Double the RL gradient | `{"denominator":131072}` | 2 |
| Ignore the first row | `{"isolate":true,"objectives":["sft"]}` | 2 |
| Also perturb the entire first row | `{"isolate":true,"perturb":true,"objectives":["sft"]}` | 2 |
| Resume from both baseline shards on NAS | `{"resume":"RUN_ID","objectives":["rl"]}` | 2 |

For CP=1 set `WORLD_SIZE=1` and `RANK=0`. The default control uses Transformer Engine. The `match_flash` probe uses PyTorch Flash SDPA with all 16 query heads. The `match_flash_groups` probe runs two eight-head calls on the same GPU and selects the same gated RMSNorm launch as CP=2. It keeps the entire chronology local and has no cross-rank communication. Both switches apply only to the disposable reference process. For resume, wait for the merged checkpoint. The probe looks in `$ARTIFACT_ROOT/projects/diyrl/runs/RUN_ID/checkpoints/diyrl/train`. On a different filesystem, use an absolute native checkpoint path for `resume`. The Python probe has its own fixed input sequence. Use the CLI's prefix cursor when consuming prepared JSONL.

Use `"objectives":["rl"]` in both plans to compare the RL step from identical unmodified weights. Comparing the second step across two independently trained first steps mixes in differences caused by the first Adam update.

For the real two-row RL control, first run the two-row SFT plan. Mount its rank-zero evidence file read-only at the indicated path. The scores come from the SFT forward before Adam. The control uses opposite unit advantages and requires every unmasked label to equal the corresponding input ID. These teacher-forced scores are a test fixture. They do not attest to what a sampler returned. To split these two rows, add `"limits":{"resident":14848,"policy":"never"}` on two ranks. To compare with one rank, add `"match_flash":true` to the original RL plan. For a scaling check, change only `"denominator":131072` and compare the two `update-1.pt` files with `--case half-denominator`.

By default rank zero writes `update-1.pt` for SFT and `update-2.pt` for RL. Both ranks log an independent masked objective calculation in `checks.jsonl`. Compare like update numbers from separate runs.

```bash
python3 experiments/static_context/verify_adam.py "$BASE/update-1.pt"
python3 experiments/static_context/verify_adam.py "$RESUMED/update-2.pt" --previous "$BASE/update-1.pt"
python3 experiments/static_context/compare_updates.py "$BASE/update-1.pt" "$GATHER/update-1.pt"
python3 experiments/static_context/compare_updates.py "$BASE/update-2.pt" "$RESUMED/update-2.pt" --case resume
python3 experiments/static_context/compare_updates.py "$RL/update-1.pt" "$HALF/update-1.pt" --case half-denominator
python3 experiments/static_context/compare_updates.py "$MASKED/update-1.pt" "$CHANGED/update-1.pt" --case isolation
```

The first update starts at identical frozen weights. The next update includes numerical changes introduced by the first. Check the pre-update BF16 model and FP32 masters as well as changes to the parameters. Adam is nonlinear and uses clipping. Halving the external denominator doubles the raw policy gradient, with no corresponding factor required of the parameter delta. The probe samples roughly 1,024 evenly spaced elements per parameter and the first 32 channels of the first GDN input at every position. The boundary probe checks all input channels. Compare numerical errors with same-path repeats. The command flags gradient cosine below 0.99 or relative L2 above 0.15. These are broad regression checks. Use `--max-grad-relative-l2` to impose a tighter bound based on same-shape repeats. A cosine threshold alone cannot detect a constant scaling error.

## Timing and capacity

Mount one masked SFT row per line at `/input.jsonl`, with `input_ids` and `labels` as in the learner guide. This probe selects the first row of each requested length and fails on a missing length. Each case is an entire update. Example `/plan.json` for a corpus with the listed lengths follows.

```json
{"cases":[
  {"mode":"sft","lengths":[29511]},
  {"mode":"sft","lengths":[29511]},
  {"mode":"rl","lengths":[29511]},
  {"mode":"sft","lengths":[97499,29002,29511],"budget":78208},
  {"mode":"rl","lengths":[97499,29002,29511],"budget":78208,"dense":true},
  {"mode":"sft","lengths":[29511,239744],"masked_tail":22400,"tail_row":1,"tidy":true},
  {"mode":"rl","lengths":[239744,29511],"masked_tail":22400,"tail_row":0,"tidy":true},
  {"mode":"sft","lengths":[239744],"masked_tail":22400,"tidy":true},
  {"mode":"rl","lengths":[239744],"masked_tail":22400,"tidy":true}
]}
```

```bash
python3 -u experiments/static_context/benchmark.py > "$RUN_RANK_DIR/console.log" 2>&1
```

The first step initializes Adam. Repeat a shape to separate first-use compilation from steady execution. The benchmark records synchronized phase boundaries, peak allocated and reserved GiB, and Linux MemAvailable sampled every 0.5 seconds in `memory.jsonl`. The `forward` mark is after any spill. `backward` starts after the loss is computed. `sync` starts final gradient synchronization. `reduced` ends it. `optimizer` follows verified reload, and `complete` includes the optimizer step and metric reduction. Sum multiple forward and backward intervals within one update. Compare critical-path time using the slower rank. `tidy` clears unused allocator blocks before timing. `dense` supervises one in four response positions, excluding the added tail.

RL uses the production Slime loss and telemetry with artificial behavior scores of −1.5 and synthetic advantages. These cases measure capacity and do not evaluate policy quality. For a real RL update, use recorded behavior scores and precomputed advantages with the prepared learner or run the online recipe.

## v0.3.0 qualification

Use the same pinned trainer and rank environment described above. In each command, start **both** ranks with the same options unless the example explicitly permits one Spark. Use a new job directory for each invocation. Each probe writes JSON and sampled tensors in the per-host log directory and uses the local checkpoint root for spill files or native checkpoints. These are synthetic controls with full BF16 parameters.

For a three-update CP=2 comparison, run the first command twice to establish repeat variation. Run the second from the same initial checkpoint. After both shards have reached shared storage, use the third command with the **complete** native training tree.

```bash
python3 -u experiments/static_context/qualify_sparse.py
python3 -u experiments/static_context/qualify_sparse.py --skip --save 2
python3 -u experiments/static_context/qualify_sparse.py --skip --resume /shared/sparse/diyrl/train
```

Compare the rank-zero directories in a CPU process with PyTorch. The Adam oracle applies to the first two updates with the probe's optimizer settings. The resume starts at update 3.

```bash
python3 experiments/static_context/compare_sparse.py /logs/dense /logs/repeat /logs/skipped --verify-adam
python3 experiments/static_context/compare_sparse.py /logs/skipped /logs/resumed --steps 3
```

The comparator reads Megatron's global pre-clip L2 norm, reports its ratio and signed difference, and compares sampled gradient coordinates separately. It rejects nonfinite norms and a zero versus nonzero mismatch. Set `--max-norm-relative-error` to gate a comparison at a fraction you have calibrated with dense repeats. A cosine of one alone cannot detect a mis-scaled update.

To check zero-gradient scheduling on one Spark or two data-parallel Sparks, repeat the commands with `--cp-size 1 --one-active 3 --reduction fixed --divisor 8192`. The third update now has one contributing segment. On DP=2 one learner receives only a masked synchronization block. For a fresh-weight check of that case, pass `--one-active 1 --stop 1` to both the dense and skipped run.

For the one-sided spill regression, repeat the three-update DP=2 skipped run with `--eviction auto --resident 1024 --evicted 2048`. The third update should show one 2,048-position pack and one 128-position masked block. Both ranks should log one eviction and one verified reload on that update. These are deliberately small test limits.

For CP=1 budget qualification use `qualify_dp.py` with either one or two learners. It initializes a reference-free learner for a direct fixed-input check. The probe partitions the samples explicitly with Slime. The prepared JSONL CLI continues to use CP equal to the number of learners. The last case below uses **two** learners and deliberately forces only one local microbatch over its resident limit. Verify that the other rank follows the same transfer schedule.

```bash
python3 -u experiments/static_context/qualify_dp.py --budget 24576
python3 -u experiments/static_context/qualify_dp.py --budget 32768
python3 -u experiments/static_context/qualify_dp.py --budget 1024 --evicted 4096 --lengths 777 911 990 1427
```

[Development results](../../docs/v0.3.0-results.md) · [Production CLI and compatibility](../../docs/v0.3.0-upgrade.md)
