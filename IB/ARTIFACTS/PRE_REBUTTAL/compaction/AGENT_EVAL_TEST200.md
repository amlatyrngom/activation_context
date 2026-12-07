# Compaction agent evaluation on eval-200: held-out TEST (C5)

Run 2026-12-07 on the user's authorization ("Oh we haven't done the held out test yet Okay you can do it now"). Read once: the pairs and AC slots are the ones dev-206 fixed (stage-2 finals, 1/10 at ac_2000, 1/5 at ac_4000). Nothing was chosen on test. Written 2026-12-07 15:13Z by `compaction/test200_report.py`.

## Setup
- Prefixes `prefixes_eval9c_200` (200 tasks in index.json), seeds 2, 3, 4, untuned frozen 9B reader for every arm.
- Same harness, command and settings as dev-206: `agent_eval/dev75_node.sh run` via `eval_keeper.sh` / `d206_queue2.sh`, `run_resume_res.py --uncapped-summary --budget 50000 --trajectory-cap 90000 --max-model-len 100000 --max-duration 6000`, 40 agents, one spot RTX PRO 6000 per job (EC2 tC1-tC4). Job lists: `agent_eval/t200_jobs_tC{1..4}.txt`.
- **Uncapped text summary: rerun**, in the same job as full / none (same harness, code and seeds as the other arms). The earlier uncapped-summary run on eval-200 (`pc_r9d50u_s{2,3,4}`, Nov 9: 69.17 % solved, 21.22k tokens, PLAN.md) used the older kit (`resume_node.sh`), so it is not reused; it is only quoted here.
- Scoring: `agent_eval/report.py` (as dev). Solved = score ≥ 1. Continuation tokens = sampled + tool tokens after the prefix, capped at 50k when answered, else 50k. Paired differences are over (task, seed) pairs. The 95 % CI is a task bootstrap (all seeds of a task resampled together, 10,000 draws). p is McNemar's exact test on the discordant pairs.

## Leakage (asserted before any eval; `IB/TMP/PRE_REBUTTAL/cmp_test200/leakage.json`)
- eval-200 tasks: 200. Of them, 0 are missing from `kit/exclude_h7.json` (322 tasks).
- lcrec_v1 (R_cmp_lcrec): 1,935 items / 1,935 tasks, eval-200 overlap **0**; held items 0, overlap 0.
- s1kl_tv_r10_c162024_s012_x528_v1 (stage 1, 1/10): 12,035 items / 2,139 tasks, eval-200 overlap **0**; held items 0, overlap 0.
- s1kl_tv_r5_c162024_s012_x528_v1 (stage 1, 1/5): 12,035 items / 2,139 tasks, eval-200 overlap **0**; held items 0, overlap 0.
- s2ce_v1_r10 (stage 2, 1/10): 4,367 items / 1,568 tasks, eval-200 overlap **0**; held items 0, overlap 0.
- s2ce_v1_r5 (stage 2, 1/5): 4,367 items / 1,568 tasks, eval-200 overlap **0**; held items 0, overlap 0.

## Test: eval-200, 200 tasks × 3 seeds
| Arm | Trained? | Reader frozen? | Solved % (mean of 3 seeds) | s2 | s3 | s4 | Continuation tokens (mean) | s2 | s3 | s4 | Answered % | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **AC 1/10 (main): `S2_ce_r10_c20_s012`, ac_2000** | yes (encoder) | yes | 69.50 | 72.00 | 71.00 | 65.50 | 17,610 | 17,691 | 17,197 | 17,941 | 92.5 | 0 |
| AC 1/5: `S2_ce_r5_c20_s012`, ac_4000 | yes (encoder) | yes | 66.50 | 65.00 | 63.50 | 71.00 | 18,471 | 20,101 | 19,594 | 15,718 | 88.5 | 39 |
| Full context (no compaction) | no | yes | 69.00 | 69.50 | 68.00 | 69.50 | 18,127 | 18,847 | 17,957 | 17,577 | 92.0 | 0 |
| Text summary, uncapped (untuned 9B writes it) | no | yes | 70.50 | 71.50 | 73.00 | 67.00 | 21,062 | 21,827 | 20,714 | 20,645 | 89.0 | 0 |
| No context (prefix dropped) | no | yes | 63.00 | 61.50 | 66.50 | 61.00 | 32,277 | 32,446 | 32,106 | 32,280 | 79.2 | 0 |

Paired differences (test):

| A − B | Pairs | Δ solved (pts) [95 % CI] | A only / B only solved | p | Δ tokens [95 % CI] |
|---|---|---|---|---|---|
| AC 1/10 − Full context | 600 | +0.50 [-2.83, +3.83] | 48 / 45 | 0.836 | -517 [-1,607, +596] |
| AC 1/10 − Text summary | 600 | -1.00 [-4.00, +2.17] | 47 / 53 | 0.617 | -3,452 [-4,742, -2,153] |
| AC 1/10 − No context | 600 | +6.50 [+2.17, +11.00] | 101 / 62 | 0.003 | -14,668 [-16,103, -13,182] |
| AC 1/5 − Full context | 600 | -2.50 [-6.33, +1.17] | 43 / 58 | 0.163 | +344 [-922, +1,630] |
| AC 1/5 − Text summary | 600 | -4.00 [-7.83, -0.17] | 48 / 72 | 0.035 | -2,591 [-4,064, -1,053] |
| AC 1/5 − No context | 600 | +3.50 [-0.83, +7.83] | 89 / 68 | 0.110 | -13,807 [-15,441, -12,123] |

### Runs that ended in an error (counted as unsolved, as on dev)
- Test: AC 1/5: s2 CUDA out of memory × 18, s3 CUDA out of memory × 18, s4 CUDA out of memory × 3.
- Dev-206: AC 1/5: s2 CUDA out of memory × 17.
- These are engine failures during the AC encode with 40 agents on one GPU (`torch.OutOfMemoryError`), not model output; the same failure hit dev-206's AC 1/5 seed 2. The headline keeps them as unsolved, exactly as dev did. Sensitivity only (pairs where neither arm errored; not used for any choice):

| A − B (no-error pairs) | Pairs | A solved % | Δ solved (pts) [95 % CI] | A only / B only | p |
|---|---|---|---|---|---|
| AC 1/10 − Full context | 600 | 69.50 | +0.50 [-2.83, +3.83] | 48 / 45 | 0.836 |
| AC 1/10 − Text summary | 600 | 69.50 | -1.00 [-4.00, +2.00] | 47 / 53 | 0.617 |
| AC 1/10 − No context | 600 | 69.50 | +6.50 [+2.00, +11.00] | 101 / 62 | 0.003 |
| AC 1/5 − Full context | 561 | 71.12 | +1.25 [-2.15, +4.68] | 43 / 36 | 0.500 |
| AC 1/5 − Text summary | 561 | 71.12 | +0.53 [-3.19, +4.24] | 48 / 45 | 0.836 |
| AC 1/5 − No context | 561 | 71.12 | +8.02 [+3.84, +12.33] | 89 / 44 | 0.000 |

## Dev-206 alongside (206 tasks × 3 seeds; recomputed here with the same scorer)
| Arm | Trained? | Reader frozen? | Solved % (mean of 3 seeds) | s2 | s3 | s4 | Continuation tokens (mean) | s2 | s3 | s4 | Answered % | Errors |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **AC 1/10 (main): `S2_ce_r10_c20_s012`, ac_2000** | yes (encoder) | yes | 69.26 | 69.90 | 68.93 | 68.93 | 16,383 | 15,632 | 17,348 | 16,168 | 93.4 | 0 |
| AC 1/5: `S2_ce_r5_c20_s012`, ac_4000 | yes (encoder) | yes | 68.61 | 63.11 | 71.36 | 71.36 | 16,955 | 18,560 | 16,218 | 16,086 | 92.1 | 17 |
| Full context (no compaction) | no | yes | 68.93 | 70.39 | 66.99 | 69.42 | 16,981 | 16,452 | 16,745 | 17,745 | 92.9 | 0 |
| Text summary, uncapped (untuned 9B writes it) | no | yes | 67.15 | 65.05 | 67.96 | 68.45 | 20,429 | 21,954 | 20,113 | 19,220 | 89.5 | 0 |
| No context (prefix dropped) | no | yes | 58.58 | 58.25 | 58.74 | 58.74 | 33,059 | 32,715 | 33,035 | 33,429 | 76.4 | 0 |

| A − B | Pairs | Δ solved (pts) [95 % CI] | A only / B only solved | p | Δ tokens [95 % CI] |
|---|---|---|---|---|---|
| AC 1/10 − Full context | 618 | +0.32 [-2.75, +3.40] | 38 / 36 | 0.908 | -598 [-1,694, +472] |
| AC 1/10 − Text summary | 618 | +2.10 [-1.13, +5.34] | 51 / 38 | 0.203 | -4,046 [-5,510, -2,550] |
| AC 1/10 − No context | 618 | +10.68 [+6.15, +15.37] | 107 / 41 | 0.000 | -16,677 [-18,086, -15,258] |
| AC 1/5 − Full context | 618 | -0.32 [-3.56, +2.75] | 43 / 45 | 0.915 | -26 [-1,142, +1,093] |
| AC 1/5 − Text summary | 618 | +1.46 [-1.94, +4.85] | 54 / 45 | 0.422 | -3,474 [-4,923, -2,016] |
| AC 1/5 − No context | 618 | +10.03 [+5.50, +14.72] | 107 / 45 | 0.000 | -16,105 [-17,525, -14,629] |

## Dev vs test, side by side (solved % / continuation tokens, mean of 3 seeds)
| Arm | Dev-206 solved % | Test solved % | Dev-206 tokens | Test tokens |
|---|---|---|---|---|
| **AC 1/10 (main): `S2_ce_r10_c20_s012`, ac_2000** | 69.26 | 69.50 | 16,383 | 17,610 |
| AC 1/5: `S2_ce_r5_c20_s012`, ac_4000 | 68.61 | 66.50 | 16,955 | 18,471 |
| Full context (no compaction) | 68.93 | 69.00 | 16,981 | 18,127 |
| Text summary, uncapped (untuned 9B writes it) | 67.15 | 70.50 | 20,429 | 21,062 |
| No context (prefix dropped) | 58.58 | 63.00 | 33,059 | 32,277 |

Caches (S3 `pre_rebuttal_20261109/compaction/agent_eval_dev75/ROLLOUTS/`): AC 1/10 (main): `S2_ce_r10_c20_s012`, ac_2000: test t200R10_s2_ac_2000, t200R10_s3_ac_2000, t200R10_s4_ac_2000, dev d206S2R10fin_s2_ac_2000, d206S2R10fin_s3_ac_2000, d206S2R10fin_s4_ac_2000; AC 1/5: `S2_ce_r5_c20_s012`, ac_4000: test t200R5_s2_ac_4000, t200R5_s3_ac_4000, t200R5_s4_ac_4000, dev d206S2R5fin_s2_ac_4000, d206S2R5fin_s3_ac_4000, d206S2R5fin_s4_ac_4000; Full context (no compaction): test t200base_s2_full, t200base_s3_full, t200base_s4_full, dev d206base_s2_full, d206base_s3_full, d206base_s4_full; Text summary, uncapped (untuned 9B writes it): test t200base_s2_summary, t200base_s3_summary, t200base_s4_summary, dev d206base_s2_summary, d206base_s3_summary, d206base_s4_summary; No context (prefix dropped): test t200base_s2_none, t200base_s3_none, t200base_s4_none, dev d206base_s2_none, d206base_s3_none, d206base_s4_none.
