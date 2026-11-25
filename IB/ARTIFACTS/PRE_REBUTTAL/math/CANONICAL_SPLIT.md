# Math canonical split and picker run (2026-11-24)

The user approved this design and asked for it to be posted, not reviewed first; the encoder choice is the coordinator's default.
The split is frozen in `IB/TMP/PRE_REBUTTAL/math_recipe/canonical/assignment.json` (version 2, assignment sha256 `34545b76…`; it replaced version 1, `1dc0552f…`, before any run used it), drawn by
`recipe/canonical_split.py draw`. The pool counts come from `recipe/canonical_pool.py`, in `canonical/pool_counts.json`.
**No test evals until the user has reviewed dev.**

## Paper rows

**Claim (user, 2026-11-24).** "AC turns a frozen model into an effective decision model by training only its inputs, not the reader
itself."

**Headline comparison.** Ours (compressed runs, encoder only, reader frozen) against the untuned 9B rows: synthesis in all three
views, and the untuned pickers. The trained reader-LoRA pickers are a reference, not the bar to beat: full runs in the main table,
results only in the appendix.

**Our recipe.** The canonical compressed-picker recipe is chosen by dev only (the 3× diagnosis, below). It is the best frozen-reader
number we can get honestly.

| Group | Method | What the 9B reads | Trained to pick? | Reader frozen? |
|---|---|---|---|---|
| Free references | Majority vote of the 3 runs; random pick; any-of-3 ceiling | final answers | – | – |
| Synthesis (untuned 9B thinks, then writes its answer; K = 5) | full runs / results only / results + summary | as named | no | yes (untuned) |
| Untuned pickers (no-think forced label) | full runs / results only / compressed (reconstruction encoder, not trained to pick) | as named | no (compressed: encoder = R_math_lcrec_final, trained only to reconstruct runs) | yes (untuned) |
| **Ours** | Picker, trained: compressed (encoder only, reader frozen) | compressed runs | yes (encoder only) | **yes** |
| Reference (main table) | Picker, trained: full runs (reader LoRA) | full runs | yes (reader LoRA) | no |
| Reference (appendix) | Picker, trained: results only (reader LoRA) | results only | yes (reader LoRA) | no |
| Ablation (appendix) | Picker, untuned: compressed (stage-1 encoder, not trained to pick) (extra stage-1 step); Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step) | compressed runs | no / yes (encoder only), from `M_s1_r10_final` | yes |

**Main pipeline (user, 2026-11-24, relayed by the coordinator; replaces the stage-1 start).** Reconstruction (FineWeb, then one pass on the 1,500 train
problems' runs: `R_math_lcrec_final`) → picker training on the canonical train split (`M_pk_ac_lc_canon`). Nothing in between: the
stage-1 (mimic full runs) step is dropped from the main recipe, because starting the picker from it makes the pipeline hard to
explain. The reader adapter of `R_math_lcrec_final` is zero (128 of 128 `lora_B` tensors are 0, checked on the host copy, whose
sha256 matches S3), so the reader is the untuned 9B.

The untuned compressed picker is the same init as the trained one (encoder `R_math_lcrec_final`, reader frozen): our method before
picker training.

**Appendix ablation (extra stage-1 step).** The earlier arm, started from the stage-1 encoder `M_s1_r10_final` (`M_pk_ac_canon`), keeps
running with the same recipe, and its untuned row stays, both labelled "(extra stage-1 step)". They are not the main row.

Only the pickers are trained on the canonical split. If the user says "retrain everything", the encoder is retrained on the new
train split as well.

Speed is reported per problem on the same GPU and stack: real wall-clock seconds, input tokens and generated tokens. It includes
the encoder pass (compressed) and the summary writing (results + summary).

## The pool (difficulty ≥ 7, by band)

| Band | Untouched | Re-splittable triples (k = 0 / 1 / 2 / 3) | Locked train triples (Mixed) | dmext + dmhard |
|---|---|---|---|---|
| 7 | 8,293 | 27 (3 / 1 / 4 / 19) | 71 (7) | 45 |
| 7.5 | 6,424 | 31 (5 / 1 / 5 / 20) | 62 (9) | 36 |
| 8 | 10,189 | 37 (5 / 2 / 5 / 25) | 85 (10) | 54 |
| 8.5 | 102 | 2,796 (413 / 265 / 470 / 1,648) | 791 (195) | 246 |
| 9 | 287 | 717 (117 / 78 / 152 / 370) | 261 (79) | 79 |
| 9.5 | 7 | 30 (2 / 4 / 5 / 19) | 10 (1) | 3 |
| 10 | 1 | 1 (0 / 0 / 1 / 0) | 1 (0) | 0 |

**What each column means**
- **Re-splittable** problems already have the recipe's 9B solver triples, outside the 1,500 training problems: dev 200 (the ≥ 7 part),
  dev_hard v1 / v2, and the picker draws v1a / v1b. No frozen model saw them, and every picker is retrained.
- **Untouched** problems are in no split, no recipe sample and no excluded set. This uses `make_dev_hard.py`'s exclusion list plus
  v2 / v1a / v1b, with question texts deduplicated. The ≥ 9 "reserve" (295) is used here: it was kept for exactly this kind of new
  held-out set.
- **Locked train**: the 1,500 recipe training problems stay in train, because the reconstruction encoder `R_math_lcrec_final`
  trained on their runs. That reason holds without stage 1 (the stage-1 encoder of the appendix ablation saw them too).
- **dmext / dmhard**: never in train; a secondary test.

**Mixed rate by band.** Mixed (k ∈ {1, 2}) is about 14 % of problems at 7–8 (train + dev triples: 44 of 313), about 26 % at 8.5 and
about 31 % at ≥ 9.

## The split (frozen)

**Pool.** 10,036 problems:
- every re-splittable triple at ≥ 7: 3,639;
- fresh draws, 6,397 in all: 2,000 each at 7, 7.5 and 8; every untouched problem at 8.5 (102); every untouched problem at ≥ 9 (295).

**Assignment.** Within each band: a seeded shuffle of the sorted ids (seed 20261124). The first 50 % go to **test**, the next 15 % to
**dev**, and the rest to **train**.
- **No problem we hill-climbed on goes to test.** These are the old dev 200 and the 400 (dev_hard v1 / v2): 595 problems at ≥ 7.
  - We chose recipes and arms (3× data, the picker arms) by their scores, so putting them in test would be a selection effect.
  - They are split separately within each band, dev : train = 15 : 35 (178 to dev, 417 to train). Every other problem keeps the
    50 / 15 / 35 rule.
  - The picker draws v1a / v1b stay eligible for test: they were only training data, and every picker is retrained.
- The rule never looks at k or any eval, so test is i.i.d. and band-stratified among the problems that were never hill-climbed on.
- It is disjoint by task id and normalised question text, asserted against: locked train, dmext / dmhard, the teacher test, every
  excluded set, and repeats inside the pool.

**Eval sets.** Fixed by rule once each split's triples exist (`canonical_split.py finalize`):
- **dev** = every Mixed problem + a seeded 100 at k = 0 + 100 at k = 3;
- **test** = every Mixed problem + 300 at k = 0 + 300 at k = 3.
- Leftover k = 0 / 3 problems of dev and test stay out of every eval set. Pickers ignore k ∈ {0, 3} anyway.

**Overall.** Reweighted to each split's natural k mix: every problem assigned to the split, by band.

**Reporting.** k = 1 and k = 2 separately, Mixed at its natural 1 : 2 ratio, by band (7–8, 8.5, ≥ 9), and overall.

**Train** = the 1,500 locked problems + the train share of the pool. The pickers use its k ∈ {1, 2} problems × 6 orderings.

### Expected sizes

Re-splittable k is known; fresh problems use the mixed rates above.

| Split | Problems assigned | Mixed (known + expected fresh) | Eval set |
|---|---|---|---|
| test | 4,720 | 426 + ≈ 480 ≈ **906** | ≈ 906 + 300 + 300 |
| dev | 1,594 | 176 + ≈ 144 ≈ **320** | ≈ 320 + 100 + 100 |
| train (pool share) | 3,722 + 1,500 locked | 391 + ≈ 333, + 343 locked ≈ **1,067** | – |

Train Mixed ≈ 1,067 problems. The 3× results-only picker had 1,174.

Test Mixed (≈ 906) is a little under the ~1,000 target, because the hill-climbed Mixed problems left test. Decision (coordinator,
2026-11-24): no extra test draws, and v2 stays frozen.
- Test-only draws at 7–8 would tilt test's difficulty mix away from dev's, which breaks the i.i.d. match between dev and test.
- 906 Mixed instead of 1,000 widens the CI by only about 5 %.

## Solver runs (fresh draws)

**Setup.** The same as dev_hard: `devhard_launch.sh` / `devhard_solve_node.sh`, untuned 9B, seeds 0..2, cap 40k, Podman sandbox.
Only EC2 has Podman.

**Shards.** 12 samples, `dev_hard/tqa_math_canon_{dev,train,test}_{0..3}`, 19,191 rows in all:
- dev: 2,886 rows;
- train: 6,693 rows;
- test: 9,612 rows.

**Order.** One EC2 GPU per shard index runs dev → train → test, so dev lands first.

**Launch fix.** `devhard_launch.sh` now stages each sample under its own S3 key, `code/samples/<ID>/`. With several nodes launching
at once, a single shared key could be overwritten before an earlier node's job starts.

**Estimate.** About 1,250–1,500 rows/h per GPU, from v1a / v1b at 8.5 (≈ 1,250); the 7–8 bands should run faster. That gives
≈ 13–15 GPU-h, about 3.5–4 h on 4 GPUs:
- dev shards done after about 0.6 h;
- train shards after about 1.9 h;
- test shards after about 3.8 h.

## Evals, training, scoring

**Untuned dev evals.**
- Synthesis K = 5: full / results / results + summary on ≈ 520 dev problems. Uses vLLM, on ORCD and EC2. About 6 GPU-h per
  1,000 problems per arm (from the seeds 3–4 cost), so ≈ 9 GPU-h, plus summaries ≈ 0.5.
- Untuned pickers on ≈ 3,100 dev items each (HF forward). Full ≈ 1.3, results ≈ 0.15, compressed ≈ 1.0 GPU-h.

**Trained pickers.** ≈ 6,400 items (k ∈ {1, 2} × 6 orderings); one pass, no LR tuning. The recipe is the same for all three arms:
- **24 examples per update** (MATH_EPU = 24), so ≈ 270 updates, about the update count of the 1×-data picker (253). Warmup 50,
  cosine, encoder LR 5e-5; reader LR 0 (compressed) or 2e-5 (the reader-LoRA arms).
  - Why 24 (3× diagnosis, RECIPE_RUNS 2026-11-24): the 3×-data compressed picker at 8 per update (868 updates) matched the 1× run
    at updates 250 and 500. It then over-trained in the low-LR tail: the 400's Mixed fell from 79.9 to 73.2, and its held-out loss
    rose from 0.53 to 1.87.
  - Gradient clipping at 1.0 was already on in every run. The loss is a mean over the mini-batch, so 24 per update keeps the
    gradient scale and lowers its variance.
  - The coordinator chose the same examples-per-update and schedule for every arm, so that no arm gets a different update count.
- **Recovery slots** at 25 / 50 / 75 % of the run, plus the final checkpoint, for every arm. Final vs slot is picked by
  canonical-dev Mixed only, with the same rule for every arm, and reported per arm.
- Each picker trains data-parallel on 2 GPUs of one node (torchrun, `distributed=True`, 2 × 12 per update; gradients summed
  once per update).
- Measured speed, from the 2-GPU vs 1-GPU smoke at 8 per update:
  - full runs: 73.9 → 37.2 s per update (1.99×);
  - compressed: 58.0 → 31.35 s (1.85×).
  - Update-1 loss is bit-identical; update-1 grad norm agrees within 0.1 %.
  - At 24 per update the work per update triples. That gives about 270 × 3 × 37 s ≈ 8.4 h (full runs) and ≈ 7 h (compressed) on
    2 GPUs; results only ≈ 0.5 h.
- Placement: ORCD, 2 GPUs on one node (`--exclude=node5004`, which grants 1 GPU to 2-GPU requests); NCCL P2P off. The main
  compressed arm (`M_pk_ac_lc_canon`, added after the pipeline change) runs on a 2× RTX PRO 6000 EC2 node instead. ORCD's QoS
  caps us at 4 GPUs at once. Fallbacks: CSAIL H200s (fully allocated on 2026-11-24), or a 2× RTX PRO 6000 EC2 node, but only after
  the single-GPU nodes are downed, keeping ≤ 4 RTX GPUs in all.

**Trained-picker dev scoring.** ≈ 3 GPU-h (HF forward), sharded across EC2 and ORCD.

**Speed pass.** Same GPU and stack, a fixed sample of dev problems per row; ≈ 1 GPU-h.

**Dev phase total ≈ 55 GPU-h.** The test phase, after the user's review, is ≈ 35 GPU-h: synthesis on ≈ 1,500 problems × 3 arms,
plus picker scoring.

## Timeline (wall clock, from 12:45Z 2026-11-24)

| When (≈) | What |
|---|---|
| 12:45Z | 4 solver GPUs on EC2 start the dev shards (3 new nodes; mP3 joins after the 3× compressed picker's scoring) |
| 13:30Z | dev triples built; dev eval set frozen; untuned dev evals start on ORCD (synthesis) + EC2 / ORCD (untuned pickers) |
| 14:45Z | train triples built → train items (CPU, arms in parallel) → the trained pickers start (2 GPUs each, one node per run) |
| 16:45Z | test triples built (no test evals) |
| ≈ 01–03Z (+1 day) | trained pickers done: ≈ 7–8.5 h each on 2 GPUs at 24 per update, started as GPUs free up under ORCD's 4-GPU cap; dev scoring ≈ 1 h after |
| ≈ 04Z (+1 day) | dev report with the paper rows and speed; the user reviews dev before any test eval |

**Timeline as run** (2026-11-24):
- mC1 was spot-preempted at 12:51Z; mC4 resumed dev shard 0 from its S3 snapshot.
- dev was frozen at 14:45Z.
- The test solver shards are deferred until after the dev phase, so the EC2 GPUs can take dev evals once the train shards finish.
- ORCD has been at our 4-GPU cap since about 14:40Z.
- ≈21:00Z the main pipeline changed (stage 1 dropped; see Paper rows). The main compressed arm `M_pk_ac_lc_canon` (init
  `R_math_lcrec_final`) runs on EC2 `mA1` (2× RTX PRO 6000 spot, g7e.12xlarge; mC6 and mC7 were torn down for it), started
  21:31Z. The stage-1-init arm `M_pk_ac_canon` (ORCD) continues as the appendix ablation.
- **New ETA (2026-11-24 21:40Z).** Main compressed arm: 292 updates at about 77 s each (the stage-1-init arm's pace on ORCD) → final
  ≈ 03:50Z. Its final scoring takes ≈ 1.6 h on one GPU (1.72 s per pick on the untuned compressed scoring) → ≈ 05:30Z. Slots 73 / 146
  / 219 are scored on mC3 / mC5 as they land. **Dev report ≈ 06Z (+1 day).** A spot preemption of `mA1` costs up to 73 updates
  (≈ 1.5 h, back to the last recovery slot) plus a new node.
- As run: `M_pk_ac_lc_canon` trained 21:31–03:45Z on mA1 with no preemption. ORCD requeued the full-runs and stage-1 arms at
  21:16Z (each resumed from its last recovery slot); the full-runs arm ended 02:59Z and its last scorings 06:01Z. **Dev report
  ≈ 06:10Z (2026-11-25)**, `CANONICAL_DEV.md`. EC2 and ORCD are empty after it; test shards 0 and 1 (solver data) wait for the
  user's dev review.
