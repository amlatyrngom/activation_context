# Math canonical split and picker run (2026-11-24)

The user approved this design and asked for it to be posted, not reviewed first; the encoder choice is the coordinator's default.
The split is frozen in `IB/TMP/PRE_REBUTTAL/math_recipe/canonical/assignment.json` (sha256 `1dc0552f…`), drawn by
`recipe/canonical_split.py draw`. The pool counts come from `recipe/canonical_pool.py`, in `canonical/pool_counts.json`.
**No test evals until the user has reviewed dev.**

## Paper rows

| Group | Method | What the 9B reads | Trained to pick? |
|---|---|---|---|
| Free references | Majority vote of the 3 runs; random pick; any-of-3 ceiling | final answers | – |
| Synthesis (untuned 9B thinks, then writes its answer; K = 5) | full runs / results only / results + summary | as named | no |
| Untuned pickers (no-think forced label) | full runs / results only / compressed | as named | no |
| Trained baseline | Picker, trained: full runs (reader LoRA) | full runs | yes (reader LoRA) |
| Ours | Picker, trained: compressed (encoder only, reader frozen) | compressed runs | yes (encoder only) |
| Appendix | Picker, trained: results only (reader LoRA) | results only | yes (reader LoRA) |

The encoder is the existing `M_s1_r10_final` (fast path). Only the pickers are retrained. If the user says "retrain everything",
the encoder is retrained on the new train split as well.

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
- **Locked train**: the 1,500 stage-1 problems stay in train, because `M_s1_r10_final` saw them.
- **dmext / dmhard**: never in train; a secondary test.

**Mixed rate by band.** Mixed (k ∈ {1, 2}) is about 14 % of problems at 7–8 (train + dev triples: 44 of 313), about 26 % at 8.5 and
about 31 % at ≥ 9.

## The split (frozen)

**Pool.** 10,036 problems:
- every re-splittable triple at ≥ 7: 3,639;
- fresh draws, 6,397 in all: 2,000 each at 7, 7.5 and 8; every untouched problem at 8.5 (102); every untouched problem at ≥ 9 (295).

**Assignment.** Within each band: a seeded shuffle of the sorted ids (seed 20261124). The first 50 % go to **test**, the next 15 % to
**dev**, and the rest to **train**.
- The rule never looks at k or any eval, so dev and test are i.i.d. and band-stratified.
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
| test | 5,018 | 503 + ≈ 475 ≈ **980** | ≈ 980 + 300 + 300 |
| dev | 1,507 | 160 + ≈ 146 ≈ **305** | ≈ 305 + 100 + 100 |
| train (pool share) | 3,511 + 1,500 locked | 330 + ≈ 330, + 343 locked ≈ **1,000** | – |

Train Mixed ≈ 1,000 problems. That is about 2.9× the original picker data: the 3× results-only picker had 1,174 problems.

## Solver runs (fresh draws)

**Setup.** The same as dev_hard: `devhard_launch.sh` / `devhard_solve_node.sh`, untuned 9B, seeds 0..2, cap 40k, Podman sandbox.
Only EC2 has Podman.

**Shards.** 12 samples, `dev_hard/tqa_math_canon_{dev,train,test}_{0..3}`, 19,191 rows in all:
- dev: 2,910 rows;
- train: 6,690 rows;
- test: 9,591 rows.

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
- Synthesis K = 5: full / results / results + summary on ≈ 505 dev problems. Uses vLLM, on ORCD and EC2. About 6 GPU-h per
  1,000 problems per arm (from the seeds 3–4 cost), so ≈ 9 GPU-h, plus summaries ≈ 0.5.
- Untuned pickers on 3,030 dev items each (HF forward). Full ≈ 1.3, results ≈ 0.15, compressed ≈ 1.0 GPU-h.

**Trained pickers.** ≈ 6,000 items, about 750 updates; same recipe, one pass, no tuning:
- full runs (reader LoRA): 61 s / update on one RTX PRO 6000 ≈ 12.7 GPU-h;
- compressed (encoder only): 42 s / update ≈ 8.8 GPU-h;
- results only: ≈ 0.7 GPU-h.
- Each picker trains data-parallel on one node: the trainer's `distributed=True` under torchrun. Same global batch of 8, gradients
  summed once per update.
- Placement: 2× H200 on CSAIL (training only), or ORCD 2 GPUs on one node. Last resort: a 2× RTX PRO 6000 EC2 node, but only after
  the single-GPU nodes are downed, keeping ≤ 4 RTX GPUs in all.
- First, a 2-GPU vs 1-GPU smoke on the same 2–3 updates: loss and grad norm within float tolerance, no refused path, real speed per
  update.

**Trained-picker dev scoring.** ≈ 3 GPU-h (HF forward), sharded across EC2 and ORCD.

**Speed pass.** Same GPU and stack, a fixed sample of dev problems per row; ≈ 1 GPU-h.

**Dev phase total ≈ 55 GPU-h.** The test phase, after the user's review, is ≈ 35 GPU-h: synthesis on ≈ 1,580 problems × 3 arms,
plus picker scoring.

## Timeline (wall clock, from 12:45Z 2026-11-24)

| When (≈) | What |
|---|---|
| 12:45Z | 4 solver GPUs on EC2 start the dev shards (3 new nodes; mP3 joins after the 3× compressed picker's scoring) |
| 13:30Z | dev triples built; dev eval set frozen; untuned dev evals start on ORCD (synthesis) + EC2 / ORCD (untuned pickers) |
| 14:45Z | train triples built → train items (CPU, arms in parallel) → the trained pickers start (2 GPUs each, one node per run) |
| 16:45Z | test triples built (no test evals) |
| ≈ 19–21Z | trained pickers done, at 2× speedup (the measured speedup replaces this); dev scoring ≈ 1 h after |
| ≈ 22Z | dev report with the paper rows and speed; the user reviews dev before any test eval |
