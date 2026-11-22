# Math hill-climb at r = 0.1, K = 5 (seeds 0-4)

Scorer: `final_compare_report.py` (lenient reading, length finish = wrong; mean / pass / maj over 5 seeds). dev = 200 problems; 400 = dev_hard at difficulty ≥ 9 (100 v1 + 300 v2). Paired CIs: problem bootstrap 10,000, sign-test p. Test sets untouched.

## Accuracy (mean / pass / maj@5, %)

| arm | dev | 400 at ≥ 9 | 400 gen median |
|---|---|---|---|
| results-only | 82.20 / 84.50 / 82.00 | 75.85 / 81.75 / 76.88 | 20,697 |
| results + summary | 83.20 / 86.00 / 83.00 | 75.20 / 80.25 / 76.00 | 6,683 |
| 9B full runs | 82.60 / 85.50 / 83.25 | 76.05 / 82.25 / 76.50 | 3,921 |
| AC r10 stage 1 | 83.20 / 87.00 / 83.00 | 74.85 / 82.75 / 75.00 | 3,724 |
| AC r10 recipe (s2hr) | 82.30 / 85.50 / 82.00 | 75.90 / 82.75 / 76.12 | 2,433 |
| J stage 1 (joint) | 82.50 / 85.50 / 83.50 | 75.05 / 83.00 / 75.62 | 3,722 |
| D stage 2 (disagreement) | 82.30 / 86.00 / 84.00 | 74.85 / 81.50 / 75.38 | 2,644 |
| J + D stage 2 | 82.60 / 85.50 / 83.25 | 74.55 / 82.00 / 76.25 | 2,907 |
| J stage 2 recipe | 82.30 / 85.50 / 83.00 | 75.10 / 82.50 / 75.75 | 2,662 |
| D + P stage 2 (on-policy added) | 82.20 / 86.00 / 82.60 | 73.70 / 81.25 / 74.50 | 2,754 |
| L4 4B stage 1 (joint) | 82.80 / 86.00 / 82.50 | 75.30 / 82.00 / 76.62 | 4,002 |
| L9 9B stage 1 (joint, capped) | 82.50 / 86.00 / 82.75 | 75.30 / 82.25 / 76.50 | 3,886 |
| R stage 2 (results-only re-solves added) | 82.60 / 85.00 / 82.50 | 75.40 / 83.50 / 75.50 | 2,613 |
| L4 4B stage 2 (J recipe) | 82.50 / 86.50 / 83.25 | 75.15 / 82.00 / 75.75 | 2,477 |

## 400 at ≥ 9, mean@5 by k (solver runs right of 3)

| arm | k=0 (n 64) | k=1 (n 45) | k=2 (n 74) | k=3 (n 217) |
|---|---|---|---|---|
| results-only | 5.9 | 46.2 | 88.1 | 98.4 |
| results + summary | 6.2 | 44.9 | 81.6 | 99.6 |
| 9B full runs | 5.3 | 47.6 | 84.6 | 99.9 |
| AC r10 stage 1 | 3.8 | 40.9 | 84.1 | 99.7 |
| AC r10 recipe (s2hr) | 2.8 | 40.4 | 90.3 | 99.9 |
| J stage 1 (joint) | 4.4 | 44.4 | 82.4 | 99.7 |
| D stage 2 (disagreement) | 3.4 | 42.7 | 82.7 | 99.9 |
| J + D stage 2 | 2.8 | 39.6 | 83.5 | 99.9 |
| J stage 2 recipe | 3.1 | 40.0 | 86.2 | 99.8 |
| D + P stage 2 (on-policy added) | 2.5 | 35.6 | 81.6 | 99.9 |
| L4 4B stage 1 (joint) | 3.1 | 44.4 | 85.1 | 99.6 |
| L9 9B stage 1 (joint, capped) | 2.5 | 45.8 | 84.3 | 99.8 |
| R stage 2 (results-only re-solves added) | 3.8 | 42.2 | 85.7 | 99.9 |
| L4 4B stage 2 (J recipe) | 2.2 | 39.1 | 87.3 | 100.0 |

## Paired mean@5 − AC r10 recipe (s2hr) (95 % CI; sign-test p)

| arm | dev | 400 at ≥ 9 |
|---|---|---|
| results-only | -0.10 (-1.80, +1.50; p 1.000) | -0.05 (-1.85, +1.80; p 1.000) |
| results + summary | +0.90 (-0.70, +2.50; p 0.200) | -0.70 (-2.65, +1.20; p 0.341) |
| 9B full runs | +0.30 (-1.00, +1.70; p 0.743) | +0.15 (-1.25, +1.55; p 0.870) |
| AC r10 stage 1 | +0.90 (-0.30, +2.10; p 0.188) | -1.05 (-2.25, +0.10; p 0.087) |
| J stage 1 (joint) | +0.20 (-1.10, +1.50; p 0.864) | -0.85 (-2.15, +0.45; p 0.193) |
| D stage 2 (disagreement) | -0.00 (-1.30, +1.30; p 1.000) | -1.05 (-2.25, +0.10; p 0.083) |
| J + D stage 2 | +0.30 (-0.50, +1.00; p 0.711) | -1.35 (-2.50, -0.20; p 0.028) |
| J stage 2 recipe | -0.00 (-1.10, +1.00; p 1.000) | -0.80 (-1.75, +0.15; p 0.202) |
| D + P stage 2 (on-policy added) | -0.10 (-1.20, +1.00; p 1.000) | -2.20 (-3.35, -1.05; p 0.000) |
| L4 4B stage 1 (joint) | +0.50 (-0.40, +1.50; p 0.442) | -0.60 (-1.85, +0.70; p 0.359) |
| L9 9B stage 1 (joint, capped) | +0.20 (-0.80, +1.20; p 0.860) | -0.60 (-1.85, +0.70; p 0.369) |
| R stage 2 (results-only re-solves added) | +0.30 (-0.70, +1.20; p 0.701) | -0.50 (-1.60, +0.60; p 0.447) |
| L4 4B stage 2 (J recipe) | +0.20 (-1.00, +1.50; p 0.871) | -0.75 (-1.90, +0.40; p 0.232) |

## Paired mean@5 − results-only (95 % CI; sign-test p)

| arm | dev | 400 at ≥ 9 |
|---|---|---|
| results + summary | +1.00 (-0.50, +2.50; p 0.121) | -0.65 (-2.45, +1.15; p 0.364) |
| 9B full runs | +0.40 (-1.70, +2.40; p 0.644) | +0.20 (-1.55, +1.95; p 0.823) |
| AC r10 stage 1 | +1.00 (-0.80, +2.90; p 0.184) | -1.00 (-2.90, +0.90; p 0.181) |
| AC r10 recipe (s2hr) | +0.10 (-1.50, +1.80; p 1.000) | +0.05 (-1.80, +1.85; p 1.000) |
| J stage 1 (joint) | +0.30 (-1.60, +2.40; p 0.749) | -0.80 (-2.65, +1.10; p 0.274) |
| D stage 2 (disagreement) | +0.10 (-2.10, +2.30; p 1.000) | -1.00 (-3.10, +1.05; p 0.183) |
| J + D stage 2 | +0.40 (-1.50, +2.50; p 0.636) | -1.30 (-3.15, +0.50; p 0.064) |
| J stage 2 recipe | +0.10 (-2.00, +2.20; p 1.000) | -0.75 (-2.60, +1.10; p 0.298) |
| D + P stage 2 (on-policy added) | +0.00 (-2.00, +2.00; p 1.000) | -2.15 (-4.15, -0.20; p 0.002) |
| L4 4B stage 1 (joint) | +0.60 (-1.20, +2.50; p 0.430) | -0.55 (-2.25, +1.20; p 0.452) |
| L9 9B stage 1 (joint, capped) | +0.30 (-1.40, +2.00; p 0.755) | -0.55 (-2.35, +1.25; p 0.457) |
| R stage 2 (results-only re-solves added) | +0.40 (-1.70, +2.50; p 0.636) | -0.45 (-2.20, +1.25; p 0.556) |
| L4 4B stage 2 (J recipe) | +0.30 (-1.50, +2.20; p 0.755) | -0.70 (-2.60, +1.20; p 0.338) |

## Encoder-scale pairs (same scorer; mean / pass / maj@5)

| pair | split | mean@5 | pass@5 | maj@5 |
|---|---|---|---|---|
| L4 4B stage 1 (joint) − J stage 1 (joint) | dev | +0.30 (-0.70, +1.40; p 0.711) | +0.50 (-1.00, +2.50; p 1.000) | -1.00 (-3.00, +1.00; p 0.625) |
| L9 9B stage 1 (joint, capped) − J stage 1 (joint) | dev | +0.00 (-1.50, +1.40; p 1.000) | +0.50 (-1.00, +2.00; p 1.000) | -0.75 (-3.50, +1.75; p 0.727) |
| L9 9B stage 1 (joint, capped) − L4 4B stage 1 (joint) | dev | -0.30 (-1.70, +1.00; p 0.736) | +0.00 (-1.50, +1.50; p 1.000) | +0.25 (-2.00, +2.50; p 1.000) |
| L4 4B stage 2 (J recipe) − J stage 2 recipe | dev | +0.20 (-1.10, +1.60; p 0.871) | +1.00 (-1.00, +3.00; p 0.625) | +0.25 (-1.75, +2.50; p 1.000) |
| L4 4B stage 2 (J recipe) − L4 4B stage 1 (joint) | dev | -0.30 (-1.30, +0.70; p 0.728) | +0.50 (-1.00, +2.50; p 1.000) | +0.75 (-0.50, +2.50; p 1.000) |
| L4 4B stage 1 (joint) − J stage 1 (joint) | 400 | +0.25 (-0.95, +1.50; p 0.753) | -1.00 (-2.75, +0.75; p 0.388) | +1.00 (-1.25, +3.25; p 0.678) |
| L9 9B stage 1 (joint, capped) − J stage 1 (joint) | 400 | +0.25 (-0.95, +1.40; p 0.743) | -0.75 (-2.75, +1.00; p 0.607) | +0.88 (-1.12, +3.00; p 0.648) |
| L9 9B stage 1 (joint, capped) − L4 4B stage 1 (joint) | 400 | +0.00 (-1.05, +1.10; p 1.000) | +0.25 (-1.25, +1.75; p 1.000) | -0.12 (-2.00, +1.75; p 1.000) |
| L4 4B stage 2 (J recipe) − J stage 2 recipe | 400 | +0.05 (-1.10, +1.20; p 1.000) | -0.50 (-2.00, +0.75; p 0.727) | +0.00 (-1.75, +1.75; p 1.000) |
| L4 4B stage 2 (J recipe) − L4 4B stage 1 (joint) | 400 | -0.15 (-1.45, +1.15; p 0.870) | +0.00 (-1.75, +1.75; p 1.000) | -0.88 (-3.12, +1.25; p 0.664) |

## GPU-h

ORCD = sacct -D ElapsedRaw over every segment (preempted / failed / cancelled included); EC2 = job wall from the run meta; ~ = approximate in the log. Evals are dev + 400 (two shards), seeds 0-4. Upstream costs are listed once, at the arm that first paid them.

| arm | own training / data | own evals | builds on |
|---|---|---|---|
| results-only | none (untuned 9B) | ORCD 2.08 + 2.77 + 5.88 (seeds 0-2) + seeds 3-4 shared with 9B full: 2.03 + 2.89 + 4.88 | - |
| results + summary | summary writing 0.56 (msum_*); summary model trained elsewhere, not counted | ORCD 0.63 + 0.73 + 0.94 + 0.44 + 0.65 + 0.70 = 4.09 | - |
| 9B full runs | none (untuned 9B) | ORCD 0.69 + 0.56 + 0.92 (seeds 0-2) + the shared seeds 3-4 jobs above | - |
| AC r10 stage 1 | ORCD 10.23 | ORCD 1.21 + 0.82 + 1.55 + 0.67 + 0.81 + 1.10 = 6.16 | lcrec 4.03; teacher samples 10.65 |
| AC r10 recipe (s2hr) | ORCD 4.91 | ORCD 0.83 + 0.65 + 1.11 + 0.75 + 0.60 + 0.84 = 4.78 | s1 |
| J stage 1 (joint) | EC2 7.57 | ORCD 1.28 + 1.29 + 2.27 = 4.84 | lcrec; teacher samples |
| D stage 2 (disagreement) | EC2 8.57; D generation CSAIL H200 4 x ~1.3 (+ ORCD 0.44 cancelled) | EC2 ~1.1 + ORCD 1.13 + 1.61 | s1 |
| J + D stage 2 | EC2 6.54 | ORCD 1.08 + 1.01 + 1.62 = 3.71 | J s1; D generation |
| J stage 2 recipe | EC2 3.44 | ORCD 1.04 + 1.09 + 1.53 = 3.66 | J s1 |
| D + P stage 2 (on-policy added) | ORCD 9.91; P sampling ORCD 4.11 + 4.14 | ORCD 1.10 + 0.99 + 1.76 = 3.85 | s1; s2hr (P sampler); D generation |
| L4 4B stage 1 (joint) | EC2 R_L4_fw 4.85 + lcrec 5.00 + s1 ~11.7 | ORCD 1.50 + 1.33 + 2.38 = 5.21 | teacher samples |
| L9 9B stage 1 (joint, capped) | EC2 R_L9_fw 4.57 (last segment) + lcrec 6.18 + s1 10.14; smokes H200 0.27 + ORCD 0.10 | ORCD 2.47 + 1.48 + 2.49 = 6.44 (v9 runs 1.29 + 1.32 + 2.23; the rest v8 attempts that failed) | teacher samples |
| R stage 2 (results-only re-solves added) | EC2 generation 13.76 + training 5.82 | ORCD 1.21 + 1.28 + 1.92 = 4.41 | s1 |
| L4 4B stage 2 (J recipe) | EC2 5.72 | ORCD 1.21 + 0.98 + 1.56 = 3.75 | L4 s1 |

Stopped without evals (coordinator, 2026-11-22 01:19Z): L4 J + D stage 2 4.36 (EC2, 240 / 614 updates), L9 J + D stage 2 3.37 (EC2, capped, 195 / 557) and 2.85 (CSAIL H200, uncapped, 184 / 614).
