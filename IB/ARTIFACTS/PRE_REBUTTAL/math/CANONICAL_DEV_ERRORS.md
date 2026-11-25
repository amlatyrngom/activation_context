# Math canonical dev: where the compressed picker loses

Dev Mixed (k ∈ {1, 2}), 370 of the 567 common problems; per-problem accuracy = greedy pick averaged over the 6 orderings, as in CANONICAL_DEV.md. Ours = Picker, trained: compressed (encoder only, reader frozen), update 219. W / L / T = problems where ours is higher / lower / equal; Δ = ours − other, in points. Run lengths: Qwen3.5 tokens of each run's text (the encoder reads each run at r = 1/10, so its rows are ≈ length / 10 and the compression is the same at every length).

## Ours vs Picker, trained: full runs (reader LoRA), final

| Slice | n | W / L / T | Δ |
|---|---|---|---|
| Mixed | 370 | 43 / 63 / 264 | -4.8 |
| k = 1 | 137 | 20 / 35 / 82 | -8.6 |
| k = 2 | 233 | 23 / 28 / 182 | -2.5 |
| 7–8, k = 1 | 65 | 6 / 17 / 42 | -14.6 |
| 7–8, k = 2 | 119 | 9 / 11 / 99 | -2.2 |
| 8.5, k = 1 | 45 | 8 / 13 / 24 | -3.3 |
| 8.5, k = 2 | 67 | 6 / 10 / 51 | -3.0 |
| ≥ 9, k = 1 | 27 | 6 / 5 / 16 | -3.1 |
| ≥ 9, k = 2 | 47 | 8 / 7 / 32 | -2.5 |

By total length of the 3 runs (quartiles over Mixed; tokens = range of the quartile):

| Quartile | tokens | k=1 n | k=1 ours / other / Δ | k=2 n | k=2 ours / other / Δ |
|---|---|---|---|---|---|
| Q1 | 2,229–8,661 | 39 | 73.9 / 80.8 / -6.8 | 53 | 85.5 / 87.4 / -1.9 |
| Q2 | 8,678–21,783 | 35 | 62.9 / 84.3 / -21.4 | 58 | 80.7 / 80.5 / +0.3 |
| Q3 | 21,805–40,353 | 25 | 75.3 / 70.0 / +5.3 | 67 | 82.6 / 90.3 / -7.7 |
| Q4 | 40,478–68,830 | 38 | 89.0 / 96.9 / -7.9 | 55 | 98.2 / 97.9 / +0.3 |

By the length rank of the odd run out (k=1: the lone right run; k=2: the lone wrong run; rank 1 = the longest of the 3):

| k | odd run's rank | n | ours | other | Δ |
|---|---|---|---|---|---|
| 1 | 1 | 38 | 66.2 | 74.6 | -8.3 |
| 1 | 2 | 39 | 73.5 | 85.9 | -12.4 |
| 1 | 3 | 60 | 82.8 | 89.2 | -6.4 |
| 2 | 1 | 112 | 91.4 | 93.6 | -2.2 |
| 2 | 2 | 63 | 84.7 | 84.9 | -0.3 |
| 2 | 3 | 58 | 79.0 | 84.5 | -5.5 |

## Ours vs Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), update 73

| Slice | n | W / L / T | Δ |
|---|---|---|---|
| Mixed | 370 | 62 / 65 / 243 | -2.6 |
| k = 1 | 137 | 37 / 33 / 67 | -0.6 |
| k = 2 | 233 | 25 / 32 / 176 | -3.7 |
| 7–8, k = 1 | 65 | 14 / 17 / 34 | -5.1 |
| 7–8, k = 2 | 119 | 9 / 14 / 96 | -3.6 |
| 8.5, k = 1 | 45 | 13 / 10 / 22 | +3.7 |
| 8.5, k = 2 | 67 | 7 / 11 / 49 | -3.7 |
| ≥ 9, k = 1 | 27 | 10 / 6 / 11 | +3.1 |
| ≥ 9, k = 2 | 47 | 9 / 7 / 31 | -3.9 |

By total length of the 3 runs (quartiles over Mixed; tokens = range of the quartile):

| Quartile | tokens | k=1 n | k=1 ours / other / Δ | k=2 n | k=2 ours / other / Δ |
|---|---|---|---|---|---|
| Q1 | 2,229–8,661 | 39 | 73.9 / 75.2 / -1.3 | 53 | 85.5 / 86.5 / -0.9 |
| Q2 | 8,678–21,783 | 35 | 62.9 / 72.4 / -9.5 | 58 | 80.7 / 86.2 / -5.5 |
| Q3 | 21,805–40,353 | 25 | 75.3 / 66.7 / +8.7 | 67 | 82.6 / 90.5 / -8.0 |
| Q4 | 40,478–68,830 | 38 | 89.0 / 86.8 / +2.2 | 55 | 98.2 / 97.6 / +0.6 |

By the length rank of the odd run out (k=1: the lone right run; k=2: the lone wrong run; rank 1 = the longest of the 3):

| k | odd run's rank | n | ours | other | Δ |
|---|---|---|---|---|---|
| 1 | 1 | 38 | 66.2 | 65.4 | +0.9 |
| 1 | 2 | 39 | 73.5 | 74.4 | -0.9 |
| 1 | 3 | 60 | 82.8 | 84.2 | -1.4 |
| 2 | 1 | 112 | 91.4 | 95.1 | -3.7 |
| 2 | 2 | 63 | 84.7 | 87.0 | -2.4 |
| 2 | 3 | 58 | 79.0 | 84.2 | -5.2 |

## Ours vs Picker, trained: results only (reader LoRA), update 73

| Slice | n | W / L / T | Δ |
|---|---|---|---|
| Mixed | 370 | 52 / 50 / 268 | +0.2 |
| k = 1 | 137 | 30 / 22 / 85 | +5.2 |
| k = 2 | 233 | 22 / 28 / 183 | -2.7 |
| 7–8, k = 1 | 65 | 13 / 9 / 43 | +3.6 |
| 7–8, k = 2 | 119 | 10 / 12 / 97 | -2.4 |
| 8.5, k = 1 | 45 | 11 / 8 / 26 | +8.1 |
| 8.5, k = 2 | 67 | 8 / 8 / 51 | +0.2 |
| ≥ 9, k = 1 | 27 | 6 / 5 / 16 | +4.3 |
| ≥ 9, k = 2 | 47 | 4 / 8 / 35 | -7.8 |

By total length of the 3 runs (quartiles over Mixed; tokens = range of the quartile):

| Quartile | tokens | k=1 n | k=1 ours / other / Δ | k=2 n | k=2 ours / other / Δ |
|---|---|---|---|---|---|
| Q1 | 2,229–8,661 | 39 | 73.9 / 72.6 / +1.3 | 53 | 85.5 / 80.5 / +5.0 |
| Q2 | 8,678–21,783 | 35 | 62.9 / 68.1 / -5.2 | 58 | 80.7 / 85.9 / -5.2 |
| Q3 | 21,805–40,353 | 25 | 75.3 / 59.3 / +16.0 | 67 | 82.6 / 92.0 / -9.5 |
| Q4 | 40,478–68,830 | 38 | 89.0 / 77.2 / +11.8 | 55 | 98.2 / 97.6 / +0.6 |

By the length rank of the odd run out (k=1: the lone right run; k=2: the lone wrong run; rank 1 = the longest of the 3):

| k | odd run's rank | n | ours | other | Δ |
|---|---|---|---|---|---|
| 1 | 1 | 38 | 66.2 | 63.6 | +2.6 |
| 1 | 2 | 39 | 73.5 | 66.7 | +6.8 |
| 1 | 3 | 60 | 82.8 | 76.9 | +5.8 |
| 2 | 1 | 112 | 91.4 | 92.7 | -1.3 |
| 2 | 2 | 63 | 84.7 | 90.2 | -5.6 |
| 2 | 3 | 58 | 79.0 | 81.3 | -2.3 |

## Per arm: consistency, calibration, k=2 failures

| Arm | all 6 picks name the same run (k=1 / k=2) | all 6 orderings the same outcome (k=1 / k=2) | all 6 wrong (k=1 / k=2) | mean p(correct) (k=1 / k=2) | ECE | AUROC (pick prob., right vs wrong) | picks by position 1 / 2 / 3 (%) |
|---|---|---|---|---|---|---|---|
| Picker, trained: compressed (encoder only, reader frozen), update 219 | 78.8 / 48.1 | 86.9 / 88.0 | 19.0 / 7.7 | 0.744 / 0.862 | 0.140 | 0.562 | 28.0 / 28.9 / 43.2 |
| Picker, trained: full runs (reader LoRA), final | 78.1 / 23.2 | 81.8 / 88.8 | 8.0 / 6.0 | 0.835 / 0.891 | 0.119 | 0.516 | 26.3 / 32.7 / 41.0 |
| Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), update 73 | 54.0 / 10.7 | 60.6 / 88.0 | 7.3 / 5.2 | 0.664 / 0.880 | 0.159 | 0.652 | 46.3 / 34.5 / 19.3 |
| Picker, trained: results only (reader LoRA), update 73 | 63.5 / 7.3 | 79.6 / 90.6 | 20.4 / 6.9 | 0.639 / 0.877 | 0.126 | 0.662 | 12.2 / 40.3 / 47.6 |

Reliability (Mixed items; bin of the pick's probability: items / mean probability / accuracy):

| Arm | 0.3–0.4 | 0.4–0.5 | 0.5–0.6 | 0.6–0.7 | 0.7–0.8 | 0.8–0.9 | 0.9–1.0 |
|---|---|---|---|---|---|---|---|
| Picker, trained: compressed (encoder only, reader frozen), update 219 | 1 / 0.40 / 0.00 | 15 / 0.47 / 0.53 | 140 / 0.55 / 0.83 | 133 / 0.65 / 0.73 | 160 / 0.75 / 0.88 | 225 / 0.85 / 0.79 | 1546 / 0.98 / 0.84 |
| Picker, trained: full runs (reader LoRA), final | – | 16 / 0.46 / 0.62 | 119 / 0.55 / 0.90 | 150 / 0.65 / 0.85 | 147 / 0.75 / 0.91 | 256 / 0.85 / 0.86 | 1532 / 0.98 / 0.87 |
| Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), update 73 | 40 / 0.38 / 0.47 | 206 / 0.46 / 0.68 | 472 / 0.55 / 0.83 | 412 / 0.65 / 0.88 | 444 / 0.75 / 0.86 | 338 / 0.85 / 0.90 | 308 / 0.96 / 0.93 |
| Picker, trained: results only (reader LoRA), update 73 | 31 / 0.38 / 0.65 | 221 / 0.46 / 0.62 | 393 / 0.55 / 0.76 | 481 / 0.65 / 0.84 | 484 / 0.75 / 0.87 | 320 / 0.84 / 0.85 | 290 / 0.97 / 0.95 |

k = 2 failures (a wrong pick on k = 2 is always the lone wrong run). Answer closeness = difflib ratio between the wrong run's final-answer string and a right run's (whitespace removed; 1 = identical strings, which math_equal would have merged):

| Arm | k=2 problems with any wrong pick | their mean closeness | the others' mean closeness | failed with closeness ≥ 0.8 |
|---|---|---|---|---|
| Picker, trained: compressed (encoder only, reader frozen), update 219 | 46 of 233 | 0.16 | 0.11 | 5 |
| Picker, trained: full runs (reader LoRA), final | 40 of 233 | 0.11 | 0.12 | 3 |
| Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), update 73 | 40 of 233 | 0.07 | 0.12 | 0 |
| Picker, trained: results only (reader LoRA), update 73 | 38 of 233 | 0.14 | 0.11 | 2 |

k = 2 problems where only ours has a wrong pick: 12; their mean closeness 0.32. Examples (task, wrong answer | right answer, ours' accuracy): d8-31318: `\frac{1}{2}` | `-\frac{1}{2}`, 67; d7-45512: `\frac{2}{3}` | `\frac{1}{3}`, 33; d8-336: `L(a,q)` | `L(b,q)`, 33; d7.5-21460: `2^{2^n-n-1}` | `2^{2^{n-1}-n}`, 17; d9-56990: `2451` | `50`, 33; d7-12648: `7` | `6`, 50; d7-28295: `0` | `-2\pi`, 0; d7.5-14351: `0` | `-\pi`, 50.

k = 2 by whether the two right runs' final answers are the same text (whitespace removed), i.e. whether the 2-vs-1 majority is visible in the answer lines alone. Accuracy = mean over the 6 orderings, %; failures = problems with any wrong pick (always the lone wrong run):

| Arm | answers agree as text (n 218): accuracy | failures | answers differ as text (n 15): accuracy | failures |
|---|---|---|---|---|
| Picker, trained: compressed (encoder only, reader frozen), update 219 | 86.2 | 43 | 90.0 | 3 |
| Picker, trained: full runs (reader LoRA), final | 88.5 | 38 | 96.7 | 2 |
| Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), update 73 | 89.8 | 39 | 95.6 | 1 |
| Picker, trained: results only (reader LoRA), update 73 | 88.9 | 34 | 93.3 | 4 |
