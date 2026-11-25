# Math reading stage: dev report (probe_interim)

## Probe A: the run's final answer from the run alone

Greedy reply to "What is this run's final answer?", exact match (math_equal) with the run's actual final answer, in %. Runs of the 567 common dev problems that submitted an answer; the reader never sees the problem statement.

What this measures: whether the compressed run ALONE conveys its final answer (the submit line is dropped from the run text). It does not explain the picker's errors: the picker's own view shows each run's `Final answer: X` as plain text after its compressed rows (`build_packets.synth_views`), so the picker never needs the encoder to carry the answer.

| Encoder | all | k=0 | k=1 | k=2 | k=3 | Mixed runs, 7–8 | 8.5 | ≥ 9 | right runs | wrong runs |
|---|---|---|---|---|---|---|---|---|---|---|
| Picker, trained: compressed, update 219 (ours) | 1.2 (n 1559) | 0.7 (n 277) | 2.0 (n 350) | 0.9 (n 632) | 1.3 (n 300) | 1.5 (n 456) | 1.0 (n 310) | 1.4 (n 216) | 1.2 (n 903) | 1.2 (n 656) |
| Picker, trained: compressed (extra stage-1 step), update 73 | 54.4 (n 1559) | 40.4 (n 277) | 53.4 (n 350) | 57.8 (n 632) | 61.3 (n 300) | 59.6 (n 456) | 49.4 (n 310) | 58.8 (n 216) | 60.4 (n 903) | 46.2 (n 656) |
| Synthesis: stage 1 (M_s1_r10_final) | 81.8 (n 1559) | 75.8 (n 277) | 79.1 (n 350) | 83.2 (n 632) | 87.7 (n 300) | 80.7 (n 456) | 80.6 (n 310) | 85.6 (n 216) | 83.6 (n 903) | 79.4 (n 656) |
| Full text (first 288 runs) | 84.7 (n 288) | 80.4 (n 56) | 80.4 (n 56) | 88.5 (n 122) | 85.2 (n 54) | 86.0 (n 178) | – | – | 86.4 (n 169) | 82.4 (n 119) |

## Probe B: do two runs reach the same final answer?

Two runs of one dev Mixed problem; yes / no by the larger label log-prob; same and different pairs balanced overall (label = math_equal of the two final answers). Accuracy in %. As probe A, this is about what the rows alone carry: the pairs are shown without their `Final answer` lines.

| Encoder | all | same pairs | different pairs | k=1 | k=2 | 7–8 | 8.5 | ≥ 9 |
|---|---|---|---|---|---|---|---|---|
| Picker, trained: compressed, update 219 (ours) | 53.5 (n 636) | 22.3 (n 318) | 84.6 (n 318) | 53.4 (n 221) | 53.5 (n 415) | 58.0 (n 293) | 51.0 (n 196) | 47.6 (n 147) |
| Picker, trained: compressed (extra stage-1 step), update 73 | 61.3 (n 636) | 29.6 (n 318) | 93.1 (n 318) | 63.3 (n 221) | 60.2 (n 415) | 65.9 (n 293) | 59.2 (n 196) | 55.1 (n 147) |
| Synthesis: stage 1 (M_s1_r10_final) | 72.0 (n 636) | 91.2 (n 318) | 52.8 (n 318) | 64.3 (n 221) | 76.1 (n 415) | 68.9 (n 293) | 73.5 (n 196) | 76.2 (n 147) |
| Reconstruction (R_math_lcrec_final) | 50.8 (n 636) | 30.8 (n 318) | 70.8 (n 318) | 56.6 (n 221) | 47.7 (n 415) | 49.5 (n 293) | 54.6 (n 196) | 48.3 (n 147) |
| Full text | 77.4 (n 636) | 91.8 (n 318) | 62.9 (n 318) | 71.0 (n 221) | 80.7 (n 415) | 74.4 (n 293) | 80.6 (n 196) | 78.9 (n 147) |

