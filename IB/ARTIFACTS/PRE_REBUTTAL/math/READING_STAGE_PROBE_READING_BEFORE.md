# Math reading stage: dev report (probe_reading_before)

## Probe A: the run's final answer from the run alone

Greedy reply to "What is this run's final answer?", exact match (math_equal) with the run's actual final answer, in %. Runs of the 567 common dev problems that submitted an answer; the reader never sees the problem statement.

What this measures: whether the compressed run ALONE conveys its final answer (the submit line is dropped from the run text). It does not explain the picker's errors: the picker's own view shows each run's `Final answer: X` as plain text after its compressed rows (`build_packets.synth_views`), so the picker never needs the encoder to carry the answer.

| Encoder | all | k=0 | k=1 | k=2 | k=3 | Mixed runs, 7–8 | 8.5 | ≥ 9 | right runs | wrong runs |
|---|---|---|---|---|---|---|---|---|---|---|
| P3 reading stage, fixed (M_rd_fixed_final) | 87.0 (n 1559) | 87.4 (n 277) | 84.0 (n 350) | 87.3 (n 632) | 89.7 (n 300) | 85.3 (n 456) | 86.1 (n 310) | 88.0 (n 216) | 87.2 (n 903) | 86.9 (n 656) |
| P4 reading stage, generated (M_rd_gen_final) | 87.1 (n 1559) | 85.2 (n 277) | 84.6 (n 350) | 87.7 (n 632) | 90.7 (n 300) | 84.4 (n 456) | 88.4 (n 310) | 88.4 (n 216) | 87.3 (n 903) | 86.9 (n 656) |

## Probe B: do two runs reach the same final answer?

Two runs of one dev Mixed problem; yes / no by the larger label log-prob; same and different pairs balanced overall (label = math_equal of the two final answers). Accuracy in %. As probe A, this is about what the rows alone carry: the pairs are shown without their `Final answer` lines.

| Encoder | all | same pairs | different pairs | k=1 | k=2 | 7–8 | 8.5 | ≥ 9 |
|---|---|---|---|---|---|---|---|---|
| P3 reading stage, fixed (M_rd_fixed_final) | 70.9 (n 636) | 96.2 (n 318) | 45.6 (n 318) | 60.6 (n 221) | 76.4 (n 415) | 70.3 (n 293) | 72.4 (n 196) | 70.1 (n 147) |
| P4 reading stage, generated (M_rd_gen_final) | 73.0 (n 636) | 95.9 (n 318) | 50.0 (n 318) | 64.3 (n 221) | 77.6 (n 415) | 70.0 (n 293) | 75.5 (n 196) | 75.5 (n 147) |

