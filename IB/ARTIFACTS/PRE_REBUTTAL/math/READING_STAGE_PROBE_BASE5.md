# Math reading stage: dev report (probe_base5)

## Probe A: the run's final answer from the run alone

Greedy reply to "What is this run's final answer?", exact match (math_equal) with the run's actual final answer, in %. Runs of the 567 common dev problems that submitted an answer; the reader never sees the problem statement.

What this measures: whether the compressed run ALONE conveys its final answer (the submit line is dropped from the run text). It does not explain the picker's errors: the picker's own view shows each run's `Final answer: X` as plain text after its compressed rows (`build_packets.synth_views`), so the picker never needs the encoder to carry the answer.

| Encoder | all | k=0 | k=1 | k=2 | k=3 | Mixed runs, 7–8 | 8.5 | ≥ 9 | right runs | wrong runs |
|---|---|---|---|---|---|---|---|---|---|---|
| R_math_lcrec_final@r0.2 | 2.4 (n 1559) | 1.1 (n 277) | 3.4 (n 350) | 1.7 (n 632) | 4.0 (n 300) | 2.6 (n 456) | 1.9 (n 310) | 2.3 (n 216) | 3.0 (n 903) | 1.7 (n 656) |

## Probe B: do two runs reach the same final answer?

Two runs of one dev Mixed problem; yes / no by the larger label log-prob; same and different pairs balanced overall (label = math_equal of the two final answers). Accuracy in %. As probe A, this is about what the rows alone carry: the pairs are shown without their `Final answer` lines.

| Encoder | all | same pairs | different pairs | k=1 | k=2 | 7–8 | 8.5 | ≥ 9 |
|---|---|---|---|---|---|---|---|---|
| R_math_lcrec_final@r0.2 | 49.4 (n 636) | 5.7 (n 318) | 93.1 (n 318) | 59.7 (n 221) | 43.9 (n 415) | 48.1 (n 293) | 52.6 (n 196) | 47.6 (n 147) |

