# Math reading stage: dev report (probe_rd_fixed_after)

## Probe A: the run's final answer from the run alone

Greedy reply to "What is this run's final answer?", exact match (math_equal) with the run's actual final answer, in %. Runs of the 567 common dev problems that submitted an answer; the reader never sees the problem statement.

What this measures: whether the compressed run ALONE conveys its final answer (the submit line is dropped from the run text). It does not explain the picker's errors: the picker's own view shows each run's `Final answer: X` as plain text after its compressed rows (`build_packets.synth_views`), so the picker never needs the encoder to carry the answer.

| Encoder | all | k=0 | k=1 | k=2 | k=3 | Mixed runs, 7–8 | 8.5 | ≥ 9 | right runs | wrong runs |
|---|---|---|---|---|---|---|---|---|---|---|
| rd_fixed final | 59.8 (n 1559) | 47.3 (n 277) | 56.3 (n 350) | 62.0 (n 632) | 70.7 (n 300) | 64.7 (n 456) | 51.6 (n 310) | 62.0 (n 216) | 66.3 (n 903) | 50.8 (n 656) |

## Probe B: do two runs reach the same final answer?

Two runs of one dev Mixed problem; yes / no by the larger label log-prob; same and different pairs balanced overall (label = math_equal of the two final answers). Accuracy in %. As probe A, this is about what the rows alone carry: the pairs are shown without their `Final answer` lines.

| Encoder | all | same pairs | different pairs | k=1 | k=2 | 7–8 | 8.5 | ≥ 9 |
|---|---|---|---|---|---|---|---|---|
| rd_fixed final | 69.3 (n 636) | 61.9 (n 318) | 76.7 (n 318) | 62.4 (n 221) | 73.0 (n 415) | 68.3 (n 293) | 68.9 (n 196) | 72.1 (n 147) |

