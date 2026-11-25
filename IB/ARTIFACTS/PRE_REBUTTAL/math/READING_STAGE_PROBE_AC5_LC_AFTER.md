# Math reading stage: dev report (probe_ac5_lc_after)

## Probe A: the run's final answer from the run alone

Greedy reply to "What is this run's final answer?", exact match (math_equal) with the run's actual final answer, in %. Runs of the 567 common dev problems that submitted an answer; the reader never sees the problem statement.

What this measures: whether the compressed run ALONE conveys its final answer (the submit line is dropped from the run text). It does not explain the picker's errors: the picker's own view shows each run's `Final answer: X` as plain text after its compressed rows (`build_packets.synth_views`), so the picker never needs the encoder to carry the answer.

| Encoder | all | k=0 | k=1 | k=2 | k=3 | Mixed runs, 7–8 | 8.5 | ≥ 9 | right runs | wrong runs |
|---|---|---|---|---|---|---|---|---|---|---|
| ac5_lc u146 | 6.6 (n 1559) | 2.5 (n 277) | 8.0 (n 350) | 7.4 (n 632) | 7.0 (n 300) | 10.1 (n 456) | 4.5 (n 310) | 6.9 (n 216) | 7.6 (n 903) | 5.2 (n 656) |

## Probe B: do two runs reach the same final answer?

Two runs of one dev Mixed problem; yes / no by the larger label log-prob; same and different pairs balanced overall (label = math_equal of the two final answers). Accuracy in %. As probe A, this is about what the rows alone carry: the pairs are shown without their `Final answer` lines.

| Encoder | all | same pairs | different pairs | k=1 | k=2 | 7–8 | 8.5 | ≥ 9 |
|---|---|---|---|---|---|---|---|---|
| ac5_lc u146 | 49.4 (n 636) | 2.2 (n 318) | 96.5 (n 318) | 60.2 (n 221) | 43.6 (n 415) | 47.4 (n 293) | 51.5 (n 196) | 50.3 (n 147) |

