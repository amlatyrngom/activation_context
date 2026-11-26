# Math reading stage: dev report (probe_rd_gen_after)

## Probe A: the run's final answer from the run alone

Greedy reply to "What is this run's final answer?", exact match (math_equal) with the run's actual final answer, in %. Runs of the 567 common dev problems that submitted an answer; the reader never sees the problem statement.

What this measures: whether the compressed run ALONE conveys its final answer (the submit line is dropped from the run text). It does not explain the picker's errors: the picker's own view shows each run's `Final answer: X` as plain text after its compressed rows (`build_packets.synth_views`), so the picker never needs the encoder to carry the answer.

| Encoder | all | k=0 | k=1 | k=2 | k=3 | Mixed runs, 7–8 | 8.5 | ≥ 9 | right runs | wrong runs |
|---|---|---|---|---|---|---|---|---|---|---|
| rd_gen u146 | 51.3 (n 1559) | 37.2 (n 277) | 46.9 (n 350) | 55.4 (n 632) | 61.0 (n 300) | 60.1 (n 456) | 43.2 (n 310) | 49.1 (n 216) | 57.3 (n 903) | 43.1 (n 656) |

## Probe B: do two runs reach the same final answer?

Two runs of one dev Mixed problem; yes / no by the larger label log-prob; same and different pairs balanced overall (label = math_equal of the two final answers). Accuracy in %. As probe A, this is about what the rows alone carry: the pairs are shown without their `Final answer` lines.

| Encoder | all | same pairs | different pairs | k=1 | k=2 | 7–8 | 8.5 | ≥ 9 |
|---|---|---|---|---|---|---|---|---|
| rd_gen u146 | 65.4 (n 636) | 73.6 (n 318) | 57.2 (n 318) | 52.0 (n 221) | 72.5 (n 415) | 65.5 (n 293) | 63.8 (n 196) | 67.3 (n 147) |

