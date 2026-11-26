# Math reading stage: dev report (probe_ac_mix8_after)

## Probe A: the run's final answer from the run alone

Greedy reply to "What is this run's final answer?", exact match (math_equal) with the run's actual final answer, in %. Runs of the 567 common dev problems that submitted an answer; the reader never sees the problem statement.

What this measures: whether the compressed run ALONE conveys its final answer (the submit line is dropped from the run text). It does not explain the picker's errors: the picker's own view shows each run's `Final answer: X` as plain text after its compressed rows (`build_packets.synth_views`), so the picker never needs the encoder to carry the answer.

| Encoder | all | k=0 | k=1 | k=2 | k=3 | Mixed runs, 7–8 | 8.5 | ≥ 9 | right runs | wrong runs |
|---|---|---|---|---|---|---|---|---|---|---|
| ac_mix8 u219 | 0.3 (n 1559) | 0.4 (n 277) | 0.9 (n 350) | 0.2 (n 632) | 0.0 (n 300) | 0.7 (n 456) | 0.3 (n 310) | 0.0 (n 216) | 0.2 (n 903) | 0.5 (n 656) |

## Probe B: do two runs reach the same final answer?

Two runs of one dev Mixed problem; yes / no by the larger label log-prob; same and different pairs balanced overall (label = math_equal of the two final answers). Accuracy in %. As probe A, this is about what the rows alone carry: the pairs are shown without their `Final answer` lines.

| Encoder | all | same pairs | different pairs | k=1 | k=2 | 7–8 | 8.5 | ≥ 9 |
|---|---|---|---|---|---|---|---|---|
| ac_mix8 u219 | 51.3 (n 636) | 83.6 (n 318) | 18.9 (n 318) | 34.8 (n 221) | 60.0 (n 415) | 53.9 (n 293) | 50.0 (n 196) | 47.6 (n 147) |

