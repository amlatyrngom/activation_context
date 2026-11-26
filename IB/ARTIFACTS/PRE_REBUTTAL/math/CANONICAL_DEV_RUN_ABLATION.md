# Math canonical dev: does the picker use the runs? (run-substitution ablations)

Dev only. The final-answer lines (`Final answer: X`) and the labels stay each agent's real ones; only the runs change. **Runs from another problem**: every run is replaced by the run at the same position of a different dev problem (a fixed seed-0 derangement over the Mixed problems). **Runs swapped between agents**: agent i shows the run of agent i+1 (mod 3) of the same problem. A picker that reads only the answer lines is unchanged by both.

Accuracy %, per problem the mean over its 6 orderings; the 362 Mixed dev problems every row has (of 378; the 72k guard drops a few once the runs change). Lone right run (k=1) is split as in `CANONICAL_DEV_MAJORITY.md` by whether the two wrong runs give the same final answer.

| Picker | Reader frozen? | Runs shown | k=1, wrong pair agrees (n 94) | k=1, all three differ (n 40) | k=2 (n 228) | Mixed (n 362) |
|---|---|---|---|---|---|---|
| Picker, trained: compressed (encoder only, reader frozen), update 219 (ours) | yes | the real runs | 80.0 | 65.8 | 86.2 | 82.3 |
| Picker, trained: full runs (reader LoRA), final | no | the real runs | 85.6 | 82.5 | 89.2 | 87.5 |
| Picker, trained: compressed (encoder only, reader frozen), update 219 (ours) | yes | runs from another problem | 68.1 | 44.6 | 83.5 | 75.2 |
| Picker, trained: compressed (encoder only, reader frozen), update 219 (ours) | yes | runs swapped between agents | 62.9 | 57.9 | 81.3 | 73.9 |
| Picker, trained: full runs (reader LoRA), final | no | runs from another problem | 53.7 | 50.8 | 79.5 | 69.6 |
| Picker, trained: full runs (reader LoRA), final | no | runs swapped between agents | 52.3 | 52.1 | 93.8 | 78.4 |

Change from the same picker with the real runs (points; problem bootstrap 95 % CI):

| Picker | Runs shown | k=1, wrong pair agrees | k=1, all three differ | k=2 | Mixed |
|---|---|---|---|---|---|
| Picker, trained: compressed (encoder only, reader frozen), update 219 (ours) | runs from another problem | -11.9 (-21.5, -2.8) | -21.2 (-37.9, -4.2) | -2.7 (-7.3, +1.9) | -7.1 (-11.3, -2.9) |
| Picker, trained: compressed (encoder only, reader frozen), update 219 (ours) | runs swapped between agents | -17.0 (-26.6, -7.6) | -7.9 (-28.7, +13.3) | -4.9 (-9.9, +0.1) | -8.4 (-13.0, -3.7) |
| Picker, trained: full runs (reader LoRA), final | runs from another problem | -31.9 (-40.4, -23.2) | -31.7 (-46.7, -15.4) | -9.7 (-14.1, -5.4) | -17.9 (-22.0, -13.8) |
| Picker, trained: full runs (reader LoRA), final | runs swapped between agents | -33.3 (-41.5, -25.0) | -30.4 (-45.0, -15.8) | +4.6 (+1.3, +8.0) | -9.1 (-13.0, -5.2) |

**Runs swapped between agents: what the picks follow** (share of all picks, %). Right answer = the picked agent's own final answer is right (= accuracy); right run = the run the picked agent now shows is a run whose own answer is right. On k=1 the two never coincide; on k=2 one agent can have both.

| Picker | Reader frozen? | k | right answer and right run | right answer only | right run only | neither |
|---|---|---|---|---|---|---|
| Picker, trained: compressed (encoder only, reader frozen), update 219 (ours) | yes | 1 (n 134) | 0.0 | 61.4 | 25.5 | 13.1 |
| Picker, trained: compressed (encoder only, reader frozen), update 219 (ours) | yes | 2 (n 228) | 53.4 | 27.9 | 18.7 | 0.0 |
| Picker, trained: full runs (reader LoRA), final | no | 1 (n 134) | 0.0 | 52.2 | 25.1 | 22.6 |
| Picker, trained: full runs (reader LoRA), final | no | 2 (n 228) | 71.3 | 22.4 | 6.2 | 0.0 |
