# Math canonical test: lone right run vs a wrong majority

Lone right run (k=1), 376 of the 1709 common test problems, split by whether the two wrong runs give the same final answer (math_equal, as majority vote groups answers). When they agree, the answer lines alone point to the wrong answer 2 to 1, so a picker must read the runs to overrule it. Accuracy = per problem, mean over the 6 orderings (pickers) or 5 seeds (synthesis), %. k=2 for reference.

| Arm | k=1, wrong pair agrees (n 243) | k=1, all three differ (n 133) | k=2 (n 748) | picks a wrong-majority run (k=1, pair agrees) |
|---|---|---|---|---|
| Ours (P3): compressed, reading stage first, trained (final) | 73.7 | 67.5 | 94.2 | 26.3 |
| P0: compressed, no reading stage, trained (u219) | 68.2 | 59.4 | 87.1 | 31.8 |
| Picker, trained: full runs (reader LoRA) | 77.2 | 77.2 | 93.9 | 22.8 |
| Picker, trained: results only (reader LoRA, u73) | 66.0 | 56.6 | 91.9 | 34.0 |
| Picker, untuned: compressed (reconstruction encoder) | 46.4 | 40.1 | 82.5 | 53.6 |
| Picker, untuned: full runs | 44.8 | 41.7 | 76.1 | 55.2 |
| Picker, untuned: results only | 57.3 | 47.9 | 61.2 | 42.7 |
| Synthesis: full runs | 49.5 | 58.2 | 88.5 | – |
| Synthesis: results only | 54.7 | 60.5 | 87.5 | – |
| Synthesis: results + summary | 54.9 | 61.7 | 86.3 | – |

Differences, Ours (P3): compressed, reading stage first, trained (final) minus each arm (points; problem bootstrap 95 % CI):

| Minus | k=1, wrong pair agrees | k=1, all three differ |
|---|---|---|
| P0: compressed, no reading stage, trained (u219) | +5.5 (+0.9, +10.2) | +8.1 (+0.3, +15.9) |
| Picker, trained: full runs (reader LoRA) | -3.5 (-7.5, +0.5) | -9.6 (-15.4, -4.0) |
| Picker, trained: results only (reader LoRA, u73) | +7.6 (+3.0, +12.3) | +10.9 (+3.6, +18.0) |
| Picker, untuned: compressed (reconstruction encoder) | +27.3 (+22.3, +32.1) | +27.4 (+20.8, +34.1) |
| Picker, untuned: full runs | +28.9 (+22.2, +35.1) | +25.8 (+17.2, +34.5) |
| Picker, untuned: results only | +16.4 (+9.3, +23.4) | +19.7 (+10.7, +28.8) |
| Synthesis: full runs | +24.2 (+16.7, +31.2) | +9.3 (-0.2, +18.8) |
| Synthesis: results only | +19.0 (+11.5, +26.3) | +7.1 (-3.1, +17.4) |
| Synthesis: results + summary | +18.8 (+11.1, +26.2) | +5.9 (-4.4, +16.5) |
