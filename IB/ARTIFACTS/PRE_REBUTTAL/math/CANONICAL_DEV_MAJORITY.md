# Math canonical dev: lone right run vs a wrong majority

Lone right run (k=1), 137 of the 567 common dev problems, split by whether the two wrong runs give the same final answer (math_equal, as majority vote groups answers). When they agree, the answer lines alone point to the wrong answer 2 to 1, so a picker must read the runs to overrule it. Accuracy = per problem, mean over the 6 orderings (pickers) or 5 seeds (synthesis), %. k=2 for reference.

| Arm | k=1, wrong pair agrees (n 95) | k=1, all three differ (n 42) | k=2 (n 233) | picks a wrong-majority run (k=1, pair agrees) |
|---|---|---|---|---|
| Ours: compressed, trained (u219) | 80.2 | 65.1 | 86.5 | 19.8 |
| Picker, trained: full runs (reader LoRA) | 85.8 | 80.6 | 89.0 | 14.2 |
| Picker, trained: results only (reader LoRA) | 74.9 | 59.9 | 89.2 | 25.1 |
| Ablation: extra stage-1 step, trained (u73) | 77.4 | 73.4 | 90.2 | 22.6 |
| Picker, untuned: compressed (reconstruction encoder) | 54.2 | 40.9 | 81.1 | 45.8 |
| Picker, untuned: full runs | 47.4 | 45.6 | 72.5 | 52.6 |
| Picker, untuned: results only | 56.5 | 50.4 | 65.5 | 43.5 |
| Synthesis: full runs | 53.1 | 54.8 | 88.7 | – |
| Synthesis: results only | 56.8 | 55.7 | 90.0 | – |
| Synthesis: results + summary | 55.6 | 58.6 | 89.8 | – |

Differences, Ours: compressed, trained (u219) minus each arm (points; problem bootstrap 95 % CI):

| Minus | k=1, wrong pair agrees | k=1, all three differ |
|---|---|---|
| Picker, trained: full runs (reader LoRA) | -5.6 (-14.0, +3.0) | -15.5 (-30.2, -1.2) |
| Picker, trained: results only (reader LoRA) | +5.3 (-2.8, +13.5) | +5.2 (-11.5, +21.4) |
| Ablation: extra stage-1 step, trained (u73) | +2.8 (-3.7, +9.8) | -8.3 (-21.0, +4.4) |
| Picker, untuned: compressed (reconstruction encoder) | +26.0 (+19.8, +31.9) | +24.2 (+11.5, +36.1) |
| Picker, untuned: full runs | +32.8 (+21.8, +43.9) | +19.4 (+4.0, +34.1) |
| Picker, untuned: results only | +23.7 (+11.2, +36.1) | +14.7 (-2.0, +31.3) |
| Synthesis: full runs | +27.1 (+15.6, +38.6) | +10.3 (-7.6, +27.8) |
| Synthesis: results only | +23.3 (+11.7, +34.8) | +9.4 (-6.5, +24.9) |
| Synthesis: results + summary | +24.6 (+12.7, +36.3) | +6.5 (-11.3, +24.0) |
