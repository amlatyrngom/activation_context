# Math pickers at r = 0.1 (greedy pick over the 3 runs, all 6 orderings)

Per problem: accuracy averaged over its 6 orderings (argmax per ordering). Overall = all problems (k = 0 counts 0, k = 3 counts 1 whatever the pick), comparable with the synthesis arms' mean@5. Problems over the 72k guard are out of every arm (dev 4, the 400: 3). Pairs: problem bootstrap 95 % CI, W/L = problems, sign-test p.

## dev (200): 196 problems in every arm

Greedy accuracy (%; pickers: averaged over the 6 orderings; synthesis: mean@5).

| Method | What the 9B reads | Trained to pick? | Reader frozen? | Lone right run (k=1, n 11) | 2 of 3 right (k=2, n 28) | Mixed (k=1+2, n 39) | Overall (n 196) |
|---|---|---|---|---|---|---|---|
| Picker, untrained: full runs | full runs | no | yes | 53.0 | 71.4 | 66.2 | 81.0 |
| Picker, untrained: results only | results only | no | yes | 69.7 | 70.2 | 70.1 | 81.8 |
| Picker, untrained: compressed, stage-1 encoder | compressed runs | no (encoder trained for synthesis) | yes | 57.6 | 69.0 | 65.8 | 81.0 |
| Picker, untrained: compressed, final-recipe encoder | compressed runs | no (encoder trained for synthesis) | yes | 54.5 | 70.8 | 66.2 | 81.0 |
| Picker, untrained: compressed, joint stage-1 encoder | compressed runs | no (encoder trained for synthesis) | yes | 57.6 | 85.7 | 77.8 | 83.3 |
| Picker, trained: results only (reader LoRA) | results only | yes (reader LoRA) | no | 63.6 | 95.2 | 86.3 | 85.0 |
| Picker, trained: full runs (reader LoRA) | full runs | yes (reader LoRA) | no | 74.2 | 94.0 | 88.5 | 85.5 |
| Picker, trained: compressed (encoder only, reader frozen) | compressed runs | yes (encoder only) | yes | 53.0 | 95.2 | 83.3 | 84.4 |
| Picker, trained on 3× data: results only | results only | yes (reader LoRA, 3× data) | no | 69.7 | 98.8 | 90.6 | 85.9 |
| Picker, trained on 3× data: compressed (encoder only, reader frozen) | compressed runs | yes (encoder only, 3× data) | yes | 75.8 | 97.0 | 91.0 | 86.0 |
| Picker, trained: compressed (encoder only, reader frozen), training seed 1 | compressed runs | yes (encoder only) | yes | 54.5 | 98.8 | 86.3 | 85.0 |
| Picker, trained on 3× data: compressed, at update 250 of 868 | compressed runs | yes (encoder only, 3× data) | yes | 54.5 | 97.0 | 85.0 | 84.8 |
| Picker, trained on 3× data: compressed, at update 500 of 868 | compressed runs | yes (encoder only, 3× data) | yes | 62.1 | 98.8 | 88.5 | 85.5 |
| Picker, trained on 3× data: results only (training seed 1) | results only | yes (reader LoRA, 3× data) | no | 62.1 | 100.0 | 89.3 | 85.6 |
| Synthesis: results only, untrained 9B writes its own answer | results only | no | yes | 52.7 | 88.6 | 78.5 | 83.4 |
| Synthesis: compressed, our AC recipe | compressed runs | no (encoder trained for synthesis) | yes | 56.4 | 86.4 | 77.9 | 83.3 |

Run IDs: Picker, untrained: full runs = `P0-full`; Picker, untrained: results only = `P0-res`; Picker, untrained: compressed, stage-1 encoder = `P0-AC-s1`; Picker, untrained: compressed, final-recipe encoder = `P0-AC-s2hr`; Picker, untrained: compressed, joint stage-1 encoder = `P0-ACJ-s1j`; Picker, trained: results only (reader LoRA) = `P-res-LoRA`; Picker, trained: full runs (reader LoRA) = `P-full-LoRA`; Picker, trained: compressed (encoder only, reader frozen) = `P-AC`; Picker, trained on 3× data: results only = `P-res-LoRA-3x`; Picker, trained on 3× data: compressed (encoder only, reader frozen) = `P-AC-3x`; Picker, trained: compressed (encoder only, reader frozen), training seed 1 = `P-AC-s1`; Picker, trained on 3× data: compressed, at update 250 of 868 = `P-AC-3x-u250`; Picker, trained on 3× data: compressed, at update 500 of 868 = `P-AC-3x-u500`; Picker, trained on 3× data: results only (training seed 1) = `P-res-LoRA-3x-s1`; Synthesis: results only, untrained 9B writes its own answer = `results`; Synthesis: compressed, our AC recipe = `ac_r10_s2hr`.

Diagnostics (pickers):

| Method | k=0 | k=3 | p(correct) k=1 / k=2 | AUROC max-p (k=1+2) | picks at 1 / 2 / 3 | k=1+2 acc over orderings min-max |
|---|---|---|---|---|---|---|
| Untrained picker (full runs) | 0.0 | 100.0 | 47.6 / 71.8 | 0.557 | 78 / 9 / 13 | 56.4-84.6 |
| Untrained picker (results only) | 0.0 | 100.0 | 54.6 / 73.8 | 0.502 | 82 / 9 / 9 | 66.7-74.4 |
| Untrained picker (compressed, stage-1 encoder) | 0.0 | 100.0 | 46.8 / 71.6 | 0.584 | 75 / 9 / 16 | 56.4-76.9 |
| Untrained picker (compressed, final-recipe encoder) | 0.0 | 100.0 | 47.8 / 72.5 | 0.627 | 75 / 8 / 17 | 56.4-82.1 |
| Untrained picker (compressed, joint stage-1 encoder) | 0.0 | 100.0 | 48.6 / 79.3 | 0.533 | 74 / 11 / 15 | 66.7-87.2 |
| Trained picker (results only) | 0.0 | 100.0 | 63.4 / 95.2 | 0.565 | 47 / 39 / 14 | 84.6-89.7 |
| Trained picker (full runs) | 0.0 | 100.0 | 74.0 / 94.1 | 0.656 | 13 / 55 / 32 | 82.1-92.3 |
| Trained picker (compressed) | 0.0 | 100.0 | 51.7 / 95.4 | 0.637 | 32 / 41 / 27 | 79.5-87.2 |
| Trained picker on 3× data (results only) | 0.0 | 100.0 | 69.7 / 98.8 | 0.604 | 44 / 44 / 13 | 87.2-92.3 |
| Trained picker on 3× data (results only, seed 1) | 0.0 | 100.0 | 62.5 / 100.0 | 0.680 | 10 / 9 / 82 | 87.2-92.3 |
| Trained picker on 3× data (compressed) | 0.0 | 100.0 | 73.2 / 96.9 | 0.609 | 22 / 37 / 41 | 87.2-94.9 |
| Trained picker on 3× data (compressed, update 250) | 0.0 | 100.0 | 47.9 / 93.1 | 0.754 | 43 / 16 / 41 | 79.5-89.7 |
| Trained picker on 3× data (compressed, update 500) | 0.0 | 100.0 | 54.1 / 97.9 | 0.690 | 45 / 25 / 30 | 84.6-92.3 |
| Trained picker (compressed, seed 1) | 0.0 | 100.0 | 55.9 / 98.7 | 0.698 | 32 / 34 / 34 | 84.6-87.2 |

Pairs (accuracy averaged over orderings, per problem):

| pair | k=1+2 | overall |
|---|---|---|
| Untrained picker (results only) − Untrained picker (full runs) | +3.8 (-9.0, +15.4; 18/11, p 0.265) | +0.8 (-1.7, +3.1; 18/11, p 0.265) |
| Untrained picker (compressed, stage-1 encoder) − Untrained picker (full runs) | -0.4 (-6.0, +5.1; 10/11, p 1.000) | -0.1 (-1.2, +1.0; 10/11, p 1.000) |
| Untrained picker (compressed, final-recipe encoder) − Untrained picker (full runs) | -0.0 (-5.6, +6.0; 8/9, p 1.000) | -0.0 (-1.1, +1.2; 8/9, p 1.000) |
| Untrained picker (compressed, joint stage-1 encoder) − Untrained picker (full runs) | +11.5 (+3.8, +19.2; 21/6, p 0.006) | +2.3 (+0.7, +4.1; 21/6, p 0.006) |
| Untrained picker (compressed, final-recipe encoder) − Untrained picker (compressed, stage-1 encoder) | +0.4 (-4.3, +5.1; 7/7, p 1.000) | +0.1 (-0.9, +1.0; 7/7, p 1.000) |
| Trained picker (results only) − Untrained picker (full runs) | +20.1 (+6.4, +32.9; 27/6, p 0.000) | +4.0 (+1.1, +6.9; 27/6, p 0.000) |
| Trained picker (results only) − Untrained picker (results only) | +16.2 (+3.4, +29.9; 14/2, p 0.004) | +3.2 (+0.5, +6.1; 14/2, p 0.004) |
| Trained picker (full runs) − Untrained picker (full runs) | +22.2 (+9.8, +34.2; 27/5, p 0.000) | +4.4 (+1.8, +7.2; 27/5, p 0.000) |
| Trained picker (full runs) − Trained picker (results only) | +2.1 (-3.4, +8.5; 4/3, p 1.000) | +0.4 (-0.7, +1.8; 4/3, p 1.000) |
| Trained picker (compressed) − Untrained picker (full runs) | +17.1 (+3.4, +30.3; 27/6, p 0.000) | +3.4 (+0.6, +6.1; 27/6, p 0.000) |
| Trained picker (compressed) − Untrained picker (compressed, stage-1 encoder) | +17.5 (+3.0, +31.2; 27/6, p 0.000) | +3.5 (+0.5, +6.4; 27/6, p 0.000) |
| Trained picker (results only) − Trained picker (compressed) | +3.0 (-4.3, +11.1; 5/3, p 0.727) | +0.6 (-0.9, +2.2; 5/3, p 0.727) |
| Trained picker (full runs) − Trained picker (compressed) | +5.1 (-4.3, +14.5; 8/3, p 0.227) | +1.0 (-0.9, +3.0; 8/3, p 0.227) |
| Trained picker on 3× data (results only) − Trained picker (results only) | +4.3 (-3.4, +12.0; 5/2, p 0.453) | +0.9 (-0.5, +2.6; 5/2, p 0.453) |
| Trained picker on 3× data (results only) − Trained picker (compressed) | +7.3 (-1.7, +17.5; 6/2, p 0.289) | +1.4 (-0.3, +3.6; 6/2, p 0.289) |
| Trained picker on 3× data (results only) − Untrained picker (full runs) | +24.4 (+12.8, +35.5; 28/3, p 0.000) | +4.8 (+2.3, +7.5; 28/3, p 0.000) |
| Trained picker on 3× data (results only, seed 1) − Trained picker on 3× data (results only) | -1.3 (-7.7, +3.0; 2/1, p 1.000) | -0.3 (-1.5, +0.6; 2/1, p 1.000) |
| Trained picker on 3× data (results only, seed 1) − Trained picker (results only) | +3.0 (-1.7, +8.5; 4/1, p 0.375) | +0.6 (-0.3, +1.7; 4/1, p 0.375) |
| Trained picker on 3× data (compressed) − Trained picker (compressed) | +7.7 (-2.1, +18.4; 9/3, p 0.146) | +1.5 (-0.5, +3.7; 9/3, p 0.146) |
| Trained picker on 3× data (compressed) − Trained picker on 3× data (results only) | +0.4 (-7.3, +7.7; 5/5, p 1.000) | +0.1 (-1.4, +1.5; 5/5, p 1.000) |
| Trained picker on 3× data (compressed) − Untrained picker (full runs) | +24.8 (+15.8, +33.3; 28/1, p 0.000) | +4.9 (+2.8, +7.2; 28/1, p 0.000) |
| Trained picker on 3× data (compressed, update 250) − Trained picker (compressed) | +1.7 (-6.0, +9.8; 5/5, p 1.000) | +0.3 (-1.2, +2.0; 5/5, p 1.000) |
| Trained picker on 3× data (compressed, update 500) − Trained picker (compressed) | +5.1 (-1.7, +13.2; 5/3, p 0.727) | +1.0 (-0.3, +2.7; 5/3, p 0.727) |
| Trained picker on 3× data (compressed, update 250) − Trained picker on 3× data (compressed) | -6.0 (-13.7, +0.9; 3/8, p 0.227) | -1.2 (-2.8, +0.2; 3/8, p 0.227) |
| Trained picker on 3× data (compressed, update 500) − Trained picker on 3× data (compressed) | -2.6 (-8.1, +3.0; 2/6, p 0.289) | -0.5 (-1.7, +0.6; 2/6, p 0.289) |
| Trained picker (compressed, seed 1) − Trained picker (compressed) | +3.0 (-2.1, +9.4; 4/3, p 1.000) | +0.6 (-0.4, +2.0; 4/3, p 1.000) |
| Trained picker on 3× data (compressed) − Trained picker (compressed, seed 1) | +4.7 (-4.7, +14.5; 7/4, p 0.549) | +0.9 (-0.9, +3.0; 7/4, p 0.549) |
| Trained picker on 3× data (compressed, update 500) − Trained picker (compressed, seed 1) | +2.1 (-3.8, +9.0; 5/3, p 0.727) | +0.4 (-0.8, +1.8; 5/3, p 0.727) |
| Trained picker (compressed, seed 1) − Untrained picker (full runs) | +20.1 (+6.8, +32.5; 27/5, p 0.000) | +4.0 (+1.2, +6.8; 27/5, p 0.000) |

Pickers − synthesis (per-problem picker accuracy − synthesis mean@5), same problems:

| pair | Lone right run (k=1) | 2 of 3 right (k=2) | Mixed (k=1+2) | Overall |
|---|---|---|---|---|
| Untrained picker (full runs) − Synthesis (results only) | +0.3 (-24.5, +22.4; 6/3, p 0.508) | -17.1 (-28.5, -5.0; 3/20, p 0.001) | -12.2 (-23.1, -0.9; 9/23, p 0.020) | -2.3 (-4.7, -0.1; 10/23, p 0.035) |
| Untrained picker (results only) − Synthesis (results only) | +17.0 (-1.8, +37.0; 5/1, p 0.219) | -18.3 (-30.7, -7.6; 1/11, p 0.006) | -8.4 (-19.8, +2.4; 6/12, p 0.238) | -1.6 (-3.9, +0.6; 7/12, p 0.359) |
| Untrained picker (compressed, stage-1 encoder) − Synthesis (results only) | +4.8 (-14.5, +22.4; 6/3, p 0.508) | -19.5 (-30.5, -8.7; 4/19, p 0.003) | -12.6 (-22.8, -2.3; 10/22, p 0.050) | -2.4 (-4.6, -0.3; 11/22, p 0.080) |
| Untrained picker (compressed, final-recipe encoder) − Synthesis (results only) | +1.8 (-21.2, +24.5; 6/3, p 0.508) | -17.7 (-28.2, -6.1; 3/20, p 0.001) | -12.2 (-22.6, -1.0; 9/23, p 0.020) | -2.3 (-4.6, -0.1; 10/23, p 0.035) |
| Untrained picker (compressed, joint stage-1 encoder) − Synthesis (results only) | +4.8 (-13.3, +22.1; 4/2, p 0.688) | -2.9 (-13.2, +6.4; 3/7, p 0.344) | -0.7 (-9.6, +7.7; 7/9, p 0.804) | -0.0 (-1.8, +1.6; 8/9, p 1.000) |
| Trained picker (results only) − Synthesis (results only) | +10.9 (-29.7, +49.1; 5/3, p 0.727) | +6.7 (-1.4, +16.2; 6/2, p 0.289) | +7.9 (-5.1, +20.7; 11/5, p 0.210) | +1.7 (-0.9, +4.3; 12/5, p 0.143) |
| Trained picker (full runs) − Synthesis (results only) | +21.5 (-12.1, +53.6; 5/3, p 0.727) | +5.5 (-2.4, +15.0; 5/2, p 0.453) | +10.0 (-1.1, +21.9; 10/5, p 0.302) | +2.1 (-0.2, +4.6; 11/5, p 0.210) |
| Trained picker (compressed) − Synthesis (results only) | +0.3 (-37.0, +36.7; 4/4, p 1.000) | +6.7 (-5.0, +19.3; 5/2, p 0.453) | +4.9 (-8.7, +19.0; 9/6, p 0.607) | +1.1 (-1.6, +3.8; 10/6, p 0.455) |
| Trained picker on 3× data (results only) − Synthesis (results only) | +17.0 (-17.0, +48.5; 5/2, p 0.453) | +10.2 (+1.0, +21.4; 6/1, p 0.125) | +12.1 (+0.3, +24.6; 11/3, p 0.057) | +2.5 (+0.2, +5.1; 12/3, p 0.035) |
| Trained picker on 3× data (results only, seed 1) − Synthesis (results only) | +9.4 (-30.3, +46.4; 5/3, p 0.727) | +11.4 (+2.1, +22.1; 6/0, p 0.031) | +10.9 (-2.5, +24.0; 11/3, p 0.057) | +2.3 (-0.3, +5.0; 12/3, p 0.035) |
| Trained picker on 3× data (compressed) − Synthesis (results only) | +23.0 (-13.6, +58.5; 5/4, p 1.000) | +8.5 (+0.2, +18.8; 6/1, p 0.125) | +12.6 (+0.5, +25.4; 11/5, p 0.210) | +2.6 (+0.2, +5.3; 12/5, p 0.143) |
| Trained picker on 3× data (compressed, update 250) − Synthesis (results only) | +1.8 (-26.1, +31.5; 4/5, p 1.000) | +8.5 (+0.8, +18.5; 5/1, p 0.219) | +6.6 (-3.5, +17.4; 9/6, p 0.607) | +1.4 (-0.6, +3.6; 10/6, p 0.455) |
| Trained picker on 3× data (compressed, update 500) − Synthesis (results only) | +9.4 (-26.7, +44.8; 5/5, p 1.000) | +10.2 (+1.0, +21.4; 6/1, p 0.125) | +10.0 (-2.5, +23.0; 11/6, p 0.332) | +2.1 (-0.4, +4.8; 12/6, p 0.238) |
| Trained picker (compressed, seed 1) − Synthesis (results only) | +1.8 (-36.4, +38.2; 3/3, p 1.000) | +10.2 (+1.7, +20.5; 6/1, p 0.125) | +7.9 (-4.9, +20.7; 9/4, p 0.267) | +1.7 (-0.8, +4.3; 10/4, p 0.180) |
| Untrained picker (full runs) − Synthesis (compressed, AC recipe) | -3.3 (-29.4, +22.7; 5/4, p 1.000) | -15.0 (-22.3, -7.1; 4/20, p 0.002) | -11.7 (-20.8, -1.9; 9/24, p 0.013) | -2.2 (-4.3, -0.2; 10/24, p 0.024) |
| Untrained picker (results only) − Synthesis (compressed, AC recipe) | +13.3 (+3.0, +26.7; 5/0, p 0.062) | -16.2 (-26.0, -7.1; 2/12, p 0.013) | -7.9 (-16.6, +0.7; 7/12, p 0.359) | -1.5 (-3.3, +0.2; 8/12, p 0.503) |
| Untrained picker (compressed, stage-1 encoder) − Synthesis (compressed, AC recipe) | +1.2 (-21.2, +23.9; 5/4, p 1.000) | -17.4 (-24.6, -9.5; 4/20, p 0.002) | -12.1 (-20.8, -2.7; 9/24, p 0.013) | -2.3 (-4.2, -0.4; 10/24, p 0.024) |
| Untrained picker (compressed, final-recipe encoder) − Synthesis (compressed, AC recipe) | -1.8 (-23.6, +18.5; 6/3, p 0.508) | -15.6 (-23.1, -7.7; 6/18, p 0.023) | -11.7 (-20.1, -3.2; 12/21, p 0.163) | -2.2 (-4.1, -0.5; 13/21, p 0.230) |
| Untrained picker (compressed, joint stage-1 encoder) − Synthesis (compressed, AC recipe) | +1.2 (-14.5, +13.0; 5/1, p 0.219) | -0.7 (-6.3, +4.4; 7/5, p 0.774) | -0.2 (-6.1, +5.1; 12/6, p 0.238) | +0.1 (-1.1, +1.1; 13/6, p 0.167) |
| Trained picker (results only) − Synthesis (compressed, AC recipe) | +7.3 (-29.1, +41.8; 5/2, p 0.453) | +8.8 (+0.2, +18.3; 8/3, p 0.227) | +8.4 (-3.6, +20.5; 13/5, p 0.096) | +1.8 (-0.6, +4.2; 14/5, p 0.064) |
| Trained picker (full runs) − Synthesis (compressed, AC recipe) | +17.9 (-10.9, +45.8; 5/2, p 0.453) | +7.6 (-1.4, +17.6; 8/3, p 0.227) | +10.5 (-0.0, +21.2; 13/5, p 0.096) | +2.2 (+0.1, +4.5; 14/5, p 0.064) |
| Trained picker (compressed) − Synthesis (compressed, AC recipe) | -3.3 (-37.9, +31.2; 4/3, p 1.000) | +8.8 (+0.5, +17.9; 7/2, p 0.180) | +5.4 (-6.6, +17.2; 11/5, p 0.210) | +1.2 (-1.2, +3.5; 12/5, p 0.143) |
| Trained picker on 3× data (results only) − Synthesis (compressed, AC recipe) | +13.3 (-17.0, +40.0; 5/1, p 0.219) | +12.4 (+3.8, +22.1; 9/1, p 0.021) | +12.6 (+2.2, +23.1; 14/2, p 0.004) | +2.6 (+0.5, +4.9; 15/2, p 0.002) |
| Trained picker on 3× data (results only, seed 1) − Synthesis (compressed, AC recipe) | +5.8 (-30.6, +39.1; 5/2, p 0.453) | +13.6 (+5.7, +22.9; 9/0, p 0.004) | +11.4 (-0.4, +22.8; 14/2, p 0.004) | +2.4 (-0.0, +4.8; 15/2, p 0.002) |
| Trained picker on 3× data (compressed) − Synthesis (compressed, AC recipe) | +19.4 (-13.0, +51.5; 6/3, p 0.508) | +10.6 (+2.7, +19.6; 9/1, p 0.021) | +13.1 (+2.1, +24.1; 15/4, p 0.019) | +2.7 (+0.5, +5.1; 16/4, p 0.012) |
| Trained picker on 3× data (compressed, update 250) − Synthesis (compressed, AC recipe) | -1.8 (-25.2, +22.1; 4/4, p 1.000) | +10.6 (+4.2, +18.3; 9/0, p 0.004) | +7.1 (-1.8, +15.7; 13/4, p 0.049) | +1.5 (-0.2, +3.3; 14/4, p 0.031) |
| Trained picker on 3× data (compressed, update 500) − Synthesis (compressed, AC recipe) | +5.8 (-26.1, +37.6; 5/4, p 1.000) | +12.4 (+3.8, +21.7; 9/1, p 0.021) | +10.5 (-1.1, +21.6; 14/5, p 0.064) | +2.2 (-0.0, +4.5; 15/5, p 0.041) |
| Trained picker (compressed, seed 1) − Synthesis (compressed, AC recipe) | -1.8 (-36.4, +32.7; 3/3, p 1.000) | +12.4 (+4.6, +21.2; 9/1, p 0.021) | +8.4 (-3.3, +19.7; 12/4, p 0.077) | +1.8 (-0.5, +4.1; 13/4, p 0.049) |

## dev_hard 400 at ≥ 9: 397 problems in every arm

Greedy accuracy (%; pickers: averaged over the 6 orderings; synthesis: mean@5).

| Method | What the 9B reads | Trained to pick? | Reader frozen? | Lone right run (k=1, n 44) | 2 of 3 right (k=2, n 73) | Mixed (k=1+2, n 117) | Overall (n 397) |
|---|---|---|---|---|---|---|---|
| Picker, untrained: full runs | full runs | no | yes | 34.5 | 69.6 | 56.4 | 71.3 |
| Picker, untrained: results only | results only | no | yes | 38.3 | 41.3 | 40.2 | 66.5 |
| Picker, untrained: compressed, stage-1 encoder | compressed runs | no (encoder trained for synthesis) | yes | 30.3 | 72.6 | 56.7 | 71.4 |
| Picker, untrained: compressed, final-recipe encoder | compressed runs | no (encoder trained for synthesis) | yes | 35.2 | 74.2 | 59.5 | 72.2 |
| Picker, untrained: compressed, joint stage-1 encoder | compressed runs | no (encoder trained for synthesis) | yes | 36.4 | 67.6 | 55.8 | 71.1 |
| Picker, trained: results only (reader LoRA) | results only | yes (reader LoRA) | no | 73.5 | 79.5 | 77.2 | 77.4 |
| Picker, trained: full runs (reader LoRA) | full runs | yes (reader LoRA) | no | 64.0 | 82.9 | 75.8 | 77.0 |
| Picker, trained: compressed (encoder only, reader frozen) | compressed runs | yes (encoder only) | yes | 74.2 | 86.5 | 81.9 | 78.8 |
| Picker, trained on 3× data: results only | results only | yes (reader LoRA, 3× data) | no | 84.5 | 84.5 | 84.5 | 79.6 |
| Picker, trained on 3× data: compressed (encoder only, reader frozen) | compressed runs | yes (encoder only, 3× data) | yes | 62.9 | 79.5 | 73.2 | 76.2 |
| Picker, trained: compressed (encoder only, reader frozen), training seed 1 | compressed runs | yes (encoder only) | yes | 74.2 | 83.8 | 80.2 | 78.3 |
| Picker, trained on 3× data: compressed, at update 250 of 868 | compressed runs | yes (encoder only, 3× data) | yes | 76.5 | 81.1 | 79.3 | 78.0 |
| Picker, trained on 3× data: compressed, at update 500 of 868 | compressed runs | yes (encoder only, 3× data) | yes | 77.3 | 81.5 | 79.9 | 78.2 |
| Picker, trained on 3× data: results only (training seed 1) | results only | yes (reader LoRA, 3× data) | no | 83.3 | 85.4 | 84.6 | 79.6 |
| Synthesis: results only, untrained 9B writes its own answer | results only | no | yes | 45.0 | 87.9 | 71.8 | 75.9 |
| Synthesis: compressed, our AC recipe | compressed runs | no (encoder trained for synthesis) | yes | 39.1 | 90.1 | 70.9 | 76.0 |

Run IDs: Picker, untrained: full runs = `P0-full`; Picker, untrained: results only = `P0-res`; Picker, untrained: compressed, stage-1 encoder = `P0-AC-s1`; Picker, untrained: compressed, final-recipe encoder = `P0-AC-s2hr`; Picker, untrained: compressed, joint stage-1 encoder = `P0-ACJ-s1j`; Picker, trained: results only (reader LoRA) = `P-res-LoRA`; Picker, trained: full runs (reader LoRA) = `P-full-LoRA`; Picker, trained: compressed (encoder only, reader frozen) = `P-AC`; Picker, trained on 3× data: results only = `P-res-LoRA-3x`; Picker, trained on 3× data: compressed (encoder only, reader frozen) = `P-AC-3x`; Picker, trained: compressed (encoder only, reader frozen), training seed 1 = `P-AC-s1`; Picker, trained on 3× data: compressed, at update 250 of 868 = `P-AC-3x-u250`; Picker, trained on 3× data: compressed, at update 500 of 868 = `P-AC-3x-u500`; Picker, trained on 3× data: results only (training seed 1) = `P-res-LoRA-3x-s1`; Synthesis: results only, untrained 9B writes its own answer = `results`; Synthesis: compressed, our AC recipe = `ac_r10_s2hr`.

Diagnostics (pickers):

| Method | k=0 | k=3 | p(correct) k=1 / k=2 | AUROC max-p (k=1+2) | picks at 1 / 2 / 3 | k=1+2 acc over orderings min-max |
|---|---|---|---|---|---|---|
| Untrained picker (full runs) | 0.0 | 100.0 | 32.8 / 69.0 | 0.478 | 66 / 18 / 16 | 49.6-59.8 |
| Untrained picker (results only) | 0.0 | 100.0 | 37.1 / 52.3 | 0.428 | 80 / 12 / 8 | 38.5-43.6 |
| Untrained picker (compressed, stage-1 encoder) | 0.0 | 100.0 | 30.6 / 70.7 | 0.442 | 58 / 18 / 24 | 53.8-60.7 |
| Untrained picker (compressed, final-recipe encoder) | 0.0 | 100.0 | 33.4 / 73.9 | 0.512 | 60 / 15 / 26 | 56.4-64.1 |
| Untrained picker (compressed, joint stage-1 encoder) | 0.0 | 100.0 | 31.9 / 72.4 | 0.521 | 56 / 19 / 25 | 53.8-60.7 |
| Trained picker (results only) | 0.0 | 100.0 | 73.9 / 79.7 | 0.438 | 61 / 25 / 14 | 76.1-78.6 |
| Trained picker (full runs) | 0.0 | 100.0 | 63.7 / 83.0 | 0.530 | 24 / 47 / 29 | 72.6-77.8 |
| Trained picker (compressed) | 0.0 | 100.0 | 73.6 / 86.4 | 0.468 | 32 / 38 / 30 | 78.6-84.6 |
| Trained picker on 3× data (results only) | 0.0 | 100.0 | 84.1 / 84.5 | 0.547 | 66 / 22 / 12 | 82.9-85.5 |
| Trained picker on 3× data (results only, seed 1) | 0.0 | 100.0 | 84.0 / 85.0 | 0.480 | 20 / 11 / 68 | 83.8-86.3 |
| Trained picker on 3× data (compressed) | 0.0 | 100.0 | 63.3 / 79.7 | 0.542 | 27 / 34 / 39 | 70.1-75.2 |
| Trained picker on 3× data (compressed, update 250) | 0.0 | 100.0 | 67.2 / 78.5 | 0.531 | 44 / 16 / 40 | 75.2-82.1 |
| Trained picker on 3× data (compressed, update 500) | 0.0 | 100.0 | 67.0 / 82.2 | 0.521 | 40 / 24 / 36 | 78.6-82.1 |
| Trained picker (compressed, seed 1) | 0.0 | 100.0 | 74.1 / 83.8 | 0.467 | 31 / 31 / 38 | 77.8-81.2 |

Pairs (accuracy averaged over orderings, per problem):

| pair | k=1+2 | overall |
|---|---|---|
| Untrained picker (results only) − Untrained picker (full runs) | -16.2 (-26.1, -6.4; 32/62, p 0.003) | -4.8 (-7.8, -1.8; 32/62, p 0.003) |
| Untrained picker (compressed, stage-1 encoder) − Untrained picker (full runs) | +0.3 (-4.0, +4.6; 35/32, p 0.807) | +0.1 (-1.2, +1.3; 35/32, p 0.807) |
| Untrained picker (compressed, final-recipe encoder) − Untrained picker (full runs) | +3.1 (-1.3, +7.5; 40/28, p 0.182) | +0.9 (-0.4, +2.3; 40/28, p 0.182) |
| Untrained picker (compressed, joint stage-1 encoder) − Untrained picker (full runs) | -0.6 (-5.6, +4.6; 37/40, p 0.820) | -0.2 (-1.7, +1.3; 37/40, p 0.820) |
| Untrained picker (compressed, final-recipe encoder) − Untrained picker (compressed, stage-1 encoder) | +2.8 (-0.6, +6.3; 35/21, p 0.081) | +0.8 (-0.2, +1.8; 35/21, p 0.081) |
| Trained picker (results only) − Untrained picker (full runs) | +20.8 (+10.8, +30.8; 64/20, p 0.000) | +6.1 (+3.0, +9.3; 64/20, p 0.000) |
| Trained picker (results only) − Untrained picker (results only) | +37.0 (+27.2, +46.7; 67/11, p 0.000) | +10.9 (+7.7, +14.3; 67/11, p 0.000) |
| Trained picker (full runs) − Untrained picker (full runs) | +19.4 (+11.0, +27.8; 63/15, p 0.000) | +5.7 (+3.1, +8.4; 63/15, p 0.000) |
| Trained picker (full runs) − Trained picker (results only) | -1.4 (-8.8, +5.8; 18/19, p 1.000) | -0.4 (-2.6, +1.8; 18/19, p 1.000) |
| Trained picker (compressed) − Untrained picker (full runs) | +25.5 (+16.4, +34.5; 69/14, p 0.000) | +7.5 (+4.6, +10.5; 69/14, p 0.000) |
| Trained picker (compressed) − Untrained picker (compressed, stage-1 encoder) | +25.2 (+16.0, +34.6; 67/17, p 0.000) | +7.4 (+4.5, +10.5; 67/17, p 0.000) |
| Trained picker (results only) − Trained picker (compressed) | -4.7 (-11.3, +1.4; 13/17, p 0.585) | -1.4 (-3.4, +0.5; 13/17, p 0.585) |
| Trained picker (full runs) − Trained picker (compressed) | -6.1 (-12.3, -0.3; 12/22, p 0.121) | -1.8 (-3.7, -0.0; 12/22, p 0.121) |
| Trained picker on 3× data (results only) − Trained picker (results only) | +7.3 (+1.1, +13.5; 18/7, p 0.043) | +2.1 (+0.3, +4.1; 18/7, p 0.043) |
| Trained picker on 3× data (results only) − Trained picker (compressed) | +2.6 (-3.1, +8.1; 17/9, p 0.169) | +0.8 (-0.9, +2.5; 17/9, p 0.169) |
| Trained picker on 3× data (results only) − Untrained picker (full runs) | +28.1 (+18.7, +37.0; 72/14, p 0.000) | +8.3 (+5.3, +11.4; 72/14, p 0.000) |
| Trained picker on 3× data (results only, seed 1) − Trained picker on 3× data (results only) | +0.1 (-3.8, +4.0; 9/10, p 1.000) | +0.0 (-1.1, +1.2; 9/10, p 1.000) |
| Trained picker on 3× data (results only, seed 1) − Trained picker (results only) | +7.4 (+1.3, +13.8; 17/10, p 0.248) | +2.2 (+0.3, +4.1; 17/10, p 0.248) |
| Trained picker on 3× data (compressed) − Trained picker (compressed) | -8.7 (-15.1, -2.4; 11/31, p 0.003) | -2.6 (-4.6, -0.6; 11/31, p 0.003) |
| Trained picker on 3× data (compressed) − Trained picker on 3× data (results only) | -11.3 (-19.1, -3.4; 12/35, p 0.001) | -3.3 (-5.8, -0.9; 12/35, p 0.001) |
| Trained picker on 3× data (compressed) − Untrained picker (full runs) | +16.8 (+7.8, +25.6; 61/24, p 0.000) | +5.0 (+2.4, +7.7; 61/24, p 0.000) |
| Trained picker on 3× data (compressed, update 250) − Trained picker (compressed) | -2.6 (-8.7, +3.4; 14/17, p 0.720) | -0.8 (-2.6, +1.0; 14/17, p 0.720) |
| Trained picker on 3× data (compressed, update 500) − Trained picker (compressed) | -2.0 (-6.6, +2.4; 11/17, p 0.345) | -0.6 (-1.9, +0.8; 11/17, p 0.345) |
| Trained picker on 3× data (compressed, update 250) − Trained picker on 3× data (compressed) | +6.1 (-0.0, +12.5; 27/12, p 0.024) | +1.8 (-0.1, +3.8; 27/12, p 0.024) |
| Trained picker on 3× data (compressed, update 500) − Trained picker on 3× data (compressed) | +6.7 (+0.4, +13.0; 29/12, p 0.011) | +2.0 (+0.1, +3.9; 29/12, p 0.011) |
| Trained picker (compressed, seed 1) − Trained picker (compressed) | -1.7 (-7.0, +3.1; 12/15, p 0.701) | -0.5 (-2.0, +1.0; 12/15, p 0.701) |
| Trained picker on 3× data (compressed) − Trained picker (compressed, seed 1) | -7.0 (-14.2, +0.4; 16/28, p 0.096) | -2.1 (-4.3, +0.1; 16/28, p 0.096) |
| Trained picker on 3× data (compressed, update 500) − Trained picker (compressed, seed 1) | -0.3 (-5.7, +5.1; 13/14, p 1.000) | -0.1 (-1.6, +1.5; 13/14, p 1.000) |
| Trained picker (compressed, seed 1) − Untrained picker (full runs) | +23.8 (+14.7, +32.8; 68/17, p 0.000) | +7.0 (+4.2, +9.9; 68/17, p 0.000) |

Pickers − synthesis (per-problem picker accuracy − synthesis mean@5), same problems:

| pair | Lone right run (k=1) | 2 of 3 right (k=2) | Mixed (k=1+2) | Overall |
|---|---|---|---|---|
| Untrained picker (full runs) − Synthesis (results only) | -10.5 (-23.5, +2.7; 13/24, p 0.099) | -18.3 (-26.9, -9.7; 12/38, p 0.000) | -15.4 (-22.9, -8.1; 25/62, p 0.000) | -4.6 (-7.2, -2.2; 34/69, p 0.001) |
| Untrained picker (results only) − Synthesis (results only) | -6.7 (-22.2, +9.0; 14/22, p 0.243) | -46.6 (-56.8, -36.4; 5/51, p 0.000) | -31.6 (-40.7, -22.1; 19/73, p 0.000) | -9.4 (-12.7, -6.2; 28/80, p 0.000) |
| Untrained picker (compressed, stage-1 encoder) − Synthesis (results only) | -14.7 (-28.0, -1.3; 11/24, p 0.041) | -15.3 (-24.0, -7.0; 15/32, p 0.019) | -15.1 (-22.6, -8.1; 26/56, p 0.001) | -4.6 (-7.1, -2.1; 35/63, p 0.006) |
| Untrained picker (compressed, final-recipe encoder) − Synthesis (results only) | -9.8 (-24.5, +5.4; 16/24, p 0.268) | -13.7 (-22.3, -5.5; 16/35, p 0.011) | -12.3 (-20.1, -4.7; 32/59, p 0.006) | -3.7 (-6.3, -1.2; 41/66, p 0.020) |
| Untrained picker (compressed, joint stage-1 encoder) − Synthesis (results only) | -8.6 (-23.0, +5.6; 15/24, p 0.200) | -20.4 (-28.9, -12.2; 14/39, p 0.001) | -16.0 (-23.4, -8.5; 29/63, p 0.001) | -4.8 (-7.3, -2.3; 38/70, p 0.003) |
| Trained picker (results only) − Synthesis (results only) | +28.5 (+10.1, +46.2; 27/12, p 0.024) | -8.5 (-19.1, +1.5; 16/15, p 1.000) | +5.4 (-4.6, +15.1; 43/27, p 0.072) | +1.5 (-1.7, +4.6; 52/34, p 0.066) |
| Trained picker (full runs) − Synthesis (results only) | +19.0 (+0.1, +38.0; 25/16, p 0.211) | -5.1 (-15.0, +4.5; 19/16, p 0.736) | +4.0 (-5.7, +13.5; 44/32, p 0.207) | +1.1 (-2.0, +4.1; 53/39, p 0.175) |
| Trained picker (compressed) − Synthesis (results only) | +29.2 (+11.4, +46.7; 30/9, p 0.001) | -1.4 (-11.3, +7.8; 20/13, p 0.296) | +10.1 (+0.7, +19.3; 50/22, p 0.001) | +2.9 (-0.1, +5.8; 59/29, p 0.002) |
| Trained picker on 3× data (results only) − Synthesis (results only) | +39.5 (+25.0, +53.6; 29/6, p 0.000) | -3.5 (-13.2, +5.6; 19/12, p 0.281) | +12.7 (+3.8, +21.3; 48/18, p 0.000) | +3.6 (+0.7, +6.5; 57/25, p 0.001) |
| Trained picker on 3× data (results only, seed 1) − Synthesis (results only) | +38.3 (+23.6, +52.4; 29/7, p 0.000) | -2.6 (-12.1, +5.9; 20/15, p 0.500) | +12.8 (+4.3, +21.4; 49/22, p 0.002) | +3.7 (+0.9, +6.4; 58/29, p 0.003) |
| Trained picker on 3× data (compressed) − Synthesis (results only) | +17.9 (-0.2, +35.0; 26/11, p 0.020) | -8.5 (-18.2, +0.6; 17/19, p 0.868) | +1.4 (-7.6, +10.4; 43/30, p 0.160) | +0.3 (-2.6, +3.2; 52/37, p 0.137) |
| Trained picker on 3× data (compressed, update 250) − Synthesis (results only) | +31.5 (+15.1, +47.3; 29/9, p 0.002) | -6.9 (-17.0, +2.6; 18/15, p 0.728) | +7.5 (-1.9, +16.7; 47/24, p 0.009) | +2.1 (-0.8, +5.1; 56/31, p 0.010) |
| Trained picker on 3× data (compressed, update 500) − Synthesis (results only) | +32.3 (+14.0, +49.9; 29/9, p 0.002) | -6.4 (-17.1, +3.5; 19/16, p 0.736) | +8.1 (-1.9, +17.9; 48/25, p 0.009) | +2.3 (-0.9, +5.3; 57/32, p 0.011) |
| Trained picker (compressed, seed 1) − Synthesis (results only) | +29.2 (+11.5, +46.5; 26/13, p 0.053) | -4.2 (-14.6, +5.5; 21/13, p 0.230) | +8.4 (-1.5, +17.9; 47/26, p 0.019) | +2.4 (-0.7, +5.4; 56/33, p 0.019) |
| Untrained picker (full runs) − Synthesis (compressed, AC recipe) | -4.6 (-14.9, +5.9; 14/24, p 0.143) | -20.5 (-27.8, -13.5; 12/38, p 0.000) | -14.5 (-20.7, -8.3; 26/62, p 0.000) | -4.7 (-6.7, -2.8; 27/66, p 0.000) |
| Untrained picker (results only) − Synthesis (compressed, AC recipe) | -0.8 (-17.2, +15.4; 18/21, p 0.749) | -48.8 (-58.7, -38.7; 3/55, p 0.000) | -30.8 (-40.3, -21.1; 21/76, p 0.000) | -9.5 (-12.7, -6.3; 22/80, p 0.000) |
| Untrained picker (compressed, stage-1 encoder) − Synthesis (compressed, AC recipe) | -8.8 (-18.8, +1.1; 13/24, p 0.099) | -17.5 (-24.3, -10.6; 9/37, p 0.000) | -14.2 (-20.0, -8.5; 22/61, p 0.000) | -4.6 (-6.5, -2.8; 23/65, p 0.000) |
| Untrained picker (compressed, final-recipe encoder) − Synthesis (compressed, AC recipe) | -3.9 (-15.2, +7.2; 19/20, p 1.000) | -15.9 (-22.5, -9.5; 12/38, p 0.000) | -11.4 (-17.3, -5.5; 31/58, p 0.005) | -3.8 (-5.6, -1.9; 32/62, p 0.003) |
| Untrained picker (compressed, joint stage-1 encoder) − Synthesis (compressed, AC recipe) | -2.7 (-13.3, +7.4; 19/20, p 1.000) | -22.6 (-29.7, -15.7; 6/45, p 0.000) | -15.1 (-21.2, -9.1; 25/65, p 0.000) | -4.9 (-6.8, -3.0; 26/69, p 0.000) |
| Trained picker (results only) − Synthesis (compressed, AC recipe) | +34.4 (+17.4, +50.6; 31/11, p 0.003) | -10.7 (-21.0, -0.9; 16/16, p 1.000) | +6.3 (-3.4, +15.8; 47/27, p 0.026) | +1.4 (-1.5, +4.3; 48/31, p 0.071) |
| Trained picker (full runs) − Synthesis (compressed, AC recipe) | +24.9 (+9.6, +40.3; 25/15, p 0.154) | -7.3 (-16.0, +0.9; 17/13, p 0.585) | +4.8 (-3.6, +13.1; 42/28, p 0.120) | +1.0 (-1.5, +3.5; 43/32, p 0.248) |
| Trained picker (compressed) − Synthesis (compressed, AC recipe) | +35.2 (+18.6, +50.7; 31/11, p 0.003) | -3.6 (-12.5, +4.6; 18/13, p 0.473) | +11.0 (+2.1, +19.8; 49/24, p 0.005) | +2.8 (+0.2, +5.5; 50/28, p 0.017) |
| Trained picker on 3× data (results only) − Synthesis (compressed, AC recipe) | +45.4 (+31.3, +58.4; 35/6, p 0.000) | -5.7 (-14.6, +2.9; 17/13, p 0.585) | +13.5 (+4.8, +22.1; 52/19, p 0.000) | +3.6 (+0.9, +6.3; 53/23, p 0.001) |
| Trained picker on 3× data (results only, seed 1) − Synthesis (compressed, AC recipe) | +44.2 (+29.1, +58.5; 35/7, p 0.000) | -4.7 (-13.5, +3.4; 18/16, p 0.864) | +13.7 (+4.8, +22.5; 53/23, p 0.001) | +3.6 (+1.0, +6.3; 54/27, p 0.004) |
| Trained picker on 3× data (compressed) − Synthesis (compressed, AC recipe) | +23.8 (+7.7, +38.9; 27/13, p 0.038) | -10.7 (-19.5, -2.4; 14/21, p 0.310) | +2.3 (-6.3, +10.8; 41/34, p 0.489) | +0.3 (-2.3, +2.9; 42/38, p 0.738) |
| Trained picker on 3× data (compressed, update 250) − Synthesis (compressed, AC recipe) | +37.4 (+23.8, +50.8; 32/7, p 0.000) | -9.1 (-18.2, -0.5; 15/16, p 1.000) | +8.4 (-0.1, +17.1; 47/23, p 0.006) | +2.1 (-0.5, +4.7; 48/27, p 0.020) |
| Trained picker on 3× data (compressed, update 500) − Synthesis (compressed, AC recipe) | +38.2 (+22.8, +53.1; 31/9, p 0.001) | -8.6 (-18.2, +0.3; 18/15, p 0.728) | +9.0 (-0.2, +17.9; 49/24, p 0.005) | +2.2 (-0.5, +5.0; 50/28, p 0.017) |
| Trained picker (compressed, seed 1) − Synthesis (compressed, AC recipe) | +35.2 (+19.9, +49.6; 31/8, p 0.000) | -6.3 (-15.8, +2.3; 18/13, p 0.473) | +9.3 (-0.0, +18.1; 49/21, p 0.001) | +2.3 (-0.4, +5.0; 50/25, p 0.005) |
