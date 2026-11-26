# Math reading stage: dev report (panel_lineage)

## Held-out reading panel (dev runs)

Per question kind: KL per answer token (9B with the full run(s) ‖ the 9B reading the encoder's rows) / gap closed ((NLL without the run − NLL with the rows) / (NLL without the run − NLL with the full run)). Kinds 8 and 10 never train. Lower KL and higher gap closed are better; NLL per token of the 9B's own answer, full run: the teacher's.

| Encoder | 1 explain turns i–j | 2 why the approach in turn j | 3 conclusion from turn j's result | 4 established by turn j | 5 approach and how it changed | 6 final answer and its chain | 7 assumptions | 8 what looks wrong (held out) | 9 how much to trust the answer | 10 where runs A and B diverge (held out) | generated questions (dev spans) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| R (R_math_lcrec_final) | 0.969 / -0.79 | 1.086 / -0.88 | 0.958 / -0.56 | 0.835 / -0.77 | 1.109 / -0.74 | 0.735 / -0.78 | 1.017 / -0.90 | 0.893 / -0.87 | 0.963 / -0.83 | 1.157 / -0.84 | 1.061 / -0.85 |
| stage 1 (M_s1_r10_final) | 0.139 / 0.73 | 0.132 / 0.75 | 0.138 / 0.76 | 0.118 / 0.74 | 0.150 / 0.74 | 0.102 / 0.73 | 0.134 / 0.73 | 0.128 / 0.71 | 0.118 / 0.75 | 0.125 / 0.78 | 0.157 / 0.71 |
| P0 picker u73 | 0.535 / -0.00 | 0.567 / -0.00 | 0.584 / 0.04 | 0.461 / 0.02 | 0.633 / -0.02 | 0.404 / 0.01 | 0.527 / -0.00 | 0.476 / 0.01 | 0.510 / 0.02 | 0.600 / 0.04 | 0.569 / -0.00 |
| P0 picker u219 | 0.516 / 0.03 | 0.532 / 0.06 | 0.576 / 0.05 | 0.445 / 0.04 | 0.595 / 0.03 | 0.395 / 0.02 | 0.513 / 0.02 | 0.459 / 0.04 | 0.497 / 0.05 | 0.607 / 0.03 | 0.535 / 0.05 |
| P3 reading stage, fixed (M_rd_fixed_final) | 0.109 / 0.77 | 0.099 / 0.80 | 0.122 / 0.78 | 0.095 / 0.78 | 0.117 / 0.79 | 0.086 / 0.76 | 0.111 / 0.76 | 0.116 / 0.72 | 0.097 / 0.79 | 0.111 / 0.79 | 0.130 / 0.74 |
| P4 reading stage, generated (M_rd_gen_final) | 0.106 / 0.78 | 0.098 / 0.80 | 0.132 / 0.76 | 0.092 / 0.78 | 0.115 / 0.79 | 0.084 / 0.77 | 0.115 / 0.75 | 0.116 / 0.72 | 0.097 / 0.78 | 0.109 / 0.79 | 0.124 / 0.76 |

References per kind (items; NLL per token with the full run / without the run): 1: 100 items, 0.241 / 0.808; 2: 100 items, 0.306 / 0.913; 3: 100 items, 0.274 / 0.909; 4: 100 items, 0.198 / 0.691; 5: 100 items, 0.257 / 0.927; 6: 100 items, 0.166 / 0.601; 7: 100 items, 0.290 / 0.848; 8: 100 items, 0.304 / 0.802; 9: 100 items, 0.303 / 0.861; 10: 100 items, 0.343 / 1.006; generated: 97 items, 0.251 / 0.847

