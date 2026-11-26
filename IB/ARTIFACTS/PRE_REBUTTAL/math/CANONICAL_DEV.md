# Math canonical dev: final report

Final rows on the frozen canonical dev (`data/canonical_dev.json`, assignment sha256 `34545b76…`). 567 problems in every row (eval set 578; 11 are out of every picker arm by the 72k-token guard): k = 0 / 1 / 2 / 3 = 97 / 137 / 233 / 100.
Accuracy in %. Pickers: greedy pick, averaged over the 6 orderings. Synthesis: mean@5. Overall: reweighted to the natural dev k mix by band, over all 1,594 problems assigned to dev (k = 0 / 1 / 2 / 3 = 238 / 141 / 237 / 978).

| Method | What the 9B reads | Trained to pick? | Reader frozen? | Lone right run (k=1, n 137) | 2 of 3 right (k=2, n 233) | Mixed (k=1+2, n 370) | Overall (n 567, reweighted) |
|---|---|---|---|---|---|---|---|
| Majority vote of the 3 runs | final answers | – | – | 10.5 | 98.4 | 65.9 | 76.9 |
| Random pick | – | – | – | 33.3 | 66.7 | 54.3 | 74.2 |
| Any-of-3 ceiling | – | – | – | 100.0 | 100.0 | 100.0 | 85.1 |
| Synthesis: full runs (K = 5) | full runs | no | yes (untuned) | 53.6 | 88.7 | 75.7 | 80.1 |
| Synthesis: results only (K = 5) | results only | no | yes (untuned) | 56.5 | 90.0 | 77.6 | 80.3 |
| Synthesis: results + summary (K = 5) | results + summary | no | yes (untuned) | 56.5 | 89.8 | 77.5 | 80.6 |
| Picker, untuned: full runs | full runs | no | yes (untuned) | 46.8 | 72.5 | 63.0 | 76.3 |
| Picker, untuned: results only | results only | no | yes (untuned) | 54.6 | 65.5 | 61.5 | 75.9 |
| Picker, untuned: compressed (reconstruction encoder, not trained to pick) | compressed runs | no (encoder = R_math_lcrec_final, trained only to reconstruct runs) | yes (untuned) | 50.1 | 81.1 | 69.6 | 77.9 |
| Picker, trained: compressed (encoder only, reader frozen), update 73 of 292 | compressed runs | yes (encoder only) | **yes** | 67.4 | 87.4 | 80.0 | 80.3 |
| Picker, trained: compressed (encoder only, reader frozen), update 146 of 292 | compressed runs | yes (encoder only) | **yes** | 70.6 | 87.4 | 81.2 | 80.6 |
| Picker, trained: compressed (encoder only, reader frozen), update 219 of 292 | compressed runs | yes (encoder only) | **yes** | 75.5 | 86.5 | 82.4 | 80.9 |
| Picker, trained: compressed (encoder only, reader frozen), final, update 292 | compressed runs | yes (encoder only) | **yes** | 74.8 | 86.8 | 82.3 | 80.9 |
| Picker, trained: full runs (reader LoRA), update 73 of 292 | full runs | yes (reader LoRA) | no | 70.3 | 91.4 | 83.6 | 81.2 |
| Picker, trained: full runs (reader LoRA), update 146 of 292 | full runs | yes (reader LoRA) | no | 83.3 | 87.7 | 86.1 | 81.8 |
| Picker, trained: full runs (reader LoRA), update 219 of 292 | full runs | yes (reader LoRA) | no | 82.7 | 89.1 | 86.7 | 81.9 |
| Picker, trained: full runs (reader LoRA), final, update 292 | full runs | yes (reader LoRA) | no | 84.2 | 89.0 | 87.2 | 82.0 |
| Picker, trained: results only (reader LoRA), update 73 of 292 | results only | yes (reader LoRA) | no | 70.3 | 89.2 | 82.2 | 80.8 |
| Picker, trained: results only (reader LoRA), update 146 of 292 | results only | yes (reader LoRA) | no | 75.9 | 83.8 | 80.9 | 80.5 |
| Picker, trained: results only (reader LoRA), update 219 of 292 | results only | yes (reader LoRA) | no | 73.2 | 83.3 | 79.6 | 80.2 |
| Picker, trained: results only (reader LoRA), final, update 292 | results only | yes (reader LoRA) | no | 73.7 | 83.6 | 80.0 | 80.3 |
| Picker, untuned: compressed (stage-1 encoder, not trained to pick) (extra stage-1 step) | compressed runs | no (encoder = M_s1_r10_final, trained only to mimic full runs) | yes (untuned) | 45.7 | 73.3 | 63.1 | 76.3 |
| Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), update 73 of 292 | compressed runs | yes (encoder only) | yes | 76.2 | 90.2 | 85.0 | 81.5 |
| Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), update 146 of 292 | compressed runs | yes (encoder only) | yes | 76.5 | 89.9 | 85.0 | 81.5 |
| Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), update 219 of 292 | compressed runs | yes (encoder only) | yes | 77.7 | 89.0 | 84.8 | 81.5 |
| Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), final, update 292 | compressed runs | yes (encoder only) | yes | 79.3 | 88.3 | 85.0 | 81.5 |
| Picker, trained: compressed (encoder only, reader frozen) (P2: compression 1/5), update 73 of 292 | compressed runs (1/5) | yes (encoder only) | yes | 66.3 | 89.5 | 80.9 | 80.5 |
| Picker, trained: compressed (encoder only, reader frozen) (P2: compression 1/5), update 146 of 292 | compressed runs (1/5) | yes (encoder only) | yes | 73.7 | 90.1 | 84.1 | 81.3 |
| Picker, trained: compressed (encoder only, reader frozen) (P2: compression 1/5), update 219 of 292 | compressed runs (1/5) | yes (encoder only) | yes | 78.0 | 86.1 | 83.1 | 81.0 |
| Picker, trained: compressed (encoder only, reader frozen) (P2: compression 1/5), final, update 292 | compressed runs (1/5) | yes (encoder only) | yes | 76.8 | 88.0 | 83.8 | 81.2 |
| Picker, trained: compressed (encoder only, reader frozen) (P5: + 8 reading examples per update), update 73 of 292 | compressed runs | yes (encoder only) | yes | 54.6 | 79.3 | 70.1 | 78.0 |
| Picker, trained: compressed (encoder only, reader frozen) (P5: + 8 reading examples per update), update 146 of 292 | compressed runs | yes (encoder only) | yes | 73.1 | 86.6 | 81.6 | 80.7 |
| Picker, trained: compressed (encoder only, reader frozen) (P5: + 8 reading examples per update), update 219 of 292 | compressed runs | yes (encoder only) | yes | 76.4 | 86.3 | 82.6 | 80.9 |
| Picker, trained: compressed (encoder only, reader frozen) (P5: + 8 reading examples per update), final, update 292 | compressed runs | yes (encoder only) | yes | 72.5 | 85.6 | 80.7 | 80.5 |
| Picker, trained: compressed (encoder only, reader frozen) (P3: reading stage (fixed questions) first), update 73 of 292 | compressed runs | yes (encoder only) | yes | 69.0 | 86.6 | 80.0 | 80.3 |
| Picker, trained: compressed (encoder only, reader frozen) (P3: reading stage (fixed questions) first), update 146 of 292 | compressed runs | yes (encoder only) | yes | 78.7 | 86.0 | 83.3 | 81.1 |
| Picker, trained: compressed (encoder only, reader frozen) (P3: reading stage (fixed questions) first), update 219 of 292 | compressed runs | yes (encoder only) | yes | 78.8 | 89.8 | 85.8 | 81.7 |
| Picker, trained: compressed (encoder only, reader frozen) (P3: reading stage (fixed questions) first), final, update 292 | compressed runs | yes (encoder only) | yes | 80.4 | 91.7 | 87.5 | 82.1 |
| Picker, trained: compressed (encoder only, reader frozen) (P4: reading stage (generated questions) first), update 73 of 292 | compressed runs | yes (encoder only) | yes | 37.8 | 68.5 | 57.1 | 74.9 |
| Picker, trained: compressed (encoder only, reader frozen) (P4: reading stage (generated questions) first), update 146 of 292 | compressed runs | yes (encoder only) | yes | 81.5 | 88.9 | 86.2 | 81.8 |
| Picker, trained: compressed (encoder only, reader frozen) (P4: reading stage (generated questions) first), update 219 of 292 | compressed runs | yes (encoder only) | yes | 77.4 | 89.6 | 85.1 | 81.5 |
| Picker, trained: compressed (encoder only, reader frozen) (P4: reading stage (generated questions) first), final, update 292 | compressed runs | yes (encoder only) | yes | 80.2 | 89.2 | 85.9 | 81.7 |

**Slot selection** (highest canonical-dev Mixed, unrounded; the same rule for every trained arm; Mixed of updates 73 / 146 / 219 / 292): compressed (main): 80.00 / 81.17 / 82.43 / 82.34 → update 219 of 292; full runs: 83.60 / 86.08 / 86.71 / 87.21 → update 292; results only: 82.21 / 80.90 / 79.59 / 79.95 → update 73 of 292; compressed, extra stage-1 step: 85.00 / 84.95 / 84.82 / 84.95 → update 73 of 292; compressed, P2 (r 1/5): 80.90 / 84.05 / 83.06 / 83.83 → update 146 of 292; compressed, P5 (reading mix): 70.14 / 81.58 / 82.61 / 80.72 → update 219 of 292; compressed, P3 (reading, fixed): 80.05 / 83.29 / 85.77 / 87.52 → update 292; compressed, P4 (reading, generated): 57.12 / 86.17 / 85.09 / 85.86 → update 146 of 292.

**Paper rows** (each trained arm at its selected slot; the full table above has every slot):

| Method | What the 9B reads | Trained to pick? | Reader frozen? | Lone right run (k=1, n 137) | 2 of 3 right (k=2, n 233) | Mixed (k=1+2, n 370) | Overall (n 567, reweighted) |
|---|---|---|---|---|---|---|---|
| Majority vote of the 3 runs | final answers | – | – | 10.5 | 98.4 | 65.9 | 76.9 |
| Random pick | – | – | – | 33.3 | 66.7 | 54.3 | 74.2 |
| Any-of-3 ceiling | – | – | – | 100.0 | 100.0 | 100.0 | 85.1 |
| Synthesis: full runs (K = 5) | full runs | no | yes (untuned) | 53.6 | 88.7 | 75.7 | 80.1 |
| Synthesis: results only (K = 5) | results only | no | yes (untuned) | 56.5 | 90.0 | 77.6 | 80.3 |
| Synthesis: results + summary (K = 5) | results + summary | no | yes (untuned) | 56.5 | 89.8 | 77.5 | 80.6 |
| Picker, untuned: full runs | full runs | no | yes (untuned) | 46.8 | 72.5 | 63.0 | 76.3 |
| Picker, untuned: results only | results only | no | yes (untuned) | 54.6 | 65.5 | 61.5 | 75.9 |
| Picker, untuned: compressed (reconstruction encoder, not trained to pick) | compressed runs | no (encoder = R_math_lcrec_final, trained only to reconstruct runs) | yes (untuned) | 50.1 | 81.1 | 69.6 | 77.9 |
| Picker, trained: compressed (encoder only, reader frozen), update 219 of 292 | compressed runs | yes (encoder only) | **yes** | 75.5 | 86.5 | 82.4 | 80.9 |
| Picker, trained: full runs (reader LoRA), final, update 292 | full runs | yes (reader LoRA) | no | 84.2 | 89.0 | 87.2 | 82.0 |
| Picker, trained: results only (reader LoRA), update 73 of 292 | results only | yes (reader LoRA) | no | 70.3 | 89.2 | 82.2 | 80.8 |
| Picker, untuned: compressed (stage-1 encoder, not trained to pick) (extra stage-1 step) | compressed runs | no (encoder = M_s1_r10_final, trained only to mimic full runs) | yes (untuned) | 45.7 | 73.3 | 63.1 | 76.3 |
| Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), update 73 of 292 | compressed runs | yes (encoder only) | yes | 76.2 | 90.2 | 85.0 | 81.5 |

Majority vote: on k=1 the lone right answer never has a majority, so its credit comes only from ties, which are split evenly (3 distinct answers → 1/3; one unanswered run plus a disagreement → 1/2). k=1 problems here: credit 0: 96; credit 0.333: 40; credit 1: 1 (of 137). 40 k=1 problems have 3 distinct answers. Credit 1 on k=1 (1) happens when the answer-equivalence check (math_equal, as in every majority row of the recipe) merges a wrong answer with the right one, so the right answer's group has 2 votes.

Main pipeline: reconstruction encoder `R_math_lcrec_final` (FineWeb, then one pass on the 1,500 train problems' runs) → picker training on the canonical train split. Picker, untuned: compressed is the same init as Picker, trained: compressed (encoder R_math_lcrec_final, reader frozen), i.e. our method before picker training.

Rows marked (extra stage-1 step) are an appendix ablation: the same recipe started from the stage-1 encoder M_s1_r10_final (trained to mimic full runs), not the main row.

Run IDs: Synthesis: full runs (K = 5) = `syn_full`; Synthesis: results only (K = 5) = `syn_res`; Synthesis: results + summary (K = 5) = `syn_sumres`; Picker, untuned: full runs = `pk0_full`; Picker, untuned: results only = `pk0_res`; Picker, untuned: compressed (reconstruction encoder, not trained to pick) = `pk0_ac_lc`; Picker, untuned: compressed (stage-1 encoder, not trained to pick) (extra stage-1 step) = `pk0_ac`; Picker, trained: results only (reader LoRA), update 73 of 292 = `pk_res_u73`; Picker, trained: results only (reader LoRA), update 146 of 292 = `pk_res_u146`; Picker, trained: results only (reader LoRA), update 219 of 292 = `pk_res_u219`; Picker, trained: results only (reader LoRA), final, update 292 = `pk_res_final`; Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), update 73 of 292 = `pk_ac_u73`; Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), update 146 of 292 = `pk_ac_u146`; Picker, trained: compressed (encoder only, reader frozen), update 73 of 292 = `pk_ac_lc_u73`; Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), update 219 of 292 = `pk_ac_u219`; Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), final, update 292 = `pk_ac_final`; Picker, trained: compressed (encoder only, reader frozen), update 219 of 292 = `pk_ac_lc_u219`; Picker, trained: full runs (reader LoRA), update 73 of 292 = `pk_full_u73`; Picker, trained: full runs (reader LoRA), update 146 of 292 = `pk_full_u146`; Picker, trained: compressed (encoder only, reader frozen), final, update 292 = `pk_ac_lc_final`; Picker, trained: compressed (encoder only, reader frozen), update 146 of 292 = `pk_ac_lc_u146`; Picker, trained: full runs (reader LoRA), update 219 of 292 = `pk_full_u219`; Picker, trained: full runs (reader LoRA), final, update 292 = `pk_full_final`; Picker, trained: compressed (encoder only, reader frozen) (P2: compression 1/5), update 73 of 292 = `pk_ac5_lc_u73`; Picker, trained: compressed (encoder only, reader frozen) (P2: compression 1/5), update 146 of 292 = `pk_ac5_lc_u146`; Picker, trained: compressed (encoder only, reader frozen) (P2: compression 1/5), update 219 of 292 = `pk_ac5_lc_u219`; Picker, trained: compressed (encoder only, reader frozen) (P2: compression 1/5), final, update 292 = `pk_ac5_lc_final`; Picker, trained: compressed (encoder only, reader frozen) (P5: + 8 reading examples per update), update 73 of 292 = `pk_ac_mix8_u73`; Picker, trained: compressed (encoder only, reader frozen) (P5: + 8 reading examples per update), update 146 of 292 = `pk_ac_mix8_u146`; Picker, trained: compressed (encoder only, reader frozen) (P5: + 8 reading examples per update), update 219 of 292 = `pk_ac_mix8_u219`; Picker, trained: compressed (encoder only, reader frozen) (P5: + 8 reading examples per update), final, update 292 = `pk_ac_mix8_final`; Picker, trained: compressed (encoder only, reader frozen) (P3: reading stage (fixed questions) first), update 73 of 292 = `pk_rd_fixed_u73`; Picker, trained: compressed (encoder only, reader frozen) (P3: reading stage (fixed questions) first), update 146 of 292 = `pk_rd_fixed_u146`; Picker, trained: compressed (encoder only, reader frozen) (P3: reading stage (fixed questions) first), update 219 of 292 = `pk_rd_fixed_u219`; Picker, trained: compressed (encoder only, reader frozen) (P3: reading stage (fixed questions) first), final, update 292 = `pk_rd_fixed_final`; Picker, trained: compressed (encoder only, reader frozen) (P4: reading stage (generated questions) first), update 73 of 292 = `pk_rd_gen_u73`; Picker, trained: compressed (encoder only, reader frozen) (P4: reading stage (generated questions) first), update 146 of 292 = `pk_rd_gen_u146`; Picker, trained: compressed (encoder only, reader frozen) (P4: reading stage (generated questions) first), update 219 of 292 = `pk_rd_gen_u219`; Picker, trained: compressed (encoder only, reader frozen) (P4: reading stage (generated questions) first), final, update 292 = `pk_rd_gen_final`.

Synthesis generation, as run (batched vLLM on one RTX PRO 6000; not the speed pass): Synthesis (full runs): median 4182 generated tokens, median 347 s per generation, 2 length-capped; Synthesis (results only): median 20474 generated tokens, median 1303 s per generation, 50 length-capped; Synthesis (results + summary): median 7283 generated tokens, median 300 s per generation, 0 length-capped. Speed per problem on a fixed sample (wall-clock, input and generated tokens, encoder and summary included) is the speed pass below.

Picker cost, from each scoring run (HF forward on one RTX PRO 6000; wall seconds over the items scored, one item = one ordering of one problem, so one pick; includes the encoder pass for the compressed view): Untuned picker (full runs): 2.40 s per pick, median 16,808 reader input tokens, 1 label token; Untuned picker (results only): 0.13 s per pick, median 182 reader input tokens, 1 label token; Untuned picker (compressed): 1.73 s per pick, median 1,904 reader input tokens, 1 label token; Untuned picker (compressed, stage-1): 1.72 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (results only), update 73 of 292: 0.10 s per pick, median 182 reader input tokens, 1 label token; Trained picker (results only), update 146 of 292: 0.08 s per pick, median 182 reader input tokens, 1 label token; Trained picker (results only), update 219 of 292: 0.08 s per pick, median 182 reader input tokens, 1 label token; Trained picker (results only), final, update 292: 0.08 s per pick, median 182 reader input tokens, 1 label token; Trained picker (compressed, stage-1), update 73 of 292: 1.74 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (compressed, stage-1), update 146 of 292: 1.74 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (compressed), update 73 of 292: 1.72 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (compressed, stage-1), update 219 of 292: 1.70 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (compressed, stage-1), final, update 292: 1.70 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (compressed), update 219 of 292: 1.70 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (full runs), update 73 of 292: 2.39 s per pick, median 16,808 reader input tokens, 1 label token; Trained picker (full runs), update 146 of 292: 2.39 s per pick, median 16,808 reader input tokens, 1 label token; Trained picker (compressed), final, update 292: 1.71 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (compressed), update 146 of 292: 1.70 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (full runs), update 219 of 292: 2.40 s per pick, median 16,808 reader input tokens, 1 label token; Trained picker (full runs), final, update 292: 2.36 s per pick, median 16,808 reader input tokens, 1 label token; Trained picker (compressed, P2 (r 1/5)), update 73 of 292: 2.10 s per pick, median 3,526 reader input tokens, 1 label token; Trained picker (compressed, P2 (r 1/5)), update 146 of 292: 2.11 s per pick, median 3,526 reader input tokens, 1 label token; Trained picker (compressed, P2 (r 1/5)), update 219 of 292: 2.12 s per pick, median 3,526 reader input tokens, 1 label token; Trained picker (compressed, P2 (r 1/5)), final, update 292: 2.11 s per pick, median 3,526 reader input tokens, 1 label token; Trained picker (compressed, P5 (reading mix)), update 73 of 292: 1.76 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (compressed, P5 (reading mix)), update 146 of 292: 1.75 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (compressed, P5 (reading mix)), update 219 of 292: 1.75 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (compressed, P5 (reading mix)), final, update 292: 1.70 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (compressed, P3 (reading, fixed)), update 73 of 292: 1.75 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (compressed, P3 (reading, fixed)), update 146 of 292: 1.74 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (compressed, P3 (reading, fixed)), update 219 of 292: 2.75 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (compressed, P3 (reading, fixed)), final, update 292: 1.52 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (compressed, P4 (reading, generated)), update 73 of 292: 1.70 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (compressed, P4 (reading, generated)), update 146 of 292: 1.74 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (compressed, P4 (reading, generated)), update 219 of 292: 1.74 s per pick, median 1,904 reader input tokens, 1 label token; Trained picker (compressed, P4 (reading, generated)), final, update 292: 1.74 s per pick, median 1,904 reader input tokens, 1 label token. The compressed view's encoder reads a median 16,631 tokens per pick (p90 51,137).

**Speed pass** (synthesis, seed 0, on a seeded sample of 30 of the 567 common dev problems, one request at a time, vLLM on one RTX PRO 6000; one generation per problem, so a K = 5 row costs 5 of these):

| Method | n | Wall s per generation, median (mean) | Input tokens, median | Generated tokens, median | Segment s / requests |
|---|---|---|---|---|---|
| Synthesis (full runs) | 30 | 36.9 (43.6) | 10,637 | 2,755 | 43.6 |
| Synthesis (results only) | 30 | 252.5 (255.1) | 234 | 19,666 | 255.1 |
| Synthesis (results + summary) | 30 | 82.5 (87.0) + summaries 2.46 s per problem (amortized: the batched summaries job, 1,423 s over 578 problems) | 1,102 | 6,471 | 87.0 |
| Trained picker (compressed), update 219 of 292: one pick, HF batch 1, deterministic kernels, as scored | 30 | 0.82 (1.45) | 1,276 | none (reads the label log-probs) | 1.45 |
| Trained picker (compressed), update 219 of 292: one pick, HF batch 1, default kernels | 30 | 0.75 (1.33) | 1,276 | none (reads the label log-probs) | 1.33 |

Picker rows (Trained picker (compressed), update 219 of 292, `pk_ac_lc_u219`; `picker_speed.py`, NVIDIA RTX PRO 6000 Blackwell Server Edition, EC2 node ip-172-31-47-117): the same 30 problems, one request at a time, ordering p012 (one pick per problem); one pick = the encoder pass over the 3 runs (one encoder call) + one reader forward that reads the label log-probs of 1 / 2 / 3, timed end to end with CUDA synchronized before and after (item -> example build -> encoder -> reader -> log-probs), model load and 3 warm-up picks not timed. Engine: HF transformers, batch size 1 (the trainer's eval path the scored picks used), not vLLM: the vLLM residual path serves generation only, and a teacher-forced label read through it would be new engine work. Results + summary includes the amortized summaries. Ratios, synthesis seconds over picker seconds (95 % CI: paired problem bootstrap of the ratio of means, 2,000 draws, seed 0): deterministic kernels, as scored: encoder pass 81 % of the wall time (median 0.61 s per pick; all 180 orderings: mean 1.43 s, encoder 81 %); Synthesis (full runs) / picker 44.8x on medians, 30.0x on means [21.3, 45.2]; Synthesis (results only) / picker 306.3x on medians, 175.5x on means [128.4, 251.8]; Synthesis (results + summary) / picker 103.1x on medians, 61.6x on means [46.8, 86.8]. default kernels: encoder pass 81 % of the wall time (median 0.56 s per pick; all 180 orderings: mean 1.33 s, encoder 81 %); Synthesis (full runs) / picker 49.1x on medians, 32.9x on means [23.2, 49.7]; Synthesis (results only) / picker 336.3x on medians, 192.3x on means [140.9, 275.5]; Synthesis (results + summary) / picker 113.2x on medians, 67.5x on means [51.5, 95.5].

Pickers, per problem (one pick = one ordering; the scoring runs above, HF forward, one item at a time on one RTX PRO 6000; one label token generated): Untuned picker (full runs): 2.40 s; Untuned picker (results only): 0.13 s; Untuned picker (compressed): 1.73 s; Trained picker (results only), final, update 292: 0.08 s; Trained picker (compressed), final, update 292: 1.71 s; Trained picker (full runs), final, update 292: 2.36 s.

Mixed by band (k=1+2; n per band in the header):

| Method | 7–8 (n 184) | 8.5 (n 112) | ≥ 9 (n 74) |
|---|---|---|---|
| Majority vote of the 3 runs | 66.7 | 64.0 | 66.7 |
| Random pick | 54.9 | 53.3 | 54.5 |
| Any-of-3 ceiling | 100.0 | 100.0 | 100.0 |
| Synthesis: full runs (K = 5) | 80.7 | 71.6 | 69.5 |
| Synthesis: results only (K = 5) | 81.8 | 74.6 | 71.4 |
| Synthesis: results + summary (K = 5) | 81.1 | 76.2 | 70.3 |
| Picker, untuned: full runs | 67.8 | 61.0 | 54.1 |
| Picker, untuned: results only | 68.3 | 60.3 | 46.4 |
| Picker, untuned: compressed (reconstruction encoder, not trained to pick) | 71.0 | 66.4 | 71.2 |
| Picker, trained: compressed (encoder only, reader frozen), update 73 of 292 | 83.2 | 75.3 | 79.3 |
| Picker, trained: compressed (encoder only, reader frozen), update 146 of 292 | 86.6 | 76.5 | 74.8 |
| Picker, trained: compressed (encoder only, reader frozen), update 219 of 292 | 85.3 | 79.6 | 79.5 |
| Picker, trained: compressed (encoder only, reader frozen), final, update 292 | 86.2 | 78.4 | 78.6 |
| Picker, trained: full runs (reader LoRA), update 73 of 292 | 87.0 | 81.0 | 79.3 |
| Picker, trained: full runs (reader LoRA), update 146 of 292 | 90.7 | 81.4 | 81.8 |
| Picker, trained: full runs (reader LoRA), update 219 of 292 | 91.8 | 81.5 | 81.8 |
| Picker, trained: full runs (reader LoRA), final, update 292 | 91.9 | 82.7 | 82.2 |
| Picker, trained: results only (reader LoRA), update 73 of 292 | 85.6 | 76.2 | 82.9 |
| Picker, trained: results only (reader LoRA), update 146 of 292 | 82.6 | 76.6 | 83.1 |
| Picker, trained: results only (reader LoRA), update 219 of 292 | 81.3 | 75.4 | 81.5 |
| Picker, trained: results only (reader LoRA), final, update 292 | 82.5 | 75.1 | 80.9 |
| Picker, untuned: compressed (stage-1 encoder, not trained to pick) (extra stage-1 step) | 68.1 | 60.4 | 54.7 |
| Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), update 73 of 292 | 89.5 | 80.4 | 80.9 |
| Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), update 146 of 292 | 90.9 | 77.8 | 80.9 |
| Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), update 219 of 292 | 90.9 | 78.7 | 79.1 |
| Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), final, update 292 | 90.0 | 78.7 | 81.8 |
| Picker, trained: compressed (encoder only, reader frozen) (P2: compression 1/5), update 73 of 292 | 84.2 | 76.2 | 79.7 |
| Picker, trained: compressed (encoder only, reader frozen) (P2: compression 1/5), update 146 of 292 | 88.2 | 78.0 | 82.9 |
| Picker, trained: compressed (encoder only, reader frozen) (P2: compression 1/5), update 219 of 292 | 88.4 | 76.6 | 79.5 |
| Picker, trained: compressed (encoder only, reader frozen) (P2: compression 1/5), final, update 292 | 87.2 | 79.0 | 82.7 |
| Picker, trained: compressed (encoder only, reader frozen) (P5: + 8 reading examples per update), update 73 of 292 | 76.6 | 67.4 | 58.1 |
| Picker, trained: compressed (encoder only, reader frozen) (P5: + 8 reading examples per update), update 146 of 292 | 84.4 | 78.3 | 79.5 |
| Picker, trained: compressed (encoder only, reader frozen) (P5: + 8 reading examples per update), update 219 of 292 | 85.5 | 78.9 | 81.1 |
| Picker, trained: compressed (encoder only, reader frozen) (P5: + 8 reading examples per update), final, update 292 | 84.6 | 74.6 | 80.4 |
| Picker, trained: compressed (encoder only, reader frozen) (P3: reading stage (fixed questions) first), update 73 of 292 | 85.7 | 76.2 | 71.8 |
| Picker, trained: compressed (encoder only, reader frozen) (P3: reading stage (fixed questions) first), update 146 of 292 | 86.2 | 78.4 | 83.3 |
| Picker, trained: compressed (encoder only, reader frozen) (P3: reading stage (fixed questions) first), update 219 of 292 | 91.2 | 79.5 | 81.8 |
| Picker, trained: compressed (encoder only, reader frozen) (P3: reading stage (fixed questions) first), final, update 292 | 91.1 | 82.6 | 86.0 |
| Picker, trained: compressed (encoder only, reader frozen) (P4: reading stage (generated questions) first), update 73 of 292 | 58.7 | 55.5 | 55.6 |
| Picker, trained: compressed (encoder only, reader frozen) (P4: reading stage (generated questions) first), update 146 of 292 | 90.9 | 80.5 | 83.1 |
| Picker, trained: compressed (encoder only, reader frozen) (P4: reading stage (generated questions) first), update 219 of 292 | 90.9 | 77.7 | 81.8 |
| Picker, trained: compressed (encoder only, reader frozen) (P4: reading stage (generated questions) first), final, update 292 | 90.7 | 79.3 | 83.8 |

Pairs on Mixed (per-problem difference; problem bootstrap 95 % CI; W/L problems; sign-test p):

| pair | Mixed |
|---|---|
| Trained picker (compressed), update 219 of 292 − Synthesis (full runs) | +6.8 (+1.8, +11.7; 117/68, p 0.000) |
| Trained picker (compressed), update 219 of 292 − Synthesis (results only) | +4.9 (+0.1, +9.7; 111/70, p 0.003) |
| Trained picker (compressed), update 219 of 292 − Synthesis (results + summary) | +5.0 (-0.1, +9.9; 100/71, p 0.032) |
| Trained picker (compressed), update 219 of 292 − Majority vote | +16.6 (+11.2, +21.9; 117/57, p 0.000) |
| Trained picker (compressed), update 219 of 292 − Untuned picker (compressed) | +12.8 (+9.6, +15.9; 176/54, p 0.000) |
| Trained picker (compressed), update 219 of 292 − Untuned picker (full runs) | +19.5 (+14.5, +24.3; 213/62, p 0.000) |
| Trained picker (compressed), update 219 of 292 − Trained picker (full runs), final, update 292 | -4.8 (-8.4, -1.2; 43/63, p 0.065) |
| Trained picker (compressed), update 219 of 292 − Trained picker (results only), update 73 of 292 | +0.2 (-3.4, +3.8; 52/50, p 0.921) |
| Trained picker (compressed), update 219 of 292 − Trained picker (compressed, stage-1), update 73 of 292 | -2.6 (-5.7, +0.5; 62/65, p 0.859) |
| Trained picker (full runs), final, update 292 − Synthesis (full runs) | +11.5 (+7.4, +15.8; 120/47, p 0.000) |
| Trained picker (compressed, stage-1), update 73 of 292 − Synthesis (full runs) | +9.3 (+5.2, +13.5; 119/61, p 0.000) |
| Trained picker (results only), update 73 of 292 − Synthesis (full runs) | +6.5 (+2.0, +11.0; 111/63, p 0.000) |
| Trained picker (compressed), update 73 of 292 − Synthesis (full runs) | +4.3 (-0.2, +8.7; 111/87, p 0.102) |
| Trained picker (compressed), update 73 of 292 − Synthesis (results only) | +2.4 (-2.0, +6.8; 101/92, p 0.565) |
| Trained picker (compressed), update 73 of 292 − Untuned picker (compressed) | +10.4 (+7.6, +13.1; 165/62, p 0.000) |
| Trained picker (compressed), update 73 of 292 − Trained picker (compressed, stage-1), update 73 of 292 | -5.0 (-7.8, -2.3; 52/87, p 0.004) |
| Trained picker (compressed), update 73 of 292 − Trained picker (results only), update 73 of 292 | -2.2 (-4.7, +0.3; 35/73, p 0.000) |
| Untuned picker (compressed) − Synthesis (full runs) | -6.0 (-10.0, -2.1; 102/165, p 0.000) |
| Synthesis (results only) − Synthesis (full runs) | +1.9 (-1.0, +4.9; 75/64, p 0.396) |
| Untuned picker (compressed) − Synthesis (results only) | -7.9 (-11.8, -4.0; 96/175, p 0.000) |
| Untuned picker (compressed) − Untuned picker (full runs) | +6.7 (+2.5, +10.7; 154/116, p 0.024) |
| Untuned picker (compressed) − Untuned picker (compressed, stage-1) | +6.5 (+2.5, +10.5; 168/107, p 0.000) |
| Synthesis (results + summary) − Synthesis (full runs) | +1.8 (-0.9, +4.4; 74/46, p 0.013) |
| Untuned picker (full runs) − Synthesis (full runs) | -12.7 (-16.4, -9.0; 77/190, p 0.000) |
| Untuned picker (results only) − Synthesis (full runs) | -14.2 (-19.4, -8.7; 88/147, p 0.000) |
| Untuned picker (compressed, stage-1) − Synthesis (full runs) | -12.6 (-16.2, -8.8; 79/203, p 0.000) |
| Untuned picker (compressed, stage-1) − Untuned picker (full runs) | +0.1 (-2.2, +2.4; 98/97, p 1.000) |
| Trained picker (results only), update 146 of 292 − Synthesis (full runs) | +5.2 (+0.2, +10.3; 120/74, p 0.001) |
| Trained picker (results only), update 219 of 292 − Synthesis (full runs) | +3.9 (-1.1, +9.0; 118/83, p 0.016) |
| Trained picker (results only), final, update 292 − Synthesis (full runs) | +4.3 (-0.8, +9.4; 116/81, p 0.015) |
| Synthesis (full runs) − Majority vote | +9.8 (+5.4, +14.2; 101/68, p 0.014) |
| Trained picker (compressed, P2 (r 1/5)), update 73 of 292 − Trained picker (compressed), update 219 of 292 | -1.5 (-4.7, +1.7; 47/59, p 0.285) |
| Trained picker (compressed, P2 (r 1/5)), update 73 of 292 − Trained picker (compressed), update 73 of 292 | +0.9 (-0.9, +2.7; 59/42, p 0.111) |
| Trained picker (compressed, P2 (r 1/5)), update 146 of 292 − Trained picker (compressed), update 219 of 292 | +1.6 (-0.9, +4.3; 43/50, p 0.534) |
| Trained picker (compressed, P2 (r 1/5)), update 146 of 292 − Trained picker (compressed), update 146 of 292 | +2.9 (+0.2, +5.7; 47/37, p 0.326) |
| Trained picker (compressed, P2 (r 1/5)), update 219 of 292 − Trained picker (compressed), update 219 of 292 | +0.6 (-2.1, +3.5; 44/46, p 0.916) |
| Trained picker (compressed, P2 (r 1/5)), final, update 292 − Trained picker (compressed), update 219 of 292 | +1.4 (-1.3, +4.1; 41/38, p 0.822) |
| Trained picker (compressed, P2 (r 1/5)), final, update 292 − Trained picker (compressed), final, update 292 | +1.5 (-1.2, +4.1; 34/29, p 0.615) |
| Trained picker (compressed, P5 (reading mix)), update 73 of 292 − Trained picker (compressed), update 219 of 292 | -12.3 (-16.6, -7.9; 65/156, p 0.000) |
| Trained picker (compressed, P5 (reading mix)), update 73 of 292 − Trained picker (compressed), update 73 of 292 | -9.9 (-13.3, -6.4; 58/147, p 0.000) |
| Trained picker (compressed, P5 (reading mix)), update 146 of 292 − Trained picker (compressed), update 219 of 292 | -0.9 (-3.3, +1.8; 43/57, p 0.193) |
| Trained picker (compressed, P5 (reading mix)), update 146 of 292 − Trained picker (compressed), update 146 of 292 | +0.4 (-2.4, +3.3; 52/51, p 1.000) |
| Trained picker (compressed, P5 (reading mix)), update 219 of 292 − Trained picker (compressed), update 219 of 292 | +0.2 (-2.3, +2.8; 39/36, p 0.818) |
| Trained picker (compressed, P5 (reading mix)), final, update 292 − Trained picker (compressed), update 219 of 292 | -1.7 (-4.7, +1.4; 40/44, p 0.744) |
| Trained picker (compressed, P5 (reading mix)), final, update 292 − Trained picker (compressed), final, update 292 | -1.6 (-4.7, +1.4; 33/40, p 0.483) |
| Trained picker (compressed, P3 (reading, fixed)), update 73 of 292 − Trained picker (compressed), update 219 of 292 | -2.4 (-6.4, +1.6; 62/79, p 0.178) |
| Trained picker (compressed, P3 (reading, fixed)), update 73 of 292 − Trained picker (compressed), update 73 of 292 | +0.0 (-3.6, +3.7; 75/72, p 0.869) |
| Trained picker (compressed, P3 (reading, fixed)), update 146 of 292 − Trained picker (compressed), update 219 of 292 | +0.9 (-1.7, +3.4; 43/39, p 0.741) |
| Trained picker (compressed, P3 (reading, fixed)), update 146 of 292 − Trained picker (compressed), update 146 of 292 | +2.1 (-1.1, +5.4; 57/43, p 0.193) |
| Trained picker (compressed, P3 (reading, fixed)), update 219 of 292 − Trained picker (compressed), update 219 of 292 | +3.3 (+0.3, +6.4; 57/41, p 0.129) |
| Trained picker (compressed, P3 (reading, fixed)), final, update 292 − Trained picker (compressed), update 219 of 292 | +5.1 (+2.3, +8.0; 60/32, p 0.005) |
| Trained picker (compressed, P3 (reading, fixed)), final, update 292 − Trained picker (compressed), final, update 292 | +5.2 (+2.5, +8.0; 53/24, p 0.001) |
| Trained picker (compressed, P4 (reading, generated)), update 73 of 292 − Trained picker (compressed), update 219 of 292 | -25.3 (-29.1, -21.4; 62/284, p 0.000) |
| Trained picker (compressed, P4 (reading, generated)), update 73 of 292 − Trained picker (compressed), update 73 of 292 | -22.9 (-26.3, -19.3; 58/267, p 0.000) |
| Trained picker (compressed, P4 (reading, generated)), update 146 of 292 − Trained picker (compressed), update 219 of 292 | +3.7 (+0.5, +7.1; 61/42, p 0.076) |
| Trained picker (compressed, P4 (reading, generated)), update 146 of 292 − Trained picker (compressed), update 146 of 292 | +5.0 (+1.6, +8.5; 65/36, p 0.005) |
| Trained picker (compressed, P4 (reading, generated)), update 219 of 292 − Trained picker (compressed), update 219 of 292 | +2.7 (-0.5, +5.9; 53/38, p 0.142) |
| Trained picker (compressed, P4 (reading, generated)), final, update 292 − Trained picker (compressed), update 219 of 292 | +3.4 (+0.5, +6.6; 54/29, p 0.008) |
| Trained picker (compressed, P4 (reading, generated)), final, update 292 − Trained picker (compressed), final, update 292 | +3.5 (+0.5, +6.7; 49/28, p 0.022) |
