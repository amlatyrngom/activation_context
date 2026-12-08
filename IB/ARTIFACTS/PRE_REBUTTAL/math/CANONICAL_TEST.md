# Math canonical test: held-out report (read once)

The held-out canonical test, run once on 2026-12-07 after the user's go-ahead ("Oh we haven't done the held out test yet Okay you can do it now and get back to me with the results"). Nothing was chosen on test: every trained picker is the checkpoint the canonical dev chose (`CANONICAL_DEV.md`), and every arm uses dev's settings and code path.

Frozen test eval set `data/canonical_test.json` (assignment sha256 `34545b76…`; every Mixed problem + 300 at k = 0 + 300 at k = 3). 1709 problems in every row (eval set 1747; 38 are out of every picker arm by the 72k-token guard): k = 0 / 1 / 2 / 3 = 286 / 376 / 748 / 299.
Accuracy in %. Pickers: greedy pick, averaged over the 6 orderings. Synthesis: mean@5. Overall: reweighted to the natural test k mix by band, over all 4,720 problems assigned to test (k = 0 / 1 / 2 / 3 = 543 / 396 / 751 / 3,030). Plain: the plain mean over the 1,709 evaluated problems (the paper's Overall since 2026-12-08).

| Method | What the 9B reads | Trained to pick? | Reader frozen? | Lone right run (k=1, n 376) | 2 of 3 right (k=2, n 748) | Mixed (k=1+2, n 1124) | Overall (n 1709, reweighted) | Overall (n 1709, plain mean) |
|---|---|---|---|---|---|---|---|---|
| Majority vote of the 3 runs | final answers | – | – | 12.2 | 98.4 | 69.5 | 80.9 | 63.2 |
| Random pick | – | – | – | 33.3 | 66.7 | 55.5 | 77.6 | 54.0 |
| Any-of-3 ceiling | – | – | – | 100.0 | 100.0 | 100.0 | 88.5 | 83.3 |
| Synthesis: full runs (K = 5) | full runs | no | yes (untuned) | 52.6 | 88.5 | 76.5 | 82.8 | 68.2 |
| Synthesis: results only (K = 5) | results only | no | yes (untuned) | 56.7 | 87.5 | 77.2 | 82.9 | 68.6 |
| Synthesis: results + summary (K = 5) | results + summary | no | yes (untuned) | 57.3 | 86.3 | 76.6 | 83.0 | 68.3 |
| Picker, untuned: full runs | full runs | no | yes (untuned) | 43.7 | 76.1 | 65.3 | 80.0 | 60.4 |
| Picker, untuned: results only | results only | no | yes (untuned) | 53.9 | 61.2 | 58.8 | 78.5 | 56.2 |
| Picker, untuned: compressed (reconstruction encoder, not trained to pick) | compressed runs | no (encoder = R_math_lcrec_final, trained only to reconstruct runs) | yes (untuned) | 44.1 | 82.5 | 69.7 | 81.0 | 63.3 |
| **Ours (P3): picker, trained: compressed, reading stage (fixed questions) first (encoder only, reader frozen), final** | compressed runs | yes (encoder only) | **yes** | 71.5 | 94.2 | 86.6 | 85.2 | 74.4 |
| Picker, trained: compressed, no reading stage (P0; encoder only, reader frozen), update 219 of 292 | compressed runs | yes (encoder only) | yes | 65.1 | 87.1 | 79.7 | 83.5 | 69.9 |
| Picker, trained: full runs (reader LoRA), final | full runs | yes (reader LoRA) | no | 77.2 | 93.9 | 88.3 | 85.6 | 75.6 |
| Picker, trained: results only (reader LoRA), update 73 of 292 | results only | yes (reader LoRA) | no | 62.7 | 91.9 | 82.2 | 84.1 | 71.5 |

Main row (Ours, P3): reconstruction encoder `R_math_lcrec_final` → reading stage with fixed questions (`M_rd_fixed`, reader frozen) → picker training on the canonical train split (`M_pk_rd_fixed_canon`, final = dev's choice). P0 is the earlier main row without the reading stage (`M_pk_ac_lc_canon`, update 219 = dev's choice). The untuned compressed picker is the reconstruction encoder before any picker training. The reader-LoRA pickers are references, not the bar to beat (results only at update 73 = dev's choice; full runs final = dev's choice).

**Paired differences** (row A minus row B, points; per-problem difference; problem bootstrap 95 % CI; W/L = problems where A is better / worse; sign-test p):

| A − B | Mixed | k=1 | k=2 |
|---|---|---|---|
| Ours (P3) − Majority vote | +17.1 (+14.4, +19.7; 303/105, p 0.000) | +59.3 (+54.6, +63.8; 283/33, p 0.000) | -4.2 (-5.8, -2.6; 20/72, p 0.000) |
| Ours (P3) − Random pick | +31.1 (+29.3, +32.8; 965/128, p 0.000) | +38.2 (+34.0, +42.3; 275/87, p 0.000) | +27.5 (+26.0, +28.9; 690/41, p 0.000) |
| Ours (P3) − Any-of-3 | -13.4 (-15.3, -11.6; 0/214, p 0.000) | -28.5 (-32.7, -24.3; 0/141, p 0.000) | -5.8 (-7.3, -4.4; 0/73, p 0.000) |
| Ours (P3) − Synthesis (full runs) | +10.1 (+7.6, +12.6; 335/146, p 0.000) | +18.9 (+13.2, +24.8; 178/81, p 0.000) | +5.7 (+3.3, +8.0; 157/65, p 0.000) |
| Ours (P3) − Synthesis (results only) | +9.4 (+6.9, +12.0; 333/158, p 0.000) | +14.8 (+8.7, +20.9; 164/96, p 0.000) | +6.7 (+4.3, +9.1; 169/62, p 0.000) |
| Ours (P3) − Synthesis (results + summary) | +10.0 (+7.3, +12.6; 310/157, p 0.000) | +14.2 (+8.0, +20.5; 158/92, p 0.000) | +7.8 (+5.3, +10.4; 152/65, p 0.000) |
| Ours (P3) − Untuned picker (full runs) | +21.3 (+18.9, +23.7; 646/133, p 0.000) | +27.8 (+22.7, +33.1; 239/81, p 0.000) | +18.1 (+15.7, +20.5; 407/52, p 0.000) |
| Ours (P3) − Untuned picker (results only) | +27.8 (+24.9, +30.7; 555/119, p 0.000) | +17.6 (+12.1, +23.2; 178/78, p 0.000) | +33.0 (+29.7, +36.3; 377/41, p 0.000) |
| Ours (P3) − Untuned picker (compressed) | +16.9 (+15.1, +18.7; 570/114, p 0.000) | +27.3 (+23.4, +31.4; 259/68, p 0.000) | +11.7 (+9.9, +13.4; 311/46, p 0.000) |
| Ours (P3) − P0 (no reading stage) | +6.9 (+4.9, +8.8; 202/85, p 0.000) | +6.4 (+2.3, +10.5; 95/49, p 0.000) | +7.1 (+5.0, +9.2; 107/36, p 0.000) |
| Ours (P3) − Trained picker (full runs, reader LoRA) | -1.7 (-3.1, -0.3; 95/119, p 0.116) | -5.7 (-9.0, -2.5; 49/75, p 0.024) | +0.3 (-1.0, +1.7; 46/44, p 0.916) |
| Ours (P3) − Trained picker (results only, reader LoRA) | +4.4 (+2.7, +6.3; 177/107, p 0.000) | +8.8 (+4.8, +12.7; 102/57, p 0.000) | +2.3 (+0.5, +4.1; 75/50, p 0.031) |
| P0 (no reading stage) − Synthesis (full runs) | +3.3 (+0.5, +6.1; 311/227, p 0.000) | +12.5 (+6.3, +18.9; 160/107, p 0.001) | -1.4 (-4.2, +1.5; 151/120, p 0.068) |
| P0 (no reading stage) − Synthesis (results only) | +2.6 (-0.2, +5.4; 309/223, p 0.000) | +8.4 (+2.0, +14.8; 153/106, p 0.004) | -0.3 (-3.1, +2.4; 156/117, p 0.021) |
| P0 (no reading stage) − Synthesis (results + summary) | +3.1 (+0.2, +6.1; 287/227, p 0.009) | +7.8 (+1.3, +14.4; 144/111, p 0.045) | +0.8 (-2.2, +3.7; 143/116, p 0.106) |

**Completeness** (checked before anything is written; any gap or failed row stops the report): picker arms hold all 6 orderings of every eval problem except the 72k-token guard's 38 (listed in the frozen picker items' build report), synthesis arms all eval problems × 5 seeds; 0 failed / empty rows everywhere.

| Method | Unit | Expected | Got | Errors / empty | Length-capped | Guard-excluded problems |
|---|---|---|---|---|---|---|
| Synthesis (full runs) | generations (problem × seed) | 8,735 | 8,735 | 0 / 0 | 1 | 0 |
| Synthesis (results only) | generations (problem × seed) | 8,735 | 8,735 | 0 / 0 | 129 | 0 |
| Synthesis (results + summary) | generations (problem × seed) | 8,735 | 8,735 | 0 / 0 | 5 | 0 |
| Untuned picker (full runs) | picks (problem × ordering) | 10,254 | 10,254 | 0 | – | 38 |
| Untuned picker (results only) | picks (problem × ordering) | 10,254 | 10,254 | 0 | – | 38 |
| Untuned picker (compressed) | picks (problem × ordering) | 10,254 | 10,254 | 0 | – | 38 |
| Ours (P3) | picks (problem × ordering) | 10,254 | 10,254 | 0 | – | 38 |
| P0 (no reading stage) | picks (problem × ordering) | 10,254 | 10,254 | 0 | – | 38 |
| Trained picker (full runs, reader LoRA) | picks (problem × ordering) | 10,254 | 10,254 | 0 | – | 38 |
| Trained picker (results only, reader LoRA) | picks (problem × ordering) | 10,254 | 10,254 | 0 | – | 38 |

How rows were run (deviations from a single uninterrupted job per row):

- Untuned picker, full runs (pk0_full) was scored in two parts on two machines of the same GPU model, with the same code bundle (math_code_v15), the same command (MATH_PICK_ZERO=1 math_job.sh pick, weights init/M_s1_r10_final, reader LoRA zeroed and checked), bf16 weights (harness default), micro-batch 1, chunks of 48, max_example_tokens 72000, deterministic mode on both parts (no non-deterministic fallback was used). Items 0-5,599 (5,600 picks, in the frozen file order) ran on ORCD (NVIDIA RTX PRO 6000 Blackwell Server Edition, ORCD's standing rq_v1 venv; Slurm job 32091762, preempted 3 times and resumed). Items 5,600-10,253 (4,654 picks) ran on an EC2 g7e.4xlarge spot node (NVIDIA RTX PRO 6000 Blackwell Server Edition, node venv from the bundle's uv.lock). The split was made because CSAIL went into maintenance and the ORCD job would otherwise have been the last row by several hours.
- The ORCD job's cancel came late (by hand at 01:33Z; the watcher missed its threshold), so it also scored positions 5,600-5,615. Those 16 ORCD rows are left out by the split boundary fixed beforehand (the EC2 rows are used). As a cross-machine check, the 16 rows scored on both machines have identical log-probabilities (max |difference| 0.0) and identical picks.
- CSAIL was not used: it went into a cluster-wide maintenance reservation (maintenance_december_7) during the run; its 3 queued picker jobs were cancelled before they started and run on ORCD instead, with the same code and settings.
- Synthesis, results only: each of the 5 seeds ran as two halves of the problem list (h0, h1) on separate EC2 nodes, same model, prompts and sampling settings; the halves are concatenated (every problem appears once per seed, checked above).
- Synthesis rows used the same weights as the dev synthesis rows (init/R_res_rq9fr_final, untuned frozen 9B) on EC2 g7e.4xlarge spot nodes (RTX PRO 6000); spot reclaims resumed from the last S3 snapshot with the same settings (listed under reruns).

Reruns after infrastructure failures (every failed item of the arm rerun with the same settings; a resumed job keeps the rows already written and reruns the rest): Synthesis (results only), job ct_syn_res_s1h0 (seed 1, first half): 0 generations had run; the whole job was relaunched (launch failed before the node started (this host's disk was full at 14:58Z: OSError 28); attempt 2 at 15:00Z ran everything); Synthesis (results only), job ct_syn_res_s1h0 (seed 1, first half): 394 of 874 generations rerun on a new node (480 kept from the last S3 snapshot) (EC2 spot node tC2 reclaimed at ~17:11Z (sky exec exit 255); recreated, same settings, resumed at 17:26Z); Synthesis (full runs), job ct_syn_full_s2: 0 generations rerun (all 1,747 had finished on the node) (the host's log stream of attempt 1 died when this host's disk filled at 14:58Z; the relaunch at 18:42Z found every row done); Synthesis (results only), job ct_syn_res_s1h1 (seed 1, second half): 701 of 873 generations rerun on a new node (172 kept from the last S3 snapshot) (EC2 spot node tC3 reclaimed at ~21:19Z (sky exec exit 255); recreated, same settings, resumed at 21:32Z); Untuned picker, compressed (job ct_pk0_ac_lc, ORCD 32090272): 6750 of 10,254 items scored after the restart (3,504 kept; rows are written only after a chunk finishes) (Slurm preemption on ORCD at 17:32Z; requeued automatically, same node type and settings, resumed at 17:36Z); P0 picker (job ct_pk_ac_lc_u219, ORCD 32090264): 10158 of 10,254 items scored after the restart (96 kept) (Slurm preemption on ORCD at 15:44Z; requeued automatically, same node type and settings, resumed at 15:49Z); Full-runs reader-LoRA picker (job ct_pk_full_final, ORCD 32090266): 8670 of 10,254 items scored after the last restart (1,584 kept) (Slurm preemption on ORCD twice (16:43Z, 17:05Z); requeued automatically, same node type and settings, resumed at 17:11Z); Synthesis (results only), job ct_syn_res_s3h1 (seed 3, second half): 487 of 873 generations rerun on a new node (386 kept from the last S3 snapshot) (EC2 spot node tC3 reclaimed at ~02:41Z (sky exec exit 255); recreated, same settings, resumed at 02:52Z).

**Dev vs test** (dev = `CANONICAL_DEV.md`, 567 common dev problems; the checkpoints were chosen on dev, so dev is slightly optimistic for the trained rows):

| Method | Reader frozen? | Mixed, dev | Mixed, test | k=1, dev | k=1, test | k=2, dev | k=2, test | Overall, dev | Overall, test |
|---|---|---|---|---|---|---|---|---|---|
| Majority vote | – | 65.9 | 69.5 | 10.5 | 12.2 | 98.4 | 98.4 | 76.9 | 80.9 |
| Random pick | – | 54.3 | 55.5 | 33.3 | 33.3 | 66.7 | 66.7 | 74.2 | 77.6 |
| Any-of-3 | – | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 85.1 | 88.5 |
| Synthesis (full runs) | yes (untuned) | 75.7 | 76.5 | 53.6 | 52.6 | 88.7 | 88.5 | 80.1 | 82.8 |
| Synthesis (results only) | yes (untuned) | 77.6 | 77.2 | 56.5 | 56.7 | 90.0 | 87.5 | 80.3 | 82.9 |
| Synthesis (results + summary) | yes (untuned) | 77.5 | 76.6 | 56.5 | 57.3 | 89.8 | 86.3 | 80.6 | 83.0 |
| Untuned picker (full runs) | yes (untuned) | 63.0 | 65.3 | 46.8 | 43.7 | 72.5 | 76.1 | 76.3 | 80.0 |
| Untuned picker (results only) | yes (untuned) | 61.5 | 58.8 | 54.6 | 53.9 | 65.5 | 61.2 | 75.9 | 78.5 |
| Untuned picker (compressed) | yes (untuned) | 69.6 | 69.7 | 50.1 | 44.1 | 81.1 | 82.5 | 77.9 | 81.0 |
| Ours (P3) | **yes** | 87.5 | 86.6 | 80.4 | 71.5 | 91.7 | 94.2 | 82.1 | 85.2 |
| P0 (no reading stage) | yes | 82.4 | 79.7 | 75.5 | 65.1 | 86.5 | 87.1 | 80.9 | 83.5 |
| Trained picker (full runs, reader LoRA) | no | 87.2 | 88.3 | 84.2 | 77.2 | 89.0 | 93.9 | 82.0 | 85.6 |
| Trained picker (results only, reader LoRA) | no | 82.2 | 82.2 | 70.3 | 62.7 | 89.2 | 91.9 | 80.8 | 84.1 |

Mixed by band (k=1+2):

| Method | 7–8 (n 639) | 8.5 (n 379) | ≥ 9 (n 106) |
|---|---|---|---|
| Majority vote | 70.4 | 67.2 | 72.6 |
| Random pick | 55.7 | 54.7 | 57.2 |
| Any-of-3 | 100.0 | 100.0 | 100.0 |
| Synthesis (full runs) | 78.9 | 72.5 | 76.2 |
| Synthesis (results only) | 77.4 | 76.7 | 77.4 |
| Synthesis (results + summary) | 78.1 | 73.8 | 78.1 |
| Untuned picker (full runs) | 66.5 | 63.3 | 64.5 |
| Untuned picker (results only) | 64.7 | 51.9 | 47.3 |
| Untuned picker (compressed) | 68.5 | 69.5 | 77.5 |
| Ours (P3) | 88.4 | 83.1 | 88.4 |
| P0 (no reading stage) | 81.9 | 76.2 | 79.6 |
| Trained picker (full runs, reader LoRA) | 90.1 | 84.7 | 90.3 |
| Trained picker (results only, reader LoRA) | 85.3 | 76.7 | 82.7 |

Majority vote on k=1 gets credit only from ties, split evenly (3 distinct answers → 1/3; an unanswered run plus a disagreement → 1/2), or when math_equal merges a wrong answer with the right one: k=1 credit 0: 246; 0.333: 126; 1: 4 (of 376).

**Leakage asserts** (`recipe/test_leakage.py`, before any test eval; `math_test/leakage.json`): all 4,720 problems assigned to test (1,747 in the eval set, 0 outside the assignment) vs the problems behind each training packet, by task id / normalised question text: (a) picker train, compressed: m_pick_ac_canon (1,168 problems, 7,008 items): 0 / 0; (a) picker train, full runs: m_pick_full_canon (1,168 problems, 7,008 items): 0 / 0; (a) picker train, results only: m_pick_res_canon (1,168 problems, 7,008 items): 0 / 0; (b) reconstruction (R_math_lcrec_final): m_lcrec_v1 (1,500 problems, 4,483 items): 0 / 0; (c) reading stage, fixed questions (P3): m_read_fixed_v1 (5,133 problems, 19,904 items): 0 / 0; the canonical train split (5,222 problems): 0 / 0. All zero: yes.

Synthesis generation, as run (batched vLLM on EC2 RTX PRO 6000 spot nodes; counted over the common problems × 5 seeds, so the length-capped counts here are a subset of the completeness table's, which covers every eval problem): Synthesis (full runs): median 3988 generated tokens, 1 of 8545 length-capped; Synthesis (results only): median 19618 generated tokens, 120 of 8545 length-capped; Synthesis (results + summary): median 7251 generated tokens, 5 of 8545 length-capped.

Picker scoring runs (HF forward, one item = one ordering = one pick; wall seconds over the items scored in the last job; the device differs between rows, so these are not a speed comparison; dev's speed pass stands): Ours (P3): 1.71 s per pick on NVIDIA RTX PRO 6000 Blackwell Server Edition, 10,254 picks, median 1,947 reader input tokens, reader zero True; P0 (no reading stage): 1.72 s per pick on NVIDIA RTX PRO 6000 Blackwell Server Edition, 10,254 picks, median 1,947 reader input tokens, reader zero True; Trained picker (full runs, reader LoRA): 2.30 s per pick on NVIDIA RTX PRO 6000 Blackwell Server Edition, 10,254 picks, median 17,396 reader input tokens, reader zero False; Untuned picker (compressed): 1.62 s per pick on NVIDIA RTX PRO 6000 Blackwell Server Edition, 10,254 picks, median 1,947 reader input tokens, reader zero True; Untuned picker (results only): 0.05 s per pick on NVIDIA RTX PRO 6000 Blackwell Server Edition, 10,254 picks, median 181 reader input tokens, reader zero True; Trained picker (results only, reader LoRA): 0.11 s per pick on NVIDIA RTX PRO 6000 Blackwell Server Edition, 10,254 picks, median 181 reader input tokens, reader zero False.

**Lone right run vs a wrong majority** (`recipe/canon_majority.py --split test`; full output `CANONICAL_TEST_MAJORITY.md`):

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

Run IDs: Ours (P3) = `p3` (pick); P0 (no reading stage) = `p0` (pick); Trained picker (full runs, reader LoRA) = `pk_full` (pick); Untuned picker (compressed) = `pk0_ac_lc` (pick); Untuned picker (results only) = `pk0_res` (pick); Trained picker (results only, reader LoRA) = `pk_res` (pick); Untuned picker (full runs) = `pk0_full` (pick); Synthesis (full runs) = `syn_full` (synth); Synthesis (results only) = `syn_res` (synth); Synthesis (results + summary) = `syn_sumres` (synth).
