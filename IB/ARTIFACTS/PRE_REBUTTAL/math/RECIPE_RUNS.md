# Math synthesis (§3.4) clean recipe: runs log (from 2026-11-17)

The recipe (CLEAN_RECIPES_PLAN §2, §4 and the 2026-11-17 math decision), one linear chain, nothing picked on the test set:

1. **Reconstruction.** Start from the shared FineWeb pair `R_res_rq9fr` (2B encoder → frozen Qwen3.5-9B reader, Hidden Residuals),
   then one pass of **long-context reconstruction on the math training runs** (`M_lcrec`), as compaction did (`compaction/stage1/LCREC.md`).
2. **Stage 1, KL**, one model per ratio (`M_s1_r10`, `M_s1_r5`): reader frozen, encoder 5e-5, warm-up 50, cosine, batch 8, one pass.
   Student = the frozen 9B reading the AC parts of the three solver runs (+ the question and results); teacher = the untuned 9B reading
   the three runs as text (the teacher test's "9B, full runs" arm, same prompt); targets = the teacher's own sampled syntheses.
3. **Stage 2, plain cross-entropy** (`M_s2_r10`, `M_s2_r5`) on the teacher's shortest correct syntheses (of k = 3 per problem, the
   shortest correct one plus any within 1.3×), from the stage-1 final, same trainer settings, one pass.
4. **Hedge** (reader LoRA 2e-5) only if the frozen arm clearly fails on dev; its fair baseline is a text reader LoRA on the same targets.

Code: `math/recipe/`. Data (local): `IB/TMP/PRE_REBUTTAL/math_recipe/`. S3: `pre_rebuttal_20261109/math/recipe/`. Every number below
was read from the file named next to it.

## Choices (and why)

| Choice | What | Why |
|---|---|---|
| Ratios | **1/10** (priority) and **1/5**, one model each | PAPER_CANON §3.4: the paper's M1 used ratio 0.1 only, so 1/10 is the paper's setting; 1/5 is the user's second default. |
| What the encoder reads | each solver run as **the same text the teacher reads** (`render_run`, 40k rule), as one user message: `ac_part([{"role": "user", "content": run_text}], AC, r)` | The student's prompt is then the teacher's prompt with each run's text replaced by its part (asserted per item), and the form is the FineWeb warm-up's passage form. rows = clamp(ceil(encoder tokens × r), 2, 4,096) per run (the paper's "ratio 0.1"). |
| Student prompt | the teacher-test full-runs prompt with each run replaced by its part (same instruction text, same "Final answer: <result>" lines) | Teacher and student differ only in how the runs are represented. |
| Long-context reconstruction | one item per training run (1,500 × 3), r ∈ {1/10, 1/5} drawn per run (seeded), warm-up reconstruction prompt, target = the run text, one pass; held panel = 50 **dev** runs × 2 sizes | Runs are long (rendered: median ≈2.6k, max ≈39k tokens per run) vs FineWeb's 1–2k; compaction showed the FineWeb-only start fails on long inputs. One shared phase for both ratios, as compaction's per-ratio runs share `R_cmp_lcrec`. Held panel from dev so no training material is held out. |
| Teacher samples | 1,500 train problems × seeds 0, 1, 2, plain vLLM, the teacher-test settings (T 1.0, top-p 0.95, top-k 20, min-p 0, presence 1.5, max_tokens 64,000, max_model_len 160,000, bf16 KV); token ids recorded | One generation serves stage 1 (every stopped sample) and stage 2 (selection). |
| Trainer limits | items whose teacher view (prompt + sample) passes 72,000 tokens are dropped and counted | The trainer's guard (compaction's too); 17 of 1,500 training prompts alone pass 72k. |
| Dev evaluation | **one code path for every arm**: the harness's residual vLLM engine and an Agent per request (no tools, one turn); text arms send no part; text prompts asserted token-equal to the teacher test's chat text | The user's fairness rule (same decoding, caps, parser, code path). Scorer = the teacher-test scorer (lenient parse, math-verify). |
| Dev proxy | dev problems' seed-0 teacher synthesis, teacher-forced: NLL under AC (r10 / r5) vs full runs vs results-only; gap closed = (NLL_results − NLL_AC) / (NLL_results − NLL_full) | The cheap in-training panel, like compaction's dev-75 gap closed. |

## Splits (`math_recipe/data/splits.json`, `build_data.py`)

- Train: 1,500 problems (1,000 `tqa_m1_train_v2` at ≥ 8.5 + 500 `tqa_train_solve_v1` DeepMath at 6–9), seeds 0–2 each; k = 0/1/2/3:
  213 / 106 / 237 / 944; single solver 75.82 %, any of 3 85.80 %; full prompt tokens median 11,378, p90 38,949, max 102,333
  (17 over 72k).
- Dev: `tqa_dev_solve_v1`, 200 problems (difficulty 6–9), seeds 0–2; k = 27 / 12 / 28 / 133; single solver 77.83 %, any of 3
  86.50 %; full prompt tokens median 17,325, max 76,799 (4 over 72k).
- Test: dmext 300 + dmhard 300 (task ids and question texts read for the overlap check only).
- Overlap, asserted: 0 shared task ids and 0 shared normalised question texts for every pair of train / dev / dmext / dmhard; 0
  duplicate questions inside a split. The 200 teacher-test problems (all in train) give the same full-prompt chat text (sha256) as
  the teacher test's `prompts.jsonl`: 200 / 200.

## Log

- 2026-11-17 ~21:30Z setup on CPU: splits + prompts (`build_data.py`), teacher sampler (`synth_gen.py`), packet builders
  (`build_packets.py`: lcrec / stage1 / stage2 / panel), proxy (`math_proxy_eval.py`), dev eval (`math_eval.py`, `make_eval_inputs.py`),
  scorer (`score_math.py`), cluster job (`math_job.sh`, `math_gh200_job.sh`), staging (`math_stage.sh`), bundles `math_code_v1/v2`.
- CSAIL at 21:25Z: quanta-h200-1 7/7 GPUs and quanta-gh200-[1-4] 4/4 held by our group's quanta-main jobs (no preemptible job to
  take). ORCD in maintenance until ~02:00Z 2026-11-18; jobs submitted there wait for it.
- Submitted on ORCD (pending until the maintenance ends): `mgen_tr0` 29462890 / `mgen_tr1` 29462916 (teacher samples, train, two
  halves), `mgen_dev` 29462917 (dev, seed 0: the proxy panel's targets), `meval_base_full` 29463530 / `meval_base_results` 29463532
  (dev text baselines through math_eval.py, seeds 0–2).
- 21:42Z the first ORCD jobs started early (maintenance over) and the two train generation halves failed in vLLM's start-up: the
  FlashInfer top-k/top-p sampler JIT-compiles with nvcc, which the node lacks (`logs/mgen_tr0_29462890.out`: "Could not find nvcc").
  Fix (`math_job.sh`): `VLLM_USE_FLASHINFER_SAMPLER=0` for every generation on every cluster (vLLM's PyTorch sampler, same sampling
  parameters; all dev arms and the teacher samples share it) + `module load cuda/13.0.1` on ORCD, the 2026-11-09 ORCD precedent.
  The three jobs that had just started with the old script (29462917, 29463530, 29463532) were cancelled by id and resubmitted.
- Long-context reconstruction packet `m_lcrec_v1` (`packets/m_lcrec_v1/build.json`): 4,483 items of 4,495 requested (5 runs left
  out: the run text holds `</think>`; 12 dropped: student history over 72,000 tokens), r = 0.1 for 2,307 / 0.2 for 2,176, target
  tokens median 2,935 / p90 13,501 / max 35,529, 89 parts clamped at 4,096 rows, **560 updates per pass**; held panel 100 items (50 dev
  runs × r10, r5). Backed up to S3 `math/recipe/packets/m_lcrec_v1/`.
- 21:45–21:47Z submitted on ORCD (mit_preemptable, 1 RTX PRO 6000 each, --requeue, resumable): `M_lcrec` 29464051 (reconstruction,
  sft, reader LR 0, panel every 50, recovery slot every 100); teacher samples `mgen_tr0..3` 29464426 / 29464428 / 29464429 /
  29464436 (train, 4 shards × seeds 0–2), `mgen_dev` 29464437 (dev seed 0, the proxy targets); dev text baselines
  `meval_base_full` 29464438, `meval_base_results` 29464439 (math_eval.py, seeds 0–2). Relay to S3: `math_relay.sh orcd` (every 20 min).
- 22:04Z ORCD started `M_lcrec` and `mgen_tr0..2` (per-user cap 4 GPUs: tr3, dev and the baselines wait). Coordinator: queue the
  long-pole jobs on CSAIL quanta-main as second copies, first to start wins (`math_arbiter.sh`; in-job claim of the run folder /
  gen shard per cluster; separate file systems and S3 prefixes per cluster). CSAIL lesson: `sbatch --export=NIL,VAR=...` jobs are
  held ("user env retrieval failed requeued held") or cancelled by root (test 3099870); plain `--export=NIL` works, so the job
  scripts take `MATH_*=value` as leading arguments. Held copies 3099708 / 3099732 / 3099854 cancelled by id; tr0..2 CSAIL copies
  cancelled (ORCD copies running).
- 22:38Z the GH200 copy of `M_lcrec` (3099930, quanta-gh200-2, fresh aarch64 venv) started training; ORCD's copy (started 22:04Z)
  was at 101 / 560 at the same s/update, so ORCD won and 3099930 was cancelled at 6 / 560.
- `M_lcrec` panel (`runs/M_lcrec/logs/train_29464051.log`, held nll per token r10 / r5): u0 0.2401 / 0.3170, u51 0.0222 / 0.0069,
  u101 0.0212 / 0.0058 (token accuracy 0.9391 → 0.9954).
- 23:10Z–00:28Z teacher samples done (`gen_in/teacher_train/`, 4 × 1,125 = 4,500, all finish stop; `gen_in/teacher_dev/`, 200, seed 0).
  Dev proxy panel `m_dev_panel_v1` (`panel.json`): 196 problems × {r10, r5, none} (4 dropped: teacher view over 72k tokens).
- 00:46Z proxy reference (`proxyref_in/proxy_ref_mdev.json`, `R_res_rq9fr_final`, 588 items): NLL per token full 0.3895, results-only
  0.5623, AC r10 0.5912, AC r5 0.6283 → gap closed r10 −0.167, r5 −0.382 (the FineWeb start is worse than results-only).
- 00:37Z stage-1 packets (`packets/m_s1_r{10,5}_v1/build.json`): 4,431 items of 4,500 each (69 dropped: student history over 72,000
  tokens), 1,478 problems, target tokens median 3,332 / p90 6,889 / max 27,032, **553 updates**; r5: 389 parts clamped at 4,096 rows.
  (Session note: the host-side watcher did not wake this agent; ~4.5 h idle until 05:02Z.)
- 02:05Z `M_lcrec` done (ORCD 29464051; 560 updates, 25.57 s effective per update, peak 63.3 GB). Held panel (100 dev runs) nll per token:

| update | r10 | r5 | all | token accuracy |
|---|---|---|---|---|
| 0 | 0.2401 | 0.3170 | 0.2785 | 0.9391 |
| 101 | 0.0212 | 0.0058 | 0.0135 | 0.9954 |
| 301 | 0.0129 | 0.0023 | 0.0076 | 0.9974 |
| 560 | 0.0074 | 0.0010 | 0.0042 | 0.9986 |

  Final = `init/R_math_lcrec_final` (host copy sha256-checked against ORCD; S3 `math/recipe/init/`), staged on ORCD and CSAIL.
- Dev text baselines (`scores/dev_baselines.json`, math_eval.py, 200 problems × seeds 0–2, the untuned 9B):

| arm | solved % | per seed | generated tokens median / mean | length stops |
|---|---|---|---|---|
| results-only | 81.83 | 81.5 / 82.0 / 82.0 | 13,983 / 16,112 | 3 |
| full runs | 82.33 | 83.0 / 81.5 / 82.5 | 3,021 / 3,480 | 0 |
| single solver | 77.83 | | | |
| majority of 3 | 81.00 | | | |
| any of 3 | 86.50 | | | |

  full − results +0.50 (95 % CI −1.83 to +2.67, sign test p 0.69).
- 05:1xZ stage 1 submitted from `R_math_lcrec_final` (KL, reader frozen, encoder 5e-5, warm-up 50, cosine, batch 8, one pass = 553
  updates; dev panel every 70 updates, recovery slot every 50): ORCD `M_s1_r10` 29502600, `M_s1_r5` 29502601; CSAIL quanta-main
  H200 + GH200 copies (arbiter: first to start wins). `mproxy_lcrec` 29502603 = the gap closed of `M_lcrec` final.
- Stage 1 started 05:20Z (`M_s1_r10`, ORCD 29502600) and 05:27Z (`M_s1_r5`, ORCD 29502601); CSAIL copies cancelled by the arbiter.
  `M_lcrec` final dev proxy (`runs/M_lcrec/proxy/final.json`, math_proxy_eval): NLL per token r10 0.7136 / r5 0.7465, gap closed
  **−0.876 / −1.066** (FineWeb start: −0.167 / −0.382): reconstruction on the runs alone hurt the synthesis proxy; the stage-1 u0
  panels give the same numbers. Stage-1 panels (dev 196, NLL per token; gap closed = (0.5623 − NLL) / (0.5623 − 0.3895)):

| run | update | AC NLL | KL | token accuracy | gap closed |
|---|---|---|---|---|---|
| M_s1_r10 | 0 | 0.7137 | 0.2780 | 0.7919 | −0.876 |
| M_s1_r10 | 71 | 0.4384 | 0.0424 | 0.8492 | 0.717 |
| M_s1_r5 | 0 | 0.7465 | 0.3068 | 0.7867 | −1.066 |
- Stage-2 packets (`packets/m_s2_r{10,5}_v1/build.json`; built on CPU from the same 4,500 teacher samples, before stage 1 ends) match
  the coordinator's stage-2 spec: plain CE on the selected teacher continuations, reader frozen, the stage-1 trainer settings, one pass;
  per training problem only correct samples (finish stop, lenient parse, math-verify = the teacher-test scorer), the shortest plus every
  other within 1.3× its generated tokens; problems without a correct sample dropped; only the 1,500 training problems are read (dev and
  test excluded by the asserted split disjointness). One addition: the trainer's 72,000-token guard drops 26 selected items (14 problems).
  Counts (same for r10 and r5): 3,661 correct samples; 1,265 problems with a correct sample (kept 1 / 2 / 3: 535 / 470 / 260) → 2,255
  selected → **2,229 items, 1,251 problems, 278 updates**, target tokens median **2,800** (p90 5,496, max 22,783). Staged on ORCD and
  CSAIL; S3 `math/recipe/packets/`. Each ratio's stage 2 starts from its own stage-1 final.
- 07:32Z `M_s1_r5` was preempted on ORCD and resumed (requeue) from its update-50 recovery slot (`sync/M_s1_r5.resumes.jsonl`).
- 08:4xZ `M_s1_r5` (29502601) cancelled after two preemptions that both resumed from its u50 slot. Each resume first recomputes an
  unlogged ~18 min baseline panel, then the u71 panel, so ~67 min between preemptions never reached the u100 slot. It was restarted
  fresh as **`M_s1_r5b`** (ORCD 29519172 + CSAIL copies): identical except a recovery slot every 25 updates. Checked against
  `sec45_train.py` (coordinator's question): a resume refuses any argument change except `--seconds` / `--resume-if-possible`, so the
  slot interval cannot change on a resume. There is no launch flag to skip the resume baseline panel (`resume_baseline`, always
  computed and not logged). `--held-panel N` exists but is fixed at the first attempt like every other argument. Both would be code
  changes, so neither was made. Every new run (stage 2, the evals) uses a slot every 25 updates from its first attempt.
- 09:35Z `M_s1_r5b` (29519172) was preempted ~50 min after its start, before its first slot (u0 panel ≈ 18 min + 25 updates), so it
  restarted at 0; cancelled. **`M_s1_r5c`** (ORCD 29522328 + CSAIL H200/GH200 copies): the same training, recovery slot every 20,
  in-training panel = `m_dev_panel64_v1` (64 of the 196 dev panel problems, `random.Random("20261117:panel64")`; ≈ 6 min). Launch
  inputs only, no code change. Its final proxy uses all 196 (`m_dev_panel_v1`), like r10.
- `M_s1_r10` panels: u141 NLL 0.4297 / KL 0.0352 / gap closed 0.767; u211 0.4272 / 0.0323 / 0.782.
- 11:4xZ chain queued on ORCD with `--dependency=afterok` (each stage-1 job ends with its final proxy on all 196 dev problems):
  `M_s1_r10` 29502600 → dev eval `meval_s1_r10` 29531213 (ac_r10, seeds 0–2) + stage 2 `M_s2_r10` 29531284 (sft, 278 updates, slot every
  20, in-training panel m_dev_panel64_v1) → `meval_s2_r10`; `M_s1_r5c` 29522328 → `meval_s1_r5` 29531292 + `M_s2_r5` 29531295 →
  `meval_s2_r5`. Stage 2 reads `init/M_s1_r{10,5c}_final` = links to the stage-1 run's `ckpt/final` (only read after afterok).
  Panels: r10 u281 gap closed 0.797, u351 0.801 (196); r5c u71 0.782 (64-problem subset vs its own references
  `scores/panel64_reference.json`: results-only 0.5659, full 0.3776).
- 15:27Z **`M_s1_r10` done** (ORCD 29502600; 553 updates, 64.1 s effective / 42.5 s median per update, peak 60.4 GB; no preemption).
  Final dev proxy (`runs/M_s1_r10/proxy/final.json`, all 196): NLL per token 0.4213, KL 0.0275, **gap closed 0.816** (FineWeb start
  −0.167, `M_lcrec` −0.876). Panels (196): u71 0.717, u141 0.767, u211 0.782, u281 0.797, u351 0.801, u421 0.810, u491 0.815,
  u553 0.816. `M_s1_r5c` (64 subset): u141 0.824, u211 0.846, u281 0.853.
- 15:39Z `M_s2_r10` started (ORCD 29531284, afterok). The dev eval `meval_s1_r10` (29531213) failed: CUDA OOM in the AC encode. The
  harness lowers the engine share by 0.1 for the AC side model (0.9 → 0.8 = 76 GB of 95), and the 2B encoder needed more than the
  remaining ~18 GB. Fix: `math_eval.py --gpu-memory-utilization` (bundle `math_code_v3`, `MATH_GPU_UTIL=0.75` → 0.65 effective). That is
  the engine's memory share only (KV-cache room); decoding, caps, parser and code path are unchanged from the text baselines (which ran
  at 0.8 effective). All four dev evals resubmitted on v3: `meval_s1_r10` 29547300, `meval_s1_r5` 29547301 (afterok r5c),
  `meval_s2_r10` 29547302 (afterok 29531284), `meval_s2_r5` 29547303 (afterok 29531295); the old 29531292/29531298/29531302 cancelled.
- 16:10Z the v3 retry of `meval_s1_r10` (29547300) aborted ("malloc(): unsorted double linked list corrupted"). The log shows 7
  concurrent "side_base - Moving model to cuda": the 96 request threads all triggered the harness's lazy first load of the 2B encoder at
  once. That race was also the real cause of the first OOM (18.4 GB = several encoder copies). Fix (`math_eval.py`, bundle
  `math_code_v4`): an AC arm runs its first request alone, then the thread pool. Once loaded, `model_to_device` returns early, so later
  requests do not reload. All dev evals resubmitted on v4 (`MATH_GPU_UTIL=0.75` kept): `meval_s1_r10` ORCD 29550751 (running 16:46Z) +
  CSAIL H200 copy 3117360 (`init/M_s1_r10_final` relayed ORCD → host → CSAIL, sha256-checked; arbiter: ORCD started first),
  `meval_s1_r5` 29550752, `meval_s2_r10` 29550754, `meval_s2_r5` 29550755 (afterok as before); v3 29547301–03 cancelled.
- Panels: `M_s1_r5c` u351 (64) NLL 0.4035, KL 0.0227, gap closed 0.862. `M_s2_r10` (stage 2, sft; 64-subset panel scored on the
  teacher's seed-0 dev syntheses) u0 NLL 0.4123 (gap 0.818), u70 0.4015 (gap 0.875).
- 17:21–17:23Z **ORCD scratch quota full** (per-user ≈1.0 TB, invisible to df; ROOT_CANON "Quotas you cannot see"): `M_s1_r5c` died
  writing its u400 slot, `M_s2_r10` its u140 slot, `meval_s1_r10` 29552238 at vLLM's compile-cache write; the afterok dependents
  were dropped. Cleanup (rm of my own items): every per-job JIT cache under `math1/cache/`, the abandoned `runs/M_s1_r5`,
  `runs/M_s1_r5b` (slots on S3 via the relay). Usage job 29554981 (`orcd_usage_job.sh`, CPU sbatch): scratch total **796 GB**
  (activation 731, hf 41, venvs 9) → ≈200 GB headroom; published slots intact: `M_s1_r5c` u380 and `M_s2_r10` u120 (record =
  directory, every .pt / .safetensors loads). From now on the jobs keep their JIT/compile caches on node-local `/tmp` (removed at
  exit), training included. Resumed with identical arguments: `M_s1_r5c` 29555707, `M_s2_r10` 29555708; `M_s2_r5` 29555709
  (afterok r5c); evals (v4, util 0.75, concurrency 32 for r10 / 24 for r5): `meval_s1_r10` 29555711 (+ CSAIL H200 copy 3117645),
  `meval_s1_r5` 29555721, `meval_s2_r10` 29555727, `meval_s2_r5` 29555736. Earlier eval tries: 29550751 OOMed after 29 rows at
  concurrency 96: the AC rows and deltas of in-flight requests sit on the GPU, hence the concurrency cap.
- 17:58Z `meval_s1_r10` 29555711 OOMed again in the AC encode after 4 more rows (33 in the file; the encoder process held 28.8 GiB
  allocated, the engine 62.29 GiB). 18:28Z all evals were resubmitted on v4 with `MATH_GPU_UTIL=0.55` (0.45 effective) and concurrency 16
  (r10) / 12 (r5): `meval_s1_r10` 29559462 (CSAIL H200 copy 3118211 cancelled by the arbiter, ORCD started first), `meval_s1_r5`
  29559463, `meval_s2_r10` 29559464, `meval_s2_r5` 29559465 (afterok as before). By 19:00Z 29559462 had 337/600 rows and no OOM.
- 18:40Z **leak check** (the coordinator suspected a leak in the encoder process). `math_eval.py` (bundle `math_code_v5`) logs this
  process's CUDA memory after every finished request to `<out>/mem.jsonl`: allocated, reserved and the peak since the last record.
  `--mem-census` adds a gc census of the live CUDA tensors. New knobs: `--encode-batch-tokens` (the AC model's
  `encode_batch_max_tokens`, default 65,536) and `--empty-cache-every`. Two ORCD runs on `M_s1_r10` final, 10 dev problems x 3 seeds,
  max_tokens 1,024, util 0.55, concurrency 16 (`eval/memtest_r10*`, not part of any result):
  - default (29559833): allocated after request 1 5.697 GiB, after request 30 5.890 GiB. In between it rose to 9.4 GiB at most and
    fell back. The census shows the extra was the fp32 rows and deltas of the last encode batch (e.g. (2459, 4096) float32 x 9),
    which the encode-queue thread references until its next batch. Peak 22.17 GiB (one encode batch); reserved grew to 24.72 GiB
    and stayed there (caching allocator).
  - encode budget 32,000 + empty_cache after every request (29559834): allocated 5.697 → 5.721 GiB; at most 14.7 GiB in between;
    peak 18.13 GiB; reserved 15.64 GiB at most, back to 5.93 GiB.
  - Verdict: **no per-request growth** (+0.19 GiB over 30 requests in the default run, ≈6 MiB per request; +0.02 GiB with the fix).
    Memory returns to the baseline once the encodes are done. The OOMs came from per-encode-batch peaks: a padded multi-input batch
    up to 65,536 side tokens, plus the previous batch's GPU outputs still held, plus allocator caching. At 0.65 effective
    utilization this exceeded the ~25 GB the encoder had; at 0.45 effective it fits. The running and queued evals keep v4 at 0.55,
    so every AC arm uses the same settings.
- 19:19Z **dev eval, stage 1 r10** (`meval_s1_r10` 29559462, v4, util 0.55, concurrency 16; 600/600 rows, every finish "stop").
  Scored with `score_math.py` (math-verify, lenient; `scores/dev_s1_r10.json`, and `scores/dev_s1_r10_vs_full.json` with reference full):

  | arm (200 dev problems x 3 seeds) | lenient acc | gen tokens median / mean | prompt tokens max |
  |---|---|---|---|
  | 9B results-only | 81.83% | 13,983 / 16,112 | 496 |
  | 9B full runs (teacher view) | 82.33% | 3,021 / 3,480 | 76,799 |
  | **AC r10, stage 1 (`M_s1_r10`)** | **83.00%** (seeds 83.0 / 83.5 / 82.5) | 3,274 / 3,629 | 7,919 |
  | single solver / majority / any-of-3 | 77.83 / 81.00 / 86.50% | | |

  AC r10 − results +1.17 pts (95% CI −1.00 to +3.33; 18 wins / 11 losses, p 0.26). AC r10 − full +0.67 pts (CI −1.17 to +2.67; 17 / 13,
  p 0.58). AC r10 vs majority 28 / 16 (p 0.096). Gap closed (single → any) 0.596 (full 0.519, results 0.462). The AC arm matches the
  full-runs teacher at about a tenth of its prompt and keeps the teacher's short syntheses (median 3,274 vs results-only 13,983 tokens).
  None of the differences is significant. The frozen arm does not fail, so no reader-LoRA hedge.
- ~20:00Z **`M_s2_r10` done** (ORCD 29555708, 278/278 updates; the resumed segment ran 158 updates in 7,055 s). Final dev proxy
  (`runs/M_s2_r10/proxy/final.json`, all 196): NLL per token 0.4041, KL 0.0486, **gap closed 0.915** (stage 1 `M_s1_r10` 0.816;
  results-only 0.5623, full 0.3895). Its dev eval `meval_s2_r10` 29559464 started on afterok (321/600 rows at 20:35Z).
- 20:49Z **dev eval, stage 2 r10** (`meval_s2_r10` 29559464, v4, util 0.55, concurrency 16; 600/600 rows, all "stop").
  `scores/dev_r10.json`, `dev_r10_vs_full.json` and `dev_r10_s2_vs_s1.json`:

  | arm | lenient acc | gen tokens median / mean |
  |---|---|---|
  | 9B results-only | 81.83% | 13,983 / 16,112 |
  | 9B full runs | 82.33% | 3,021 / 3,480 |
  | AC r10 stage 1 | 83.00% | 3,274 / 3,629 |
  | **AC r10 stage 2** (`M_s2_r10`) | **81.83%** (80.5 / 82.0 / 83.0) | 2,742 / 3,048 |

  Stage 2 − results 0.00 pts (CI −2.50 to +2.67; 15 / 15). Stage 2 − full −0.50 pts (CI −2.33 to +1.50; 11 / 14, p 0.69).
  Stage 2 − stage 1 −1.17 pts (CI −3.00 to +0.67; 9 / 16, p 0.23). Stage 2 shortens the syntheses (median 2,742 vs 3,274 tokens)
  without a significant accuracy change. Its dev proxy improved (0.915 vs 0.816), but dev accuracy did not.
- 21:30Z **goal update** (coordinator, from the user): raise the solve rate on hard problems without a reader LoRA. MVP: AC clearly
  above results-only at ≥9. Two parallel lines:
  - **dev_hard** (`make_dev_hard.py`): `tqa_math_dev_hard_v1`, 180 fresh DeepMath problems (d8.5 80, d9 96, d9.5 4; seed 20261118;
    sample sha256 224ba6de…). 0 shared ids and question texts with train / dev / dmext / dmhard / the teacher test (asserted). Also
    excluded: every DeepMath sample.json, at3, `excluded_tasks_m1`, and 1,456 hard ids scanned in PAPER_TRAJ_QA and the math folders.
    No unused hard problem had solver runs (all 1,063 train ≥8.5 problems are in train), so the 3 × 9B solver runs are being
    generated (`kit/run_tqa_solve_v2.py`, the dmhard setup). They need the Podman sandbox: none on ORCD (probe 29570145), so they run
    on the coordinator's Sky node dvA as sky job 19 (`devhard_launch.sh` / `devhard_solve_node.sh`; S3 mirror every 5 min, resumable).
  - **stage 2 hard8**: 5 more teacher samples (seeds 3–7, same 9B / prompt / sampler / caps) for the 1,063 training problems at ≥8.5
    (`data/tasks_train_ge85.json`: d8.5 791, d9 261, d9.5 10, d10 1). ORCD `mgen_h8_0..3` 29573151 / 29573157 / 29573162 /
    29573164 (bundle `math_code_v6`, nice 1000, two at a time: the r5 chain goes first). Packet `m_s2_hard8_v1` per ratio
    (`build_packets.py stage2 --gen-extra`): ≥8.5 problems select over all 8 samples, the others keep their 3.
- ~21:30Z **`M_s1_r5c` done** (553/553; the resumed segment ran 173 updates in 12,820 s). Final dev proxy (all 196): NLL per token
  0.4117, KL 0.0193, **gap closed 0.871** (r10 stage 1: 0.816). On afterok: `M_s2_r5` 29555709 and `meval_s1_r5` 29559463 started
  ~21:55Z.
- 21:36Z **dev_hard solver runs done** on dvA (sky job 19: 540/540 rows in ~35 min; S3 `math/dev_hard/ROLLOUTS/`). Downloaded into
  `dev_hard/dl_solver/` and built with `build_dev_hard_data.py`: `data/{problems,prompts,eval_inputs}_devhard.jsonl`
  (`devhard_summary.json`). The 0-overlap asserts were re-run on the solver rows. 180 problems, k = 0/1/2/3: 28 / 20 / 28 / 104; single
  solver 71.85%, any-of-3 84.44%. d8.5 (80): single 74.58%, any 85.00%. ≥9 (100): single 69.67%, any 84.00%. Full prompt median 8,786
  tokens, max 89,821.
- 22:00Z dev_hard evals on ORCD (bundle v6, nice 100; seeds 0–2): math_eval `mevh_results` 29574772 and `mevh_full` 29574776
  (R_res_rq9fr pair, as the dev baselines), `mevh_s1_r10` 29574777, `mevh_s2_r10` 29574780, `mevh_s1_r5` 29574856, `mevh_s2_r5`
  29574844 (afterok `M_s2_r5`). AC arms at util 0.55, concurrency 16 (r10) / 12 (r5). Teacher-test path (`synth_gen.py`, plain
  vLLM): `mgenh_tg27` 29574830 (unsloth/Qwen3.8-27B-NVFP4, full) and `mgenh_tg9` 29574828 (9B, full), so 27B − 9B is paired
  within one code path.
- 22:38Z **dev eval, stage 1 r5** (`meval_s1_r5` 29559463, 600/600, all "stop"; `scores/dev_s1_r5.json`, `dev_s1_r5_vs_full.json`):
  **82.67%** (83.0 / 82.5 / 82.5), gen tokens median 3,112 / mean 3,527, prompt max 12,581. r5 − results +0.83 pts (CI −1.17 to
  +3.00; 14 / 9, p 0.40). r5 − full +0.33 pts (CI −1.50 to +2.33; 13 / 11, p 0.84). vs majority 24 / 14 (p 0.14). Gap closed (single →
  any) 0.558. Like r10 stage 1 (83.00), it matches the full-runs teacher on dev.
- ~22:50Z `M_s2_r5` (29555709) was preempted at about u56 and requeued (PENDING, Resources); it resumes from its latest slot.
- 01:30Z **dev_hard results (v1: every arm except 27B and r5 stage 2)**. `devhard_report.py`; per-band score files are `scores/devhard_{all,d8.5,ge9}_vs_{results,full,tg9_full}.json`; the tables are in `scores/devhard_report_v1.md`. Accuracy % (generated tokens median):

  | arm | all (180) | d8.5 (80) | ≥9 (100) | gen median |
  |---|---|---|---|---|
  | single / majority / any-of-3 | 71.85 / 73.33 / 84.44 | 74.58 / 76.25 / 85.00 | 69.67 / 71.00 / 84.00 | |
  | 9B results-only | 76.11 | 80.83 | 72.33 | 18,741 |
  | 9B full runs (math_eval) | 77.78 | 80.83 | 75.33 | 3,384 |
  | 9B full runs (teacher-test path) | 77.41 | 79.58 | 75.67 | 3,496 |
  | AC r10 stage 1 | 76.85 | 80.83 | 73.67 | 3,184 |
  | AC r10 stage 2 | 76.11 | 80.42 | 72.67 | 1,871 |
  | AC r5 stage 1 | 77.59 | 81.25 | 74.67 | 3,209 |

  ≥9, paired diffs (95% CI; W/L): full − results +3.00 (−1.33, +7.67; 21/12, p 0.16). AC r10 s1 − results +1.33 (−2.67, +5.67). AC r10 s2 − results +0.33. AC r5 s1 − results +2.33 (−1.33, +6.00; 17/10, p 0.25). AC r10 s1 − full −1.67 (−5.33, +2.00). AC r5 s1 − full −0.67 (−3.67, +2.00). No difference is significant. On dev_hard ≥9 the AC arms sit between results-only and full runs. Stage 2 (3-sample selection) shortens the syntheses (r10: median 1,871 vs 3,184) and loses about 1 pt at ≥9. The MVP (AC clearly above results-only at ≥9) is not met. 27B full (29589575, ninja fix) and AC r5 s2 are pending. The first two 27B tries failed: HF offline with the model not cached (fetched by 29587304, 22 GB), then ninja missing from PATH.
- ~02:40Z **dev_hard 27B full** (`mgenh_tg27` 29589575, unsloth/Qwen3.8-27B-NVFP4, teacher-test path, 540/540, all "stop";
  `scores/devhard_report_v2.md`): all 79.07% (gen median 2,413), d8.5 82.50%, **≥9 76.33%** (gen median 2,850). Paired vs 9B full
  on the same path (tg9_full): all +1.67 (CI −2.22, +5.56; 37/28, p 0.32), d8.5 +2.92 (−2.50, +8.75; p 0.21), **≥9 +0.67 (−4.67,
  +5.67; 22/20, p 0.88)**. vs results-only: all +2.96 (−0.56, +6.67; 37/21, p 0.048), ≥9 +4.00 (−0.33, +9.00; 23/11, p 0.06).
  Coordinator's bar for 27B RFT targets (27B − 9B full at ≥9: at least +3 with p < 0.1): **not met** (+0.67, p 0.88), so no 27B
  target generation. The 27B is not better than the 9B teacher on dev_hard ≥9; both beat results-only by 3–4 pts there.
- ~03:20Z **`M_s2_r5` done** (278/278; preempted once at about u56 and resumed). Final dev proxy (196): NLL per token 0.3943, KL 0.0408, **gap
  closed 0.972** (r5 stage 1: 0.871; r10 stage 2: 0.915). Its evals `meval_s2_r5` 29559465 (dev) and `mevh_s2_r5` 29574844
  (dev_hard) are now eligible. hard8 teacher samples: 3,942 / 5,315 (shards 0 and 1 done; 2 running; 3 preempted at 543, requeued).
- 04:14Z **dev eval, stage 2 r5** (`meval_s2_r5` 29559465, 600/600, all "stop"; `scores/dev_r5.json`, `dev_r5_vs_full.json`,
  `dev_r5_s2_vs_s1.json`): **81.67%** (81.0 / 82.5 / 81.5), gen median 2,667 / mean 2,918. s2 − results −0.17 (CI −2.33, +2.00; 11 / 12).
  s2 − full −0.67 (−2.50, +1.00; 10 / 14, p 0.54). s2 − s1 −1.00 (−2.33, +0.33; 6 / 12, p 0.24). Same pattern as r10: stage 2
  (3-sample selection) shortens the syntheses and costs about 1 pt (n.s.), although its dev proxy rose to 0.972.
- ~06:10Z **hard8 packets** (all 5,315 seed 3–7 samples landed, sha-checked, S3 `math/recipe/gen_in/teacher_train_s37/`). Built on the host
  with `build_packets.py stage2 --gen-extra` (`packets/<name>/build.json`; SHA256SUMS; S3 `math/recipe/packets/`; staged on ORCD
  `data/packets/`):

  | packet | items (requested) | problems | updates / pass | target median / mean |
  |---|---|---|---|---|
  | `m_s2_r10_v1` (3 samples, baseline) | 2,229 (2,255) | 1,251 | 278 | 2,800 / 3,168.0 |
  | `m_s2_hard8_r10_v1` (shortest rule over 8 samples at ≥8.5) | 3,187 (3,220) | 1,275 | 398 | 2,633 / 3,008.1 |
  | `m_s2_hard8rnd9_r10_v1` (size-matched random correct at ≥9) | 3,187 (3,220) | 1,275 | 398 | 2,786 / 3,226.7 |

  The 33 dropped items have a student history over 72k tokens. Problems with ≥1 correct sample, 3 → 8 samples: ≥9 216 → 225 of 272;
  d8.5 667 → 682 of 791; <8.5 382 of 437 (no extra samples). Random variant (`--random-min-difficulty 9`: k = size of the
  within-1.3× set, drawn without replacement from all correct samples, seeded by task id), ≥9: 225 problems, 608 items, target median
  3,915.5 / mean 4,272.8 vs the shortest rule's 2,656.5 / 3,123.8 on the same problems. `m_s2_hard8_r5_v1` (r 0.2): same 3,187 items
  and target stats. Training (ORCD, bundle v6, init `M_s1_r10_final`, sft, slot every 20): `M_s2h_r10` 29616157 and `M_s2hr_r10`
  29616158; the r5 runs follow after both.
- ~06:30Z **dev_hard AC r5 stage 2** (`mevh_s2_r5` 29574844, 540/540; `scores/devhard_report_v3.md`, every arm): all 75.93% (gen
  median 1,976), d8.5 79.17%, **≥9 73.33%** (gen median 1,512). ≥9 paired: − results +1.00 (CI −2.33, +4.67; 15/12, p 0.70), − full
  −2.00 (−6.33, +2.00; 11/17, p 0.34). r5 stage 1 at ≥9: 74.67. As for r10, stage 2 (3-sample selection) roughly halves the generated
  tokens and loses about 1 pt at ≥9 (n.s.).
- 11:24Z / 11:29Z **`M_s2h_r10` and `M_s2hr_r10` done** (398/398 each, about 4 h 50 min; peak 57.1 GB). u398 held panel (64): NLL per
  token 0.3948 / 0.3942 (u0 0.4123). Final dev proxy (all 196): **gap closed 0.915 (shortest rule) / 0.918 (random at ≥9)**, KL
  per token 0.0477 / 0.0477 (item-mean 0.0511 / 0.0511); 3-sample stage 2 `M_s2_r10`: 0.915, KL per token 0.0486 (item-mean 0.0522)
  [corrected 2026-11-19, see the KL note below]. Evals running / queued: dev `meval_s2h_r10` 29620426,
  `meval_s2hr_r10` 29620428; dev_hard `mevh_s2h_r10` 29620427, `mevh_s2hr_r10` 29620433. r5 (from `M_s1_r5c_final`, nice 200 so the
  r10 evals start first): `M_s2h_r5` 29633624, `M_s2hr_r5` 29633627; evals afterok: dev 29633628 / 29633639, dev_hard 29633637 /
  29633640 (util 0.55, conc 12). A first r5 submission (29633582–29633609) passed `--nice` after the job script; cancelled by id.
- 12:35Z **hard8 r10 evals** (dev: `scores/dev_r10_s2h_vs_s1.json`, `dev_r10_s2hr_vs_s2h.json`; dev_hard: `scores/devhard_report_v4_r10_hard8.md`,
  `devhard_report.py` with `DEVHARD_REFS=results,full,ac_r10_s1`, which rewrites `scores/devhard_<band>_vs_{results,full}.json` with
  these arms; the v3 tables stay in `devhard_report_v3.md`). Accuracy % (gen median); diffs vs r10 stage 1 (95 % CI; W/L, p):

  | arm | dev (200) | dev_hard all (180) | d8.5 (80) | ≥9 (100) | ≥9 − s1 |
  |---|---|---|---|---|---|
  | results-only | 81.83 (13,983) | 76.11 | 80.83 | 72.33 (19,824) | −1.33 (−5.67, +2.67) |
  | 9B full | 82.33 (3,021) | 77.78 | 80.83 | 75.33 (3,349) | +1.67 (−2.00, +5.67) |
  | AC r10 s1 | 83.00 (3,274) | 76.85 | 80.83 | 73.67 (2,947) | — |
  | AC r10 s2 (3 samples) | 81.83 (2,742) | 76.11 | 80.42 | 72.67 (1,461) | −1.00 (−4.67, +2.33) |
  | AC r10 s2 hard8 shortest | 82.17 (2,644) | 76.67 | 80.00 | 74.00 (1,461) | +0.33 (−4.33, +4.67; 16/15) |
  | AC r10 s2 hard8 random ≥9 | 81.83 (2,699) | 77.41 | 81.67 | 74.00 (1,629) | +0.33 (−3.00, +3.67; 12/11) |

  dev − s1: shortest −0.83 (−2.50, +0.83; 8/13, p 0.38), random −1.17 (−2.83, +0.33; 6/13, p 0.17); random − shortest on dev −0.33
  (−1.67, +1.00; p 0.81). ≥9 − results-only: +1.67 for both (shortest −3.33, +6.67; random −2.67, +6.00; p 0.49 / 0.46). hard8 recovers
  the ~1 pt that the 3-sample stage 2 lost at ≥9 (72.67 → 74.00, back to stage-1 level) while keeping its shorter syntheses (gen median
  1,461 / 1,629 vs s1 2,947), but neither variant beats stage 1 or the full-runs teacher; random vs shortest makes no measurable
  difference. MVP (AC clearly above results-only at ≥9) still not met.
- Coordinator decisions (2026-11-19): the math recipe candidate is recon → stage 1 → stage 2 hard8 (shortest rule); random-at-≥9 is
  dropped (no gain). r5 hard8 (both variants) finishes as queued.
- 12:45Z **rationalization (STaR-style) step** (`recipe/build_rat.py`; `data/rat_select.json`). Problems: train, difficulty ≥ 8.5, ≤ 1
  correct of the 8 ordinary teacher samples: **170** (d8.5 118, d9 52; 0 correct 156, 1 correct 14; solver k 0/1/2: 142/18/10); 79
  have binary golds (Yes 45, True 26, No 8). Prompt: the full-runs prompt with one block before the final rule that states the gold
  answer and asks for a self-contained derivation that never refers to it (`RAT_BLOCK`); prompt tokens median 12,347, max 77,981
  (`data/prompts_rat_v1.jsonl`, sha256 e03eeb0e…, S3 `math/recipe/data/`). Generation `mgen_rat` 29637374 (ORCD, bundle v6, the
  9B with the same sampler / caps, seeds 100–103: 680 samples). Kept = stopped, gold reached (teacher-test scorer), leak filter
  passed (`LEAK`, case-insensitive regex on the whole reply, thinking included), then the shortest rule per problem; binary golds are
  counted but left out of the packet (coordinator). Leak filter on the 8,504 ordinary teacher samples of all ≥ 8.5 train problems:
  675 flagged (7.9 %; "expected answer" 423, "ground truth" 127), so it is conservative. The training items keep the ordinary
  student / teacher views (no gold answer); `build_packets.py stage2 --gen-rat` adds them to the hard8 shortest selection.
- 14:02Z **rationalization samples** (`mgen_rat` 29637374, 680/680 in 1 h 12 min; `gen_in/rat_v1`, sha-checked, S3). `build_rat.py filter
  --exclude-binary` (`gen_in/rat_v1_kept_nb/filter.json`): drops wrong answer 444, leak 199, no stop 1; passing 36 samples on 24
  problems: binary 30 on 20 (23 after the shortest rule; out of the packet), **non-binary 6 on 4 → 5 kept items** (d8.5 2, d9 3;
  generated median 1,914). Leak hits on correct samples: "known: " 167, "(given/known/…/expected) answer" 162, "self-contained" 109,
  "ground truth" 86, others ≤ 54; the same filter flags 165 of the 1,360 ordinary samples of these problems. Even with the gold
  stated, 279 of 364 non-binary samples miss it, 219 of them answering Yes/No/True/False: in 69 of the 91 non-binary-gold problems the
  ordinary teacher samples answer yes/no in ≥ 5 of 8 (gold 'f(x) = x', 'e^{O(N)}', '0' for "determine whether Ext^1 = 0" …). The
  ≥ 8.5 "never solved" set is dominated by yes/no questions with object golds (label / format mismatch). dev_hard: 9 of 180 problems
  have a non-binary gold with ≥ 2 of 3 solver answers yes/no (8 of the 28 k = 0 problems). 5 items add < 1 update to hard8: training
  not recommended (sent to the coordinator with options). Packet `m_s2_hard8rat_r10_v1` built on CPU in case.
- Coordinator: rationalization not trained (option i); `m_s2_hard8rat_r10_v1` stays built, unused (3,191 items incl. the 5
  rationalized, 398 updates; SHA256SUMS, S3). Benchmark scoring unchanged (the label question goes to the user).
- 14:22Z **dev_hard sensitivity: label-mismatch problems excluded** (existing outputs only; `scores/labelmismatch.json`: excluded =
  gold not in {Yes, No, True, False} and ≥ 2 of 3 solver answers in that set → 9 of 180 dev_hard problems (d8.5 4, d9 5; 8 with
  k = 0); the same rule finds **13 of 200 dev problems** (all k = 0; d6 3, d6.5 1, d7 1, d7.5 2, d8 5, d9 1)). Tables:
  `scores/devhard_report_v5.md` (standard, every arm, refs results / full / tg9_full / ac_r10_s1) and
  `scores/devhard_report_v5_sensitivity_labelmismatch_excluded.md` (score files `devhard_lmx_*`). ≥ 9, standard (100) → sensitivity
  (95): results 72.33 → 76.14, 9B full 75.33 → 78.95, tg9 full 75.67 → 79.30, 27B 76.33 → 80.35, AC r10 s1 73.67 → 76.49, r10 s2
  72.67 → 75.79, r10 hard8 74.00 → 77.19, r10 hard8 random 74.00 → 76.84, r5 s1 74.67 → 77.89, r5 s2 73.33 → 76.84. The gaps barely
  move: full − results +3.00 → +2.81 (p 0.16 → 0.22), hard8 − results +1.67 → +1.05, r5 s1 − results +2.33 → +1.75; still nothing
  significant.
- 17:38Z / 17:50Z **`M_s2h_r5` and `M_s2hr_r5` done** (398/398 each, wall 19,802 / 19,904 s, peak 62.5 GB). u398 held panel (64): NLL per
  token 0.3832 / 0.3830. Final dev proxy (196, `runs/*/proxy/final.json`): **gap closed 0.975 / 0.975**, KL per token 0.0401 / 0.0408
  (item-mean 0.0432 / 0.0440); 3-sample `M_s2_r5` (same file): 0.972, KL per token 0.0408 (item-mean 0.0437) [corrected, KL note below]. Evals started on afterok: dev 29633628 / 29633639, dev_hard 29633637 / 29633640.
- **KL note (correction, 2026-11-19)**: `runs/<run>/proxy/final.json` holds two KL values: `groups["mdev/<r>"].kl_token` (token-weighted
  KL per token, the field every earlier entry reports as "KL") and `item_mean_kl` (the mean over the 196 items' own KLs). The two
  hard8 entries above first gave `item_mean_kl` as "KL" next to earlier per-token values (M_s2_r5: 0.0408 per token vs 0.0437 item-mean,
  same file, both right). Corrected to per token, item-mean in parentheses. All final proxies (kl_token / item_mean_kl): M_s1_r10 0.0275 /
  0.0294, M_s1_r5c 0.0193 / 0.0208, M_s2_r10 0.0486 / 0.0522, M_s2_r5 0.0408 / 0.0437, M_s2h_r10 0.0477 / 0.0511, M_s2hr_r10 0.0477 /
  0.0511, M_s2h_r5 0.0401 / 0.0432, M_s2hr_r5 0.0408 / 0.0440. Gap closed and NLL per token were not affected.
- 19:26Z **hard8 r5 evals** (dev: `scores/dev_r5_s2h_vs_s1.json`, `dev_r5_s2hr_vs_s2h.json`; dev_hard: `scores/devhard_report_v6.md`
  and `devhard_report_v6_sensitivity_labelmismatch_excluded.md`, refs results / full / ac_r10_s1 / ac_r5_s1; two relay copies lagged
  and were pulled directly, all four gen files sha-equal to ORCD). Accuracy % (gen median); paired diffs (95 % CI; W/L, p):

  | arm | dev (200) | dev_hard all | d8.5 | ≥9 (100) | ≥9 − r5 s1 | ≥9, mismatch excluded (95) | − r5 s1 (excl.) |
  |---|---|---|---|---|---|---|---|
  | results-only | 81.83 | 76.11 | 80.83 | 72.33 | −2.33 (−6.00, +1.33; 10/17, p 0.25) | 76.14 | −1.75 |
  | 9B full | 82.33 | 77.78 | 80.83 | 75.33 | +0.67 (−2.00, +3.67) | 78.95 | +1.05 |
  | AC r5 s1 | 82.67 (3,112) | 77.59 | 81.25 | 74.67 (3,129) | — | 77.89 | — |
  | AC r5 s2 (3 samples) | 81.67 (2,667) | 75.93 | 79.17 | 73.33 (1,512) | −1.33 (−4.33, +1.67; 10/14, p 0.54) | 76.84 | −1.05 |
  | AC r5 s2 hard8 shortest | 81.83 (2,685) | 75.37 | 80.42 | **71.33** (1,684) | **−3.33 (−6.33, −0.67; 8/18, p 0.08)** | 74.39 | −3.51 (−6.67, −0.70; p 0.08) |
  | AC r5 s2 hard8 random ≥9 | 82.33 (2,683) | 77.04 | 80.00 | 74.67 (2,227) | +0.00 (−2.33, +2.33; 8/8, p 1.00) | 77.54 | −0.35 |

  dev − r5 s1: shortest −0.83 (−2.50, +0.67; 7/12, p 0.36), random −0.33 (−1.83, +1.17; 7/9, p 0.80); random − shortest +0.50
  (−0.83, +2.17; p 0.61). dev_hard ≥9, shortest − 9B full −4.00 (−7.33, −1.33; 6/18, p 0.02); random − shortest at ≥9 **+3.33 (+0.33, +6.33;
  16/6, p 0.053)** (`scores/devhard_ge9_r5_s2hr_vs_s2h.json`). At r5 the shortest rule loses ~3 pts at ≥9 against stage 1 (bootstrap CI excludes 0, sign
  test p 0.08), the random variant does not; at r10 both variants scored 74.00. The recipe choice (hard8 shortest) rests on r10 only.
- 19:32Z **Decision (coordinator): the recipe's stage 2 is hard8 random-at-≥ 9** (`m_s2_hard8rnd9_r{10,5}_v1`: below 8.5 the shortest
  correct of 3 + within 1.3×; d8.5 the same rule over 8; ≥ 9 k correct samples drawn at random from all 8, k = the within-1.3× set
  size, seeded by task id). Recipe = recon → stage 1 → this stage 2 (`M_s2hr_r10`, `M_s2hr_r5`); stage 1 stays the accuracy
  reference in every table. Evidence (dev_hard ≥ 9, vs own stage 1): random r10 74.00 vs 73.67 (+0.33, p 1.00), r5 74.67 vs 74.67
  (+0.00, p 1.00); shortest r10 74.00 (+0.33), r5 71.33 (−3.33, CI −6.33 to −0.67, p 0.08); ≥ 9 generated median cut 2,947 → 1,629
  (r10, −45 %), 3,129 → 2,227 (r5, −29 %). Summary: `recipe/RECIPE_SUMMARY.md`; tables from `recipe/recipe_summary_tables.py`
  (`scores/recipe_summary_tables.md`; dev scores `scores/summary_dev_{std,lmx}_vs_*.json`, dev sensitivity subset
  `scores/problems_dev_labelmismatch_excl.jsonl`, 187 problems). GPU-h (sacct, incl. preempted segments): teacher samples 4.71 + dev 0.37,
  recon 4.03, stage 1 r10 10.23 / r5 11.34 (+3.58 abandoned r5 starts), hard8 samples 5.46, stage 2 r10 4.91 / r5 5.68; dropped arms:
  hard8 shortest 4.86 / 5.66, rationalization generation 1.19. No new GPU work; test sets untouched.
- 2026-11-19 **dev_hard v2** (user request via the coordinator: a larger ≥ 9 pool so 2–3 pt differences can become significant;
  train / test untouched). `make_dev_hard.py --id tqa_math_dev_hard_v2 --count-9 300 --count-85 0 --seed 20261119` with v1's own
  exclusions + v1's sample.json (`--used`, and the new `--protect`: excluded and asserted disjoint like the splits). Untouched before the
  draw: ≥ 9 944 ids, d8.5 2,808. Drawn 300 (d9 284, d9.5 16; no yes/no filtering); 0 shared ids / texts with train, dev, dmext, dmhard,
  the teacher test and v1 (asserted at the draw and again on the solver rows). sample.json sha256 0de2117b…. Solver runs on dvA (sky,
  1 GPU; `devhard_launch.sh dvA tqa_math_dev_hard_v2 900`): 900/900 at 22:35Z (rollouts sha256 b2405e63…, S3). `build_dev_hard_data.py
  … _v2 problems_devhard.jsonl` → `data/{problems,prompts,eval_inputs}_devhard_v2.jsonl` (prompts c29f340f…, eval inputs 6dadaea8…):
  k = 0/1/2/3: 48 / 32 / 57 / 163; single solver 70.56 %, any of 3 84.00 %; full prompt median 8,167, max 79,277 tokens. ORCD evals
  (bundle v6, nice 100, seeds 0–2, v1's settings): `mevh2_tg27` 29693769, `mevh2_results` 29693774, `mevh2_full` 29693777,
  `mevh2_tg9` 29693778, `mevh2_s1_r10` 29693779, `mevh2_s2hr_r10` 29693781, `mevh2_s1_r5` 29693784, `mevh2_s2hr_r5` 29693785. Report on
  the 400 combined ≥ 9 problems: `recipe/devhard400_report.py`.
- 02:19Z (2026-11-20) **dev_hard v2 evals**: 7 of 8 arms 900/900 (all sha-matched to ORCD); `mevh2_results` still running (477/900 at
  02:19Z, preempted several times). **Report on the 400 at ≥ 9 without results-only** (`DEVHARD400_SKIP=results devhard400_report.py`,
  `scores/devhard400_report_partial.md`, `scores/devhard400/partial_no_results/`; score_math.py unchanged). k 0/1/2/3 = 64/45/74/217;
  single 70.33, majority 73.25, any-of-3 84.00. Accuracy: 9B full 76.08, tg9 full 75.08, **tg27 full 78.33**, AC r10 s1 74.25, r10 s2hr
  75.17, r5 s1 75.33, r5 s2hr 75.33. Paired: **tg27 − tg9 +3.25 (CI +0.67, +5.92; 99/60, p 0.003)**; tg27 − full +2.25 (−0.50, +5.08;
  93/66, p 0.039); full − tg9 +1.00 (n.s.); AC r10 s1 − full −1.83 (−3.50, −0.17; p 0.030); every AC arm within ±1 of tg9 (n.s.).
  yes/no gold (291): full 82.70, tg9 81.90, tg27 85.22 (− tg9 +3.32, CI +0.11, +6.53, p 0.012), AC 81.10–81.79. Other gold (109): full
  58.41, tg9 56.88, tg27 59.94 (− tg9 +3.06, CI −1.22, +7.03, p 0.12), AC 55.96–58.41. Sensitivity, label-mismatch problems excluded
  (373): full 81.50, tg9 80.43, tg27 84.00 (− tg9 +3.57, CI +0.80, +6.43, p 0.002), AC 79.36–80.52. v2 k = 3 problems where tg27 misses
  the gold in all 3 seeds: 2 (d9-16111: gold 0, tg27 Yes ×3; d9-42822: gold Yes, tg27 No ×3), `partial_no_results/tg27_k3_allwrong_v2.json`.
  The coordinator's 27B bar (tg27 − tg9 at ≥ 9 ≥ +3 with p < 0.1) is met on the 400 (on v1's 100 alone it was +0.67).
- 02:28Z **27B stage-2 targets** (coordinator, after the bar above). CPU checks: for all 1,063 train ≥ 8.5 prompts the 27B template
  (`enable_thinking`, `reasoning_effort="medium"`) renders the same chat text as the 9B, and the stored prompt ids match; the two
  tokenizers have identical vocabularies (248,077, same added tokens). ORCD `mgen27_0..3` 29718196 / 29718198 / 29718199 / 29718200
  (bundle v6, nice 100, `MATH_MODEL=unsloth/Qwen3.8-27B-NVFP4`, `tasks_train_ge85.json`, `prompts_train.jsonl` full, seeds 0–7, 4
  shards; arm `teacher_train_27b`). Estimate: 8,504 rows ≈ 17–20 GPU-h (9B hard8 3.97 s/row × the 27B's 1.74× on dev_hard v1);
  stage 2 r10 + r5 ≈ 10.6; evals ≈ 6+. Packet: `build_packets.py stage2 --gen-replace` (every ≥ 8.5 problem the 27B covers gets the
  27B's 8 samples in place of all its 9B ones; selection rule and item guard unchanged; no 9B fallback).
- 05:50Z **dev_hard 400 at ≥ 9, full report** (`mevh2_results` 900/900 after several preemptions; pulled directly and sha-matched;
  `devhard400_report.py` → `scores/devhard400_report.md`, `scores/devhard400/`). results-only 75.33 (gen median 20,717); − results:
  9B full +0.75 (−1.25, +2.75; 62/53, p 0.46), tg9 −0.25, **tg27 +3.00 (+0.42, +5.67; 93/57, p 0.004)**, AC r10 s1 −1.08 (p 0.28),
  r10 s2hr −0.17, r5 s1 +0.00, r5 s2hr −0.00 (all n.s.). yes/no gold (291): results 82.36, tg27 +2.86 (p 0.027), AC −0.57 to −1.26.
  Other gold (109): results 56.57, tg27 +3.36 (p 0.071), AC −0.61 to +1.83. Label-mismatch excluded (373): results 80.70, tg27 +3.31
  (+0.36, +6.17; p 0.003), AC −0.18 to −1.34. On v1's 100 alone results-only was 72.33 and full − results +3.00 (p 0.16); on the 400
  that gap is +0.75: the AC arms tie results-only at ≥ 9 (MVP not met) with 6–11× fewer generated tokens; only the 27B separates. The
  CIs are re-drawn per arm set, so they differ from the partial run's by ≤ 0.08.
- 04:37Z `mgen27_3` (29718200), restarted after a preemption on node5202, FAILED at vLLM start (22.62 / 94.97 GiB free: the GPU was
  held by another process); a FAILED exit is not requeued, so it was resubmitted as 29729556 (`--exclude=node5202`), resuming from its 566 rows.
- 07:12Z **27B teacher samples done**: 8,504 / 8,504 (1,063 train ≥ 8.5 problems × seeds 0–7; 8,503 stop, 1 length; all
  unsloth/Qwen3.8-27B-NVFP4); sha-matched to ORCD, `gen_in/teacher_train_27b/` (SHA256SUMS), S3 `math/recipe/gen_in/teacher_train_27b/`.
- 07:31Z **27B stage-2 packets** `m_s2_hard8rnd9_27b_r{10,5}_v1` (`build_packets.py stage2 --gen teacher_train --gen-extra
  teacher_train_s37 --gen-replace teacher_train_27b --random-min-difficulty 9`; SHA256SUMS; S3 `math/recipe/packets/`; staged on ORCD).
  All 1,063 ≥ 8.5 problems take the 27B's 8 samples in place of the 9B's 8 (strict, no 9B fallback; coordinator: keep); < 8.5 keeps its
  9B samples (700 items, identical). Problems with ≥ 1 correct sample, 9B-8 → 27B-8: d8.5 682 → 699 of 791, ≥ 9 225 → 234 of 272;
  correct samples 6,774 → 7,006. Same rule and 72k item guard (31 dropped vs 33): **4,011 items / 501 updates** vs s2hr's 3,187 / 398
  (d8.5 2,549 vs 1,880; ≥ 9 762 vs 607): the 27B's correct samples are shorter and more uniform, so more fall within 1.3× of the shortest.
  Median target 1,732 vs 2,786 (d8.5 1,368 vs 2,619; ≥ 9 2,109 vs 3,923; < 8.5 2,656.5 both); max 30,721 vs 18,513. Coordinator: keep the
  packet as built (more data, same rule); a size-matched control only if a 27B arm beats s2hr or results-only at ≥ 9 with p < 0.1.
  Training (ORCD, bundle v6, same settings as M_s2hr, sft): `M_s2h27_r10` 29744329 (init M_s1_r10_final), `M_s2h27_r5` 29744842 (init
  M_s1_r5c_final); afterok evals (seeds 0–2): `meval_s2h27_r{10,5}` 29744330 / 29744845 (dev), `mevh_s2h27_r{10,5}` 29744333 /
  29744850 (dev_hard v1), `mevh2_s2h27_r{10,5}` 29744336 / 29744851 (dev_hard v2).
- 13:29Z **`M_s2h27_r10` done** (29745015 after 29744329 died at start on node5202: CUDA OOM, another process held 71.80 GiB; the
  afterok evals were auto-cancelled and resubmitted, all with `--exclude=node5202`). 501/501 (last segment 441 updates in 17,672 s,
  39.76 s/update, peak 63.2 GB). Final dev proxy (196): gap closed 0.818, KL per token 0.0562 (item-mean 0.0612) vs `M_s2hr_r10` 0.918 /
  0.0477 (0.0511): the proxy scores the AC against the 9B teacher's syntheses, so a 27B-target model fitting them less well is expected.
- 15:00Z **r10 27B-target evals** (`meval / mevh / mevh2_s2h27_r10` 29745017 / 29745018 / 29745020; sha-matched). Dev
  (`scores/dev_r10_s2h27_vs_*.json`): **82.00 %** (82.5 / 82.0 / 81.5), gen median 1,190 (s2hr 2,699); − results +0.17 (−1.83, +2.17),
  − full −0.33, − s2hr +0.17 (−0.83, +1.33), − s1 −1.00 (−3.00, +0.83; p 0.33). dev_hard 400 at ≥ 9 (`scores/devhard400_s2h27_r10.md`,
  `devhard400_report.py` DEVHARD400_27B=1): **76.58 %** (77.8 / 74.5 / 77.5), gen median 2,266; − results +1.25 (−1.17, +3.67; 77/62,
  p 0.235), − tg9 +1.50 (p 0.133), − tg27 −1.75 (−4.25, +0.75; p 0.106), − s2hr +1.42 (−0.50, +3.42; 63/46, p 0.125). yes/no gold
  (291): 84.54, − results +2.18 (p 0.093), − s2hr +2.75 (+0.23, +5.38; p 0.015), − tg27 −0.69; other gold (109): 55.35, − s2hr −2.14
  (p 0.17), − tg27 −4.59 (p 0.017). Label-mismatch excluded (373): 81.95, − results +1.25, − s2hr +1.61 (p 0.10). The coordinator's
  size-matched-control trigger (≥ 9 vs s2hr or results-only with p < 0.1) is not met on the 400; it is on the yes/no subset only.
- 14:52Z `M_s2h27_r5` training done (501/501; last segment 401 updates, 46.31 s/update, peak 65.4 GB); proxy and evals follow.
- ~16:15Z **host disk full** (root 484G at 100 %): the relay's local mirror of ORCD `runs/` (every run's checkpoint slot) was 80G. The 10
  finished runs' `sync/` were checked file by file against S3 (all present, same sizes) and deleted locally (they stay on ORCD and S3);
  `math_relay.sh` gained `RELAY_DONE_RUNS` (those runs' `sync/` no longer mirrored) and was restarted with it; disk 86 % at 16:23Z.
  `M_s2h27_r5`'s checkpoints are complete on S3 too (verified) and stay local.
- 16:45Z **r5 27B-target evals and the combined report** (`meval / mevh / mevh2_s2h27_r5` 29744845 / 29744850 / 29744851; sha-matched;
  `scores/dev_r5_s2h27_vs_*.json`, `scores/devhard400_s2h27.md`). `M_s2h27_r5` final dev proxy: gap closed 0.869, KL per token 0.0473
  (item-mean 0.0518) vs `M_s2hr_r5` 0.975 / 0.0408 (9B targets: see the r10 note). Dev: **83.33 %** (82.0 / 83.0 / 85.0), gen median
  1,229; − results +1.50 (−0.33, +3.67; 16/7, p 0.093), − full +1.00 (p 0.33), − s2hr +1.00 (−1.00, +3.17; p 0.31), − s1 +0.67 (p 0.50).
  dev_hard 400 at ≥ 9: **75.92 %** (75.8 / 77.2 / 74.8), gen median 2,256; − results +0.58 (−1.75, +2.92; p 0.60), − tg9 +0.83, − tg27
  −2.42 (−4.92, −0.00; p 0.021), − r5 s2hr +0.58 (−1.67, +2.83; p 0.60). yes/no 83.16 (− s2hr +1.49, p 0.26); other 56.57 (− s2hr −1.83,
  p 0.29); label-mismatch excluded 81.14 (− s2hr +0.63). r10 in the same run: 76.58, − results +1.25 (p 0.235), − s2hr +1.42 (p 0.125).
  **Control trigger (all 400, a 27B arm beats s2hr or results-only at ≥ 9 with p < 0.1): not met at either ratio**; no size-matched
  control. 27B targets: accuracy kept or slightly up (n.s.), dev generated tokens halved (median ~1.2k vs ~2.7k), tg27 still 1.75–2.42
  above. GPU-h (sacct, all segments): 27B samples 11.17 (3.25 + 2.56 + 2.59 + 2.77; incl. preempted / failed segments), `M_s2h27_r10`
  5.79 (incl. the 149 s OOM start on node5202), `M_s2h27_r5` 6.98. Recipe switch to 27B targets: coordinator's call.
- 2026-11-20 **Decision (coordinator, significance rule): stage 2 stays on 9B targets** (one teacher, simpler pipeline); 27B-target
  stage 2 is a documented ablation (no significant change at ≥ 9, about half the generated tokens on dev). `RECIPE_SUMMARY.md` updated
  (dev_hard v2 / 400 at ≥ 9 for every arm; 9B full ≈ results-only at ≥ 9 on the 400; the 27B teacher +3; the ablation);
  `recipe_summary_tables.py` now also prints the 400 tables (all / yes/no / other / label-mismatch excluded) and the ablation's dev rows
  → `scores/recipe_summary_tables.md`. No new GPU jobs until the user decides on next steps; test sets untouched.

## Final comparison at ratio 1/10: results + summary (the paper's arm) and seeds 3–4 (2026-11-20)

Coordinator / user task: math reports ratio 1/10 only, stage 2 on 9B targets (s2hr). The final comparison is AC r10 recipe vs
results-only, 9B full runs and **results + summary**, which this recipe had never run. Test sets (dmext / dmhard) untouched, including
the paper's dmhard summary-prompt files (test-set data: not used even as a check).
- 17:20Z **summary prompts** (`recipe/build_sumres_prompts.py`, CPU): the paper's builder (`PAPER_TRAJ_QA/kit/build_summary_prompts.py`,
  unchanged) on an at3-style sync root `sumres/<split>/SYNC` made from the same full solver rows the full-runs arm renders (asserted:
  every run's `render_run` text = the full-runs arm's run). dev 600, dev_hard v1 540, v2 900 prompts; max prompt 36,445 / 35,342 /
  38,754 tokens (under gen_summaries_vllm's 50,000 − 8,192).
- Code: `math_job.sh summ SPLIT` runs `gen_summaries_vllm.py` unchanged (untuned 9B, one 8,192-token turn, fp8 KV, max_model_len
  50,000, resample at seed + 1000 when a turn has no compact call); `math_eval.py` arm `sumres` (text arm, the results arm's sampler and
  caps, prompt ids asserted against the inputs'); `build_sumres_inputs.py` (CPU) builds `data/eval_inputs_<split>_sumres.jsonl` with
  `run_synth1call_v2.build_prompt(..., "synth_summary_result", ...)` unchanged and checks it against the paper builder's own `--dry`
  output; `final_compare_report.py` (mean@K, pass@K, maj@K, paired vs results-only and vs results + summary). Bundle `math_code_v7`.
- 17:22Z summary jobs `msum_dev / msum_devhard / msum_devhard_v2` 29788742 / 29788747 / 29788748 (ORCD, --exclude=node5202).
- 17:27Z seeds 3–4, first job: `ms34_dev_text` 29789241 (dev results + full, seeds 3,4, pair R_res_rq9fr_final, nice 100).
- 17:42–17:54Z **summaries done** (`sumres/<split>/ROLLOUTS/math_sum_<split>_summaries/rollouts.jsonl`, sha-matched to this host, S3
  `math/recipe/sumres/`): dev 600 runs (24 resampled at seed + 1000, 3 still without a summary → the paper's NO_SUMMARY text; median
  467 generated tokens; job 11 min), dev_hard v1 540 (16 / 3; 421), v2 900 (13 / 2; 416.5). fp8 KV ran on the RTX PRO 6000.
- **sumres inputs** (`build_sumres_inputs.py`; `data/eval_inputs_{dev,devhard,devhard_v2}_sumres.jsonl`, S3 `math/recipe/data/`):
  results = the inputs' solver_results; the same builder with synth_result reproduces the results-only text and ids for every
  problem; the first 5 problems' text per split found verbatim in `run_synth1call_v2.py --dry` (the paper's builder) on the same sync
  root and summaries. Prompt tokens median / max: dev 1,194 / 1,735, v1 1,105 / 1,882, v2 1,102 / 1,884.
- Evals (bundle v7, pair R_res_rq9fr_final, arm sumres, the results arm's settings): seeds 0–2 `meval_dev_sumres` 29791350,
  `mevh_sumres` 29791822, `mdevh2_sumres` 29792110; seeds 3–4 (nice 100, folders `*_s34_*`): results + full `ms34_dev_text`
  29789241, `mdevh_s34_text` 29792057, `mdevh2_s34_text` 29792058; s1 / s2hr r10 29792060 / 29792061 (dev), 29792062 / 29792064
  (v1), 29792071 / 29792080 (v2); sumres 29792081 / 29792083 / 29792111. Seeds 3–4 estimate (sacct ElapsedRaw of the seeds 0–2 jobs
  × 2/3): ~8.6 GPU-h for the four old arms + ~4.2 for sumres.
- **Arm J** (coordinator: joint question-aware part at r 0.1; split over 40,960 encoder tokens at a run boundary, because
  max_view_rows 4,096 is structural; each part = task text + its runs' blocks; no problem dropped). `build_packets.py --joint`,
  `make_eval_inputs.py --joint`, `math_eval.py` arm `ac_r10j` (bundle v8). Joint part lengths (Qwen3.5-2B chat template): train
  p50 11,243 / p90 38,823 / p99 73,695 / max 102,198. **Multi-part problems:** train 124 / 1,500 (102 in 2 parts, 22 in 3); dev 25 / 200
  (21 / 4); dev_hard v1 12 / 180 (11 / 1); v2 15 / 300 (12 / 3). Every item and eval part has rows = ceil(0.1 × tokens) (0 clamped).
  Packets (same items as the per-run recipe, same teacher-view drops): `m_s1j_r10_v1` 4,431 items (69 dropped, as m_s1_r10_v1),
  rows per item mean 1,561 vs 1,548; `m_s2j_hard8rnd9_r10_v1` 3,187 items (33 dropped, as m_s2_hard8rnd9_r10_v1). Panels
  `m_dev_panel_j_v1` (196, r10 group only, same item ids and teacher views → teacher_mdev.pt reused), `m_dev_panel64_j_v1` (64).
  Memory smoke `m_s1j_smoke16_v1`: 8 items with 40,639–40,936-token parts + 8 with the most encoder tokens per item within the
  teacher limit; `M_s1j_smoke16` 29791541 (KL from R_math_lcrec_final, 2 updates). Chain (afterok, nice 150): `M_s1j_r10` 29792532 →
  `M_s2j_r10` 29792535 (init `M_s1j_r10_final` links); evals ac_r10j seeds 0–4: s1j 29792537 / 29792539 / 29792542, s2j 29792549 /
  29792551 / 29792552.
- **Arm P** sampling (nice 200): M_s2hr_r10 (ac_r10, the eval sampler) on the 1,063 training problems at ≥ 8.5
  (`data/eval_inputs_train_ge8.5.jsonl`), seeds 0–3 `mP_s2hr_r10_a` 29792553, 4–7 `mP_s2hr_r10_b` 29792877.
- 18:01Z relay restarted (RELAY_DONE_RUNS = the 11 finished runs).
- 19:05Z **J memory smoke** `M_s1j_smoke16` (29791541, COMPLETED 459 s): KL from R_math_lcrec_final on the 16 smoke items; peak
  59.9 GB (M_s1_r10: 60.4 GB), 95.17 s/update median (98.2 / 92.2). 40,960 split kept; the J chain is released.
- 19:30Z **dev results + summary** (`meval_dev_sumres` 29791350, COMPLETED 1,990 s; `scores/final_compare/dev_k3.json`,
  `scores/final_compare_k3.md`): mean@3 **83.33**, pass@3 85.50, maj@3 83.67, gen median 5,384; − results-only +1.50 (−0.17, +3.17;
  15/6, p 0.078); AC r10 recipe − results + summary −1.50 (p 0.093), s1 − results + summary −0.33 (p 0.82). By k (27 / 12 / 28 / 133):
  results 0.0 / 55.6 / 86.9 / 99.7; results + summary 7.4 / 63.9 / 85.7 / 100.0.
- 19:30Z coordinator / user mandate (24–48 h hill-climb at r 0.1, encoders up to 9B allowed). **Arm D**: 16 more 9B full-runs teacher
  samples (seeds 8–23) for the 556 training problems with k ∈ {0, 1, 2} (`data/tasks_train_k012.json`; 213 / 106 / 237; 437 at ≥ 8.5):
  `mgen_d16_0..3` 29801470 / 29801471 / 29801474 / 29801475 (nice 50). `build_packets.py stage2 --gen-focus DIR --focus-k 0,1,2
  --focus-max 8`: those problems keep up to 8 correct samples drawn at random from all their correct samples; the rest the recipe
  rule. **Arm L** (9B encoder): run_qa.harness shares one loaded 9B base when QA4B_SIDE = QA4B_READER (two LoRAs); smoke
  `M_9b_smoke16` 29801522 (fresh AC modules, the 16 J smoke items, KL, nice 50); 4B smoke `M_4b_smoke16` 29793293 (nice 100).
- 20:00–20:25Z **EC2 and CSAIL opened for math** (coordinator). `recipe/math_ec2_launch.sh` (host) / `math_ec2_node.sh` (node): one
  math_job.sh job per SkyPilot spot RTX PRO 6000 node as one sky job; code bundle, math_job.sh and inputs from S3 math/recipe/ (bundle
  sha256 + MANIFEST checked on the node), the run folder mirrored to S3 `math/recipe/cluster/ec2/<kind>/<name>/` every 10 min (optimizer
  included, for spot recovery). Nodes `mL1` (eu-west-2c) and `mJ1` (ap-south-1b); `sky ls` total 3 with dvB. ORCD duplicates cancelled
  by id after squeue: 29801522 (9B smoke), 29792532 / 29792535 (J chain), 29792537 / 29792539 / 29792542 / 29792549 / 29792551 /
  29792552 (J evals; to be resubmitted once the J pairs exist). `M_s1j_r10` runs on mJ1 (init R_math_lcrec_final, KL, held panel64_j).
- 20:12Z 9B smoke `M_9b_smoke16` (mL1) exit 1 in 22 s: `row_head_linear_skip is for unequal side and reader widths` (math_job.sh sets
  SEC45_LINEAR_SKIP=1 for the 2B). Fix: MATH_ENCODER = the reader → SEC45_LINEAR_SKIP=0 (identity skip); commit ce9aaec. Relaunched as
  `M_9b_smoke16b` (20:21Z).
- CSAIL D generation (quanta-h200, --account=quanta, the incident setup): shard 0 `mgen_d16_0` 3138527; shards 1–3 resubmitted
  after the job scripts were re-uploaded (the pre-job check refused them: math_job.sh changed on this host). ORCD copies 29801470–75
  stay queued; the claim-first scheme keeps one copy per shard and the other is cancelled by id when one starts.
- 20:31Z **9B smoke `M_9b_smoke16b` (mL1): does not fit 96 GB.** Update 1 (8 items, 40,639–40,936 encoder tokens) done in 239.2 s
  (2B on the same smoke: 98.2 / 92.2 s), allocator already at the limit; update 2 (8 items, 65,367–69,265 tokens) CUDA OOM (93.26 GiB
  allocated of 94.97) in the encoder's per-layer passage attention. Stage-1 J packet encoder tokens per item: 303 / 4,431 (6.84 %)
  over 40,960, 168 (3.79 %) over 50,000; p95 46,709, p99 58,656, max 69,265. 2B per-run chain for scale: lcrec 14,493 s, s1 36,338 s,
  s2hr 17,243 s. CSAIL quanta nodes all unavailable (h200-1 maint, gh200-1..4 down); D copies there pending (3138526 / 3138527 /
  3138545 / 3138546; duplicate 3138541 cancelled by id). 4B smoke `M_4b_smoke16` moved to mL1 (ORCD 29793293 cancelled by id);
  `math_ec2_launch.sh` forwards MATH_MODELS.
- 20:48Z **4B smoke `M_4b_smoke16` (mL1) fits**: peak 77.3 GB, 179.89 s/update median (188.5 / 171.2; 2B 95.17). Coordinator: run
  **L4** (4B, uncapped) and **L9** (9B, stage-1/2 training items capped at 40,960 total encoder tokens, eval uncapped; past 48 h OK;
  to a CSAIL H200 uncapped if one returns). GPU order: J s1 → D gen / D s2 → L4 → L9 → seeds 3–4 → P (ORCD: seeds 3–4 nice 1000,
  P nice 2500; mevh_sumres stays nice 0).
- `recipe/cap_packet.py` (drops items over the cap, nothing else): `m_s1j_r10_cap41k_v1` 4,128 of 4,431 (303 dropped, 6.84 %; by k
  0/1/2/3 60 / 62 / 94 / 87; k 0/1/2 focus items 216 / 1,599 = 13.5 %, 73 of 534 focus problems; 102 problems lost entirely);
  `m_s2j_hard8rnd9_r10_cap41k_v1` 2,992 of 3,187 (195, 6.12 %; focus 131 / 804 = 16.3 %, 51 of 331). m_lcrec_v1 max 35,533 tokens
  per item: no cap. On S3 packets/.
- 20:5xZ **L4 lcrec** `M_L4_lcrec` on mL1 (fresh 4B AC modules, m_lcrec_v1, sft, held lcrec panel /50, ckpt /25). L9 waits for an
  EC2 slot (`sky ls` = 4 with dvA recreated: dvA, dvB, mJ1, mL1).
- 21:11Z CSAIL quanta-h200-1 back: D shards 0–3 run there (3138526 / 3138527 / 3138545 / 3138546; 139 prompts × 16 seeds = 2,224
  runs for shard 0). The claim is per cluster filesystem, so ORCD had also started shards 1–3: ORCD copies 29801470 / 71 / 74 / 75
  cancelled by id. Progress 21:00Z: J s1 step 40 / 553 (mJ1, ~19–31 s/update); L4 lcrec step 11 / 560 (mL1, ~30 s/update).
  Joint D packet build checked on a 60-problem dry run (`stage2 --joint --gen-focus`, 155 items).
- 21:28Z **400 at ≥ 9, results + summary** (`mevh_sumres` 29791822 COMPLETED 1,300 s, 540 rows, sha 30d8c585…; + devh2_sumres;
  `scores/final_compare/ge9_400_k3.json`, `final_compare_k3.md`): mean@3 75.25, pass@3 79.00, maj@3 76.50, gen median 6,687 (results-only
  75.33 / 80.50 / 76.25, 20,717); − results-only −0.08 (−1.92, +1.75; 49/50, p 1.000), pass −1.50 (p 0.210), maj +0.25 (p 1.000).
  AC r10 recipe − results + summary −0.08 (p 1.000), pass +1.50 (p 0.327); 9B full − results + summary pass +2.75 (+0.75, +4.75;
  14/3, p 0.013). By k (64 / 45 / 74 / 217): results + summary 5.7 / 44.4 / 82.4 / 99.7; results-only 5.7 / 43.0 / 87.8 / 98.3.
- 22:02Z **L4 fresh lcrec flat** (`M_L4_lcrec`, mL1; linear-skip head, least-squares init, fit cosine 0.389 vs the 2B's 0.361): held
  lcrec r10 nll / token 0.440 (u0) → 0.405 (u51) → 0.397 (u101) (2B from its FineWeb pair: 0.240 → 0.022 by u51). Stopped at step 125
  (slot on S3). Coordinator / canon: from-scratch encoders need the reconstruction warm-up → `math_job.sh MATH_RECON=1` (commit
  20e9d27; FineWeb data on S3 `math/recipe/packets/fineweb_recon_v1` with SHA256SUMS). **R_L4_fw** (mL1, 22:05Z) and **R_L9_fw** (new
  node mF1, us-west-2b, 22:10Z; `sky ls` 3 → 4 checked right before; dvA's scheduler stopped by the coordinator): 2,000 × 8 FineWeb
  reconstruction, fresh AC modules. run.json vs R_res_rq9fr: identical except the encoder, ckpt_every 100 (spot), the seconds
  backstop and the loss argparse default (items 16,000 / held 500 / LR 5e-5 / reader 0 / warmup 50 / cosine / micro-batch 2 / seed 0
  / penalty 1.0, 0.25 / res layers all / ac_fields / first updates equal). L9: identity skip (9B = reader width).
- 22:38–22:45Z **D generation done** (CSAIL H200 × 4, 3138526 / 27 / 45 / 46, ~1.3 h each): 8,896 rows = 556 k∈{0,1,2} problems
  × seeds 8–23 (python -I parse; sha-matched; S3 `math/recipe/gen/teacher_train_d16/`). CSAIL pre-job check then refused new jobs
  (`CHANGED after BUILT: venv/.../vllm/transformers_utils/processors/__pycache__`, dir mtime 21:23Z, no file newer than the build):
  coordinator: CSAIL closed (guard untouched; a fresh venv with no bytecode writes only on its go-ahead). Seeds 3–4 text evals stay on ORCD.
- **D packets** (`build_packets.py stage2 --r 0.1 --gen teacher_train --gen-extra teacher_train_s37 --gen-focus teacher_train_d16
  --random-min-difficulty 9`): `m_s2d_r10_v1` 4,914 items (recipe 3,187; 115 dropped over the student-history limit), focus items
  2,646 = 52.6 % (k 0 / 1 / 2: 190 / 650 / 1,806 items; problems with ≥ 1 correct among all 19 samples 36 / 92 / 235 of 213 / 106 / 237),
  target median 3,522 (recipe 2,786), 614 updates. Joint `m_s2jd_r10_v1` (same items; 1,210 / 84 / 13 problems in 1 / 2 / 3 parts) and
  L9's `m_s2jd_r10_cap41k_v1` (4,459; 455 dropped = 9.26 %, k 0/1/2 items 391 / 2,531 = 15.4 %, 54 of 349 focus problems). S3 packets/.
- 23:00Z dvB gone (`sky ls` 3, checked) → node **mD1** (eu-west-2c): **D stage 2** `M_s2d_r10` (init M_s1_r10_final, sft, held panel64
  r10, proxy r10 at the end).
- 2026-11-21 ~00:10Z spot node **mF1 reclaimed** (R_L9_fw at ~step 560): new node **mF2** (ap-south-1b; `sky ls` 3 → 4 checked);
  R_L9_fw restored from S3 and resumed from the update-500 recovery slot (00:37Z). Host watcher (`chain3`) now also flags nodes not UP.
  Progress 00:16Z: J s1 296 / 553, R_L4_fw 897 / 2,000, D s2 79 / 614. ORCD: seeds 3–4 jobs preempted / requeued repeatedly.
- 02:12Z **seeds 3–4 K = 5** (`final_compare_report.py --seeds 0,1,2,3,4` → `scores/final_compare_k5.md`): dev complete (s2h27 ref
  missing); 400 at ≥ 9 complete except 9B full (devh2_s34_text full still running). dev mean / pass / maj@5: results-only 82.20 / 84.50 /
  82.00, results + summary 83.20 / 86.00 / 83.00, 9B full 82.60 / 85.50 / 83.25, s1 83.20 / 87.00 / 83.00, s2hr 82.30 / 85.50 / 82.00
  (no paired difference significant). 400: results-only 75.85 / 81.75 / 76.88, results + summary 75.20 / 80.25 / 76.00, s1 74.85 /
  82.75 / 75.00, s2hr 75.90 / 82.75 / 76.12; s2hr − results-only mean +0.05 (−1.80, +1.85); s1 and s2hr pass@5 vs results + summary
  +2.50 (p 0.021 each); by k 0/1/2/3 s2hr 2.8 / 40.4 / 90.3 / 99.9 vs results-only 5.9 / 46.2 / 88.1 / 98.4. Progress 01:13Z: J s1 350 / 553
  (held 0.415), R_L4_fw 1,200 / 2,000 (held 0.023), R_L9_fw 600 / 2,000 (0.053), D s2 125 / 614 (0.400 at u100). Host watcher `chain4`
  adds: D's dev eval (seeds 0–4) on mD1 once M_s2d_r10's init is published, then J stage-2 recipe M_s2j_r10 on mD1.
- 03:13Z **K = 5 complete on the 400** (9B full seeds 3–4 in): 9B full 76.05 / 82.25 / 76.50 (mean / pass / maj@5; − results-only mean
  +0.20 (−1.55, +1.95); − results + summary pass +2.00 (−0.25, +4.25; p 0.115)); by k 5.3 / 47.6 / 84.6 / 99.9. Only tg27 / s2h27
  reference rows lack seeds 3–4.
- 03:00Z **R_L4_fw done** (u2000 held nll / token 0.0119; 17,452 s) → init published → **M_L4_lcrec_fw** on mL1 (560 updates, ~31 s / update):
  panel 0.217 (u0) → 0.0076 (u51) vs 2B lcrec 0.240 → 0.022 and fresh 4B 0.440 → 0.397: the warm-up fixes the 4B starvation.
  Host chain (`chain5`) queues L4 J stage 1 KL (m_s1j_r10_v1, uncapped, proxy off) on mL1 and L9 J stage 1 (m_s1j_r10_cap41k_v1) on mF2.
- 03:55Z **J stage 1 `M_s1j_r10` done** (553 updates, median 30.56 s / update, effective 48.81, wall 27,268 s = 7.57 GPU-h, peak 59.9 GB);
  init published; chain launched **J + D stage 2 `M_s2jd_r10`** on mJ1 (04:00Z). J s1 pair staged to ORCD (sha256 per file) and its
  ac_r10j evals submitted, seeds 0–4: dev 29889112, devh 29889266, devh2 29889282 (joint inputs). Coordinator 03:40Z: L4 past 48 h OK
  (report real stage-1 s / update after ~25 updates; eval L4 stage-1 final on its own before stage 2); L9 capped stage 1 held until
  the coordinator OKs it (chain marker set). `final_compare_report.py` gains the hill-climb arms (shown once rows exist).
- 04:12Z J s1 dev eval 29889112 **OOMed** in the AC encode after 20 rows (submitted without the AC eval memory settings: engine 76.5 GiB).
  Cancelled 29889266 / 29889282 by id; resubmitted with `MATH_GPU_UTIL=0.45 MATH_EVAL_CONC=16` (the ac_r10j setting): dev 29891521, devh
  29891527, devh2 29891559 (restart skips the rows already written). D's EC2 dev eval in the host chain now sets `MATH_GPU_UTIL=0.55
  MATH_EVAL_CONC=16` (the ac_r10 setting).
- 06:45Z **J stage 1 scored, K = 5** (ac_r10j on the joint inputs, seeds 0–4; ORCD): dev 82.50 / 85.50 / 83.50 (mean / pass / maj@5;
  per-run s1 83.20 / 87.00 / 83.00; − results-only mean +0.30 (−1.60, +2.40)); 400 at ≥ 9 75.05 / 83.00 / 75.62 (s1 74.85 / 82.75 / 75.00;
  − results-only mean −0.80 (−2.65, +1.10); − results + summary pass +2.75 (+0.50, +5.00; p 0.027)); by k 4.4 / 44.4 / 82.4 / 99.7
  (s1 3.8 / 40.9 / 84.1 / 99.7). J s1 ≈ per-run s1. `final_compare_report.py`: hill-arm file list de-duplicated.
- **Arm P packet** `m_s2p_r10_v1` (`build_packets.py stage2 --r 0.1 --onpolicy P_s2hr_r10_{a,b}/gen_ac_r10.jsonl --random-min-difficulty 9`):
  8,504 student samples on the 1,063 train ≥ 8.5 problems; correct-of-8 0: 168, 1–7: 132, 8: 763 → 263 items (5 dropped over the
  student-history limit), 129 problems, 32 updates (< the 50-update warmup). Not trained; asked the coordinator (run / widen / drop).
- R_L9_fw done 05:18Z (u2000, valid; init published) → **M_L9_lcrec_fw** on mF2 (u0 panel 0.224). P sampling done (a 04:20Z, b 05:17Z).
- 06:55Z **Arm P → D + P** (coordinator: drop standalone P; fold its data into D). `build_packets.py` gains `--onpolicy-add FILES`
  (stage 2 with `--gen-focus`): on the student's mixed problems (1–7 of 8 correct) up to `--focus-max` (8) of its correct samples
  drawn at random (D's focus treatment), added to D's items. `m_s2dp_r10_v1` = D's build command + `--onpolicy-add
  P_s2hr_r10_{a,b}`: D's 4,914 items unchanged (same ids, same order; checked) + **580 P items** (590 requested, 10 over the
  student-history limit) on 129 problems (132 mixed; 126 of them already D focus problems; P items by k 0 / 1 / 2 / 3: 46 / 178 / 318 / 38).
  5,494 items, 686 updates, target median 3,596. **Focus share 52.6 % → 56.9 %** (build.json focus items over all; k = 0–2 items or
  P items 56.6 %). Recipe schedule and LR unchanged. SHA256SUMS, S3 `packets/`, staged on ORCD. **`M_s2dp_r10`** (init M_s1_r10_final,
  sft, held panel64 r10, proxy r10) ORCD 29914065 (pending 07:00Z). The standalone P packet `m_s2p_r10_v1` stays unused (S3 only).
- 07:41Z **D stage 2 `M_s2d_r10` done** (614 updates, median 47.16 s / update, effective 50.04, wall 30,863 s = 8.57 GPU-h, peak 60.6 GB;
  held panel64 r10 nll / token 0.4123 → 0.3925). Init published; chain: D dev eval (seeds 0–4) on mD1 (07:51Z), D devh / devh2 evals on
  ORCD 29919355 / 29919372 (ac_r10, util 0.55, conc 16). M_s2dp_r10 running on ORCD since ~07:00Z.
- 08:09Z **L4 lcrec done** (`M_L4_lcrec_fw`: panel 0.2171 → 0.0021 at u560; 18,009 s) → **L4 J stage 1 `M_L4_s1j`** on mL1 (4B,
  m_s1j_r10_v1 uncapped, KL, proxy off; u0 held 0.693 vs 2B J s1 0.660). First 24 updates: mean 56.2 s / update, median 54.6, max 110.2
  (2B J s1 median 30.6): ~10 h with panels → ~18:30Z. Chain `chain8`: then the L4 s1 ac_r10j evals on ORCD (seeds 0–4) and L4 stage 2
  (`M_L4_s2jd`, m_s2jd_r10_v1 uncapped) on mL1.
- 09:48Z **D stage 2 scored, K = 5** (ac_r10; dev on EC2 mD1, devh / devh2 on ORCD): dev 82.30 / 86.00 / 84.00 (mean / pass / maj@5;
  − results-only mean +0.10 (−2.10, +2.30), maj +2.00 (−0.50, +5.00); − s2hr mean −0.00, maj +2.00 (+0.50, +4.00; 4/0, p 0.125));
  400 at ≥ 9 74.85 / 81.50 / 75.38 (− results-only mean −1.00 (−3.10, +1.05; p 0.183); − results + summary −0.35; − s2hr mean −1.05
  (−2.25, +0.10; 56/77, p 0.083), pass −1.25 (−2.50, +0.00); − s1 +0.00); by k 3.4 / 42.7 / 82.7 / 99.9 vs s2hr 2.8 / 40.4 / 90.3 / 99.9.
  D gains slightly on k = 0 / 1 and loses k = 2. Paired J s1 − s1: dev mean −0.70 (−1.80, +0.30), 400 +0.20 (−1.05, +1.55)
  (scratchpad `pair_vs.py`, final_compare_report's scoring). GPU-h: D s2 8.57 (EC2), evals dev ~1.1 (EC2), devh 1.13 / devh2 1.61
  (ORCD sacct -D); J s1 evals 1.28 / 1.29 / 2.27 (ORCD, OOM attempts included); P sampling 4.11 / 4.14.
- 09:09Z **J stage-2 recipe `M_s2j_r10`** on mD1 (m_s2j_hard8rnd9_r10_v1, init M_s1j_r10_final, 398 updates).
- 10:00Z coordinator: **L9 capped stage 1 approved** (scale is the remaining lever; no second D variant); chain marker released, so
  `M_L9_s1j` (m_s1j_r10_cap41k_v1, 9B, KL) starts on mF2 when L9 lcrec ends. Its held panel (panel64_j r10) is uncapped: 7 of 64 items are
  over 40,960 encoder tokens (max 65,200); forward only, watched at u0. L4 s1, when scored, is paired directly against 2B J s1.
- 10:35Z **J + D stage 2 `M_s2jd_r10` done** (614 updates, median 35.05 s / update, effective 38.19, wall 23,551 s = 6.54 GPU-h, peak
  59.4 GB; held panel64_j r10 0.4122 → 0.3923). Init published; ac_r10j evals seeds 0–4 on ORCD 29936982 / 83 / 84 (dev / devh / devh2).
  mJ1 left idle (autostop). Host chain now `chain9` (J+D / J s2 / D+P evals; ORCD steps stop on exit 97).
- 12:42Z **J + D scored, K = 5** (ac_r10j, ORCD): dev 82.60 / 85.50 / 83.25 (− results-only mean +0.40 (−1.50, +2.50); − results +
  summary −0.60; − s2hr +0.30 (−0.50, +1.00)); 400 at ≥ 9 74.55 / 82.00 / 76.25 (− results-only −1.30 (−3.15, +0.50; p 0.064);
  − results + summary −0.65; **− s2hr −1.35 (−2.50, −0.20; 57/84, p 0.028)**; − D −0.30; − J s1 −0.50); by k 2.8 / 39.6 / 83.5 / 99.9
  (dev 4.4 / 53.3 / 87.9 / 100.0). D's k = 2 loss carries over. GPU-h: train 6.54 (EC2); evals 1.08 / 1.01 / 1.62 (ORCD).
- 11:41Z **L9 capped stage 1 `M_L9_s1j`** on mF2 (4,128 items → 516 updates; L9 lcrec panel 0.2236 → 0.0018, 22,263 s): u0 panel
  0.696 (uncapped panel64_j: no OOM); updates ~40–70 s.
- 14:30Z **J stage-2 recipe scored, K = 5** (`M_s2j_r10`, 398 updates, 12,387 s = 3.44 GPU-h EC2; ac_r10j on ORCD, 1.04 / 1.09 / 1.53
  GPU-h): dev 82.30 / 85.50 / 83.00 (− results-only +0.10 (−2.00, +2.20); − results + summary −0.90; − s2hr −0.00 (−1.10, +1.00));
  400 at ≥ 9 75.10 / 82.50 / 75.75 (− results-only −0.75 (−2.60, +1.10); − results + summary −0.10, pass +2.25 (+0.25, +4.50; p 0.064);
  − s2hr −0.80 (−1.75, +0.15; p 0.202); − J s1 +0.05); by k 3.1 / 40.0 / 86.2 / 99.8 (dev 5.9 / 53.3 / 85.0 / 99.8). J ≈ per-run at
  stage 2 too. mD1 idle (autostop).
- 14:45Z **Arm R** (coordinator: stage 2 on re-solve targets by the results-only reader). Feasibility (sent to the coordinator): the
  full pool (556 k ∈ {0,1,2} problems × 8) would be ~112M generated tokens ≈ 24 GPU-h at the measured results-arm throughput (devh_results
  11.87M tokens / 9,747 s, base_results 9.67M / 7,198 s; k012 means 30,636 / 30,091 / 21,517 tokens on devh / devh2 / base) + ~20 GPU-h
  training ≈ 47 GPU-h. Coordinator chose **option B**: k ∈ {0,1} only (319 training problems: 213 / 106; 0 in dev / devh / devh2),
  8 samples each, 40k target cap; estimate ~14 GPU-h generation (stop partway and train on what exists if > 30 % over), ~8 training,
  ~4.5 evals. Inputs `data/eval_inputs_train_k01_res.jsonl` (`make_eval_inputs.py train --k 0,1 --results-prompt`: the results prompt
  as build_data.py builds it for dev, asserted equal to prompts_dev.jsonl text and token ids on all 200 dev problems). Generation =
  math_eval.py arm `results` (the untuned 9B; pair M_s1_r10_final only builds the engine, text arms run with no LoRA), util 0.8,
  conc 96, **max_tokens 40,000** (same seeds and sampler, so every sample that stops under 40k is the one 64k would give; a sample hitting
  40k is a length finish = unsolved = what the cap drops), seeds 0–3 on new spot node **mR1** (`trk01_res_a`, 14:57Z) and 4–7 on **mR2**
  (`trk01_res_b`; `sky ls` 2 → 3 → 4 checked before each launch). Builder: `build_packets.py --resolve-add FILES` (correct re-solves
  ≤ --resolve-cap 40,000 target tokens, up to --focus-max 8 per problem, seeded; stored as seeds 300 + seed; added to the recipe's
  items, as P went into D). Packet = s2hr's build + `--resolve-add`; then `M_s2r_r10` from M_s1_r10_final (sft, LR / warmup / one pass
  unchanged), ac_r10 evals seeds 0–4 on dev / devh / devh2. Prompt probe (s2hr with the results-only instruction) skipped: on all 200
  dev problems the results prompt is the AC/full prompt with only the run blocks and the instruction's two run references removed.
- 16:58Z **D + P training done** (ORCD 29914065) → ac_r10 evals seeds 0–4 on ORCD 29961028 / 29961061 / 29961077 (dev / devh / devh2).
- ~17:05Z **spot reclaim in eu-west-2c**: mL1 (M_L4_s1j, recovery slots up to update 425 of 553 on S3), mR1 and mR2 (arm R generation:
  438 / 424 rows mirrored to S3, 9.67M / 9.37M generated tokens) all gone (`sky ls` 1: mF2). 17:45Z replacements (`sky ls` 1 → 3 → 3
  checked before each): **mL2** (ap-south-1b) resumes M_L4_s1j from S3; **mR3** / **mR4** resume trk01_res_a / _b (math_eval skips the
  ids already in gen_results.jsonl; requests in flight at the reclaim are lost and counted in R's generation GPU-h).
  Correction: M_L4_s1j had reached update 449 of 553 at the reclaim (train_local.log on S3); no final and no slot after 425 on S3,
  so the resume from the update-425 slot repeats 24 updates (~128 to go, ~2 h at ~55 s / update + panels).
- 19:55Z **D + P scored, K = 5** (`M_s2dp_r10`, 686 updates, ORCD 35,689 s = 9.91 GPU-h; held panel64 r10 0.4123 → 0.3926; ac_r10
  evals ORCD 1.10 / 0.99 / 1.76 GPU-h, sacct -D, no requeues): dev 82.20 / 86.00 / 82.60 (mean / pass / maj@5; − results-only +0.00
  (−2.00, +2.00); − results + summary −1.00; − s2hr −0.10 (−1.20, +1.00)); **400 at ≥ 9 73.70 / 81.25 / 74.50** (− results-only
  −2.15 (−4.15, −0.20; 75/118, p 0.002); − results + summary −1.50 (−3.35, +0.30; p 0.028); **− s2hr −2.20 (−3.35, −1.05; 45/89,
  p 0.000)**; − D −1.15 (−2.30, −0.05; p 0.071)); by k 2.5 / 35.6 / 81.6 / 99.9 (s2hr 2.8 / 40.4 / 90.3 / 99.9; dev 5.2 / 53.3 / 86.4 /
  99.5). The student's own correct samples on its mixed problems make D worse at k = 1 and 2. Gen median 2,754 (400).
- 21:04Z **CSAIL reopened by the coordinator** (user asked for a check of the guard trip, reopen if benign). Coordinator's findings:
  the 2026-11-20 21:23:08Z trip was a create + delete in `venv/.../vllm/transformers_utils/processors/__pycache__`, 12 min after our
  own 4 mgen_d16 jobs started on quanta-h200-1 (most likely their vLLM startup); every file there keeps its build-time mtime; all 37
  .py files byte-identical to the official vllm-0.28.0 x86_64 wheel (sha256 = uv.lock); all 37 .pyc valid headers with the code
  objects Python 3.14.7 compiles from those sources; the guard's scan found nothing else (hf entries belong to hf/BUILT, older).
  The coordinator touched `cmp_csail/venv/BUILT` (2026-11-21T21:04:33Z) with a note in `venv/BUILT.remarks` and is re-running the
  guard's find check. Rule from here: any new trip, even in the same folder → stop and report; never re-mark it ourselves.
- 21:20Z **CSAIL use**: 9B memory smoke `M_9b_smoke16h` on quanta-h200 (3146064, qos quanta-main; fresh 9B encoder,
  m_s1j_smoke16_v1 = the smoke that OOMed at 96 GB on mL1; KL, 2 updates; job scripts + packet uploaded and sha256-checked; pre-job
  check: no shell startup files, venv / uv_python / hf / tools unchanged since BUILT). Fits → uncapped L9 stage 2 (m_s2jd_r10_v1) on
  one H200; the capped L9 stage 2 (`M_L9_s2jd`, m_s2jd_r10_cap41k_v1) starts on mF2 when M_L9_s1j ends (host chain `chain14`, which
  also submits the L9 s1 ac_r10j evals on ORCD). Note: PYTHONDONTWRITEBYTECODE=1 was already exported on CSAIL by math_job.sh during
  the mgen_d16 jobs of the trip, so vLLM jobs stay off CSAIL until the coordinator decides. L4 s1 done 20:56Z (553 updates, resumed
  segment 9,958 s), ac_r10j evals ORCD 29990185 / 29990190 / 29990194; L4 stage 2 `M_L4_s2jd` (m_s2jd_r10_v1) on mL2 since 20:57Z.
- 21:25Z coordinator: **vLLM jobs stay off CSAIL** (ORCD / EC2 have the eval capacity). Only exception: a 9B-encoder eval that OOMs at
  96 GB may go to an H200, with PYTHONPYCACHEPREFIX set outside the venv; a guard trip after that → stop and report.
- 21:28Z **9B smoke fits an H200** (`M_9b_smoke16h`, CSAIL 3146064, 971 s): peak 98.0 GB of 139.8, median 157.54 s / update (176.4 /
  138.6). L9 s1 done 21:56Z (516 updates, 36,496 s on mF2) → capped stage 2 `M_L9_s2jd` (m_s2jd_r10_cap41k_v1) on mF2; **uncapped
  stage 2 `M_L9_s2jdU`** (m_s2jd_r10_v1, 4,914 items, init M_L9_s1j_final relayed S3 → host → CSAIL, packet / panels / init
  sha256-checked) CSAIL quanta-h200 3147785 (4 days, requeue), pending on priority.
- 22:20Z the L4 / L9 s1 ac_r10j evals failed at start (29990185 / 90 / 94, 29995957 / 58 / 59: "pair has encoder Qwen3.5-4B … expected
  2B": the eval jobs lacked MATH_ENCODER). `orcd_eval_pair.sh` passes `ENC` as MATH_ENCODER; resubmitted: L4 29996455 / 57 / 58
  (MATH_ENCODER Qwen3.5-4B), L9 29996461 / 64 / 66 (9B; linear skip off as in training).
- 22:53Z **Arm R generation done**: 2,552 rows (319 problems × seeds 0–7; S3 `cluster/ec2/eval/trk01_res_{a,b}/`). GPU-h (job
  wall, both spot segments; the 17:08Z reclaim lost the requests in flight): a 2.17 + 4.62 = 6.79, b 2.09 + 4.88 = 6.97, **13.76**
  (node time incl. setup ~14.6) vs the 14 GPU-h estimate. Last segments: a 838 requests in 16,424.7 s.
- **R packet `m_s2r_r10_v1`** (s2hr's build + `--resolve-add trk01_res_{a,b}/gen_results.jsonl --resolve-seeds 8 --resolve-cap 40000`):
  correct re-solves (teacher-test scorer) k = 0: **73** on 18 of 213 problems; k = 1: **388** on 82 of 106 (1,704 / 848 samples).
  40k cap: **511 samples hit 40,000 tokens** (length finish = unsolved; 295 k 0, 216 k 1 = 20.0 %), 0 correct samples over the cap.
  461 R items requested, **314 built** (k 0 / 1: 59 / 255); **147 dropped by the recipe's 72k student-history guard** (long runs + long
  target). The 3,187 recipe items as s2hr. Packet 3,501 items, **R share 8.97 %**, 437 updates (s2hr 398); R target median 24,197
  (max 39,488); packet reader tokens max 42,871 (D trained with 40,429). S3 packets/. 23:00Z **`M_s2r_r10`** on mR4 (init
  M_s1_r10_final, sft, LR / warmup / one pass as s2hr, held panel64 r10, proxy at the end). Chain `chain15`: then ac_r10 evals seeds 0–4
  on ORCD (dev / devh / devh2), and the L4 / L9 stage-2 ac_r10j evals as their finals land.
- 00:15Z **L9 eval fix, bundle `math_code_v9`**: the L9 s1 ac_r10j evals (v8) thrashed and failed (devh 29996464 / devh2 29996466:
  cudaErrorInvalidValue in vLLM's cumem allocator after 213 "Moving model to cuda"; dev 29996461 at 3 rows after 33 min). Cause:
  run_qa.harness loads ONE base when the pair's encoder = reader (9B → 9B), so the HF encoder and the vLLM engine of that same
  loaded model evicted each other on every encode (4B / 2B: 1 move). `math_eval.py eval_harness`: in that case only, the encoder
  gets its own loaded copy (`side_base`, same Hub id, same adapters / AC fields / saved shape); every other pair still goes through
  run_qa.harness unchanged. Smoke ORCD 30005256 (6 devh problems × 2 seeds): 12 rows, 1 move, exit 0 in ~6 min. 29996461 cancelled
  by id (squeue first); the v8 partial folders moved aside (`*.v8_thrash`); L9 s1 evals resubmitted on v9: 30006174 / 76 / 84.
  L4 s1 devh done (29996457); L4 dev / devh2 running. `M_s2r_r10` (mR4) 41–54 s / update, u0 held 0.4123.
- 01:25Z **L4 stage 1 scored, K = 5** (`M_L4_s1j`, 4B joint, ac_r10j, MATH_ENCODER 4B; ORCD): dev 82.80 / 86.00 / 82.50 (mean / pass /
  maj@5); 400 at ≥ 9 75.30 / 82.00 / 76.62, gen median 4,002; by k 3.1 / 44.4 / 85.1 / 99.6 (dev 5.9 / 60.0 / 85.0 / 100.0).
  **Paired vs 2B J s1 (same scorer): dev mean +0.30 (−0.70, +1.40; 16/13), 400 +0.25 (−0.95, +1.50; 83/78), pass −1.00, maj +1.00** —
  no scaling gain at stage 1. 400: − results-only −0.55 (−2.25, +1.20); − results + summary +0.10, pass +1.75 (+0.00, +3.75; p 0.118);
  − s2hr −0.60 (−1.85, +0.70); − per-run s1 +0.45. GPU-h (EC2 job wall): s1 ~11.7 (8.95 to the 17:08Z reclaim, 24 updates redone,
  + 2.77 resumed); R_L4_fw 4.85, lcrec 5.00; evals (ORCD sacct -D, preempted segments incl.) 1.49 / 1.31 / 2.37.
- 01:19Z coordinator: **stop the J + D stage-2 runs of L4 / L9** (every D arm at 2B is below s2hr, from k = 2; the fair scale test is
  the J analogue of s2hr, m_s2j_hard8rnd9_r10_v1 = M_s2j_r10's packet, 75.10 at 2B). Stopped (SIGTERM to the trainer; the node script
  uploaded the run folder) / cancelled by id after squeue:
  `M_L4_s2jd` mL2 at update 240 / 614 (slots 200, 225 on S3), 20:57:56 → 01:19:19Z = 4.36 GPU-h; `M_L9_s2jd` mF2 at 195 / 557 (slot
  175 on S3), 21:58:11 → 01:20:07Z = 3.37 GPU-h; `M_L9_s2jdU` CSAIL 3147785 at 184 / 614 (slot 175; relayed CSAIL → host → S3
  `cluster/csail/runs/M_L9_s2jdU/`), 2:50:55 = 2.85 GPU-h. 10.58 GPU-h in all. 01:21Z **`M_L4_s2j`** on mL2 (4B,
  m_s2j_hard8rnd9_r10_v1, init M_L4_s1j_final, sft, LR / warmup / one pass, proxy off). L9 holds for its s1 evals: stage 2 on
  m_s2j_hard8rnd9_r10_v1 only if L9 s1 − 2B J s1 on the 400 is ≥ +0.5 mean@5 or a significant pass / maj gain; that packet has 195
  of 3,187 items over the 41k cap (m_s2j_hard8rnd9_r10_cap41k_v1), so it would run uncapped on one CSAIL H200 (training only).
- 02:40Z **L9 stage 1 scored, K = 5** (`M_L9_s1j`, 9B joint, capped 41k training, eval uncapped; ac_r10j on ORCD, bundle v9, 1 encoder
  move per job): dev 82.50 / 86.00 / 82.75; 400 at ≥ 9 75.30 / 82.25 / 76.50, gen median 3,886; by k 2.5 / 45.8 / 84.3 / 99.8 (dev 3.0 /
  50.0 / 90.0 / 100.0). **Paired vs 2B J s1, 400: mean +0.25 (−0.95, +1.40; 77/72), pass −0.75 (−2.75, +1.00), maj +0.88 (−1.12, +3.00)**;
  dev +0.00. vs L4 s1: 400 +0.00 (−1.05, +1.10). vs results-only −0.55 (−2.35, +1.25); vs results + summary +0.10, pass +2.00 (−0.25,
  +4.25; p 0.134); vs s2hr −0.60 (−1.85, +0.70). **Below the coordinator's bar (≥ +0.5 mean or a significant pass / maj gain) → L9
  stopped**: no L9 stage 2; mF2 already down (autostop). GPU-h: R_L9_fw 4.57 (final segment's 16,468 s; the mF1 segment before its
  reclaim not in meta), lcrec 6.18, s1 10.14 (mF2), J+D s2 runs stopped 3.37 + 2.85 (H200), smokes 0.27 (H200) + 0.10; evals ORCD 1.29 /
  1.32 / 2.23 (v8 attempts that failed: 1.61 more, sacct; corrected 08:40Z from "< 0.6").
- 05:03Z **`M_s2r_r10` done** (mR4): 437 / 437 updates, stop complete, 20,947 s (5.82 GPU-h); published `init/M_s2r_r10_final`. Its ac_r10 evals
  are on ORCD (dev / 400 seeds 0–4: 30034202 / 03 / 04, submitted 05:10Z). `M_L4_s2j` is at slot 250 / 398 at 05:27Z.
- 08:05Z **R stage 2 scored, K = 5** (`M_s2r_r10`, ac_r10, ORCD 30034202 / 03 / 04, each preempted once and requeued): dev 82.60 / 85.00 /
  82.50 (gen median 2,793); 400 at ≥ 9 75.40 / 83.50 / 75.50 (2,613). 400 mean@5 by k 3.8 / 42.2 / 85.7 / 99.9 (s2hr 2.8 / 40.4 / 90.3 /
  99.9; results-only 5.9 / 46.2 / 88.1 / 98.4); dev 4.4 / 56.7 / 86.4 / 100.0. **Paired, 400:** − s2hr mean −0.50 (−1.60, +0.60; p 0.447),
  pass +0.75, maj −0.62; − results-only mean −0.45 (−2.20, +1.25), pass +1.75 (p 0.210), maj −1.38 (p 0.281); − results + summary mean
  +0.20, **pass +3.25 (+1.25, +5.50; 16/3, p 0.004)**, maj −0.50; − D+P mean +1.70 (+0.55, +2.90; p 0.006). Dev: − s2hr +0.30, −
  results-only +0.40, − results + summary −0.60 (all n.s.). **No gain over s2hr**: k = 0/1 move +1.0 / +1.8 points, k = 2 drops −4.6.
  GPU-h: generation 13.76, training 5.82, evals 1.21 / 1.28 / 1.92 = 4.41 including preempted attempts (3.51 completed attempts only):
  total 23.99.
- 09:50Z **L4 stage 2 (J recipe) scored, K = 5** (`M_L4_s2j`, 4B joint, m_s2j_hard8rnd9_r10_v1, 398 updates, EC2 mL2 20,594 s = 5.72
  GPU-h; ac_r10j, MATH_ENCODER 4B, ORCD 30047513 / 64 / 66, 1 encoder move each, 1.21 / 0.98 / 1.56 = 3.75 GPU-h, no requeues):
  dev 82.50 / 86.50 / 83.25 (gen median 2,765); 400 at ≥ 9 75.15 / 82.00 / 75.75 (2,477); 400 by k 2.2 / 39.1 / 87.3 / 100.0 (dev 5.2 /
  56.7 / 87.1 / 99.5). **Scale pair at stage 2, − 2B J s2: 400 mean +0.05 (−1.10, +1.20; 69/68), pass −0.50, maj +0.00; dev +0.20**.
  400: − s2hr −0.75 (−1.90, +0.40; p 0.232); − results-only −0.70 (−2.60, +1.20); − results + summary −0.05, pass +1.75 (p 0.189);
  − L4 s1 −0.15. No encoder-scale gain at stage 2 either. Last arm (coordinator): no new arms.
- 09:55Z **Hill-climb summary** `math/HILL_CLIMB_K5.md` (`recipe/hill_summary.py`, from final_compare_report's K = 5 json, which now
  pairs every arm against s2hr too): all 14 arms' dev / 400 mean / pass / maj@5, the 400 per-k table, paired mean@5 vs s2hr and vs
  results-only, encoder-scale pairs, GPU-h per arm (ORCD sacct -D, all segments). No arm beats s2hr or results-only on the 400; the
  only significant differences are losses (J + D −1.35, D + P −2.20 vs s2hr). EC2: no clusters (`sky ls`); CSAIL: no jobs.

## Reader-LoRA upper bound at r = 0.1 (T-full / T-res; separate arms, not the frozen-reader recipe)

User request (via coordinator, 2026-11-22): untuned Qwen3.5-9B + reader LoRA (r128, LR 2e-5, warmup 50, cosine, batch 8, one pass,
CE on targets only), no encoder / AC; s2hr's stage-2 items and targets; T-full input = the 9B full-runs prompt, T-res = the
results-only prompt. **On hold** (coordinator): the user settles the training data first; read-only checks only.
- Read-only fit check (scratchpad `tlora/fit_stats.py`) on `m_s2_hard8rnd9_r10_v1` (3,187 items): the in-context user turn equals the
  prompts_train.jsonl full prompt on all 3,187; prompt + target (9B tokenizer) T-full median 14,142 / p90 38,213 / max 69,744 (266 over
  41k, 53 over 60k), 58.3M tokens; T-res median 2,788 / p90 5,886 / max 18,515, 10.3M tokens. **72k guard drops 0 in either arm**: the
  packet builder already dropped the 33 items whose full text + target exceeded it (3,220 requested). Estimate (rough, scaled from
  s2hr): training T-full ~11–15, T-res ~2–3 GPU-h; evals K = 5 ~4–5 (T-full), ~3–4 (T-res; up to ~20 if it keeps results-only's
  20k-token outputs); ~21–27 GPU-h typical, ~40 worst case. T-full's > 60k items need a memory smoke at 96 GB first.

## Math pickers at r = 0.1 (decision-model synthesis; separate study, outside the frozen-reader recipe)

User spec (via coordinator, 2026-11-23): T-full / T-res dropped for now. The reader reads the 3 runs and names the right agent; scored
by the full-vocab log-probs of "1" / "2" / "3" after a forced "Correct agent: " (empty thinking block), greedy, all 6 orderings, no
sampling. Arms: P0-full, P0-res (untuned 9B), P0-AC (frozen 9B + s1 / s2hr encoders, ac_r10; J s1, ac_r10j); trained P-full-LoRA,
P-res-LoRA (reader LoRA r128 / 256, LR 2e-5) and P-AC (encoder 5e-5 from M_s1_r10_final, frozen reader), warmup 50, cosine, batch 8,
one pass, loss −log Σ p(correct labels).
- 2026-11-23 **Code** (bundle `math_code_v10` 94721bea…; activation differs from v9 only by this change): `ac_model_training.py`
  `_label_loss` for items with info `label_choices` / `label_correct` (SFT only; the last target token is the label slot; micro-batch
  path refuses them); `recipe/picker_build.py` (items from each arm's own prompt builder on the permuted problem; the INSTRUCTION's
  "No tools are available to you: …" sentence dropped and FINAL_RULE replaced by the picker text, each asserted once; template
  enable_thinking=False; target "Correct agent: " = [31995, 8057, 25, 220] + label 16 / 17 / 18), `picker_score.py` (the trainer's eval,
  resumable), `picker_libcheck.py` + math_job.sh modes `pick`, `libcheck`; `picker_report.py`.
- **Items** (`data/picker_v1/`, `packets/m_pick_{full,res,ac,acj}_v1`, S3 packets/): train 343 problems (k 1: 106, k 2: 237) × 6 = 2,058
  → 2,028 built; dev 1,200 → 1,176; the 400: 2,400 → 2,382. The 72k guard (on the full-text view, as every packet) drops whole
  problems in every arm alike: train 5, dev 4, the 400 3 (all 6 orderings each), so all arms score the same problems. Full-text
  student tokens (train): median 17,109, max 71,948, 72 items over 60k, 47.3M in all.
- 14:3xZ **Zero-training scoring on ORCD** (v10): pk0_full 30199667, pk0_res 30199668, pk0_ac_s1 30199669, pk0_ac_s2hr 30199670,
  pk0_acj_s1j 30199671 (text arms assert a zero reader adapter: M_s1_r10_final's 256 lora_B tensors are 0). EC2 `mP1` (sky ls 0 → 1)
  for the libcheck (v9 vs v10 on stage-2 items) and the P-full-LoRA memory smoke (16 longest items, 69,710–71,948 tokens).
- 19:50Z **Zero-training pickers scored** (ORCD, all COMPLETED: 5,666 / 524 / 4,334 / 4,269 / 3,164 s = 4.99 GPU-h; `math/PICKERS.md`).
  The 400 (397 problems), greedy accuracy over 6 orderings, k=1 / k=2 / k=1+2 / overall: P0-full 34.5 / 69.6 / 56.4 / 71.3;
  P0-res 38.3 / 41.3 / 40.2 / 66.5; P0-AC-s1 30.3 / 72.6 / 56.7 / 71.4; P0-AC-s2hr 35.2 / 74.2 / 59.5 / 72.2; P0-ACJ-s1j 36.4 / 67.6 /
  55.8 / 71.1 (synthesis on the same problems: results-only 45.0 / 87.9 / 71.8 / 75.9, s2hr 39.1 / 90.1 / 70.9 / 76.0). Position 1 bias
  everywhere: picks at position 1 = 66 % (full), 80 % (res), 56–60 % (AC) on the 400. Pairs on the 400, k=1+2: P0-res − P0-full
  −16.2 (−26.1, −6.4; p 0.003); AC arms − P0-full +0.3 / +3.1 / −0.6 (n.s.). Untuned pickers trail both synthesis arms by 11–31 points
  on k=1+2 (all p ≤ 0.006). Dev (196): P0-ACJ-s1j − P0-full +11.5 on k=1+2 (+3.8, +19.2; p 0.006), not seen on the 400.
- 19:47Z EC2 mP1 had autostopped idle (`sky ls` 0); relaunched (`sky ls` 0 → 1) for the libcheck, the memory smoke and training.
- 20:30Z **libcheck: non-picker items bit-identical v9 vs v10** (mP1, `eval/pk_libcheck`, S3 cluster/ec2/eval/pk_libcheck/): 4 stage-2
  items of m_s2_hard8rnd9_r10_v1 with M_s1_r10_final, SFT eval, deterministic; each bundle's own `activation` loaded (paths printed):
  losses 0.7196786403656006 / 0.5826635956764221 / 0.71761155128479 / 0.5931491851806641 in both → IDENTICAL.
- 20:25Z **P-full-LoRA memory smoke** (`M_pk_full_smoke`, mP1, the 16 longest full-text items, 69,710–71,948 tokens, reader LR 2e-5,
  2 updates): exit 0, **peak 71.9 GB** of 95, 206.4 s / update (8 items ≈ 570k tokens). Fits on the RTX PRO 6000; no H200 needed.
  (The first mP1 sat idle ~5 h and autostopped: the host's `pgrep -f "sky setup"` matched its own shell, so the setup's end was
  missed. ORCD copies of the smoke / libcheck were cancelled by id while still pending: 30235294, 30235237.)
- 20:31Z **Trained pickers launched** (v10, init M_s1_r10_final, sft + picker loss, warmup 50, cosine, batch 8, one pass, 253 updates,
  recovery slot every 25): **P-full-LoRA** `M_pk_full` on mP1 (m_pick_full_v1, reader LR 2e-5; expected ~5 h at the smoke's rate);
  **P-res-LoRA** `M_pk_res` ORCD 30240065 (m_pick_res_v1, reader LR 2e-5); **P-AC** `M_pk_ac` ORCD 30240067 (m_pick_ac_v1, encoder
  5e-5, reader frozen). Hypothesis: the zero-training gap is mostly position-1 bias, which the label loss removes first; P-res-LoRA
  should gain most, and P-full-LoRA − P-res-LoRA then measures what the runs add.
- 21:15Z **P-res-LoRA scored** (`M_pk_res` mP2: 253 updates, 954 s, train picker loss → 0.0000 by update ~200; eval `pk_res` 330.7 s;
  init/M_pk_res_final on S3). The 400 (397), k=1 / k=2 / k=1+2 / overall: **73.5 / 79.5 / 77.2 / 77.4** (P0-res 38.3 / 41.3 / 40.2 /
  66.5; results-only 45.0 / 87.9 / 71.8 / 75.9; s2hr 39.1 / 90.1 / 70.9 / 76.0); picks at 1 / 2 / 3 61 / 25 / 14 %, k=1+2 accuracy
  76.1–78.6 across orderings. Pairs, the 400, k=1+2: − P0-res +37.0 (+27.2, +46.7; p 0.000); − P0-full +20.8 (+10.8, +30.8; p 0.000);
  − results-only +5.4 (−4.6, +15.1; 43/27, p 0.072); − s2hr +6.3 (−3.4, +15.8; 47/27, p 0.026); by k vs results-only: k=1 +28.5
  (+10.1, +46.2; p 0.024), k=2 −8.5 (−19.1, +1.5). Overall − results-only +1.5 (−1.7, +4.6; p 0.066). Dev (196): 63.6 / 95.2 / 86.3 /
  85.0; k=1+2 − results-only +7.9 (−5.1, +20.7; p 0.210).
- 21:20Z **hill-climb b: more picker data** (mandate candidate b). Why: P-res-LoRA's training loss reached 0.0000 (memorised its 343
  problems × 6 orderings) while its held-out picker loss on k ∈ {1, 2} items rose above the untrained picker's (the 400: 2.0242 vs P0-res
  1.0117; dev 1.4152 vs 0.5736; mean of the `loss` field of picks.jsonl): a large train/eval gap, so the arm looks data-limited.
  Hypothesis: P-res-LoRA trained on ≈ 3× more problems (same recipe, one pass) raises the 400's k=1+2 accuracy above 77.2. Draw:
  `make_dev_hard.py` (new `--role`; otherwise unchanged) with dev_hard v2's own `--used` / `--used-ids` list + v2's sample.json, and
  `--protect` v1 and v2 (asserted 0 shared ids and texts with train / dev / dmext / dmhard / the teacher test / dev_hard v1 / v2):
  `tqa_math_pick_train_v1a` (seed 20261123; d8.5 1,350, d9 168, d9.5 3, d10 1; sha256 6fe741a9…) and `tqa_math_pick_train_v1b`
  (seed 20261124, `--used` v1a too; d8.5 1,350, d9 165, d9.5 7; sha256 bc80b66f…; 0 shared ids with v1a). Untouched before v1b's
  draw: ≥ 9 468, d8.5 1,453; about 300 at ≥ 9 stay unused as a reserve for any later dev set. Solver runs as dev_hard's
  (`devhard_launch.sh`, untuned 9B, seeds 0..2, cap 40k): v1a on mP2 (sky job 4, 4,566 rows, started 21:22Z); v1b on mP4 (new spot
  node, `sky ls` 3 → 4; sky job 2, started 21:35Z). Budget: dev_hard v2's 900 rows took 38.8 min on one GPU, so ≈ 0.65 GPU-h per 900 rows at ≥ 9; both draws
  (9,132 rows) are ≈ 6.6 GPU-h at that rate, under the 15 GPU-h sizing; stopped at 15 GPU-h whatever the row count.
- 01:27Z (2026-11-24) **fresh draws solved; 3×-data picker launched.** Solver runs: v1a 4,566/4,566 rows on mP2 (21:22–01:13Z; rollouts
  sha256 431cea8b…), v1b 4,566/4,566 on mP4 (21:35–01:21Z; 4910d56f…); both on S3 `dev_hard/ROLLOUTS/<id>/`; ≈ 7.6 GPU-h of solver
  wall time. `build_dev_hard_data.py … _pick_a` / `_pick_b` (split label `pick_train`; v1a checked disjoint from dev_hard v1 / v2, v1b
  also from v1a; train / dev / dmext / dmhard / the teacher test as always): v1a k = 0/1/2/3 232 / 145 / 270 / 875 (single solver
  72.5 %, any of 3 84.8 %), v1b 222 / 150 / 266 / 884 (73.0 %, 85.4 %). `picker_build.py --arms res --splits train2`: 831 new problems
  with k ∈ {1, 2} × 6 = 4,986 items, 4,920 built (66 items / 11 problems over the 72k guard), plus v1's 2,028 items read back
  sha-checked → packet `m_pick_res_v2` 6,948 items (items sha256 78c58c5c…; 868 updates per pass; S3 recipe/packets/). Training
  **"Picker, trained on 3× data: results only"** `M_pk_res3x` on mP2 (sky job 5; same recipe as P-res-LoRA: v10, init M_s1_r10_final,
  reader LoRA LR 2e-5, warmup 50, cosine, batch 8, one pass); scoring chained (eval `pk_res3x`, res_dev + res_dh400).
- 01:29Z **"Picker, trained: compressed (encoder only, reader frozen)" scored** (`M_pk_ac` mP3: 253 updates, 12,166 s, peak 56.0 GB,
  train picker loss 0.0001 at the end; eval `pk_ac` 4,114.7 s, reader zero asserted; init/M_pk_ac_final and the eval on S3). The 400
  (397), k=1 / k=2 / k=1+2 / overall: **74.2 / 86.5 / 81.9 / 78.8**; picks at 1 / 2 / 3 32 / 38 / 30 %; k=1+2 78.6–84.6 across
  orderings. Pairs, the 400: − Synthesis (results only) k=1+2 **+10.1 (+0.7, +19.3; 50/22, p 0.001)**, overall +2.9 (−0.1, +5.8;
  59/29, p 0.002); − Synthesis (compressed, AC recipe) k=1+2 +11.0 (+2.1, +19.8; p 0.005), overall +2.8 (+0.2, +5.5; p 0.017); −
  untrained compressed stage-1 picker k=1+2 +25.2 (p 0.000); Trained picker (results only) − this −4.7 (−11.3, +1.4; p 0.585). Dev
  (196): 53.0 / 95.2 / 83.3 / 84.4; − Synthesis (results only) k=1+2 +4.9 (p 0.607). Held-out picker loss on k ∈ {1, 2} rose here
  too (the 400 1.2825 vs untrained 0.8246; dev 1.1801 vs 0.5953): the same train/eval gap as the results-only picker.
- 01:35Z **"Picker, trained on 3× data: compressed"** `M_pk_ac3x` on mP3 (sky job 4). Hypothesis: the trained compressed picker is
  data-limited too (train loss → 0.0001, held-out loss up), so 3× problems raise its k=1+2 above 81.9 on the 400. Packet
  `m_pick_ac_v2` (`picker_build.py --arms ac --splits train2`: 4,920 of 4,986 new items built, the same 11 problems over the guard;
  encoder tokens per item median 13,844, max 69,919; + v1's 2,028 → 6,948 items, sha256 4b1b1801…; 868 updates). Same recipe as
  P-AC (encoder LR 5e-5, reader frozen, init M_s1_r10_final). Expected ≈ 11.6 GPU-h at P-AC's 48 s/update; scoring chained (`pk_ac3x`).
- 02:35Z **"Picker, trained on 3× data: results only" scored — hypothesis b confirmed** (`M_pk_res3x` mP2: 868 updates, 2,998 s,
  train loss 0.0001 at the end; eval `pk_res3x` 286.4 s; init/M_pk_res3x_final and the eval on S3). The 400 (397), k=1 / k=2 / k=1+2 /
  overall: **84.5 / 84.5 / 84.5 / 79.6** (1× data 73.5 / 79.5 / 77.2 / 77.4); picks at 1 / 2 / 3 66 / 22 / 12 %; k=1+2 82.9–85.5
  across orderings. Pairs, the 400, k=1+2: − Trained picker (results only, 1×) **+7.3 (+1.1, +13.5; 18/7, p 0.043)**; − Trained
  picker (compressed, 1×) +2.6 (−3.1, +8.1; p 0.169); − Synthesis (results only) **+12.7 (+3.8, +21.3; 48/18, p 0.000)**, overall
  +3.6 (+0.7, +6.5; 57/25, p 0.001); − Synthesis (compressed, AC recipe) +13.5 (+4.8, +22.1; p 0.000), overall +3.6 (p 0.001); by k vs
  results-only synthesis: k=1 +39.5 (+25.0, +53.6), k=2 −3.5 (−13.2, +5.6; p 0.281). Dev (196): 69.7 / 98.8 / 90.6 / 85.9; − 1× +4.3
  on k=1+2 (p 0.453); − Synthesis (results only) +12.1 (+0.3, +24.6; p 0.057), overall +2.5 (p 0.035). Held-out picker loss on
  k ∈ {1, 2} fell with more data (the 400 1.1693 vs 2.0242 at 1×; dev 0.7495 vs 1.4152).
- 02:40Z **"Picker, trained: full runs (reader LoRA)" scored** (`M_pk_full` mP1: 253 updates, 15,462 s, peak 71.9 GB; eval `pk_full`
  5,413.4 s; init/M_pk_full_final and the eval on S3). The 400 (397): **64.0 / 82.9 / 75.8 / 77.0**; picks 24 / 47 / 29 %; k=1+2
  72.6–77.8 across orderings. Pairs, the 400, k=1+2: − Trained picker (results only) −1.4 (−8.8, +5.8; 18/19, p 1.000); − Trained
  picker (compressed) −6.1 (−12.3, −0.3; 12/22, p 0.121); − untrained full-runs picker +19.4 (p 0.000); − Synthesis (results only)
  +4.0 (−5.7, +13.5; p 0.207). Dev (196): 74.2 / 94.0 / 88.5 / 85.5; − Trained picker (results only) +2.1 (p 1.000). **Candidate a
  not taken**: its condition (full-runs picker > results-only picker) fails on both splits, so no compressed picker with reader LoRA.
  Candidate c not taken: trained no-think pickers already beat synthesis on k=1+2; no-think picking is not clearly the limit.
- 02:43Z **seed check** (coordinator: the noise floor before comparing the two 3× pickers). `math_job.sh` train takes `MATH_SEED`
  (default 0, so every earlier run is unchanged; it sets sec45_train's `--seed`: pool shuffle, the trainer's epoch order and torch
  seed; the LoRA is loaded from init, not drawn). `M_pk_res3x_s1` on mP2 (sky job 7): "Picker, trained on 3× data: results only" with
  MATH_SEED=1, everything else as `M_pk_res3x`; scoring chained (`pk_res3x_s1`).
- 03:47Z **seed check scored** (`M_pk_res3x_s1` mP2: 868 updates, 2,941 s; eval `pk_res3x_s1` 291.1 s; on S3). "Picker, trained on 3×
  data: results only (training seed 1)": the 400 83.3 / 85.4 / 84.6 / 79.6 (seed 0 84.5 / 84.5 / 84.5 / 79.6); dev 62.1 / 100.0 / 89.3
  / 85.6 (seed 0 69.7 / 98.8 / 90.6 / 85.9). **Seed 1 − seed 0**: the 400 Mixed (k=1+2) +0.1 (−3.8, +4.0; 9/10, p 1.000), Overall +0.0
  (−1.1, +1.2); dev Mixed −1.3 (−7.7, +3.0; 2/1, p 1.000), Overall −0.3 (−1.5, +0.6). Position bias does not carry over between seeds
  (picks at 1 / 2 / 3 on the 400: seed 0 66 / 22 / 12 %, seed 1 20 / 11 / 68 %) while accuracy matches. Seed 1 − Synthesis (results
  only) on the 400: Mixed +12.8 (+4.3, +21.4; p 0.002), Overall +3.7 (+0.9, +6.4; p 0.003).
- 13:05Z **"Picker, trained on 3× data: compressed (encoder only, reader frozen)" scored** (`M_pk_ac3x` mP3: 868 updates, 36,829 s;
  eval `pk_ac3x` 4,063.6 s, peak 35.3 GB; init/M_pk_ac3x_final and the eval on S3). The 400 (397): **62.9 / 79.5 / 73.2 / 76.2**.
  Pairs, the 400, Mixed (k=1+2) / Overall:
  - − Trained picker (compressed, 1×): −8.7 (−15.1, −2.4; 11/31, p 0.003) / −2.6;
  - − Trained picker on 3× data (results only): −11.3 (−19.1, −3.4; 12/35, p 0.001) / −3.3;
  - − Synthesis (results only): +1.4 (−7.6, +10.4; p 0.160) / +0.3.
  Both drops are beyond the seed-to-seed noise floor (±4 Mixed, ±1 Overall). Dev (196): 75.8 / 97.0 / 91.0 / 86.0; − 1×
  compressed +7.7 (p 0.146); − 3× results only +0.4 (p 1.000). So 3× data helped the results-only picker on both splits, while the
  compressed picker gained on dev but lost on the 400.
- **Canonical split and run** (`CANONICAL_SPLIT.md`, user-approved design):
  - 12:30Z v1 drawn (sha 1dc0552f).
  - 12:34Z v2, coordinator: no hill-climbed problem in test. The old dev 200 and dev_hard v1 / v2 at ≥ 7 (595) go to dev / train
    only, at 15 : 35. v1 was superseded before any run used it, and is archived in canonical/superseded_v1.
    Assignment sha 34545b76 (S3 recipe/canonical/). Sizes: test 4,720 / dev 1,594 / train 3,722 + 1,500 locked.
  - The coordinator decided against extra test-only draws (they would break the i.i.d. match with dev).
  - 12:36Z solver chains launched (dev → train → test per shard; `devhard_launch.sh`, per-ID S3 sample keys): shards 0 / 1 / 2 on new
    spot nodes mC1 / mC2 (eu-west-2c) and mC3 (ap-south-1b); shard 3 queued on mP3 behind `pk_ac3x`. EC2 total: 4 GPUs.
- **Data-parallel picker training** (user):
  - `sec45_train.py --distributed`: each rank sets its GPU before the harness, the trainer runs with distributed=True, and rank 0
    writes run.json, ckpt/final, meta and stats.
  - `math_job.sh` MATH_NPROC=N launches it under torchrun. Bundle `math_code_v11` (d3ba3506…); the `activation` package is
    identical to v10.
  - CSAIL quanta-h200: all 7 GPUs allocated and 7 jobs pending (4-day limits), so fallback 1: ORCD.
  - ORCD findings:
    - node5004 grants 1 GPU to a 2-GPU request (3 jobs, and a probe with --requeue --export=NIL); another node granted 2. 2-GPU jobs
      now use --exclude=node5004.
    - NCCL peer-to-peer hangs at the first collective on the RTX PRO 6000 nodes (PIX topology). Probe 30335231: the default timed
      out after 150 s; NCCL_P2P_DISABLE=1 took 0.4 s. `math_job.sh` sets NCCL_P2P_DISABLE=1 for MATH_NPROC > 1 (MATH_NCCL_P2P=1
      turns P2P back on).
  - 1-GPU smoke references (3 updates, seed 0, packets m_pick_ac_v1 / m_pick_full_v1, ORCD node5004):
    - compressed (`SM_ac_g1`): loss 0.5927 / 0.5340 / 0.5016, 58.0 / 50.5 / 62.0 s;
    - full runs (`SM_full_g1`): loss 0.4732 / 0.7116 / 0.4564, 78.0 / 69.3 / 73.9 s.
  - The 2-GPU runs (`SM_ac_g2d`, `SM_full_g2d`) are queued.
- 12:51Z **mC1 lost to a spot preemption** (not a `sky down`; the cluster vanished from `sky ls`) at dev_0 47 / 723 rows. The chain
  went on to report rc 0 for train_0 and test_0 ("cluster 'mC1' does not exist"), so I only noticed at 13:21Z. Fixes:
  - the chain now requires the S3 DONE marker after each job, and stops otherwise;
  - the running chains on mC2, mC3 and mP3 were restarted for train, test (their dev jobs keep running on the nodes);
  - 13:22Z new spot node **mC4** (eu-west-2c) for shard 0; the solver resumes from its S3 snapshot. EC2 total: 4 GPUs (mC2, mC3,
    mC4, mP3).
  The dev builds now run in completion order (`build_dev_hard_data.py`, suffix `_canon_dev_<s>`, every earlier problems file
  asserted disjoint).
- 13:10Z **Diagnosis of the 3× compressed picker's drop** (coordinator; it runs before any canonical compressed-picker training):
  - Packet sanity (CPU):
    - m_pick_ac_v2's first 2,028 items are byte-identical to m_pick_ac_v1: same ids, and every field equal (ac_messages,
      in_context_messages, assistant_token_ids, info with labels, weights). The 4,920 new items are all train2, with no id overlap.
    - Run configs (run.json) of `M_pk_ac` and `M_pk_ac3x` are equal except data and steps (253 vs 868): same init pair, models,
      ratio, ac_fields, seed and order seed.
    - Init M_s1_r10_final is identical on the host, ORCD and S3 (sha256).
    - New items: k=1 35 % (v1 30 %); difficulty 8.5 86 %, ≥ 9 14 % (v1 has 6–8: 20 %); median encoder tokens 13,849 (v1 16,948).
  - Training curves (50-update windows):
    - `M_pk_ac` loss 0.48 → 0.35 → 0.26 → 0.13 → 0.04 → 0.00; max grad norm window mean 27.
    - `M_pk_ac3x` loss stays 0.42–0.57 through update 250 and 0.30–0.41 to update 500, then 0.27 → 0.09 → 0.00. Grad-norm window
      means spike: 101 at updates 100–150, 65–76 at 300–500. `M_pk_res3x` has no such spikes (≤ 21).
  - Held-out picker loss (mean over k ∈ {1, 2} items):
    - compressed: dev 1.18 (1×) → 0.62 (3×); the 400 1.28 → 1.87;
    - results only: dev 1.42 → 0.75; the 400 2.02 → 1.17.
  - Recovery slots 250 and 500 of `M_pk_ac3x` (S3 → host → ORCD, sha-checked) are being scored on ORCD: `pk_ac3x_u250` 30336704,
    `pk_ac3x_u500` 30336723. Seed-1 rerun of "Picker, trained: compressed (1× data)": `M_pk_ac_s1` 30336047 (v10, MATH_SEED=1,
    everything else as `M_pk_ac`), scoring `pk_ac_s1` chained (30336056).
- 14:50Z **Diagnosis: recovery slots of the 3× compressed picker scored** (ORCD `pk_ac3x_u250` 4,313 s, `pk_ac3x_u500`; S3
  cluster/orcd/eval/).
  - The 400 (397), k=1 / k=2 / Mixed / Overall:
    | Checkpoint | k=1 | k=2 | Mixed | Overall | Held-out loss |
    |---|---|---|---|---|---|
    | 1× final (update 253) | 74.2 | 86.5 | 81.9 | 78.8 | 1.28 |
    | 3×, update 250 | 76.5 | 81.1 | 79.3 | 78.0 | 0.50 |
    | 3×, update 500 | 77.3 | 81.5 | 79.9 | 78.2 | 0.53 |
    | 3× final (update 868) | 62.9 | 79.5 | 73.2 | 76.2 | 1.87 |
  - Pairs, the 400, Mixed:
    - update 250 − 1× −2.6 (p 0.720); update 500 − 1× −2.0 (p 0.345);
    - update 500 − 3× final +6.7 (+0.4, +13.0; p 0.011); update 250 − 3× final +6.1 (p 0.024).
  - Dev (old 200, 39 Mixed problems), Mixed: 1× 83.3; update 250 85.0; update 500 88.5; final 91.0. Held-out loss: 0.40 / 0.45 /
    0.62.
  - So the 400's drop happens after update 500, in the low-LR tail where the training picker loss goes to 0 (zero-ish losses
    10 % → 89 % of updates from window 600 to 850). The held-out loss on the 400 then rises from 0.53 to 1.87: confident wrong
    picks. Updates 250 and 500 are within noise of the 1× run, despite the early grad-norm spikes. This looks like over-training of
    the 3×-data run's tail, not instability.
  - Gradient clipping was already on: the trainer clips at max_grad_norm = 1.0 (default; sec45_train does not change it), and the
    logged norms are pre-clip. Pre-clip norm > 1 in 68 % (1×) / 81 % (3×) of updates. So fix (b) is in place in every run.
- **2-GPU vs 1-GPU smoke passed** (ORCD, `math_code_v11`, NCCL P2P off, 3 updates of m_pick_*_v1, seed 0):
  - full runs (reader LoRA), `SM_full_g2d` vs `SM_full_g1`:
    - update 1 loss identical (0.473174499347806); grad norm 14.7336 vs 14.7470 (0.09 %);
    - updates 2–3 loss 0.7023 / 0.4532 vs 0.7116 / 0.4564;
    - 37.2 vs 73.9 s per update median: **1.99×**; peak 70.4 GB both.
  - compressed (encoder only), `SM_ac_g2d` vs `SM_ac_g1`:
    - update 1 loss identical (0.592718280851841); grad norm 14.3249 vs 14.3227 (0.02 %);
    - update 2 loss 0.5410 vs 0.5340;
    - 31.35 vs 58.0 s per update: **1.85×**.
  - After the first optimizer step, runs on the same GPU count also diverge: a repeat 1-GPU compressed run (`SM_ac_g1b`) gave update
    2 loss 0.5223 and grad norm 29.93, against 0.5340 and 21.68 the first time. Training is not deterministic (deterministic=False).
    So the 2-GPU differences after update 1 are within run-to-run noise.
  - No refused path was hit. The picker loss runs with micro-batch 1, the trainer partitions each update by cost, and rank 0 wrote
    every file.
- 14:45Z **Canonical dev frozen** (`canonical_split.py finalize dev` → data/canonical_dev.json):
  - 1,594 problems assigned; natural k 0 / 1 / 2 / 3 = 238 / 141 / 237 / 978.
  - Eval set 578 = Mixed 378 (k=1 141, k=2 237) + 100 at k=0 + 100 at k=3. Sources: fresh shards 318, picker draws 188, dev_hard
    v1 / v2 55, old dev 17.
  - Eval inputs (`eval_inputs_canon_dev.jsonl`, sha 9d6530ab…), summary prompts (1,734), picker items for full / res / ac
    (3,402 items each). 11 problems are dropped from every picker arm by the 72k-token guard, as in v1; reports use the common
    problems.
  - All on S3 recipe/data/ and packets/picker_v1/, and on ORCD.
- ORCD dev evals submitted:
  - synthesis K = 5 results (`cd_syn_res`) and full (`cd_syn_full`), pair R_res_rq9fr_final;
  - untuned pickers `cd_pk0_{res,full,ac}`, init M_s1_r10_final, reader zero asserted;
  - summaries `summ_canon_dev`. The first summaries job (30345204) failed: FlashInfer could not load a cached .so from the shared
    $HOME/.cache/flashinfer. `math_job.sh` now sets FLASHINFER_WORKSPACE_BASE per job; resubmitted as 30346043.
- 14:31Z **Test solver shards deferred** (dev first). The chains were stopped after the train jobs were queued, so each EC2 node
  frees up after its train shard for dev evals. The test shards run after the dev phase; their samples are frozen and unchanged.
- 14:58Z **Canonical picker recipe agreed** (coordinator, under the user's autonomy; not a user approval).
  - Fix (a): 24 examples per update (MATH_EPU=24), for every trained picker arm (compressed, full runs reader LoRA, results-only
    reader LoRA), so that no arm gets a different update count.
  - 2 GPUs × 12 per update; encoder LR 5e-5, warmup 50, cosine, one pass. Reader LR 0 (compressed) or 2e-5 (the LoRA arms).
  - Recovery slots at 25 / 50 / 75 % (MATH_CKPT = ceil(updates / 4), MATH_KEEP=all), plus the final. Final vs slot is picked per
    arm by canonical-dev Mixed only, with the same rule for every arm.
  - No arm had started.
  - `picker_build.py` now records batch 24 in the canonical packets' build.json.
  - `canon_train_pipeline.sh` (scratchpad) runs, once the 4 train shards are built:
    - finalize train;
    - the packets `m_pick_{full,res,ac}_canon` (+ SHA256SUMS);
    - S3 recipe/packets/ and ORCD data/.
- 15:00Z **ORCD queue cleared for the 2-GPU training jobs** (QoS cap 4 GPUs).
  - Cancelled by id, after squeue: `cd_pk0_ac` (30345844, pending) and `pk_ac_s1` (30336056, pending, chained on the seed-1 run).
  - Both move to EC2, behind the train solver shards:
    - `cd_pk0_ac` on mC2 (sky job 5);
    - `pk_ac_s1` on mC3, by `pk_s1_chain.sh`: it waits for M_pk_ac_s1's TRAINED, pulls the run (→ S3 cluster/orcd/runs/),
      publishes init/M_pk_ac_s1_final, then scores ac_dev and ac_dh400.
  - `cd_pk0_full` had already started on ORCD and stays there.
  - The seed-1 run M_pk_ac_s1 was at update 111 / 253 at 14:52Z.
  - ORCD keeps only the latest recovery slot when MATH_KEEP=final (the EC2 runs kept every slot through the S3 snapshots). The
    canonical runs therefore use MATH_KEEP=all, so the 25 / 50 / 75 % slots are linked into ckpt/.
- 15:21Z **Train shard 2 DONE** (mC3, 1,674 rows).
  - mC3 would have sat idle until the seed-1 scoring, so it now runs **test shard 2** (2,403 rows). This is solver data only: no
    test eval.
  - Test shard 3 is queued on mP3 behind train shard 3.
  - The seed-1 scoring (`pk_s1_chain.sh`) moves to mC2, behind `cd_pk0_ac`.
  - Plan for the other two nodes:
    - mC4: the results-only trained picker after train shard 0. Same 24 per update; on one GPU, which is the same update as
      2 × 12 (the update-1 smoke was bit-identical).
    - mC2: the trained-picker dev scoring later.
- 16:19Z **Canonical train frozen** (`canonical_split.py finalize train` → data/canonical_train.json; also on S3 recipe/data/).
  - Train shards: 0 DONE 16:16Z (mC4), 1 at 15:23Z (mC2), 2 at 15:20Z (mC3), 3 at 15:52Z (mP3), 1,674 / 1,674 / 1,674 / 1,671 rows.
  - 3,722 pool problems assigned, natural k 0 / 1 / 2 / 3 = 477 / 289 / 551 / 2,405.
  - Train = 5,222 problems (1,500 locked + the pool share). **Mixed 1,183** (840 from the pool share). Expected ≈ 1,067; the 3×
    results-only picker had 1,174.
- 16:23–16:33Z **Canonical picker packets** (`picker_build.py --splits canon_train`, one arm at a time):
  - each arm built 7,008 of 7,098 items (k=1 2,322, k=2 4,686);
  - the same 15 problems are dropped in every arm by the 72k-token guard;
  - packets: `m_pick_full_canon` sha256 a15675e9…, `m_pick_res_canon` f83c481a…, `m_pick_ac_canon` 41b2b82d…;
  - compressed encoder tokens per item: median 17,459, p90 51,483, max 71,700;
  - on S3 recipe/packets/ and ORCD data/packets/ (sha256-checked); build reports on S3 recipe/data/picker_v1/.
  - **292 updates of 24**, slots every 73 updates (73 / 146 / 219), plus the final.
- **Canonical trained pickers submitted** (init M_s1_r10_final, warmup 50, cosine, encoder LR 5e-5, seed 0, MATH_KEEP=all):
  - "Picker, trained: full runs (reader LoRA)" `M_pk_full_canon`: ORCD 30357557, 2 GPUs, reader LR 2e-5 (16:24Z; pending under
    the 4-GPU cap).
  - "Picker, trained: compressed (encoder only, reader frozen)" `M_pk_ac_canon`: ORCD 30358645, 2 GPUs, reader LR 0 (16:34Z;
    pending).
  - "Picker, trained: results only (reader LoRA)" `M_pk_res_canon`: EC2 mC4 (sky job 4), 1 GPU × 24, reader LR 2e-5. This is the
    same update as 2 × 12, since update 1 of the 1- vs 2-GPU smoke was bit-identical.
- 16:49Z **Seed-1 rerun trained** (`M_pk_ac_s1`, ORCD 30336047). 253 updates; this job did 178 of them after the preemption resume,
  at 45.5 s/update median, peak 56.0 GB.
  - Run backed up to S3 cluster/orcd/runs/M_pk_ac_s1/ (29 files, sizes match the host copy). The host copy of its checkpoints was
    then deleted for disk.
  - Init on S3 recipe/init/M_pk_ac_s1_final.
  - Scoring `pk_ac_s1` (ac_dev, ac_dh400) is queued on mC2 behind `cd_pk0_ac`.
  - Two script bugs, both fixed:
    - `cluster_lib.sh` sets `W` and `S3` itself, so a script that defines them before sourcing it gets sec35's values.
    - The first chain looked for TRAINED under sec35's W and stopped.
    - The init was first published to S3 `sec35/init/M_pk_ac_s1_final`. That was a new key that overwrote nothing; it was copied
      to `math/recipe/init/` and the stray copy deleted.
    - The scripts now use their own variable names.
- 16:53Z **`summ_canon_dev` failed again** (30346043, node5106, 0 rows): FlashInfer's xqa kernel (fp8 KV) was built in the job's
  own workspace but would not load (`Failed to load dynamic shared library .../cached_ops/xqa_...`).
  - The first failure was on node5204. The 2026-11-20 summaries also needed `--exclude=node5202`, so this looks node-specific.
  - Resubmitted as 30362676 with `--exclude=node5004,node5106,node5202,node5204`.
- 17:12Z **"Picker, trained: compressed (encoder only, reader frozen)" `M_pk_ac_canon` started** (ORCD node5101, 2 GPUs; 7,008
  items → 292 updates of 24).
  - The full-runs arm `M_pk_full_canon` was released from hold and waits for 2 GPUs.
  - Untuned picker on full runs, `cd_pk0_full`, is done (S3 cluster/orcd/eval/cd_pk0_full).
- 17:20Z **"Picker, trained: results only (reader LoRA)" `M_pk_res_canon` trained** (mC4: 292 updates of 24, 2,879 s; init
  `M_pk_res_canon_final` and slots `_u73` / `_u146` / `_u219` on S3 recipe/init/).
  - Dev scorings `pk_res_canon_{u73,u146,u219,final}` (items res_canon_dev) are queued on mC4 (`pk_canon_ec2.sh`).
  - The canonical pickers are scored on canonical dev only. The 400 is now split between dev and train, so it is no longer a
    clean held-out set.
- 17:24Z **Synthesis on results only moved from ORCD to EC2** (`syn_move.sh`).
  - It runs about 4× slower than synthesis on full runs: 691 of 2,890 generations in 2 h 40 min, vs ≈1,500.
  - Cancelled `cd_syn_res` 30345208 by id; its partial output is on S3 cluster/orcd/eval/cd_syn_res.
  - The rows were split by seed into the EC2 eval folders `cd_syn_res_a` (seeds 0,1: 276 rows), `_b` (2,3: 278) and `_c` (4: 137).
    `math_eval` skips ids already written.
  - Queued on mC3 (behind test shard 2), mC2 (behind `pk_ac_s1`) and mC4 (behind the results-only scorings).
  - This freed ORCD for `summ_canon_dev`, which started on node5104. The full-runs arm starts when synthesis on full runs ends.
- 17:50Z **Summaries running** (`summ_canon_dev` 30365247, node5101), after three more failures (30362676, 30364198, 30364653).
  - Root cause: libstdc++.
    - Today's FlashInfer builds in the shared $HOME/.cache/flashinfer were compiled with spack g++ 12.2.0 by another job (`.so`
      dated 11-24 09:42 and 12:40, `cxx = .../gcc/12.2.0/...` in build.ninja). They need GLIBCXX_3.4.26.
    - The system libstdc++ on ORCD tops out at 3.4.25, so dlopen fails. The 11-19/20 builds used the system `c++`.
  - The per-job workspace (my earlier fix) did not help: fresh builds also failed to load. `math_job.sh` now keeps the shared cache
    by default (`MATH_FI_PER_JOB=1` opts in).
  - The working job passes, through `--export`:
    - `LD_LIBRARY_PATH=/orcd/software/core/001/spack/pkg/gcc/12.2.0/yt6vabm/lib64` (the newer libstdc++, backward compatible);
    - `FLASHINFER_CUBINS_REPOSITORY=http://127.0.0.1:9/`. With the artifactory unreachable, vLLM uses FlashInfer's native decode,
      not the XQA kernel, as on 11-20.
  - The summary text generation is unchanged: same script, same untuned 9B, fp8 KV; only the attention kernel differs.
- **Compressed canonical picker speed**: ≈ 80 s per update of 24 on 2 GPUs, so ≈ 6.5 h; ends ≈ 23:45Z.
- 18:14Z **Summaries done** (`summ_canon_dev` 30365247: 1,734 rows; on S3 recipe/sumres/canon_dev/).
  - `build_sumres_inputs.py canon_dev` → `eval_inputs_canon_dev_sumres.jsonl` (sha256 ec97f526…):
    - 20 runs have no summary and get the paper's no-summary text;
    - 79 runs were resampled; median 488 generated tokens;
    - prompt tokens median 1,192.5, max 1,977;
    - the paper builder's check passed on the first 5 problems.
  - Inputs on S3 recipe/data/ and ORCD data/.
  - Synthesis on results + summary is queued on EC2, split by seed: `cd_syn_sumres_a` (seeds 0,1) on mP3 behind test shard 3,
    `_b` (2,3) on mC4 behind `cd_syn_res_c`, `_c` (4) on mC3 behind `cd_syn_res_a`.
- 18:14Z **Synthesis on full runs done** (`cd_syn_full` 30345210: 2,890 generations, K = 5 × 578; S3 cluster/orcd/eval/cd_syn_full).
- 18:18Z **"Picker, trained: full runs (reader LoRA)" `M_pk_full_canon` started** (ORCD node5101, 2 GPUs; 292 updates of 24).
  - ORCD now runs only the two canonical training jobs, 4 of 4 GPUs.
  - Test shard 2 is DONE (mC3, 17:53Z); test shard 3 is still running on mP3.
- 18:20Z **Diagnosis, step 3: the seed-1 rerun of "Picker, trained: compressed (1× data)" scored** (`pk_ac_s1` on mC2; init
  M_pk_ac_s1_final; PICKERS.md regenerated with P-AC-s1, P-AC-3x-u250 and P-AC-3x-u500).
  - The 400, k=1 / k=2 / Mixed / Overall:
    | Checkpoint | k=1 | k=2 | Mixed | Overall | Held-out loss |
    |---|---|---|---|---|---|
    | Seed 0 | 74.2 | 86.5 | 81.9 | 78.8 | 1.28 |
    | Seed 1 | 74.2 | 83.8 | 80.2 | 78.3 | 1.44 |
  - Dev (old 200), seed 1: 54.5 / 98.8 / 86.3 / 85.0; held-out loss 1.09.
  - Pairs on the 400, Mixed:
    - seed 1 − seed 0: −1.7 (−7.0, +3.1; p 0.701);
    - 3× final − seed 1: −7.0 (−14.2, +0.4; p 0.096). Against seed 0 it was −8.7 (p 0.003);
    - 3× update 500 − seed 1: −0.3 (p 1.000).
  - Reading:
    - The two 1× seeds are 1.7 points apart on the 400's Mixed. The 3× final is 7.0–8.7 below both, so seed noise explains at
      most about 1.7 of the 8.7-point gap.
    - The 3× run at update 500 matches both 1× seeds.
    - So the drop is the 3× run's over-trained tail, not seed noise or instability. The canonical recipe of 24 per update (about
      the 1× update count) is the fix already in place.
- 18:28Z **Interim canonical dev report** (`recipe/canon_report.py` → math/CANONICAL_DEV.md, scores/canonical/dev.json).
  - 567 common problems (578 − 11 dropped by the guard); Mixed n 370. Overall is reweighted to the natural dev k mix by band.
  - Rows so far: the free rows; synthesis on full runs; the three untuned pickers; the results-only trained picker's four
    checkpoints.
  - Mixed:
    - majority vote 65.9, random pick 54.3;
    - synthesis on full runs 75.7;
    - untuned pickers: full runs 63.0, results only 61.5, compressed 63.1;
    - trained results-only picker: 82.2 / 80.9 / 79.6 / 80.0 at updates 73 / 146 / 219 / 292.
  - Posted to the coordinator. No checkpoint is selected yet.
- 18:30Z **Dev scorings for the ORCD arms queued** (`afterok` on their training jobs):
  - `pk_ac_canon_{u73,u146,u219,final}` 30369232–35;
  - `pk_full_canon_{u73,u146,u219,final}` 30369237–41;
  - pair `runs/<RUN>/sync/ckpt/{step_000NN,final}`.
- 18:50Z **Speed pass set up.**
  - Sample: `canon_speed_inputs.py dev 30` draws a seeded 30 of the 567 common dev problems (`data/speed_dev.json`; inputs
    `eval_inputs_canon_dev_speed.jsonl` sha256 88bd518f…, `_sumres_speed` 69b6b82e…; on S3 recipe/data/).
  - Synthesis rows: `speed_{full,results,sumres}` are queued on mC2 behind `cd_syn_res_b`. One request at a time
    (MATH_EVAL_CONC=1), seed 0, pair R_res_rq9fr_final, so each generation's `seconds` is its real latency.
  - Picker rows use each scoring run's own wall time per pick (now in the report).
  - The summary writing for results + summary is batched in `gen_summaries_vllm.py`, so its cost is the summaries job's
    wall time over the problems, labeled as amortized.
  - The coordinator's renaming is applied in the report and CANONICAL_SPLIT.md: "Picker, untuned: compressed (stage-1 encoder,
    not trained to pick)". The majority-vote k=1 footnote reports 40 of the 137 k=1 problems with 3 distinct answers.
  - Test shard 3 is DONE (mP3, 18:46Z). Test shards 0 and 1 remain; they run after the dev phase.
- 20:05Z **EC2 rebalanced.** Synthesis on results + summary runs fast: `cd_syn_sumres_a` had 1,015 of 1,156 generations at
  20:02Z.
  - `cd_syn_sumres_c` (seed 4) is now also queued on mP3, behind `_a`. The copy queued on mC3 will restore the finished rows
    from S3 and skip them (math_eval skips ids already written).
  - Test shard 0 is queued on mP3 after that (solver data only).
  - Synthesis on results only, at 20:02Z: `_a` 706 / 1,156, `_b` 606 / 1,156, `_c` 493 / 578.
- ≈20:20Z **mC4 and mP3 lost to spot preemption** (both eu-west-2c; gone from `sky ls`; not a `sky down`).
  - Running then:
    - mC4: `cd_syn_res_c`, at 493 / 578 at its 20:02Z snapshot, with `cd_syn_sumres_b` queued;
    - mP3: `cd_syn_sumres_c`, just started, with test shard 0 queued.
  - Everything resumes from the S3 snapshots.
  - 20:30Z: new spot nodes mC5 and mC6 being set up (EC2 back to 4 GPUs: mC2, mC3, mC5, mC6).
- 20:45Z **mC2 also lost to spot preemption** (eu-west-2c, like mC4 and mP3).
  - Running then: `cd_syn_res_b`, at 718 / 1,156 on S3, with the three speed jobs queued.
  - 20:47Z: mC7 being set up.
  - Requeued, all resuming from S3:
    - mC5 (ap-south-1b): `cd_syn_res_c` (seed 4), then `cd_syn_sumres_b` (seeds 2,3);
    - mC6: `cd_syn_sumres_c` (seed 4), then test shard 0;
    - mC7: `cd_syn_res_b`, then the speed jobs.
  - EC2 total: 4 GPUs (mC3, mC5, mC6, mC7).
- ≈21:00Z **Main recipe changed (user, relayed by the coordinator).** Stage 1 is dropped from the main pipeline: reconstruction
  encoder `R_math_lcrec_final` → picker training on the canonical train split, nothing in between.
  - Check: `R_math_lcrec_final`'s reader adapter is zero (128 of 128 `lora_B` tensors are 0, max |x| 0; host copy, whose sha256
    matches the S3 copy the nodes fetch). The same check on `M_s1_r10_final` also gives 128 of 128 zero.
  - New main arm "Picker, trained: compressed (encoder only, reader frozen)" `M_pk_ac_lc_canon`: init `R_math_lcrec_final`, otherwise
    the canonical recipe (same packet `m_pick_ac_canon`, 24 per update, 292 updates, encoder LR 5e-5, reader LR 0, warmup 50,
    cosine, seed 0, slots 73 / 146 / 219 + final, MATH_KEEP=all), on 2 GPUs.
  - New untuned row "Picker, untuned: compressed (reconstruction encoder, not trained to pick)" `cd_pk0_ac_lc`
    (MATH_PICK_ZERO=1, `ac_canon_dev`).
  - `M_pk_ac_canon` (init `M_s1_r10_final`, ORCD 30358645) keeps running; it and `cd_pk0_ac` are relabelled appendix ablations
    "(extra stage-1 step)" in CANONICAL_SPLIT.md and the report (`canon_report.py`).
  - Locked train: the 1,500 stay locked because the reconstruction encoder trained on their runs; that holds without stage 1.
- 21:07–21:09Z **EC2 freed for a 2-GPU node** (cap 4; `sky ls` showed mC3, mC5, mC6, mC7).
  - `sky teardown mC7` (21:07Z): just set up, nothing had run on it.
  - `sky teardown mC6` (21:08Z) right after its 21:08Z S3 snapshot: `cd_syn_sumres_c` at 389 / 578 rows on S3. Test shard 0,
    queued behind it, is deferred (the test data waits for the user's dev review).
  - 21:09Z `mA1` (2× RTX PRO 6000 spot, g7e.12xlarge, us-east-2c) being set up for `M_pk_ac_lc_canon`. EC2 total: 4 GPUs
    (mC3, mC5, mA1 × 2).
  - Requeued (FIFO, each resumes from S3): mC5 `cd_syn_res_c` (571 / 578) → `cd_syn_sumres_b` → `cd_syn_res_b` (718 / 1,156);
    mC3 `cd_syn_res_a` (868 / 1,156 at 20:43Z) → `cd_syn_sumres_c` (already queued; resumes at 389) → `cd_pk0_ac_lc` →
    `speed_full` → `speed_results` → `speed_sumres`.
- 21:31Z **`M_pk_ac_lc_canon` started** on mA1 (sky job 2): "x2 packet m_pick_ac_canon (7008 items -> 292 updates of 24) init
  R_math_lcrec_final loss sft reader_lr 0". Updates 1–2: 95.0 s, 61.8 s (loss 0.5736, 0.7708); both GPUs at 100 %, 60.6 / 56.0 GB.
  - A host watcher publishes each slot (step 73 / 146 / 219) as init/M_pk_ac_lc_canon_uN once its three weight files are on S3 at
    full size, and queues its scoring: u73 → mC5, u146 → mC3, u219 → mC5 (behind their synthesis jobs). The final is published
    at exit 0 and scored on mA1.
  - ETA: final ≈ 03:50Z at the stage-1-init arm's ≈ 77 s per update; final scoring ≈ 1.6 h → dev report ≈ 06Z (+1 day).
- 22:33–23:00Z **EC2 synthesis parts done:** `cd_syn_res_a` (mC3, 22:33Z, 1,156), `cd_syn_sumres_b` (mC5, 22:38Z, 1,156),
  `cd_syn_sumres_c` (mC3, 23:00Z, 578); `cd_syn_res_c` had finished at 21:09Z (578). Pulled to cluster/ec2/eval/.
  - **Synthesis: results + summary (K = 5)** is complete (parts a + b + c), interim canonical dev: k=1 56.5, k=2 89.8, Mixed 77.5,
    Overall 80.6 (n 137 / 233 / 370 / 567). vs synthesis on full runs, Mixed: +1.8 (bootstrap CI −0.9, +4.4; W/L 74/46, sign p
    0.013). As run: median 7,283 generated tokens, median 300 s per generation.
  - Synthesis on results only waits for `cd_syn_res_b` (mC5; 2,453 of 2,835 generations in the report's merge at 23:0xZ).
  - `M_pk_ac_lc_canon` at update 69 of 292 at 23:00Z.
- 23:12Z `M_pk_ac_lc_canon` slot 73 published (init/M_pk_ac_lc_canon_u73; 5,673 s for 73 updates = 77.7 s per update); its
  scoring `pk_ac_lc_canon_u73` queued on mC5 (sky job 5, behind `cd_syn_res_b`).
- **ORCD preemption, found 23:3xZ:** `M_pk_full_canon` and `M_pk_ac_canon` were requeued and restarted together on node5202 at
  21:16:07Z (`--requeue`; each resumed from its last recovery slot). At 23:31Z: `M_pk_ac_canon` update 250 of 292 (≈ 00:25Z
  final), `M_pk_full_canon` update 158 of 292 (≈ 95 s per update → ≈ 03:00Z final). Their scorings are dependent jobs.
- 00:26Z **`M_pk_ac_canon` (appendix ablation, extra stage-1 step) trained** (ORCD 30358645; timing after the 21:16Z resume: 146
  updates, 77.97 s per update effective, peak 58.0 GB). Its scorings `pk_ac_canon_u73` / `_u146` started at 00:27Z (`_u219`,
  `_final` pending, Priority).
  - Backed up to S3 cluster/orcd/runs/M_pk_ac_canon/ one checkpoint at a time (`final`, `step_00073` / `00146` / `00219`, 8 files
    each, bytes equal host vs S3; host copies removed for disk), plus logs; the recovery copies (AC_MODELS / LORAS) were left out.
- 00:47Z **"Picker, untuned: compressed (reconstruction encoder, not trained to pick)" `cd_pk0_ac_lc` scored** (mC3; 3,402 items,
  5,877.9 s, peak 35.5 GB, reader_zero true). Interim canonical dev, k=1 / k=2 / Mixed / Overall: **50.1 / 81.1 / 69.6 / 77.9**
  (stage-1-encoder untuned row: 45.7 / 73.3 / 63.1 / 76.3). Mixed pairs: − synthesis on full runs −6.0 (CI −10.0, −2.1; 102/165,
  p 0.000); − untuned picker on full runs +6.7 (+2.5, +10.7; 154/116, p 0.024); − the stage-1-encoder untuned row +6.5 (+2.5,
  +10.5; 168/107, p 0.000). Mixed by band 7–8 / 8.5 / ≥ 9: 71.0 / 66.4 / 71.2. 1.73 s per pick.
  - 00:43Z slot 146 published; `pk_ac_lc_canon_u146` queued on mC3 (sky job 11, behind the speed jobs).
- 01:19Z **`cd_syn_res_b` done** (mC5; 1,156). **Synthesis: results only (K = 5)** complete (parts a + b + c), interim canonical dev
  k=1 / k=2 / Mixed / Overall: 56.5 / 90.0 / 77.6 / 80.3; Mixed by band 81.8 / 74.6 / 71.4. Mixed − synthesis on full runs +1.9
  (CI −1.0, +4.9; 75/64, p 0.396). As run: median 20,474 generated tokens, median 1,303 s per generation, 50 length-capped.
  All three synthesis rows are now complete.
- 01:13Z `speed_full` done (mC3): 30 problems one request at a time, 1,307.9 s segment. `speed_results`, `speed_sumres` follow.
- 02:13Z `M_pk_ac_lc_canon` slot 219 published; `pk_ac_lc_canon_u219` queued on mC5 (sky job 6, behind `_u73`).
- ≈02:05Z ORCD `pk_ac_canon_u73` / `_u146` done (5,923.5 / 5,924.5 s, 3,402 items each; pulled, on S3 cluster/orcd/eval/);
  `_u219` / `_final` running on node5106. Interim, appendix ablation (extra stage-1 step), k=1 / k=2 / Mixed / Overall: u73
  76.2 / 90.2 / 85.0 / 81.5; u146 76.5 / 89.9 / 85.0 / 81.5 (Mixed by band 7–8 / 8.5 / ≥ 9: 89.5 / 80.4 / 80.9 and 90.9 / 77.8 /
  80.9). No slot selected yet (u219 and final pending).
- 02:59Z **"Picker, trained: full runs (reader LoRA)" `M_pk_full_canon` trained** (ORCD 30357557; after the 21:16Z resume: 219
  updates, 93.85 s per update effective, peak 71.9 GB). Backed up to S3 cluster/orcd/runs/M_pk_full_canon/ checkpoint by
  checkpoint (`final`, `step_00073` / `00146` / `00219`, 8 files each, bytes equal; host copies removed). Scorings
  `pk_full_canon_u73` / `_u146` started 03:06Z (node5203); `_u219` / `_final` wait for GPUs (QOS cap).
- 03:03Z **Main arm slot u73 scored** (`pk_ac_lc_canon_u73`, mC5; 3,402 items, 5,849.9 s, reader_zero true). Interim, "Picker,
  trained: compressed (encoder only, reader frozen), update 73 of 292", k=1 / k=2 / Mixed / Overall: **67.4 / 87.4 / 80.0 / 80.3**;
  Mixed by band 83.2 / 75.3 / 79.3. Mixed pairs: − synthesis full runs +4.3 (CI −0.2, +8.7; 111/87, p 0.102); − synthesis results
  only +2.4 (−2.0, +6.8; 101/92, p 0.565); − its untuned init +10.4 (+7.6, +13.1; 165/62, p 0.000); − the stage-1 ablation at u73
  −5.0 (−7.8, −2.3; 52/87, p 0.004); − results-only reader LoRA at u73 −2.2 (−4.7, +0.3; 35/73, p 0.000). No slot selected
  (u146 / u219 / final pending).
- 03:29Z `speed_results` done (mC3): 30 problems one request at a time, 7,652.6 s segment (`speed_full`: 1,307.9 s). `speed_sumres`
  running; `pk_ac_lc_canon_u146` behind it on mC3.
- 03:45Z **Main arm `M_pk_ac_lc_canon` trained** (mA1, exit 0; 292 updates, 22,413 s, ≈ 76.8 s per update; no preemption). On S3
  cluster/ec2/runs/M_pk_ac_lc_canon/ (ckpt `final`, `step_00073` / `00146` / `00219`, 8 files each). Final published as
  init/M_pk_ac_lc_canon_final (valid, complete); `pk_ac_lc_canon_final` queued on mA1 (sky job 3, 03:46Z).
- ≈03:45Z ORCD `pk_ac_canon_u219` / `_final` done (5,778.3 / 5,770.2 s); pulled, on S3. **All four slots of the ablation arm
  (extra stage-1 step) are scored**, interim, k=1 / k=2 / Mixed / Overall: u73 76.2 / 90.2 / 85.0 / 81.5; u146 76.5 / 89.9 /
  85.0 / 81.5; u219 77.7 / 89.0 / 84.8 / 81.5; final 79.3 / 88.3 / 85.0 / 81.5.
  - Selection rule (highest canonical-dev Mixed, the same for every arm), unrounded from scores/canonical/dev.json: u73 85.000
    (1,887 of 2,220 picks = 370 problems × 6 orderings), u146 and final 84.955 (1,886), u219 84.820 (1,883) → **u73**, by one pick:
    the four slots are within 4 picks of 2,220.
  - Results-only arm (reader LoRA), all slots scored earlier: u73 82.207, u146 80.901, final 79.955, u219 79.595 → **u73**.
- 04:17Z **Speed pass done** (mC3; 30 seeded dev problems, seed 0, one request at a time, vLLM, RTX PRO 6000; per generation,
  median (mean) wall s / median input tokens / median generated tokens): full runs 36.9 (43.6) / 10,637 / 2,755; results only
  252.5 (255.1) / 234 / 19,666; results + summary 82.5 (87.0) / 1,102 / 6,471, plus the summaries amortized 2.46 s per problem
  (`summ_canon_dev`: 1,423 s of generation over 578 problems, batched). A K = 5 row costs 5 generations. Pickers (from their
  scoring runs, HF forward, micro-batch 1): 2.40 s per pick (full runs), 0.13 s (results only), 1.73 s (compressed, encoder
  included). `canon_report.py` now has `--speed` / `--summ` for this table. `pk_ac_lc_canon_u146` starts on mC3 next.
- 04:44Z **Main arm slot u219 scored** (`pk_ac_lc_canon_u219`, mC5; 5,788.0 s, reader_zero true): k=1 / k=2 / Mixed / Overall
  75.5 / 86.5 / **82.4** / 80.9 (u73: 67.4 / 87.4 / 80.0 / 80.3); Mixed by band 85.3 / 79.6 / 79.5. u146 (mC3) and final (mA1)
  still scoring.
  - 04:45Z `sky teardown mC5` (idle after u219; its outputs are on S3 and pulled). EC2: mA1 (2) + mC3 = 3 GPUs.
- ≈05:20Z ORCD `pk_full_canon_u73` / `_u146` done (8,142.8 / 8,133.2 s; pulled, on S3). "Picker, trained: full runs (reader
  LoRA)", k=1 / k=2 / Mixed / Overall: u73 70.3 / 91.4 / 83.6 / 81.2; u146 83.3 / 87.7 / 86.1 / 81.8 (Mixed by band 87.0 / 81.0 /
  79.3 and 90.7 / 81.4 / 81.8). `_u219` / `_final` running (≈ 06:00Z).
- 05:29Z **Main arm final scored** (`pk_ac_lc_canon_final`, mA1; 5,818.4 s, reader_zero true): 74.8 / 86.8 / 82.3 / 80.9 (Mixed by
  band 86.2 / 78.4 / 78.6). Main arm so far, Mixed: u73 80.0, u219 82.4, final 82.3; u146 still scoring on mC3.
  - 05:31Z `sky teardown mA1` (idle; the run and every scoring are on S3, scorings pulled). EC2: mC3 only (1 GPU).
- 06:01Z **All dev rows scored**: `pk_ac_lc_canon_u146` (mC3, 5,799.5 s), ORCD `pk_full_canon_u219` / `_final` (8,170.0 / 8,036.2 s);
  pulled, on S3. 06:02Z `sky teardown mC3` (idle; every output on S3 and pulled). **EC2: 0 nodes.** ORCD: no jobs.
- ≈06:10Z **Canonical dev report** (`CANONICAL_DEV.md`, no longer interim; `scores/canonical/dev.json`). Slot selection by the
  approved rule (highest dev Mixed, unrounded, same for every arm; Mixed at updates 73 / 146 / 219 / 292):
  - compressed, main (`M_pk_ac_lc_canon`): 80.00 / 81.17 / 82.43 / 82.34 → **u219**: k=1 75.5, k=2 86.5, Mixed **82.4**, Overall 80.9;
  - full runs (reader LoRA): 83.60 / 86.08 / 86.71 / 87.21 → **final**: 84.2 / 89.0 / 87.2 / 82.0;
  - results only (reader LoRA): 82.21 / 80.90 / 79.59 / 79.95 → **u73**: 70.3 / 89.2 / 82.2 / 80.8;
  - compressed, extra stage-1 step (ablation): 85.00 / 84.95 / 84.82 / 84.95 → **u73**: 76.2 / 90.2 / 85.0 / 81.5.
  - Main (u219) on Mixed: − synthesis full runs +6.8 (CI +1.8, +11.7; 117/68, p 0.000); − synthesis results only +4.9 (+0.1,
    +9.7; 111/70, p 0.003); − synthesis results + summary +5.0 (−0.1, +9.9; 100/71, p 0.032); − majority +16.6; − its untuned
    init +12.8 (+9.6, +15.9; 176/54); − untuned full-runs picker +19.5; − full-runs reader LoRA (final) −4.8 (−8.4, −1.2; 43/63,
    p 0.065); − results-only reader LoRA (u73) +0.2 (−3.4, +3.8; 52/50, p 0.921); − stage-1 ablation (u73) −2.6 (−5.7, +0.5;
    62/65, p 0.859).
  - The selected rows are picked on dev itself, so they are slightly optimistic on dev; the test split (after the user's review)
    is the clean number.

## 2026-11-25: the two gaps (ours vs the full-runs reader-LoRA picker on k=1; ours vs the stage-1 ablation on k=2)

New agent took over at ≈10:30Z (the previous one was cancelled mid-task). All work is on canonical dev only.
- 10:4xZ **Task 1, error breakdown** (`recipe/canon_errors.py`, CPU, existing picks; → `math/CANONICAL_DEV_ERRORS.md`,
  `scores/canonical/dev_errors.json`). Ours = `pk_ac_lc_canon_u219`, vs `pk_full_canon_final` and `pk_ac_canon_u73`. Mixed n 370.
  - Ours − full runs (reader LoRA): k=1 −8.6 (W/L/T 20 / 35 / 82), k=2 −2.5 (23 / 28 / 182). The k=1 loss is largest at 7–8
    (−14.6, n 65) and in the 2nd length quartile (−21.4, n 35).
  - Ours − stage-1 ablation: k=1 −0.6 (37 / 33 / 67), k=2 −3.7 (25 / 32 / 176); the k=2 loss is spread over every band (−3.6 to
    −3.9) and is larger when the lone wrong run is the shortest (−5.2, n 58) than the longest (−3.7, n 112).
  - Ours is consistent and over-confident: all 6 orderings give the same outcome on 86.9 % of k=1 problems, and **all 6 are wrong on
    19.0 % of k=1 problems** (full runs 8.0 %, ablation 7.3 %). 1,546 of 2,220 Mixed picks have probability ≥ 0.9, 84 % right
    (ablation: 308 such picks, 93 % right). ECE 0.140 / 0.119 / 0.159; AUROC of the pick probability 0.562 / 0.516 / 0.652.
  - k=2 failures (a wrong k=2 pick is always the lone wrong run): ours 46 of 233 problems with any wrong pick (full 40, ablation 40);
    the wrong and right answer strings are not closer on failed problems (difflib 0.16 vs 0.11). 18 k=2 problems fail only for ours.
  - The previous agent's `picker_build.py` change (arm `ac5` = the compressed picker view at r 0.2) is kept; the r=1/5 items were
    built by it at 10:13–10:22Z (`m_pick_ac5_canon` 7,008 items sha256 507697e8…, `ac5_canon_dev.pkl` 3,402 items 0d8b6358…; S3).
- 10:5xZ **Task 3 check**: the lcrec packet (`packets/m_lcrec_v1/items.pkl`, the training items of `R_math_lcrec_final`) holds 2,307
  items at r 0.1 and **2,176 at r 0.2**, so r = 1/5 was in its training. `mA2` (2× RTX PRO 6000 spot) being set up for it.
- 10:51Z **Task 3 launched**: `M_pk_ac5_lc_canon` on mA2 (2 GPUs; packet `m_pick_ac5_canon`, 7,008 items → 292 updates of 24,
  init `R_math_lcrec_final`, reader LR 0; canonical recipe), ≈ 85 s per update → final ≈ 17:45Z.
- 11:0x–12:15Z **Reading stage, dev generation and writer check** (`recipe/reading_build.py`, `reading_gen.py`; bundles
  `math_code_v13`, `v14`; EC2 mR1 / mR2, 1 GPU each):
  - Turns joined back to the stored run text exactly for all 15,666 train and 1,734 dev runs; specs: train 31,306 (2 per run), dev
    panel 100 per template 1–10 + 150 generated-question spans.
  - Dev answers, fixed templates (`rd_a_fixed_dev`): 1,000 prompts, 9.11M prompt tokens in 573 s. 816 ended on their own, 184 hit the
    320-token cap (templates 4 and 6 most). Both kinds are kept as KL targets (`ANSWER_OK`).
  - Writer versions on the 150 dev spans: v1 68 kept, nearly all "How did … evolve from X to Y"; v2 (assigned openings) 59;
    v3 (+ conclusion filter, 6 candidates) 113. The coordinator flagged content leaks in v3, so v4 adds the tightened prompt and the
    content filter (≥ 2 run-only content words), with 12 candidates: **97 of 150 (65%)**. Details are in `READING_STAGE.md`.
  - `reading_gen.py --n`: an n>1 first try with vLLM `SamplingParams(n=…)` returned one output per request, so each candidate is
    now its own request (seed + 1000 c, adjacent, prefix-cached).
  - Train prompts: answer prompts (fixed) 31,306 / 189.2M tokens; S3 and ORCD. The writer prompts were rebuilt with v4 at 12:16Z.
  - Two-shard jobs mirroring one S3 folder could overwrite each other's shard file with a stale copy (s3x putdir re-uploads a
    restored file whose size differs). So every shard now gets its own job name (`rd_w_train_s0` / `_s1`,
    `rd_a_fixed_train` / `_s1`); the first same-name writer jobs were cancelled before they ran.
  - `READING_STAGE.md` written (design, encoder view, filters, counts, GPU-h / ETA, samples) and posted to the coordinator at 12:00Z.
- 11:27–11:41Z **Task 2, probe A, ours** (`prA_u219`, EC2 mR2, 1,559 runs in 828 s): the 9B names the run's final answer from ours'
  compressed run for **1.2%**; the full-text ceiling's first 288 runs give 84.7%. The other probe A / B jobs are on ORCD
  (30453481/2, 30453485/87/98, 30453511/18, prA_full 30457283; pending) and EC2 (prA_lcrec). ORCD prA_lcrec 30453477 was cancelled
  by mistake while it was already running (I meant to cancel a pending duplicate); it is rerun on EC2.
- 12:1xZ Coordinator: the picker's view already shows each run's `Final answer: X` as text (`build_packets.synth_views`), so probe A
  is not about the picker's errors; noted in `READING_STAGE.md`. Direct test added to `canon_errors.py` (+ the results-only arm
  `pk_res_canon_u73`): on the 218 of 233 k=2 problems whose two right answers are the same text, ours still picks the lone wrong run
  in some ordering on 43 (accuracy 86.2%); the results-only picker 34 (88.9%), the ablation 39 (89.8%), full runs 38 (88.5%).
- 12:2x–12:50Z Probes from ORCD (all exit 0) and EC2: probe A (exact answer from the run alone, 1,559 runs): ours u219 1.2%,
  `R_math_lcrec_final` 2.1%, stage-1 ablation u73 54.4%, `M_s1_r10_final` 81.8%, full text 84.7% (first 288 runs; the full job runs
  on ORCD 30457283). Probe B (same answer? 636 balanced pairs): ours 53.5, lcrec 50.8, ablation 61.3, s1 72.0, full 77.4.
  `READING_STAGE_PROBE_INTERIM.md`.
- 12:3x–12:50Z Writer v4 train prompts (31,306, 200.4M tokens) → `prompts_writer4_canon_train.jsonl`. Shards: 0/2 on mR2
  (`rd_w_train_s0`), 1/4 on mR1 (`rd_w_train_q1`), 3/4 on ORCD 30460104 (`rd_w_train_q3`). Generated dev answers for v4 questions
  (`rd_a_gen5_dev`, 97: 91 ended on their own). Dev panel `packets/m_read_panel_v1` built (1,097 items + the same with the run
  withheld; S3 + ORCD). Panels of the base encoders queued on ORCD: `rp_lcrec` 30460136, `rp_s1r10` 30460137.
- 12:4xZ Training-speed smoke `M_read_smoke` (ORCD 30459385, 2 GPUs, 600 fixed-arm train items = 25 updates of 24, from the
  partial shard-0 answers; packet `m_read_smoke_v1`, discarded after timing).
- 12:52Z `M_read_smoke` (2 GPUs) failed at start: the trainer's distributed path accepts KL only from a precomputed
  `teacher_targets_file` (`ac_model_training.py` __post_init__). Two smokes now: `M_read_smoke1g` (1 GPU, online teacher,
  30460949) and the 2-GPU path: `recipe/teacher_targets.py` precomputes the frozen 9B's top-32 targets (the trainer's own
  `_store_teacher_targets`; reader asserted zero), `sec45_train.py --teacher-targets`, `math_job.sh tteach / tmerge`, bundle
  `math_code_v15`; `tt_smoke` 30460996 → `M_read_smoke2g` 30461016 (afterok). The faster path is used for both arms.
- 13:2x–13:40Z Fixed-arm train answers complete: 31,306 (26,502 ended on their own, 4,804 at the 320-token cap; EC2 shard 0 4,642 s,
  ORCD shard 1). Built `packets/m_read_fixedall_v1` (all 31,306; 0 dropped) for the mix arm. Held-out reading panel of the base
  encoders (`READING_STAGE_PANEL_BASE.md`): `R_math_lcrec_final` gap closed −0.56 to −0.90 per kind (worse than no run at all);
  `M_s1_r10_final` 0.71–0.78 on every kind, held-out 8 and 10 included.
- 13:3xZ Smoke `M_read_smoke1g` (1 GPU, online teacher): the first 8 updates of 24 took 31–43 s. So the reading arms train on 1 GPU
  each (24 per update = the same update as 2 × 12); the precompute path stays unused. `M_read_smoke2g` was cancelled.
- 13:4xZ Coordinator / user: pure arms with a lineage table (`READING_STAGE.md`), hill-climbing allowed if explainable, probes A / B
  before and after every picker. **P5 `M_pk_ac_mix8_canon`** (ORCD 30463957): the canonical picker packet + 2,336 fixed-arm reading
  examples (8 per update, 32 per update, 292 updates; `recipe/mix_packet.py`, `packets/m_pick_ac_canon_mix8_v1`), SFT, init R.
  Probe items at r 0.2 for P2 (`probe*_ac5_dev.pkl`); R at r 0.2 probes queued (30464022/3).
- 14:0x–14:25Z Writer train shards 3/4 (ORCD, 94,104 candidate rows) and 1/4 (mR1, 93,216) done. Train pass rate (version 4):
  3/4 4,941 of 7,842 specs (63.0%), 1/4 4,932 of 7,768 (63.5%); about the dev rate, above the 50% line. Their answer prompts
  (`prompts_answer_gen_q3_canon_train.jsonl` 26.6M tokens, `_q1_` 26.0M) run per shard: q3 on ORCD 30467637 (pending), q1 on mR1
  (`rd_a_gen_train_q1`). P5 `M_pk_ac_mix8_canon` started on ORCD ≈ 14:10Z. R at r 0.2 probes (P2's "before";
  `READING_STAGE_PROBE_BASE5.md`): probe A 2.4%, probe B 49.4% (same 5.7 / different 93.1), the same as R at r 0.1 (2.1 / 50.8).
- 14:49–15:22Z Generated-arm answers q1 (mR1, 4,932 rows) and q3 (ORCD 30467637, 4,941) done. Writer shard 0/2 done 15:13Z
  (mR2, 188,352 candidate rows; 10,031 of 15,696 specs get a question, 63.9%). Its answers run as two shards of one prompt file
  (`prompts_answer_gen_s0_canon_train.jsonl`, 52.6M tokens): 0/4 on mR2 (`rd_a_gen_train_s0a`), 2/4 on mR1 (`rd_a_gen_train_s0b`;
  the file holds only the runs of writer shard 0/2, i.e. sha1 ≡ 0 mod 2). A chain (`read_chain.sh`, scratchpad) then rebuilds the full
  generated answer prompts, builds `m_read_fixed_v1` / `m_read_gen_v1` and starts P3 / P4 (1 GPU each on mR2 / mR1). A first chain
  run passed relative paths after a `cd` and built 0 prompts; it was stopped before any job was queued and rerun with absolute paths.
  While mR1 waits: probes A / B of the P2 slot u73 (`prA_ac5_u73`, `prB_ac5_u73`). P5 slots are scored on ORCD as they land
  (`p5_slots.sh`, only while our ORCD jobs hold < 4 GPUs). P2 u73 / u146 scoring on ORCD (30466322, 30469663). CSAIL 14:2xZ: h200 7/7
  and gh200 4/4 in use.
- 15:59Z P2 slot u73 scored (ORCD 30466322, 3,402 items in 7,158 s): dev Mixed 80.9 (k=1 66.3, k=2 89.5), vs P0 at u73 80.0
  (paired +0.9, CI −0.9 to +2.7, p 0.111) and P0's chosen u219 82.4. `canon_report.py` names the lineage arms (P2, P3, P4, P5
  rows and their slot selection). `prB_ac5_u73` first failed on mR1 (its cached `data/picker_v1` predates `probeB_ac5_dev.pkl`);
  the file and the new SHA256SUMS were added to S3 `packets/picker_v1`, the failed job's S3 output folder was removed, and it was
  requeued on mR2 (fresh fetch). mR2 also runs the reading panel of P0 u219 (`rp_u219`) before P3. The P3 / P4 trainer logs are
  copied every 10 min to `logs/train_M_rd_{fixed,gen}.log` (host) and S3 `cluster/ec2/logs/` (coordinator: KL per update).
- 16:03–16:25Z Generated-arm answers complete (19,904: 18,949 ended on their own, 955 at the cap; 1.67 GPU-h). Writer total 4.61
  GPU-h; pass rate over all train specs 19,904 of 31,306 (63.6%). Packets `m_read_fixed_v1` / `m_read_gen_v1` built (19,904 items
  each, same specs, 0 dropped; 829 updates of 24; S3). **P3 `M_rd_fixed`** (mR2, sky job 18) and **P4 `M_rd_gen`** (mR1, job 17)
  queued: 1 GPU, KL to the frozen 9B (online teacher), init R, reader LR 0, encoder 5e-5, 24 per update, slots every 208 updates
  (`MATH_KEEP=all`), bundle `math_code_v15`. Each node first finishes one reading-panel job (`rp_u219` = P0's chosen slot, `rp_u73`
  = P0 at u73; they also kept the nodes from auto-stopping while idle). Probes of P2 u73 (`READING_STAGE_PROBE_P2_U73.md`): probe A
  7.3%, probe B 50.0% (it answers "different" on every pair: same 0.0, different 100.0).
- 16:29–16:55Z **mR2 lost to a spot reclaim** (eu-west-2c) while `rp_u219` ran and P3 waited behind it. A new mR2 (ap-south-1b)
  was set up; P3 `M_rd_fixed` started there at 16:44Z (update 1: KL 0.934, 27.7 s). `rp_u219` was moved to ORCD (30482351).
  P4 `M_rd_gen` is starting on mR1 after `rp_u73`. Reading panel of P0 at u73 (`READING_STAGE_PANEL_LINEAGE.md`): gap closed
  −0.02 to +0.04 on every kind, i.e. about as informative as no run at all (R: −0.56 to −0.90; stage 1: 0.71–0.78).
  The ORCD 4-GPU cap is enforced by the QOS (a fifth job pends with QOSMaxGRESPerUser).
  Chains for the next steps, all in the scratchpad:
  - `p3_next.sh`: after `M_rd_fixed`, it publishes the init and queues the panel and probes A / B on mR2. When P2 has exited it
    starts the P3 picker `M_pk_rd_fixed_canon` on mA2 (2 GPUs, the canonical recipe) and scores each slot on ORCD.
  - `p4_next.sh`: after `M_rd_gen`, it does the same with mR1 for the panel and probes. The P4 picker `M_pk_rd_gen_canon` trains
    on ORCD (2 GPUs) and its slots are scored there.
  - `orcd_backup_runs.sh`: copies the ORCD runs P5 and P4 to S3 when their final lands.
- 17:0xZ P2 slot u146 scored: dev Mixed **84.1** (k=1 73.7, k=2 90.1). Paired vs P0 at u146: +2.9 (CI +0.2 to +5.7, sign-test p 0.33);
  vs P0's chosen u219: +1.6 (CI −0.9 to +4.3). P3 (16:44Z) and P4 (16:55Z) are training (≈ 25 s per update → ≈ 6 h each).
  `reclaim_watch.sh` (scratchpad) sets a lost spot node up again and relaunches its run (resumes from the S3 recovery slot):
  P3, P4, P2.
- 17:1xZ Overnight automation (scratchpad; each script stops on ORCD exit 97 and never retries):
  - `after_slots.sh KEY`, one per arm P2 / P5 / P3 / P4. When all four dev scorings of the arm exit 0, it reruns the canonical
    report and takes the slot with the highest dev Mixed. It then runs probes A / B on that slot on ORCD, writes
    `READING_STAGE_PROBE_<KEY>_AFTER.md` and commits it with `CANONICAL_DEV.md`.
  - Still to do by hand: the reports of the reading panels and the "before" probes of the P3 / P4 encoders. Their jobs are queued
    by `p3_next.sh` / `p4_next.sh`.
- 17:1x–17:32Z **Run-substitution ablation** (coordinator's dev diagnosis: does our picker use the run content?).
  `picker_build.py --ablate xprob|swap` builds the variants for the canon_dev Mixed problems × 6 orderings, arms ac and full. The
  answer lines and labels stay real; only the runs change. They are written as `data/picker_v1/<arm>_canon_dev_<ablation>.pkl`.
  - **xprob, "runs from another problem"**: a seed-0 derangement over the 378 Mixed problems, each run kept at its position.
  - **swap, "runs swapped between agents"**: agent i shows the run of agent i+1 mod 3.
  - **Items built**: 2,220 of 2,268 for each file. The 72k guard drops 8 problems: for swap the same 8 as the unablated items, for
    xprob a different 8.
  - **Scoring**, ORCD at `--nice=10000` (behind the lineage arms): `ab_ours_xprob` 30485865, `ab_ours_swap` 30485867 (ours u219,
    reader asserted zero), `ab_full_xprob` 30485868 and `ab_full_swap` 30485869 (`M_pk_full_canon` final).
  - **Report**: `canon_run_ablation.py` → `CANONICAL_DEV_RUN_ABLATION.md`, written and committed by `ablate_chain.sh` /
    `ablate_finish.sh` when the jobs end.
  - The empty `cluster/orcd/eval/pk_rd_*_canon_u73` folders on the host are placeholders made by `after_slots.sh`'s polling
    (`orcd_pull.sh` creates the local folder before its rsync). Nothing exists on ORCD or S3.
- 17:5xZ **Compaction re-timing** (coordinator, low priority, dev only). `timing_chain.sh` (scratchpad) waits until P3's
  panel / probes are queued on mR2, then queues two jobs behind them with the existing tooling (`agent_eval/launch.sh` →
  `dev75_node.sh run`):
  - Both jobs: dev-206, the first 30 prefixes, agents per GPU 1, seed 2, tag `d206time_v1`, `RUN_TIMEOUT=7200`.
  - Job 1, `summary_write`: the untuned 9B, uncapped summary.
  - Job 2, `ac_2000` with `S2_ce_r10_c20_s012`: hidden residuals, `--max-turns 1`, so only the encode is timed.
  The run notes holding `ac_compact_seconds` are not mirrored to S3, so the chain copies them off the node.
  `compaction/timing_report.py` reproduces the kit's panel (c) numbers: mean, bootstrap 95% CI and the ratio. The chain writes
  `compaction/TIMING_NEW_RECIPE.md` and commits it. Expected ≈ 23–24Z.
- 18:2xZ **Picker speed pass, apples to apples** (coordinator, low priority, dev only). Ours u219 (`init/M_pk_ac_lc_canon_u219`) on the
  speed pass's seeded 30 dev problems (`data/speed_dev.json`, the 30 the synthesis arms were timed on). One request at a time.
  - One pick = the encoder pass over the 3 runs (one encoder call) + one reader forward reading the label log-probs.
  - Timed end to end with CUDA synchronized; the encoder call is timed separately for the encoder share. Model load and 3 warm-up
    picks are not timed.
  - Engine: HF batch 1, the trainer's eval path the scored picks used. Not vLLM: the vLLM residual path only generates, and a
    teacher-forced label read through it would be new engine work (more than the ~1 h allowed).
  - Two kernel settings (deterministic, as scored; default) × all 6 orderings; the headline is ordering p012 (one pick per problem).
  - New `recipe/picker_speed.py`, `math_job.sh pspeed`, bundle `math_code_v16` (only math/ files differ from v15; `activation`
    identical). `canon_report.py --pick-speed NAME:DIR` adds the rows and the ratios to the speed pass.
  - Runs on EC2 mA2 in the idle gap between the P2 picker's end and the P3 picker's start (which waits for P3's reading stage, ≈ 23Z+),
    so it delays no lineage arm (`speed_chain.sh` → `eval/pspeed_u219`).
- 18:23–18:32Z `pspeed_u219` on mA2 (exit 0; 360 timed picks = 30 problems × 6 orderings × 2 kernel settings, 541.7 s with load).
  All 360 picks match the scored `pk_ac_lc_canon_u219` picks (log-probs identical). The rows are in CANONICAL_DEV.md's speed pass
  (`canon_report_final_cmd.sh` adds `--pick-speed` once the run has finished). Per pick, ordering p012, deterministic kernels:
  median 0.82 s, mean 1.45 s, encoder 81 % of the wall time. Time grows with run length. mA2 then waits idle for the P3 picker.
  The same report run added the first P5 row (u73, scored on ORCD).
- 18:4xZ **Ablation scoring moved to the idle mA2.** Three of the four run-substitution scorings now run on EC2 mA2 (FIFO, bundle
  `math_code_v15`, the same as ORCD): `ab_ours_xprob`, `ab_ours_swap`, `ab_full_xprob` (≈ 2 s per item → ≈ 4 h).
  - Why: mA2 waits idle for the P3 picker until ≈ 23Z+, and at nice 10000 on ORCD these would have waited behind every lineage
    scoring and the P4 picker.
  - Their pending ORCD jobs were cancelled by id (30485865, 30485867, 30485868). `ab_full_swap` stays on ORCD (30485869).
  - Full-runs pair: `init/M_pk_full_canon_final`, an S3 copy of the S3 backup of ORCD `runs/M_pk_full_canon/sync/ckpt/final`.
  - `ablate_chain2.sh` replaces the old chain's wait and the finish step: it pulls, writes the report and commits.
- 18:3xZ P5 check for the coordinator (no run). The SFT loss is a per-example mean:
  - Each example's objective is its token mean; a picker example's is −log p(correct label).
  - Update loss = Σ objective × weight / 32. All weights are 1.0, so picker examples hold 24/32 of each update.
  - Reading examples in `m_pick_ac_canon_mix8_v1`: 2,336, target tokens mean 251.0, median 252, 380 at the 320 cap.
- 19:3xZ ORCD:
  - P2 u219 scoring finished (30480651, 2:00 h). `rp_u219` finished (30482351, 31 min).
  - P5 `M_pk_ac_mix8_canon` (30463957) was preempted after it saved update 219 and is requeued (pending). The trainer resumes from
    its last kept slot.
  - `p5_slots.sh` counted pending jobs as GPUs in use, so u146 / u219 had not been submitted. It is replaced by `p5_slots2.sh`, which
    submits each slot and lets the QOS enforce the cap: u146 is 30498718 (pending); u219 and final follow.
  - Reading panel of P0 at u219 added to `READING_STAGE_PANEL_LINEAGE.md`: gap closed +0.02 to +0.06 on every kind (u73: −0.02 to
    +0.04). The picker encoder stays far from stage 1 (0.71–0.78).
- 21:1xZ **P2 complete on dev.** The final slot was scored (30490063). Slot by dev Mixed: u73 80.9, u146 84.1, u219 83.1, final 83.8.
  `after_slots.sh` chose **u146**: +1.6 vs P0 u219 (CI −0.9 to +4.3, p 0.53). Its probes A / B (after) were submitted on ORCD as
  30510948 / 30510950 and are waiting on partition priority. P3 reading at update 402/829 (21:1xZ).
- 21:2xZ Ablation: `ab_full_swap` also moved to mA2 (sky job 7, after `ab_full_xprob`). ORCD 30485869 was cancelled while pending,
  since ORCD is congested (1 of our GPUs running, the rest waiting on partition priority). `ablate_chain3.sh` replaces chain2.
  - Expected end ≈ 01Z, before the P3 reading stage ends (update 402/829 at 21:1xZ, ≈ 33 s per update).
  - Interim results (not committed): ours u219, dev Mixed 82.3 with the real runs, 75.2 with runs from another problem, 73.9 with
    runs swapped between agents.
- 00:56Z **Run-substitution ablation complete** (`CANONICAL_DEV_RUN_ABLATION.md`, df96625). All four ablated scorings ran on EC2 mA2
  (bundle v15); the unablated rows are the existing scorings. Common set: 362 Mixed problems × 6 orderings.
  - Dev Mixed for ours u219: 82.3 with the real runs, 75.2 with runs from another problem, 73.9 with runs swapped.
  - Dev Mixed for the full-runs LoRA picker: 87.5 real, 69.6 from another problem, 78.4 swapped.
  - On k=1 with swapped runs, ours follows the right answer line in 61.4 % of picks and the right run in 25.5 %; the full-runs
    picker 52.2 % / 25.1 %.
- 02:04Z / 02:09Z **P3 / P4 reading stages done** (829 updates each; `init/M_rd_fixed_final`, `init/M_rd_gen_final`). Their
  reading panels and before-probes are queued: `rp/prA/prB_rd_fixed` on mR2, `rp/prA/prB_rd_gen` on mR1. The compaction re-time is
  queued on mR2 behind them.
- 02:09Z **The P3 picker launch failed: mA2 no longer existed.** The node has SkyPilot's 30-min idle auto-down. It went idle when the
  last ablation job ended (00:54Z) and was torn down before P3's reading ended. My scheduling error (the gap fill did not account
  for the auto-down).
  - 02:13Z mA2 was set up again: 2 spot GPUs, us-east-2c; `sky ls` showed 2 GPUs before, so 4 in total.
  - 02:2xZ `M_pk_rd_fixed_canon` launched there with p3_next's exact command (sky job 2). Started at 02:25Z, about 20 min later
    than planned.
  - `p3_next.sh` still runs and picks up the slots from S3 under the same run name.
  - `reclaim_watch.sh M_pk_rd_fixed_canon` now watches the run (relaunch/M_pk_rd_fixed_canon.sh).
- 02:4xZ **Reading panels of the P3 / P4 encoders** (`READING_STAGE_PANEL_LINEAGE.md`). Gap closed:
  - P3 `M_rd_fixed_final`: 0.72–0.80 on every kind; KL 0.086–0.130.
  - P4 `M_rd_gen_final`: 0.72–0.80; KL 0.084–0.132.
  - For comparison, stage 1 0.71–0.78 and R −0.90 to −0.56.
  - The held-out kinds also transfer: kind 8 is 0.72 for both, kind 10 is 0.79 for both, generated questions on dev spans 0.74 / 0.76.
- 03:2xZ **Probes A / B of the P3 / P4 reading encoders** (before the picker; `READING_STAGE_PROBE_READING_BEFORE.md`):
  - P3: probe A 87.0, probe B 70.9 (same 96.2 / different 45.6).
  - P4: probe A 87.1, probe B 73.0 (same 95.9 / different 50.0).
  - For comparison: R 2.1 / 50.8, stage 1 81.8 / 72.0, full text 88.4 / 77.4.
- 04:1xZ **Compaction re-time done** (`compaction/TIMING_NEW_RECIPE.md`; 94aca9b, then the cold-start row). mR2, dev-206 first
  30 prefixes, one run at a time.
  - Text summary write (untuned 9B, uncapped): 6.16 s [5.92, 6.40].
  - AC encode (`S2_ce_r10_c20_s012`, 1/10): 1.94 s [1.09, 3.63] with all 30 encodes, so 3.2× [1.7, 5.8].
  - The first encode of the process took 26.37 s (cold start); the other 29 took 1.06–1.16 s. Without it: 1.09 s [1.09, 1.10], so
    5.6× [5.4, 5.8] (paper: 5.5×).
  - The text writes show no cold start: vLLM warms up before the first request.

## 2026-12-07: held-out canonical TEST (user-authorized: "Oh we haven't done the held out test yet Okay you can do it now")
Read once. Every slot and recipe is fixed by dev; nothing is chosen on test. Report: `math/CANONICAL_TEST.md` (pending).
- Solver shards `dev_hard/tqa_math_canon_test_{0..3}` (9,612 rows, untuned 9B, seeds 0..2, 40k cap, EC2 Podman).
  - 2 and 3 were already DONE on S3 (Nov 24) and are built: any-of-3 0.814 / 0.853.
  - 0 and 1 run on tS0 / tS1 (11:48Z, ETA ≈ 13:40Z), driven by `recipe/test_solver_keeper.sh`.
- `recipe/test_freeze.sh` is idempotent, with one marker per step under IB/TMP/PRE_REBUTTAL/math_test/. Its steps:
  - build the shards, then finalize test;
  - build the eval set (every Mixed problem + 300 at k=0 + 300 at k=3, as in CANONICAL_SPLIT.md);
  - run the leakage asserts (`test_leakage.py`: ids and normalised text vs the picker train packets, `m_lcrec_v1` and the P3 reading packet `m_read_fixed_v1`, plus canonical_train);
  - build the eval inputs, the summary prompts and the picker items (full / res / ac), and upload them to S3.
- GPU placement (bundle `math_code_v15`, the bundle of dev's final scorings; same pairs as dev):
  - EC2 (`test_ec2_queue.sh`, `test_jobs/ec2_*.txt`): summaries; synthesis full runs s0–4 and results + summary s0–4; results only s4, split into two halves.
  - CSAIL H200 (`test_csail_submit.sh`): synthesis results only s0–3, then the untuned full-runs picker.
  - CSAIL GH200: untuned results-only picker, then the results-only reader LoRA at u73.
  - ORCD (`test_orcd_submit.sh`): P3 `M_pk_rd_fixed_canon_final`, P0 `M_pk_ac_lc_canon_u219`, full-runs reader LoRA `runs/M_pk_full_canon/sync/ckpt/final`, and the untuned compressed picker `R_math_lcrec_final`.
  - The ORCD pair weights were checked by sha256 against the CSAIL copies staged from this host / S3 (identical).
- `canon_majority.py --split test` and `canon_errors.per_problem(split=...)` give the majority k=1 split for test. The dev rerun is byte-identical.
- 15:4xZ **`test_report.py` completeness guards** (user/coordinator: a failure must never silently drop items or count as wrong; the
  report is not written on any gap):
  - pickers: all 6 orderings per problem, finite log-probs, no duplicate rows, problems = eval set minus the item arm's 72k-guard list;
  - guard list from the frozen picker items' build report (dropped = 6 × lost problems, every recorded failure is the guard);
    eval set minus `common` must equal it;
  - synthesis: all eval problems × 5 seeds, 0 error / unknown-finish / empty rows (length-capped counted apart);
  - Expected / Got / Errors columns per row, and infrastructure reruns from `math_test/reruns.json`.
  - Checked on dev (`--split dev`, scratch output): all 13 rows identical to scores/canonical/dev.json (max |Δ| 3e-16), the 4
    shared Mixed pairs identical, every arm complete (pickers 3,402 = 6 × 567, guard 11; synthesis 2,890 = 5 × 578). Negative tests
    (an ordering removed, a NaN log-prob, a wrong guard list, a missing / error / empty generation) all stop the report.
- 2026-12-08 01:33Z **untuned full-runs picker split closed**. The split watcher never fired at 5,504 picks; it was killed, and ORCD 32091762 was
  cancelled by hand (squeue showed ours, ct_pk0_full) with 5,616 rows, exactly the first 5,616 items in file order. Gap below K = 0
  (`SPLIT_NO_GAP`). The 16 ORCD rows at positions 5,600–5,615 are left out by the fixed boundary (the EC2 tail rows are used); on
  those 16 both machines gave identical log-probs (max |Δ| 0.0). Merge: `recipe/test_final.sh` →
  `math_recipe/cluster/merged/eval/ct_pk0_full` (10,254 picks; `split_parts.json`).
- Reruns after infrastructure failures (`math_test/reruns.json`): tC3 spot reclaims (ct_syn_res_s1h1: 701 of 873 rerun; ct_syn_res_s3h1:
  487 of 873), and ORCD preemption resumes (pk0_ac_lc, P0 u219, pk_full final, pk0_full ×3).
- 2026-12-08 06:10Z all outputs pulled; 06:2xZ **`CANONICAL_TEST.md`** + `CANONICAL_TEST_MAJORITY.md` written (every completeness guard
  passed: pickers 10,254 = 6 × 1,709 each, guard 38; synthesis 8,735 = 5 × 1,747 each, 0 error / empty). Mixed / k=1 / k=2 / Overall:
  Ours (P3) 86.6 / 71.5 / 94.2 / 85.2; P0 u219 79.7 / 65.1 / 87.1 / 83.5; trained full runs (reader LoRA) 88.3 / 77.2 / 93.9 / 85.6;
  trained results only (reader LoRA, u73) 82.2 / 62.7 / 91.9 / 84.1; synthesis full / results / results + summary Mixed 76.5 / 77.2 /
  76.6; untuned pickers full / results / compressed Mixed 65.3 / 58.8 / 69.7; majority 69.5. P3 − P0 Mixed +6.9 (+4.9, +8.8);
  P3 − best synthesis (results only) +9.4 (+6.9, +12.0); P3 − trained full runs −1.7 (−3.1, −0.3).
