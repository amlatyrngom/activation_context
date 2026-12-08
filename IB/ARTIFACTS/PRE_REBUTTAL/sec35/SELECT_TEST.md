# §3.1 Select → text on the held-out test1000 (untuned 2B selects, untuned 9B reads)

Plain BM25 (no gold injection), the same 1,000 test questions, retrieval files, reader prompt, decoding and scorer as the §3.1 test rows in `TEST.md`; only the selection step differs from the untuned text row. Read once; nothing was tuned on test.

## Result

| k | Accuracy | Mean selected passages | Mean 9B input tokens | Questions with nothing selected | Both golds selected |
|---|---|---|---|---|---|
| 100 | **44.3** | 9.82 | 1,281 | 0 | 35.0 % |
| 200 | **46.6** | 19.34 | 2,478 | 0 | 38.2 % |

For reference on the same questions (`TEST.md`): untuned text 48.7 / 54.4 / 57.6 at plain k = 20 / 100 / 200; AC main row (KL stage 2, frozen reader) 49.9 / 58.0 / 60.5.

## Paired differences (select → text minus the other row)

Delta in points [95% paired bootstrap CI], exact McNemar p (scoreboard.py's `paired`); **bold** = p < 0.05.

| Select k | − untuned text, plain k=20 | − AC main row, same k | − untuned text, same k |
|---|---|---|---|
| 100 | **-4.4** [-6.9, -1.7] p=0.001 | **-13.7** [-16.3, -11.2] p<0.001 | **-10.1** [-12.8, -7.5] p<0.001 |
| 200 | -2.1 [-4.7, +0.7] p=0.160 | **-13.9** [-16.7, -11.2] p<0.001 | **-11.0** [-13.6, -8.4] p<0.001 |

## Mean 9B input tokens on test1000 (x-positions)

Prompt length the 9B reads, chat template included (generation prompt, thinking off). AC: rows = the AC rows the eval feeds the reader (sum over the k/20 encoder calls of ceil(0.1 × the call's 2B tokens)); total = the reader's whole input with those rows (the quantity the paper's eval500 x-positions used: text 2,396 / 11,996 / 24,351; ideal 2,402 / 11,996 / 24,350; AC 331 / 1,306 / 2,559).

| Setting | Text (untuned row) | AC rows | AC total reader input |
|---|---|---|---|
| plain k=20 | 2,403 | 234 | 332 |
| plain k=100 | 12,144 | 1,223 | 1,321 |
| plain k=200 | 24,583 | 2,485 | 2,583 |
| ideal 20I | 2,407 | 234 | 332 |
| ideal 100I | 12,145 | 1,223 | 1,321 |
| ideal 200I | 24,583 | 2,485 | 2,583 |
| select → text, k=100 / 200 | 1,281 / 2,478 | – | – |

## Selector and reader details

| k | Selector calls / question | Selector prompt tokens / call | Selector new tokens / question | Selector length stops (cap 64) | 9B new tokens / question | 9B length stops (cap 1024) | 9B answered |
|---|---|---|---|---|---|---|---|
| 100 | 5 | 2,518 | 81.5 | 194 | 128.4 | 38 | 96.3 % |
| 200 | 10 | 2,557 | 165.3 | 346 | 132.7 | 44 | 95.6 % |

## Smoke test (dev1000, first 50 questions, same pipeline, before the test read)

| k | Accuracy (n = 50) | Untuned text on the same 50, same k | Mean selected | Answered | Selector replies with a `Selected:` line |
|---|---|---|---|---|---|
| 100 | 38.0 | 50.0 | 9.64 | 94.0 % | 250 / 250 |
| 200 | 36.0 | 46.0 | 19.14 | 98.0 % | 500 / 500 |

(Untuned text at plain k=20 on the same 50: 50.0.)

## How it was run

- **Arm** (original `sel{K}r`, `rq_runs/20261027_select_baseline/rq_select_eval2.py` + `run_select2.sh --tag r`, fetched from S3 and
  ported, not reimplemented): the k BM25 passages are cut into k/20 calls of 20 in rank order; per call the untuned Qwen3.5-2B gets the
  original `SELECT` prompt (question, then the 20 passages numbered by global rank), thinking off, and names at most 2 (the AC budget,
  1/10), the most relevant first; the original `parse_selected` keeps the in-call numbers of the last `Selected:` line, de-duplicated,
  first 2. The 9B reads the selected passages in call order (within a call, in the order named), renumbered from 1, under
  `rq_common.READ`; a question with nothing selected reads `rq_common.NO_PASSAGES` (the original rule; the no-context row's prompt).
- **Changed from the eval500 version** (to match the current §3.1 test rows): questions/retrieval = `hotpot_tasks_bm25e_v1/test1000`
  (`build_bm25_eval.py`; byte-identical to the `hotpot_tasks_kI_v2/test1000` rows the test table scores) instead of eval500; the 9B
  reader = `text_lora_eval_hf.py --base` (HF, greedy, left-padded batch 8, cap 1,024, thinking off, strict last `Final answer:` line)
  from code bundle `sec35_code_v5` (the untuned text test row's), instead of vLLM with 3 sampled passes (temperature 0.7, presence
  penalty 1.5) and cap 12,288. The selector settings are unchanged (vLLM, here 0.28.0 from the project lock; greedy; cap 64 new tokens; max model length 16,384).
- **Scripts** (`sec35/select_test/`): `select_phase.py` (selector), `select_read.py` (wraps `text_lora_eval_hf.py`, swapping only the
  passage list, as `jobs/ref_view_eval.py` does for the reference lines), `select_node.sh` / `select_launch.sh` (one SkyPilot EC2 spot
  RTX PRO 6000, one sky job: selector, then the 9B per k), `select_tokens.py` (token means, tokenizer only), `select_table.py` (writes this file).
- **Outputs**: S3 `pre_rebuttal_20261109/sec35/select_test/out/{dev1000,test1000}/` (select files with every selector reply, the 9B's
  per-question rows and summaries) and `select_test/tokens_test1000.json` (the token means above); local copies
  `IB/TMP/PRE_REBUTTAL/select_test/out/` and `sec35/select_test/tokens_test1000.json`.

Rescore check: every output re-scored to its summary accuracy (±0.05).
