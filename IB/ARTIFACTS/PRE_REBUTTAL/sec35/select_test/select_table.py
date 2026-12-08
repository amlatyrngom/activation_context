"""SELECT_TEST.md (2026-12-08): the select -> text baseline on the held-out test1000, next to the §3.1 test rows (TEST.md).
Every number is read from files:
  select outputs   IB/TMP/PRE_REBUTTAL/select_test/out/<split>/ (select_node.sh; mirrored on S3 sec35/select_test/out/)
  §3.1 test rows   IB/TMP/PRE_REBUTTAL/scoreboard/outs/orcd_rq_eval_test_{text_base,ac}/ (the files test_table.py scores)
  token means      select_test/tokens_test1000.json (select_tokens.py)
Scorer: rq_common.score from the sec35 code bundle (as test_table.py / scoreboard.py). Paired statistics: scoreboard.py's own paired()
(95% paired bootstrap CI, 2,000 resamples, seed 0; exact two-sided McNemar p), loaded from its source so the code is the same.
    .venv/bin/python -I IB/ARTIFACTS/PRE_REBUTTAL/sec35/select_test/select_table.py
"""
import ast, json, math, random, sys, tarfile, tempfile
from pathlib import Path

ROOT = Path("/home/ubuntu/activation_context")
OUTS = ROOT / "IB/TMP/PRE_REBUTTAL/scoreboard/outs"
SEL = ROOT / "IB/TMP/PRE_REBUTTAL/select_test/out"
DATA = ROOT / "IB/TMP/PRE_REBUTTAL/data"
CODE = ROOT / "IB/TMP/PRE_REBUTTAL/code/sec35_code_v6.tar.gz"
SEC35 = ROOT / "IB/ARTIFACTS/PRE_REBUTTAL/sec35"
HERE = SEC35 / "select_test"

_tmp = tempfile.mkdtemp()
with tarfile.open(CODE) as t:
    t.extractall(_tmp, members=[m for m in t.getmembers() if m.name.endswith("rq_kit/rq_common.py")], filter="data")
sys.path.insert(0, str(next(Path(_tmp).rglob("rq_common.py")).parent))
from rq_common import score  # noqa: E402

_src = (SEC35 / "scoreboard.py").read_text()
_fn = next(n for n in ast.parse(_src).body if isinstance(n, ast.FunctionDef) and n.name == "paired")
_ns = {"random": random, "math": math}
exec(compile(ast.Module(body=[_fn], type_ignores=[]), "scoreboard.py:paired", "exec"), _ns)
paired = _ns["paired"]


def rows(p):
    with open(p) as f:
        return [json.loads(l) for l in f if l.strip()]


Q = {s: {r["id"]: r for r in rows(DATA / f"hotpot_tasks_bm25e_v1/{s}.jsonl")} for s in ("test1000", "dev1000")}
checks = []


def vec(p, q, n):
    s = Path(str(p)[:-len(".jsonl")] + ".summary.json")
    v = {r["id"]: score(r.get("pred"), q[r["id"]])["acc"] for r in rows(p)}
    assert len(v) == n, f"{p}: {len(v)} rows, expected {n}"
    want, got = json.loads(s.read_text())["acc"], 100 * sum(v.values()) / len(v)
    if abs(got - want) > 0.05:
        checks.append(f"{p.name}: rescored {got:.2f} vs summary {want}")
    return v


acc = lambda v: 100 * sum(v.values()) / len(v)


def cell(a, b):
    d, lo, hi, p = paired(a, b); st = "**" if p < 0.05 else ""
    return f"{st}{d:+.1f}{st} [{lo:+.1f}, {hi:+.1f}] " + ("p<0.001" if p < 0.001 else f"p={p:.3f}")


T = Q["test1000"]
SELV = {k: vec(SEL / f"test1000/select_r.test1000.k{k}.jsonl", T, 1000) for k in (100, 200)}
SUM = {k: json.loads((SEL / f"test1000/select_r.test1000.k{k}.summary.json").read_text()) for k in (100, 200)}
TEXT = {k: vec(OUTS / f"orcd_rq_eval_test_text_base/text_base.test1000.k{k}.jsonl", T, 1000) for k in (20, 100, 200)}
AC = {k: vec(OUTS / f"orcd_rq_eval_test_ac/T_res_rq9fr_kI_KL_u02400.test1000.k{k}.jsonl", T, 1000) for k in (20, 100, 200)}
for v in (*SELV.values(), *TEXT.values(), *AC.values()):
    assert set(v) == set(T)
TOK = json.loads((HERE / "tokens_test1000.json").read_text())
SM = {k: json.loads((SEL / f"dev1000/select_r.dev1000.k{k}.summary.json").read_text()) for k in (100, 200)}
SMV = {k: vec(SEL / f"dev1000/select_r.dev1000.k{k}.jsonl", Q["dev1000"], 50) for k in (100, 200)}
SMS = {k: rows(SEL / f"dev1000/dev1000.sel{k}r.select.jsonl") for k in (100, 200)}
f0 = lambda x: f"{x:,.0f}"

out = ["# §3.1 Select → text on the held-out test1000 (untuned 2B selects, untuned 9B reads)\n",
       "Plain BM25 (no gold injection), the same 1,000 test questions, retrieval files, reader prompt, decoding and scorer as the "
       "§3.1 test rows in `TEST.md`; only the selection step differs from the untuned text row. Read once; nothing was tuned on test.\n",
       "## Result\n",
       "| k | Accuracy | Mean selected passages | Mean 9B input tokens | Questions with nothing selected | Both golds selected |",
       "|---|---|---|---|---|---|"]
for k in (100, 200):
    s = TOK[f"select_k{k}"]
    out.append(f"| {k} | **{acc(SELV[k]):.1f}** | {s['selected_per_q']:.2f} | {f0(s['reader_tokens'])} | {s['none_selected_q']} | {s['both_golds_selected_pct']:.1f} % |")
out += ["\nFor reference on the same questions (`TEST.md`): untuned text " + " / ".join(f"{acc(TEXT[k]):.1f}" for k in (20, 100, 200))
        + " at plain k = 20 / 100 / 200; AC main row (KL stage 2, frozen reader) " + " / ".join(f"{acc(AC[k]):.1f}" for k in (20, 100, 200)) + ".\n",
        "## Paired differences (select → text minus the other row)\n",
        "Delta in points [95% paired bootstrap CI], exact McNemar p (scoreboard.py's `paired`); **bold** = p < 0.05.\n",
        "| Select k | − untuned text, plain k=20 | − AC main row, same k | − untuned text, same k |", "|---|---|---|---|"]
for k in (100, 200):
    out.append(f"| {k} | {cell(SELV[k], TEXT[20])} | {cell(SELV[k], AC[k])} | {cell(SELV[k], TEXT[k])} |")
out += ["\n## Mean 9B input tokens on test1000 (x-positions)\n",
        "Prompt length the 9B reads, chat template included (generation prompt, thinking off). AC: rows = the AC rows the eval feeds the "
        "reader (sum over the k/20 encoder calls of ceil(0.1 × the call's 2B tokens)); total = the reader's whole input with those rows "
        "(the quantity the paper's eval500 x-positions used: text 2,396 / 11,996 / 24,351; ideal 2,402 / 11,996 / 24,350; AC 331 / 1,306 / 2,559).\n",
        "| Setting | Text (untuned row) | AC rows | AC total reader input |", "|---|---|---|---|"]
for name, lab in (("plain_k20", "plain k=20"), ("plain_k100", "plain k=100"), ("plain_k200", "plain k=200"),
                  ("20I", "ideal 20I"), ("100I", "ideal 100I"), ("200I", "ideal 200I")):
    t = TOK[name]
    out.append(f"| {lab} | {f0(t['text_tokens'])} | {f0(t['ac_rows'])} | {f0(t['ac_reader_tokens'])} |")
out.append(f"| select → text, k=100 / 200 | {f0(TOK['select_k100']['reader_tokens'])} / {f0(TOK['select_k200']['reader_tokens'])} | – | – |")
out += ["\n## Selector and reader details\n", "| k | Selector calls / question | Selector prompt tokens / call | Selector new tokens / question | "
        "Selector length stops (cap 64) | 9B new tokens / question | 9B length stops (cap 1024) | 9B answered |", "|---|---|---|---|---|---|---|---|"]
for k in (100, 200):
    s, m = TOK[f"select_k{k}"], SUM[k]
    out.append(f"| {k} | {s['selector_calls_per_q']:.0f} | {f0(s['selector_prompt_tokens_mean'])} | {s['selector_new_tokens_per_q']:.1f} | "
               f"{s['selector_length_stops']} | {m['new_tokens_mean']:.1f} | {m['length_stops']} | {m['answered']:.1f} % |")
DEVTEXT = {20: "s3_kI_eval_text/text_base.dev1000.k20.jsonl", 100: "s3_kI_eval_text/text_base.dev1000.k100.jsonl",
           200: "orcd_rq_eval_kI_text/text_base.dev1000.k200.jsonl"}           # the dev1000 untuned text rows (scoreboard.py's sources)


def dev50(k):
    v = [score(r.get("pred"), Q["dev1000"][r["id"]])["acc"] for r in rows(OUTS / DEVTEXT[k]) if r["id"] in SMV[100]]
    assert len(v) == 50
    return 100 * sum(v) / len(v)


out += ["\n## Smoke test (dev1000, first 50 questions, same pipeline, before the test read)\n",
        "| k | Accuracy (n = 50) | Untuned text on the same 50, same k | Mean selected | Answered | Selector replies with a `Selected:` line |",
        "|---|---|---|---|---|---|"]
for k in (100, 200):
    calls = [c for r in SMS[k] for c in r["calls"]]
    has = sum(1 for c in calls if any(l.strip().lower().lstrip("*").startswith("selected") for l in c["text"].splitlines()))
    out.append(f"| {k} | {acc(SMV[k]):.1f} | {dev50(k):.1f} | {sum(len(c['selected']) for c in calls) / len(SMS[k]):.2f} | {SM[k]['answered']:.1f} % | {has} / {len(calls)} |")
out.append(f"\n(Untuned text at plain k=20 on the same 50: {dev50(20):.1f}.)")
out += ["""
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
"""]
out.append("Rescore check: " + ("; ".join(checks) if checks else "every output re-scored to its summary accuracy (±0.05)."))
(SEC35 / "SELECT_TEST.md").write_text("\n".join(out) + "\n")
print("\n".join(out))
