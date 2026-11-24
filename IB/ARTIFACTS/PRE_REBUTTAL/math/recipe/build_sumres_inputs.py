"""
Math recipe Results + Summary (2026-11-20, CPU, this host): the eval inputs of the "sumres" arm of math_eval.py. Per problem of a
split, the paper's results + summary prompt, run_synth1call_v2.build_prompt("deepmath", task, "synth_summary_result", results,
summaries) unchanged, with each run's summary from gen_summaries_vllm.py (read by run_synth.read_summaries; a run without one gets the
paper's NO_SUMMARY text) and its result (run_synth.solver_result at the 40k cap), plus its 9B chat-template ids (enable_thinking, as
build_data.py and run_synth1call_v2 tokenize). The rows are eval_inputs_<split>.jsonl's rows with prompts["sumres"] added.

Checks: the results (paper path) equal the inputs' solver_results; the same builder with "synth_result" gives the inputs' results
prompt text and ids (so the task text, results and tokenization are the results-only arm's); and the first --check problems' text is
found verbatim in the paper's own builder output (run_synth1call_v2.py --dry on the same sync root and summaries).

    .venv/bin/python build_sumres_inputs.py SPLIT [--check 5]
      reads sumres/<split>/SYNC (build_sumres_prompts.py + the summaries pulled to ROLLOUTS/math_sum_<split>_summaries/rollouts.jsonl)
      -> data/eval_inputs_<split>_sumres.jsonl (+ .sha256), sumres/<split>/inputs_report.json
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
M = ROOT / "IB/TMP/PRE_REBUTTAL/math_recipe"
KIT = ROOT / "IB/TMP/PAPER_TRAJ_QA/kit"
PATHS = [str(KIT), str(ROOT / "IB/TMP/PAPER_COMPACTION/kit"), str(ROOT)]   # build_sumres_prompts.py's kit paths (run_synth imports resume_program)
sys.path[:0] = PATHS
from run_synth import NO_SUMMARY, load_solvers, read_summaries, solver_result   # noqa: E402
from run_synth1call_v2 import MODEL_ID, build_prompt                           # noqa: E402

CAP = 40_000


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=("dev", "devhard", "devhard_v2", "canon_dev", "canon_test"))
    p.add_argument("--check", type=int, default=5)
    a = p.parse_args()
    sync = M / "sumres" / a.split / "SYNC"
    at3, tag = f"math_{a.split}", f"math_sum_{a.split}"
    solvers = load_solvers(sync, at3)
    spath = sync / "ROLLOUTS" / f"{tag}_summaries" / "rollouts.jsonl"
    summaries = read_summaries(spath)
    raw = [json.loads(line) for line in open(spath) if line.strip()]
    inputs = [json.loads(line) for line in open(M / "data" / f"eval_inputs_{a.split}.jsonl")]
    assert set(summaries) == {(r["task_id"], s) for r in inputs for s in (0, 1, 2)}, f"{len(summaries)} summary rows for {len(inputs)} problems"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID)

    def ids(prompt: str) -> list[int]:
        text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        return tok.encode(text, add_special_tokens=False)

    out = M / "data" / f"eval_inputs_{a.split}_sumres.jsonl"
    lengths, missing = [], 0
    with open(out, "w") as f:
        for r in inputs:
            t = r["task_id"]
            rows = [solvers[(t, s)] for s in (0, 1, 2)]
            results = [solver_result(row, CAP) for row in rows]
            assert results == r["solver_results"], f"{t}: results differ from the inputs'"
            user_prompt = rows[0]["agent_config"]["user_prompt"]
            res_text = build_prompt("deepmath", user_prompt, "synth_result", results, [None] * 3)
            assert res_text == r["prompts"]["results"]["text"], f"{t}: results-only text differs"
            assert ids(res_text) == r["prompts"]["results"]["ids"], f"{t}: results-only ids differ"
            written = [(summaries.get((t, s)) or {}).get("summary") for s in (0, 1, 2)]
            missing += sum(w is None for w in written)
            text = build_prompt("deepmath", user_prompt, "synth_summary_result", results, written)
            sid = ids(text)
            lengths.append(len(sid))
            r["prompts"]["sumres"] = {"text": text, "ids": sid}
            r["summaries"] = written
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out.parent / (out.name + ".sha256")).write_text(hashlib.sha256(out.read_bytes()).hexdigest() + f"  {out.name}\n")

    checked = []
    if a.check:
        dry = subprocess.run([sys.executable, str(KIT / "run_synth1call_v2.py"), "--sync-root", str(sync), "--at3-id", at3, "--summaries-tag", tag,
                              "--out", str(M / "sumres" / a.split / "paper_dry"), "--dry", str(a.check), "--conditions", "synth_summary_result"],
                             capture_output=True, text=True, check=True, env={**os.environ, "PYTHONPATH": os.pathsep.join(PATHS)}).stdout
        for r in inputs[:a.check]:   # the paper's builder walks sample.json's task ids (sorted, = the inputs' order)
            block = f"=== synth_summary_result/deepmath/{r['task_id']}\n{r['prompts']['sumres']['text']}\n\n"
            assert block in dry, f"{r['task_id']}: not the paper builder's text"
            checked.append(r["task_id"])
    gen = [x["generated_tokens"] for x in raw]
    report = {"split": a.split, "problems": len(inputs), "runs": len(summaries), "runs_without_summary": missing,
              "no_summary_text": NO_SUMMARY, "summary_rows_attempt1": sum(x.get("attempt") == 1 for x in raw),
              "summary_rows_no_compact_call": sum(x.get("finish_reason") != "submitted" for x in raw),
              "summary_generated_tokens_median": statistics.median(gen), "summary_stop_length": sum(x.get("stop") == "length" for x in raw),
              "sumres_prompt_tokens": {"median": statistics.median(lengths), "max": max(lengths)},
              "paper_builder_checked": checked, "out": str(out.relative_to(ROOT)), "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}
    (M / "sumres" / a.split / "inputs_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
