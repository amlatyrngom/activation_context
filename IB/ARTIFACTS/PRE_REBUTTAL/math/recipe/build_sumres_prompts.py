"""
Math recipe Results + Summary (2026-11-20, CPU, this host): the summary-writing prompts of the paper's arm for every solver run of a
split, built by the paper's own builder (IB/TMP/PAPER_TRAJ_QA/kit/build_summary_prompts.py, unchanged: run_synth.write_prefix at
the 40k cap, ResumeFromPrefix variant summary_write, CaptureSummaryTool, the solver's system prompt and tools, the study's config).
The builder reads an at3-style sync root; this makes one under IB/TMP/PRE_REBUTTAL/math_recipe/sumres/<split>/SYNC from the same
full solver rows the full-runs arm renders (build_data.py's sources: a later row of a (task, seed) wins, as both loaders do), with a
sample.json of the split's problems, and asserts that every run's render_run text equals the full-runs arm's run text.

    .venv/bin/python build_sumres_prompts.py SPLIT [--limit N]     SPLIT = dev | devhard | devhard_v2 | canon_dev | canon_test
      -> sumres/<split>/prompts/math_sum_<split>_summary_prompts.jsonl (gen_summaries_vllm.py's input)
"""
import argparse
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
M = ROOT / "IB/TMP/PRE_REBUTTAL/math_recipe"
KIT = ROOT / "IB/TMP/PAPER_TRAJ_QA/kit"
ROLL = {"dev": M / "dl_dev/rollouts.jsonl", "devhard": M / "dev_hard/dl_solver/rollouts.jsonl", "devhard_v2": M / "dev_hard/dl_solver_v2/rollouts.jsonl"}
PROBLEMS = {"dev": M / "data/problems_dev.jsonl", "devhard": M / "data/problems_devhard.jsonl", "devhard_v2": M / "data/problems_devhard_v2.jsonl"}
# canonical split (2026-11-24): canonical_evalset.py's per-split files
ROLL |= {f"canon_{s}": M / f"dev_hard/dl_canon_{s}/rollouts.jsonl" for s in ("dev", "test")}
PROBLEMS |= {f"canon_{s}": M / f"data/problems_canon_{s}.jsonl" for s in ("dev", "test")}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=sorted(ROLL))
    p.add_argument("--limit", type=int, default=None)
    a = p.parse_args()
    problems = {r["task_id"]: r for r in map(json.loads, open(PROBLEMS[a.split]))}
    tasks = sorted(problems)
    base = M / "sumres" / a.split
    sync = base / "SYNC"
    at3 = f"math_{a.split}"
    rows = {}
    for line in open(ROLL[a.split]):
        if not line.strip():
            continue
        r = json.loads(line)
        task = r["agent_config"].get("dataset_task") or {}
        if (r["agent_config"].get("metadata") or {}).get("benchmark") == "deepmath" and task.get("task_id") in problems:
            rows[(task["task_id"], int(r["seed"]))] = line if line.endswith("\n") else line + "\n"
    assert set(rows) == {(t, s) for t in tasks for s in (0, 1, 2)}, f"{len(rows)} solver rows for {len(tasks)} problems"
    sys.path[:0] = [str(HERE), str(KIT), str(ROOT / "IB/TMP/PAPER_COMPACTION/kit"), str(ROOT)]
    import build_data as D                                    # its kit paths, render_run, slim and the teacher test's CAP
    for (t, s), line in rows.items():
        assert D.render_run(D.slim(json.loads(line)), D.CAP) == problems[t]["runs"][s], f"{t} s{s}: not the full-runs arm's run"
    (sync / "ROLLOUTS" / at3).mkdir(parents=True, exist_ok=True)
    (sync / "ROLLOUTS" / at3 / "rollouts.jsonl").write_text("".join(rows[(t, s)] for t in tasks for s in (0, 1, 2)))
    (sync / "PAPER_TRAJ_QA" / at3).mkdir(parents=True, exist_ok=True)
    (sync / "PAPER_TRAJ_QA" / at3 / "sample.json").write_text(json.dumps({"sample": {"deepmath": {"task_ids": tasks}}}))
    print(f"{a.split}: {len(tasks)} problems, {len(rows)} runs; every render_run text equals the full-runs arm's", flush=True)
    os.environ["ACTIVATION_SYNC_ROOT"] = str(sync)
    import build_summary_prompts
    sys.argv = ["build_summary_prompts.py", "--at3-id", at3, "--tag", f"math_sum_{a.split}", "--out", str(base / "prompts")] + (["--limit", str(a.limit)] if a.limit else [])
    return build_summary_prompts.main()


if __name__ == "__main__":
    raise SystemExit(main())
