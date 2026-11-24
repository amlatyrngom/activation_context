"""
Math canonical split (2026-11-24; CANONICAL_SPLIT.md), CPU on this host: one split's eval set as the recipe's per-split files, so the
existing builders run on it unchanged (make_eval_inputs.py canon_<split>, build_sumres_prompts.py canon_<split>, picker_build.py).

The eval list is data/canonical_<split>.json's (canonical_split.py finalize). Each problem's record and prompts are copied verbatim
from the per-source file that built it (problems_<source>.jsonl / prompts_<source>.jsonl: dev, dev_hard v1 / v2, the picker draws,
the canonical fresh shards); its full solver rows are copied from that source's rollouts, in file order (a later row of a (task, seed)
wins, as every loader reads them). Asserted: every eval problem found exactly once, with prompts "full" and "results", and seeds 0..2.
Run with `python -I` (it reads downloaded rollout files).

    .venv/bin/python -I canonical_evalset.py dev|test
      -> data/problems_canon_<split>.jsonl, data/prompts_canon_<split>.jsonl (+ .sha256), dev_hard/dl_canon_<split>/rollouts.jsonl
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
M = ROOT / "IB/TMP/PRE_REBUTTAL/math_recipe"
DATA, DH = M / "data", M / "dev_hard"


def rollouts_of(source: str) -> Path:
    fixed = {"dev": M / "dl_dev/rollouts.jsonl", "devhard": DH / "dl_solver/rollouts.jsonl", "devhard_v2": DH / "dl_solver_v2/rollouts.jsonl",
             "devhard_pick_a": DH / "dl_solver_pick_a/rollouts.jsonl", "devhard_pick_b": DH / "dl_solver_pick_b/rollouts.jsonl"}
    if source in fixed:
        return fixed[source]
    assert source.startswith("devhard_canon_"), source
    return DH / f"dl_{source[len('devhard_'):]}/rollouts.jsonl"          # e.g. dev_hard/dl_canon_dev_0/rollouts.jsonl


def main() -> int:
    split = sys.argv[1]
    assert split in ("dev", "test"), split
    doc = json.loads((DATA / f"canonical_{split}.json").read_text())
    want = set(doc["eval"])
    sources = sorted(p.name[len("problems_"):-len(".jsonl")] for p in DATA.glob("problems_*.jsonl")
                     if not p.name.startswith("problems_canon_") and p.name != "problems_train.jsonl")
    problems, prompts, rows, origin = {}, [], [], {}
    for source in sources:
        mine = {}
        for r in map(json.loads, open(DATA / f"problems_{source}.jsonl")):
            if r["task_id"] in want:
                assert r["task_id"] not in problems, f"{r['task_id']} in two sources"
                mine[r["task_id"]] = r
        if not mine:
            continue
        problems |= mine
        origin |= {t: source for t in mine}
        got = Counter()
        for r in map(json.loads, open(DATA / f"prompts_{source}.jsonl")):
            if r["task_id"] in mine:
                prompts.append(r); got[r["task_id"]] += 1
                assert r["condition"] in ("full", "results"), r["condition"]
        assert all(got[t] == 2 for t in mine), f"{source}: prompts missing"
        seeds = Counter()
        with open(rollouts_of(source)) as handle:
            for line in handle:
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                task = row["agent_config"]["dataset_task"]["task_id"]
                if task in mine:
                    rows.append(line if line.endswith("\n") else line + "\n"); seeds[(task, int(row["seed"]))] += 1
        assert {k for k in seeds} >= {(t, s) for t in mine for s in (0, 1, 2)}, f"{source}: solver rows missing"
    missing = want - set(problems)
    assert not missing, f"{len(missing)} eval problems not found (e.g. {sorted(missing)[:3]})"
    outs = {DATA / f"problems_canon_{split}.jsonl": [json.dumps(problems[t], ensure_ascii=False) + "\n" for t in sorted(problems)],
            DATA / f"prompts_canon_{split}.jsonl": [json.dumps(r, ensure_ascii=False) + "\n" for r in sorted(prompts, key=lambda r: (r["task_id"], r["condition"]))],
            DH / f"dl_canon_{split}/rollouts.jsonl": rows}
    for path, lines in outs.items():
        assert not path.exists(), f"{path} exists; never rewritten"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            f.writelines(lines)
        if path.parent == DATA:
            (path.parent / (path.name + ".sha256")).write_text(hashlib.sha256(path.read_bytes()).hexdigest() + f"  {path.name}\n")
    print(json.dumps({"split": split, "problems": len(problems), "k": dict(sorted(Counter(p["k"] for p in problems.values()).items())),
                      "by_source": dict(sorted(Counter(origin.values()).items())), "solver_rows": len(rows)}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
