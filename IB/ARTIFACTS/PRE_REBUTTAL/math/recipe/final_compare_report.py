"""
Math recipe final comparison (2026-11-20, CPU, this host), ratio 1/10 only: results-only, results + summary (the paper's arm), 9B full
runs, AC r10 stage 1 and AC r10 recipe (s2hr), with tg27 (27B full runs, teacher-test path; dev_hard only) and AC r10 stage 2 on 27B
targets (s2h27) as reference rows. On dev (200) and on dev_hard's 400 at >= 9 (v1's 100 + v2's 300, as devhard400_report.py).

Per arm over K seeds (--seeds, default 0,1,2), scored exactly as score_math.py (lenient reading, a length stop or a missing row is
unsolved, right = score_synth1call.score >= 1):
  mean@K  accuracy over problem x seed;
  pass@K  the problem is solved by at least one seed;
  maj@K   plurality vote of the K seeds' lenient answers (answers grouped by score_synth.math_equal with each group's first answer;
          length stops cast no vote); a tie between the largest groups counts the expected value of a uniform pick among them
          (the solver majority's rule in score_math.py); no vote at all counts unsolved.
Paired vs results-only and vs results + summary: the difference, a 95 % bootstrap CI over problems (10,000 draws, seed 0), and an exact
sign test (mean: problem x seed pairs; pass / maj: problems, wins = higher). Generated tokens: median over rows (score_math's quantile).
Cross-check: mean@3 of every arm already scored by score_math.py equals that file's value.

    .venv/bin/python -I final_compare_report.py [--seeds 0,1,2]  -> scores/final_compare/{dev,ge9_400}_k<K>.json, final_compare_k<K>.md
"""
import argparse
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "IB/TMP/PAPER_COMPACTION/kit"))
sys.path.insert(0, str(ROOT / "IB/TMP/PAPER_TRAJ_QA/kit"))
import score_synth_lenient as lenient           # noqa: E402
from score_synth import math_equal              # noqa: E402
from score_synth1call import score, sign_test   # noqa: E402

M = ROOT / "IB/TMP/PRE_REBUTTAL/math_recipe"
C = M / "cluster/orcd"
OUT = M / "scores/final_compare"
MAIN = ("results", "sumres", "full", "ac_r10_s1", "ac_r10_s2hr")
REFROWS = ("tg27_full", "ac_r10_s2h27")
LABEL = {"results": "results-only", "sumres": "results + summary", "full": "9B full runs", "ac_r10_s1": "AC r10 stage 1",
         "ac_r10_s2hr": "AC r10 recipe (s2hr)", "tg27_full": "ref: 27B full runs (teacher-test path)", "ac_r10_s2h27": "ref: AC r10 stage 2, 27B targets"}
# arm -> gen files (several folders when later seeds ran separately); dev_hard: v1 files + v2 files
DEV = {"results": ["eval/base_results/gen_results.jsonl"], "sumres": ["eval/dev_sumres/gen_sumres.jsonl"], "full": ["eval/base_full/gen_full.jsonl"],
       "ac_r10_s1": ["eval/s1_r10/gen_ac_r10.jsonl"], "ac_r10_s2hr": ["eval/s2hr_r10/gen_ac_r10.jsonl"], "ac_r10_s2h27": ["eval/s2h27_r10/gen_ac_r10.jsonl"]}
HARD = {"results": ["eval/devh_results/gen_results.jsonl", "eval/devh2_results/gen_results.jsonl"],
        "sumres": ["eval/devh_sumres/gen_sumres.jsonl", "eval/devh2_sumres/gen_sumres.jsonl"],
        "full": ["eval/devh_full/gen_full.jsonl", "eval/devh2_full/gen_full.jsonl"],
        "ac_r10_s1": ["eval/devh_s1_r10/gen_ac_r10.jsonl", "eval/devh2_s1_r10/gen_ac_r10.jsonl"],
        "ac_r10_s2hr": ["eval/devh_s2hr_r10/gen_ac_r10.jsonl", "eval/devh2_s2hr_r10/gen_ac_r10.jsonl"],
        "tg27_full": ["gen/dh_tg27_full/gen_dh_tg27_full.0of1.jsonl", "gen/dh2_tg27_full/gen_dh2_tg27_full.0of1.jsonl"],
        "ac_r10_s2h27": ["eval/devh_s2h27_r10/gen_ac_r10.jsonl", "eval/devh2_s2h27_r10/gen_ac_r10.jsonl"]}
# seeds 3-4 (2026-11-20): folders <split>_s34_<arm>; results and full of a split share one text folder
for _split, _d in (("dev", DEV), ("devh", HARD), ("devh2", HARD)):
    _d["results"].append(f"eval/{_split}_s34_text/gen_results.jsonl"); _d["full"].append(f"eval/{_split}_s34_text/gen_full.jsonl")
    _d["sumres"].append(f"eval/{_split}_s34_sumres/gen_sumres.jsonl")
    _d["ac_r10_s1"].append(f"eval/{_split}_s34_s1_r10/gen_ac_r10.jsonl"); _d["ac_r10_s2hr"].append(f"eval/{_split}_s34_s2hr_r10/gen_ac_r10.jsonl")
# hill-climb arms (2026-11-21), seeds 0-4 in one folder per split; ORCD folders under eval/, EC2 ones under ../ec2/eval/ (relayed from S3).
# Shown only once a row exists (no "not yet available" entry before that).
HILL = {"ac_r10j_s1": ("J stage 1 (joint)", "eval/{s}_s1j_r10/gen_ac_r10j.jsonl"), "ac_r10_s2d": ("D stage 2 (disagreement)", "{e}{s}_s2d_r10/gen_ac_r10.jsonl"),
        "ac_r10j_s2jd": ("J + D stage 2", "{e}{s}_s2jd_r10/gen_ac_r10j.jsonl"), "ac_r10j_s2j": ("J stage 2 recipe", "{e}{s}_s2j_r10/gen_ac_r10j.jsonl"),
        "ac_r10_s2dp": ("D + P stage 2 (on-policy added)", "eval/{s}_s2dp_r10/gen_ac_r10.jsonl"),
        "ac_r10j_L4s1": ("L4 4B stage 1 (joint)", "eval/{s}_L4s1j_r10/gen_ac_r10j.jsonl"),
        "ac_r10j_L9s1": ("L9 9B stage 1 (joint, capped)", "eval/{s}_L9s1j_r10/gen_ac_r10j.jsonl"),
        "ac_r10j_L4s2j": ("L4 4B stage 2 (J recipe)", "eval/{s}_L4s2j_r10/gen_ac_r10j.jsonl"),
        "ac_r10_s2r": ("R stage 2 (results-only re-solves added)", "{e}{s}_s2r_r10/gen_ac_r10.jsonl")}
for _arm, (_label, _pat) in HILL.items():
    LABEL[_arm] = _label
    for _d, _splits in ((DEV, ("dev",)), (HARD, ("devh", "devh2"))):
        _d[_arm] = list(dict.fromkeys(f for _s in _splits for f in (_pat.format(s=_s, e="eval/"), _pat.format(s=_s, e="../ec2/eval/"))))
CHECK = {"dev": M / "scores/dev_r10_s2h27_vs_results.json", "ge9_400": M / "scores/devhard400/s2h27/all_vs_results.json"}


def quantile(values: list, q: float):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else None


def vote(task: dict, answers: list) -> float:
    groups = []                                      # [first answer, count]
    for x in answers:
        if not isinstance(x, str):
            continue
        for g in groups:
            if math_equal(g[0], x):
                g[1] += 1
                break
        else:
            groups.append([x, 1])
    if not groups:
        return 0.0
    top = max(g[1] for g in groups)
    tied = [g for g in groups if g[1] == top]
    return sum(score(task, g[0]) >= 1.0 for g in tied) / len(tied)


def load_arm(files: list, meta: dict, seeds: list) -> dict:
    rows = {}
    for rel in files:
        path = C / rel
        if not path.exists():
            continue                                 # a later-seeds folder not pulled yet: the row count marks the arm absent
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                if r["task_id"] in meta and r["seed"] in seeds:
                    key = (r["task_id"], r["seed"])
                    assert key not in rows, f"{rel}: {key} twice"
                    rows[key] = r
    return rows


def evaluate(meta: dict, rows: dict, seeds: list) -> dict:
    ok, ans, gen, missing = {}, {}, [], 0
    for t in meta:
        for s in seeds:
            r = rows.get((t, s))
            if r is None:
                missing += 1
                ok[(t, s)], ans[(t, s)] = False, None
                continue
            gen.append(r["generated_tokens"])
            a = lenient.readings("deepmath", r["text"])["lenient"][0]
            length = r["finish"] == "length"
            ok[(t, s)] = (not length) and score(r["dataset_task"], a) >= 1.0
            ans[(t, s)] = None if length else a
    per = {t: {"mean": sum(ok[(t, s)] for s in seeds) / len(seeds), "pass": float(any(ok[(t, s)] for s in seeds)),
               "maj": vote(meta[t]["dataset_task"], [ans[(t, s)] for s in seeds])} for t in meta}
    return {"ok": ok, "per": per, "missing": missing, "gen_median": quantile(gen, 0.5), "rows": len(gen)}


def paired(a: dict, b: dict, tasks: list, seeds: list, boot: int = 10_000) -> dict:
    out = {}
    for metric in ("mean", "pass", "maj"):
        rng = random.Random(0)
        diffs = [a["per"][t][metric] - b["per"][t][metric] for t in tasks]
        draws = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs) for _ in range(boot))
        if metric == "mean":
            w = sum(a["ok"][(t, s)] and not b["ok"][(t, s)] for t in tasks for s in seeds)
            l = sum(b["ok"][(t, s)] and not a["ok"][(t, s)] for t in tasks for s in seeds)
        else:
            w, l = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        out[metric] = {"diff": sum(diffs) / len(diffs), "ci95": [draws[int(0.025 * boot)], draws[int(0.975 * boot) - 1]], "wins": w, "losses": l,
                       "p": round(sign_test(w, l), 4)}
    return out


def problems(split: str) -> dict:
    if split == "dev":
        rows = [json.loads(l) for l in open(M / "data/problems_dev.jsonl")]
    else:
        v1 = [r for r in map(json.loads, open(M / "data/problems_devhard.jsonl")) if float(r["difficulty"]) >= 9]
        v2 = [json.loads(l) for l in open(M / "data/problems_devhard_v2.jsonl")]
        assert len(v1) == 100 and len(v2) == 300
        rows = v1 + v2
    return {r["task_id"]: r for r in sorted(rows, key=lambda r: r["task_id"])}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="0,1,2")
    a = p.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]
    K = len(seeds)
    OUT.mkdir(parents=True, exist_ok=True)
    md = [f"# Math final comparison, ratio 1/10, K = {K} seeds ({a.seeds})", ""]
    for split, files in (("dev", DEV), ("ge9_400", HARD)):
        meta = problems(split)
        tasks = sorted(meta)
        res, absent = {}, []
        for arm in MAIN + REFROWS + tuple(HILL):
            if arm not in files:
                continue                              # tg27 ran on dev_hard only
            rows = load_arm(files[arm], meta, seeds)
            if arm in HILL and not rows:
                continue
            if len(rows) != len(tasks) * K:
                absent.append(f"{arm} ({len(rows)} of {len(tasks) * K} rows)")
                continue
            res[arm] = evaluate(meta, rows, seeds)
        if K == 3 and CHECK[split].exists():
            ref = json.loads(CHECK[split].read_text())["arms"]
            for arm, r in res.items():
                if arm in ref:
                    mine = sum(r["ok"].values()) / len(r["ok"])
                    assert abs(mine - ref[arm]["lenient"]) < 1e-12, (split, arm, mine, ref[arm]["lenient"])
        out = {"split": split, "tasks": len(tasks), "seeds": seeds, "absent": absent, "arms": {}}
        for arm, r in res.items():
            out["arms"][arm] = {"rows": r["rows"], "missing": r["missing"], "gen_median": r["gen_median"],
                                **{f"{m}@{K}": sum(r["per"][t][m] for t in tasks) / len(tasks) for m in ("mean", "pass", "maj")},
                                f"mean@{K}_by_k": {str(k): sum(r["per"][t]["mean"] for t in tasks if meta[t]["k"] == k) / max(1, sum(meta[t]["k"] == k for t in tasks))
                                                   for k in range(4)},
                                **{f"vs_{ref}": paired(r, res[ref], tasks, seeds) for ref in ("results", "sumres", "ac_r10_s2hr") if ref in res and ref != arm}}
        (OUT / f"{split}_k{K}.json").write_text(json.dumps(out, indent=1))
        name = "dev (200 problems)" if split == "dev" else "dev_hard 400 at ≥ 9"
        md += [f"## {name}", ""] + (["tg27 (27B full runs) was not run on dev.", ""] if split == "dev" else []) + ([f"Not yet available: {', '.join(absent)}.", ""] if absent else [])
        md += [f"| arm | mean@{K} | pass@{K} | maj@{K} | gen median |", "|---|---|---|---|---|"]
        for arm, v in out["arms"].items():
            md.append(f"| {LABEL[arm]} | {100 * v[f'mean@{K}']:.2f} | {100 * v[f'pass@{K}']:.2f} | {100 * v[f'maj@{K}']:.2f} | {v['gen_median']:,} |")
        nk = {k: sum(meta[t]["k"] == k for t in tasks) for k in range(4)}
        md += ["", f"mean@{K} by k (solver runs right of 3):", "", "| arm | " + " | ".join(f"k={k} (n {nk[k]})" for k in range(4)) + " |", "|---|---|---|---|---|"]
        for arm, v in out["arms"].items():
            md.append(f"| {LABEL[arm]} | " + " | ".join(f"{100 * v[f'mean@{K}_by_k'][str(k)]:.1f}" for k in range(4)) + " |")
        for ref in ("results", "sumres", "ac_r10_s2hr"):
            if ref not in res:
                continue
            md += ["", f"Paired − {LABEL[ref]} (95 % CI; W/L, sign-test p):", "",
                   f"| arm | mean@{K} | pass@{K} | maj@{K} |", "|---|---|---|---|"]
            for arm, v in out["arms"].items():
                x = v.get(f"vs_{ref}")
                if x:
                    md.append(f"| {LABEL[arm]} | " + " | ".join(
                        f"{100 * x[m]['diff']:+.2f} ({100 * x[m]['ci95'][0]:+.2f}, {100 * x[m]['ci95'][1]:+.2f}; {x[m]['wins']}/{x[m]['losses']}, p {x[m]['p']:.3f})"
                        for m in ("mean", "pass", "maj")) + " |")
        md.append("")
    (M / "scores" / f"final_compare_k{K}.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
