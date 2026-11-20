"""
dev_hard combined >= 9 report (2026-11-19, CPU, this host): v1's 100 problems at >= 9 + v2's 300 (tqa_math_dev_hard_v2) = 400, every
arm's v1 and v2 gen files joined per arm. score_math.py (unchanged) on four problem subsets, against results / full / tg9_full:
  all      the 400
  yesno    gold in {Yes, No, True, False} (case-insensitive)
  other    every other gold
  lmx      sensitivity: label-mismatch problems excluded (gold not yes/no while >= 2 of the 3 solver answers are; scores/labelmismatch.json's rule)
Writes scores/devhard400/{problems_<subset>.jsonl, gen_<arm>.jsonl, <subset>_vs_<ref>.json, tg27_k3_allwrong_v2.json} and prints markdown.
The tg27 list: v2 problems with k = 3 where the 27B (teacher-test path) misses the gold in all 3 seeds, for a later check by hand.

    .venv/bin/python -I devhard400_report.py
"""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
sys.path.insert(0, str(ROOT / "IB/TMP/PAPER_COMPACTION/kit"))
sys.path.insert(0, str(ROOT / "IB/TMP/PAPER_TRAJ_QA/kit"))
M = ROOT / "IB/TMP/PRE_REBUTTAL/math_recipe"
C = M / "cluster/orcd"
OUT = M / "scores/devhard400"
BINARY = {"yes", "no", "true", "false"}
ARMS = {  # name: (v1 gen file, v2 gen file)
    "results": ("eval/devh_results/gen_results.jsonl", "eval/devh2_results/gen_results.jsonl"),
    "full": ("eval/devh_full/gen_full.jsonl", "eval/devh2_full/gen_full.jsonl"),
    "tg9_full": ("gen/dh_tg9_full/gen_dh_tg9_full.0of1.jsonl", "gen/dh2_tg9_full/gen_dh2_tg9_full.0of1.jsonl"),
    "tg27_full": ("gen/dh_tg27_full/gen_dh_tg27_full.0of1.jsonl", "gen/dh2_tg27_full/gen_dh2_tg27_full.0of1.jsonl"),
    "ac_r10_s1": ("eval/devh_s1_r10/gen_ac_r10.jsonl", "eval/devh2_s1_r10/gen_ac_r10.jsonl"),
    "ac_r10_s2hr": ("eval/devh_s2hr_r10/gen_ac_r10.jsonl", "eval/devh2_s2hr_r10/gen_ac_r10.jsonl"),
    "ac_r5_s1": ("eval/devh_s1_r5/gen_ac_r5.jsonl", "eval/devh2_s1_r5/gen_ac_r5.jsonl"),
    "ac_r5_s2hr": ("eval/devh_s2hr_r5/gen_ac_r5.jsonl", "eval/devh2_s2hr_r5/gen_ac_r5.jsonl"),
}
REFS = ("results", "full", "tg9_full")
if os.environ.get("DEVHARD400_27B"):  # 2026-11-20: the stage-2 arms trained on 27B targets, against the coordinator's references too
    ARMS.update({"ac_r10_s2h27": ("eval/devh_s2h27_r10/gen_ac_r10.jsonl", "eval/devh2_s2h27_r10/gen_ac_r10.jsonl"),
                 "ac_r5_s2h27": ("eval/devh_s2h27_r5/gen_ac_r5.jsonl", "eval/devh2_s2h27_r5/gen_ac_r5.jsonl")})
    REFS = ("results", "tg9_full", "tg27_full", "ac_r10_s2hr", "ac_r5_s2hr")
    OUT = OUT / "s2h27"
if os.environ.get("DEVHARD400_SKIP"):  # an early run without some arms (e.g. results-only still generating): its own folder
    SKIP = set(os.environ["DEVHARD400_SKIP"].split(","))
    ARMS = {k: v for k, v in ARMS.items() if k not in SKIP}
    REFS = tuple(r for r in REFS if r not in SKIP)
    OUT = OUT / ("partial_no_" + "_".join(sorted(SKIP)))


def binary(r: dict) -> bool:
    return r["dataset_task"]["gold_answer"].strip().lower() in BINARY


def mismatch(r: dict) -> bool:
    return not binary(r) and sum((x or "").strip().lower() in BINARY for x in r["solver_results"]) >= 2


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    v1 = [json.loads(l) for l in open(M / "data/problems_devhard.jsonl")]
    v2 = [json.loads(l) for l in open(M / "data/problems_devhard_v2.jsonl")]
    v1 = [r for r in v1 if float(r["difficulty"]) >= 9]
    assert len(v1) == 100 and len(v2) == 300 and all(float(r["difficulty"]) >= 9 for r in v2)
    assert not {r["task_id"] for r in v1} & {r["task_id"] for r in v2}
    allp = v1 + v2
    subsets = {"all": allp, "yesno": [r for r in allp if binary(r)], "other": [r for r in allp if not binary(r)], "lmx": [r for r in allp if not mismatch(r)]}
    for name, rows in subsets.items():
        (OUT / f"problems_{name}.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    ids = {r["task_id"] for r in allp}
    for arm, (a, b) in ARMS.items():
        lines = []
        for part, src in (("v1", a), ("v2", b)):
            rows = [l for l in open(C / src) if l.strip() and json.loads(l)["task_id"] in ids]
            assert len(rows) == (300 if part == "v1" else 900), (arm, part, len(rows))
            lines += rows
        (OUT / f"gen_{arm}.jsonl").write_text("".join(l if l.endswith("\n") else l + "\n" for l in lines))
    labels = {"all": "all 400 at ≥ 9", "yesno": "yes/no gold", "other": "other gold",
              "lmx": "sensitivity: label-mismatch problems excluded"}
    for name in subsets:
        scored = {}
        for ref in REFS:
            out = OUT / f"{name}_vs_{ref}.json"
            cmd = [sys.executable, "-I", str(HERE / "score_math.py"), "--problems", str(OUT / f"problems_{name}.jsonl"), "--reference", ref, "--out", str(out)]
            cmd += [x for arm in ARMS for x in ("--arm", f"{arm}={OUT / f'gen_{arm}.jsonl'}")]
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            scored[ref] = json.loads(out.read_text())
        first = scored[REFS[0]]
        sr = first["solver_references"]
        print(f"\n### {labels[name]}: {first['tasks']} problems (k {first['k_tasks']}); single {100 * sr['single']['all']:.2f}, "
              f"majority {100 * sr['majority']['all']:.2f}, any-of-3 {100 * sr['any']['all']:.2f}")
        print("| arm | acc | per seed | gen median | " + " | ".join(f"− {r} (CI; W/L, p)" for r in REFS) + " |")
        print("|---|---|---|---|" + "---|" * len(REFS))
        for arm in ARMS:
            v = first["arms"][arm]
            cells = []
            for r in REFS:
                x = scored[r]["arms"][arm].get(f"vs_{r}")
                cells.append("—" if x is None else f"{100 * x['diff']:+.2f} ({100 * x['ci95'][0]:+.2f}, {100 * x['ci95'][1]:+.2f}; {x['wins']}/{x['losses']}, p {x['p']:.3f})")
            seeds = "/".join(f"{100 * s:.1f}" for s in v["lenient_per_seed"].values())
            print(f"| {arm} | {100 * v['lenient']:.2f} | {seeds} | {v['generated_tokens']['median']:,} | " + " | ".join(cells) + " |")
    # the 27B's all-wrong k = 3 problems of v2
    import score_synth_lenient as lenient
    from score_synth1call import score
    rows27 = {}
    for l in open(C / ARMS["tg27_full"][1]):
        if l.strip():
            r = json.loads(l)
            rows27.setdefault(r["task_id"], []).append(r)
    listed = []
    for p in v2:
        if p["k"] != 3:
            continue
        rs = sorted(rows27[p["task_id"]], key=lambda r: r["seed"])
        answers = [lenient.readings("deepmath", r["text"])["lenient"][0] for r in rs]
        ok = [r["finish"] != "length" and score(p["dataset_task"], a) >= 1.0 for r, a in zip(rs, answers)]
        if not any(ok):
            listed.append({"task_id": p["task_id"], "gold": p["dataset_task"]["gold_answer"], "aliases": p["dataset_task"].get("gold_answer_aliases"),
                           "solver_results": p["solver_results"], "tg27_answers": answers, "finish": [r["finish"] for r in rs],
                           "question": p["dataset_task"]["agent_prompt"][:400]})
    (OUT / "tg27_k3_allwrong_v2.json").write_text(json.dumps(listed, indent=1, ensure_ascii=False))
    print(f"\n### v2 k = 3 problems where tg27 misses the gold in all 3 seeds: {len(listed)} (scores/devhard400/tg27_k3_allwrong_v2.json)")
    for x in listed:
        print(f"- {x['task_id']}: gold {x['gold']!r}; solvers {x['solver_results']}; tg27 {x['tg27_answers']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
