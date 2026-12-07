"""
C5 held-out TEST report (2026-12-07, user-authorized): compaction agent evaluation on eval-200, seeds 2-4, next to dev-206.

    python -I test200_report.py DL_DIR OUT_MD OUT_JSON

DL_DIR holds <S3 cache folder>/rollouts.jsonl for every test (t200*) and dev-206 (d206*) cache below (pulled from S3
compaction/agent_eval_dev75/ROLLOUTS/, the folders with a DONE marker). Every number comes from agent_eval/report.py (the dev-75 /
dev-206 scorer: solved = score >= 1; continuation tokens = min(tokens, 50k) when answered, else 50k; task bootstrap over prefixes,
all seeds of a prefix together, 10,000 draws; McNemar exact on discordant (prefix, seed) pairs), restricted to each set's index.json.
"""
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
REPORT = HERE / "agent_eval" / "report.py"
SEEDS = (2, 3, 4)
SETS = {
    "test": {"label": "eval-200 (held-out test)", "index": ROOT / "IB/TMP/PAPER_COMPACTION/node_sync/pc-a_live/pc/prefixes_eval9c_200/index.json",
             "caches": {"full": "t200base_s{s}_full", "none": "t200base_s{s}_none", "summary": "t200base_s{s}_summary",
                        "ac10": "t200R10_s{s}_ac_2000", "ac5": "t200R5_s{s}_ac_4000"}},
    "dev": {"label": "dev-206", "index": ROOT / "IB/TMP/PRE_REBUTTAL/dev_expand/prefixes_dev9_206/index.json",
            "caches": {"full": "d206base_s{s}_full", "none": "d206base_s{s}_none", "summary": "d206base_s{s}_summary",
                       "ac10": "d206S2R10fin_s{s}_ac_2000", "ac5": "d206S2R5fin_s{s}_ac_4000"}},
}
NAMES = {
    "ac10": ("**AC 1/10 (main): `S2_ce_r10_c20_s012`, ac_2000**", "yes (encoder)", "yes"),
    "ac5": ("AC 1/5: `S2_ce_r5_c20_s012`, ac_4000", "yes (encoder)", "yes"),
    "full": ("Full context (no compaction)", "no", "yes"),
    "summary": ("Text summary, uncapped (untuned 9B writes it)", "no", "yes"),
    "none": ("No context (prefix dropped)", "no", "yes"),
}
SHORT = {"ac10": "AC 1/10", "ac5": "AC 1/5", "full": "Full context", "summary": "Text summary", "none": "No context"}
ORDER = ("ac10", "ac5", "full", "summary", "none")
COMPARES = ("ac10:full", "ac10:summary", "ac10:none", "ac5:full", "ac5:summary", "ac5:none")


def run_report(dl: Path, index: Path, specs: list[str], compares: tuple = ()) -> dict:
    out = dl / "_tmp_report.json"
    cmd = [sys.executable, "-I", str(REPORT), "--prefixes", str(index), "--out", str(out)]
    for spec in specs:
        cmd += ["--arm", spec]
    for c in compares:
        cmd += ["--compare", c]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    data = json.loads(out.read_text())
    out.unlink()
    return data


def error_check(dl: Path, cfg: dict, index: set) -> dict:
    """Runs that ended in `error`: count per arm and seed, the last traceback line class, and (sensitivity only, not the headline)
    each AC arm's paired differences over the pairs where neither arm errored (same task bootstrap / McNemar as report.py)."""
    import random
    from collections import Counter, defaultdict
    sys.path.insert(0, str(HERE / "agent_eval"))
    import report as RP
    runs, causes = {}, {}
    for arm in ORDER:
        runs[arm], causes[arm] = {}, Counter()
        for s in SEEDS:
            path = dl / cfg["caches"][arm].format(s=s) / "rollouts.jsonl"
            for task, r in RP.load(str(path), 50_000).items():
                if task in index:
                    runs[arm][(task, s)] = r
            for line in open(path):
                row = json.loads(line)
                if row.get("finish_reason") == "error" and RP.task_of(row) in index:
                    last = ((row.get("score_feedback") or "").strip().splitlines() or [""])[-1]
                    causes[arm][(s, "CUDA out of memory" if "OutOfMemoryError" in last else last[:80])] += 1
    sens = {}
    for c in COMPARES:
        a, b = c.split(":")
        keys = sorted(k for k in set(runs[a]) & set(runs[b]) if runs[a][k]["finish"] != "error" and runs[b][k]["finish"] != "error")
        by = defaultdict(list)
        for k in keys:
            by[k[0]].append(k)
        pre = sorted(by)
        delta = lambda ch: 100 * sum(runs[a][k]["solved"] - runs[b][k]["solved"] for p_ in ch for k in by[p_]) / sum(len(by[p_]) for p_ in ch)
        rng = random.Random(0)
        draws = sorted(delta([rng.choice(pre) for _ in pre]) for _ in range(10_000))
        x = sum(runs[a][k]["solved"] and not runs[b][k]["solved"] for k in keys)
        y = sum(runs[b][k]["solved"] and not runs[a][k]["solved"] for k in keys)
        sens[c] = {"pairs": len(keys), "delta": delta(pre), "ci": (draws[249], draws[9749]), "a_only": x, "b_only": y,
                   "p": RP.mcnemar_exact(x, y), "solved_a": 100 * sum(runs[a][k]["solved"] for k in keys) / len(keys)}
    return {"errors": {arm: {f"s{s} {cause}": n for (s, cause), n in sorted(causes[arm].items())} for arm in ORDER}, "sensitivity": sens}


def evaluate(dl: Path, key: str) -> dict:
    cfg = SETS[key]
    n_index = len(json.loads(cfg["index"].read_text())["prefixes"])
    path = lambda arm, s: dl / cfg["caches"][arm].format(s=s) / "rollouts.jsonl"
    for arm in ORDER:
        for s in SEEDS:
            assert path(arm, s).exists(), f"missing {path(arm, s)}"
    pooled = run_report(dl, cfg["index"], [f"{arm}:{s}:{path(arm, s)}" for arm in ORDER for s in SEEDS], COMPARES)
    for arm in ORDER:
        assert pooled["arms"][arm]["runs"] == n_index * len(SEEDS), f"{key} {arm}: {pooled['arms'][arm]['runs']} runs, want {n_index * len(SEEDS)}"
    per_seed = {s: run_report(dl, cfg["index"], [f"{arm}:{s}:{path(arm, s)}" for arm in ORDER])["arms"] for s in SEEDS}
    index = {e["task_id"] for e in json.loads(cfg["index"].read_text())["prefixes"]}
    return {"label": cfg["label"], "n_prefixes": n_index, "pooled": pooled, "per_seed": per_seed, "error_check": error_check(dl, cfg, index),
            "caches": {arm: [cfg["caches"][arm].format(s=s) for s in SEEDS] for arm in ORDER}}


def main() -> int:
    dl, out_md, out_json = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    res = {key: evaluate(dl, key) for key in ("test", "dev")}
    leak = json.loads((ROOT / "IB/TMP/PRE_REBUTTAL/cmp_test200/leakage.json").read_text())
    out_json.write_text(json.dumps(res, indent=1))
    t, d = res["test"], res["dev"]
    L = []
    w = L.append
    w("# Compaction agent evaluation on eval-200: held-out TEST (C5)")
    w("")
    w(f"Run 2026-12-07 on the user's authorization (\"Oh we haven't done the held out test yet Okay you can do it now\"). Read once: the "
      "pairs and AC slots are the ones dev-206 fixed (stage-2 finals, 1/10 at ac_2000, 1/5 at ac_4000). Nothing was chosen on test. "
      f"Written {datetime.now(timezone.utc):%Y-%m-%d %H:%MZ} by `compaction/test200_report.py`.")
    w("")
    w("## Setup")
    w(f"- Prefixes `prefixes_eval9c_200` ({t['n_prefixes']} tasks in index.json), seeds 2, 3, 4, untuned frozen 9B reader for every arm.")
    w("- Same harness, command and settings as dev-206: `agent_eval/dev75_node.sh run` via `eval_keeper.sh` / `d206_queue2.sh`, "
      "`run_resume_res.py --uncapped-summary --budget 50000 --trajectory-cap 90000 --max-model-len 100000 --max-duration 6000`, 40 agents, "
      "one spot RTX PRO 6000 per job (EC2 tC1-tC4). Job lists: `agent_eval/t200_jobs_tC{1..4}.txt`.")
    w("- **Uncapped text summary: rerun**, in the same job as full / none (same harness, code and seeds as the other arms). The earlier "
      "uncapped-summary run on eval-200 (`pc_r9d50u_s{2,3,4}`, Nov 9: 69.17 % solved, 21.22k tokens, PLAN.md) used the older kit "
      "(`resume_node.sh`), so it is not reused; it is only quoted here.")
    w("- Scoring: `agent_eval/report.py` (as dev). Solved = score ≥ 1. Continuation tokens = sampled + tool tokens after the prefix, "
      "capped at 50k when answered, else 50k. Paired differences are over (task, seed) pairs. The 95 % CI is a task bootstrap (all seeds "
      "of a task resampled together, 10,000 draws). p is McNemar's exact test on the discordant pairs.")
    w("")
    w("## Leakage (asserted before any eval; `IB/TMP/PRE_REBUTTAL/cmp_test200/leakage.json`)")
    w(f"- eval-200 tasks: {leak['eval200_tasks']}. Of them, {leak['eval200_not_in_exclude_h7']} are missing from `kit/exclude_h7.json` "
      f"({leak['exclude_h7_tasks']} tasks).")
    for name, p in leak["packets"].items():
        w(f"- {name}: {p['train']['items']:,} items / {p['train']['tasks']:,} tasks, eval-200 overlap **{p['train']['eval200_overlap']}**; "
          f"held items {p['held']['items']}, overlap {p['held']['eval200_overlap']}.")
    w("")

    def arm_table(r: dict) -> None:
        w("| Arm | Trained? | Reader frozen? | Solved % (mean of 3 seeds) | s2 | s3 | s4 | Continuation tokens (mean) | s2 | s3 | s4 | Answered % | Errors |")
        w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for arm in ORDER:
            a = r["pooled"]["arms"][arm]
            ps = [r["per_seed"][s][arm] for s in SEEDS]
            name, trained, frozen = NAMES[arm]
            w(f"| {name} | {trained} | {frozen} | {a['solved_pct']:.2f} | " + " | ".join(f"{x['solved_pct']:.2f}" for x in ps)
              + f" | {a['mean_tokens']:,.0f} | " + " | ".join(f"{x['mean_tokens']:,.0f}" for x in ps) + f" | {a['answered_pct']:.1f} | {a['errors']} |")

    def cmp_table(r: dict) -> None:
        w("| A − B | Pairs | Δ solved (pts) [95 % CI] | A only / B only solved | p | Δ tokens [95 % CI] |")
        w("|---|---|---|---|---|---|")
        for c in COMPARES:
            x = r["pooled"]["comparisons"][c]
            a, b = c.split(":")
            w(f"| {SHORT[a]} − {SHORT[b]} | {x['pairs']} | "
              f"{x['delta_solved_pts']:+.2f} [{x['delta_solved_ci'][0]:+.2f}, {x['delta_solved_ci'][1]:+.2f}] | {x['a_only']} / {x['b_only']} | "
              f"{x['mcnemar_p']:.3f} | {x['delta_tokens']:+,.0f} [{x['delta_tokens_ci'][0]:+,.0f}, {x['delta_tokens_ci'][1]:+,.0f}] |")

    w(f"## Test: eval-200, {t['n_prefixes']} tasks × 3 seeds")
    arm_table(t)
    w("")
    w("Paired differences (test):")
    w("")
    cmp_table(t)
    w("")
    w("### Runs that ended in an error (counted as unsolved, as on dev)")
    for label, r in (("Test", t), ("Dev-206", d)):
        errs = {arm: e for arm, e in r["error_check"]["errors"].items() if e}
        w(f"- {label}: " + ("; ".join(f"{SHORT[arm]}: " + ", ".join(f"{k} × {n}" for k, n in e.items()) for arm, e in errs.items()) or "none") + ".")
    w("- These are engine failures during the AC encode with 40 agents on one GPU (`torch.OutOfMemoryError`), not model output; the "
      "same failure hit dev-206's AC 1/5 seed 2. The headline keeps them as unsolved, exactly as dev did. Sensitivity only (pairs where "
      "neither arm errored; not used for any choice):")
    w("")
    w("| A − B (no-error pairs) | Pairs | A solved % | Δ solved (pts) [95 % CI] | A only / B only | p |")
    w("|---|---|---|---|---|---|")
    for c in COMPARES:
        x = t["error_check"]["sensitivity"][c]
        a, b = c.split(":")
        w(f"| {SHORT[a]} − {SHORT[b]} | {x['pairs']} | {x['solved_a']:.2f} | {x['delta']:+.2f} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}] | "
          f"{x['a_only']} / {x['b_only']} | {x['p']:.3f} |")
    w("")
    w(f"## Dev-206 alongside ({d['n_prefixes']} tasks × 3 seeds; recomputed here with the same scorer)")
    arm_table(d)
    w("")
    cmp_table(d)
    w("")
    w("## Dev vs test, side by side (solved % / continuation tokens, mean of 3 seeds)")
    w("| Arm | Dev-206 solved % | Test solved % | Dev-206 tokens | Test tokens |")
    w("|---|---|---|---|---|")
    for arm in ORDER:
        a, b = d["pooled"]["arms"][arm], t["pooled"]["arms"][arm]
        w(f"| {NAMES[arm][0]} | {a['solved_pct']:.2f} | {b['solved_pct']:.2f} | {a['mean_tokens']:,.0f} | {b['mean_tokens']:,.0f} |")
    w("")
    w("Caches (S3 `pre_rebuttal_20261109/compaction/agent_eval_dev75/ROLLOUTS/`): " + "; ".join(
        f"{NAMES[arm][0].strip('*')}: test {', '.join(t['caches'][arm])}, dev {', '.join(d['caches'][arm])}" for arm in ORDER) + ".")
    out_md.write_text("\n".join(L) + "\n")
    print(out_md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
