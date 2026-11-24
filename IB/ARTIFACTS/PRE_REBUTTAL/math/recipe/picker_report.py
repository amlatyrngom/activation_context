"""
Math pickers (2026-11-23): report over picker_score.py outputs (eval/<NAME>/picks.jsonl, pulled to the host's cluster folders).
Per item: p = softmax of the 3 label log-probs (renormalised over the labels), pick = argmax (greedy), right = the picked position's
run is right (solver_right). Per problem: accuracy averaged over its orderings (6). Primary: that accuracy by k (0-3), on k = 1+2 and
overall (all problems; directly comparable with the synthesis arms' mean@5). Secondary: mean probability on a correct run (k = 1, 2;
k = 2 sums both), AUROC of max-prob separating right from wrong picks on k = 1+2, position bias (share of picks per position) and the
spread of k = 1+2 accuracy across the 6 orderings. Pairs: per-problem accuracy differences, problem bootstrap (10,000) + sign test;
pickers vs the synthesis arms results-only / s2hr on k = 1+2 use those arms' per-problem mean@5 (final_compare_report's scoring).
Run with python -I; writes math/PICKERS.md and scores/pickers/report.json.

    python picker_report.py NAME=FOLDER [NAME=FOLDER ...] [--pairs A:B,...]
"""
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import final_compare_report as F  # noqa: E402

SPLITS = {"dev": "dev", "dh400": "ge9_400"}
SYNTH = {"results": "results-only", "ac_r10_s2hr": "s2hr"}
# Display names (user request via the coordinator, 2026-11-23): run name -> (Method, what the 9B reads, trained to pick?, short name for
# pair lines). Rows follow this order; run IDs go in a footnote.
NAMES = {
    "P0-full": ("Picker, untrained: full runs", "full runs", "no", "Untrained picker (full runs)"),
    "P0-res": ("Picker, untrained: results only", "results only", "no", "Untrained picker (results only)"),
    "P0-AC-s1": ("Picker, untrained: compressed, stage-1 encoder", "compressed runs", "no (encoder trained for synthesis)",
                 "Untrained picker (compressed, stage-1 encoder)"),
    "P0-AC-s2hr": ("Picker, untrained: compressed, final-recipe encoder", "compressed runs", "no (encoder trained for synthesis)",
                   "Untrained picker (compressed, final-recipe encoder)"),
    "P0-ACJ-s1j": ("Picker, untrained: compressed, joint stage-1 encoder", "compressed runs", "no (encoder trained for synthesis)",
                   "Untrained picker (compressed, joint stage-1 encoder)"),
    "P-res-LoRA": ("Picker, trained: results only (reader LoRA)", "results only", "yes (reader LoRA)", "Trained picker (results only)"),
    "P-full-LoRA": ("Picker, trained: full runs (reader LoRA)", "full runs", "yes (reader LoRA)", "Trained picker (full runs)"),
    "P-AC": ("Picker, trained: compressed (encoder only, reader frozen)", "compressed runs", "yes (encoder only)", "Trained picker (compressed)"),
    "P-res-LoRA-3x": ("Picker, trained on 3× data: results only", "results only", "yes (reader LoRA, 3× data)",
                      "Trained picker on 3× data (results only)"),
    "P-AC-3x": ("Picker, trained on 3× data: compressed (encoder only, reader frozen)", "compressed runs", "yes (encoder only, 3× data)",
                "Trained picker on 3× data (compressed)"),
    "P-AC-s1": ("Picker, trained: compressed (encoder only, reader frozen), training seed 1", "compressed runs", "yes (encoder only)",
                "Trained picker (compressed, seed 1)"),
    "P-AC-3x-u250": ("Picker, trained on 3× data: compressed, at update 250 of 868", "compressed runs", "yes (encoder only, 3× data)",
                     "Trained picker on 3× data (compressed, update 250)"),
    "P-AC-3x-u500": ("Picker, trained on 3× data: compressed, at update 500 of 868", "compressed runs", "yes (encoder only, 3× data)",
                     "Trained picker on 3× data (compressed, update 500)"),
    "P-res-LoRA-3x-s1": ("Picker, trained on 3× data: results only (training seed 1)", "results only", "yes (reader LoRA, 3× data)",
                         "Trained picker on 3× data (results only, seed 1)"),
    "results": ("Synthesis: results only, untrained 9B writes its own answer", "results only", "no", "Synthesis (results only)"),
    "ac_r10_s2hr": ("Synthesis: compressed, our AC recipe", "compressed runs", "no (encoder trained for synthesis)", "Synthesis (compressed, AC recipe)"),
}
short = lambda n: NAMES[n][3] if n in NAMES else n
# "Reader frozen?" (user's paper claim, 2026-11-24: AC trains only the reader's inputs): no only where the reader LoRA is trained
frozen = lambda n: "no" if "reader LoRA" in NAMES.get(n, ("", "", "?"))[2] else "yes" if n in NAMES else "?"


def load(folder: Path) -> dict:
    rows = {}
    for line in open(folder / "picks.jsonl"):
        r = json.loads(line)
        rows[r["item_id"]] = r
    return rows


def item_stats(r: dict) -> dict:
    lp = r["logp"]
    m = max(lp)
    e = [math.exp(x - m) for x in lp]
    p = [x / sum(e) for x in e]
    pick = max(range(3), key=lambda i: lp[i])
    return {"p": p, "pick": pick, "right": bool(r["solver_right"][pick]), "p_correct": sum(p[i] for i in range(3) if r["solver_right"][i]),
            "maxp": max(p)}


def auroc(pos: list, neg: list):
    if not pos or not neg:
        return None
    s = sorted([(x, 1) for x in pos] + [(x, 0) for x in neg])
    rank, i, total = 0.0, 0, 0.0
    while i < len(s):                                   # average ranks over ties
        j = i
        while j < len(s) and s[j][0] == s[i][0]:
            j += 1
        avg = (i + j + 1) / 2
        total += avg * sum(1 for k in range(i, j) if s[k][1])
        i = j
    return (total - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def per_problem(rows: dict, split: str) -> dict:
    out = {}
    for r in rows.values():
        if r["eval_split"] != split:
            continue
        s = item_stats(r)
        d = out.setdefault(r["task_id"], {"k": r["k"], "items": []})
        d["items"].append({**s, "perm": r["perm"]})
    for d in out.values():
        d["acc"] = sum(x["right"] for x in d["items"]) / len(d["items"])
    return out


def boot(diffs: list, n: int = 10_000):
    rng = random.Random(0)
    d = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs) for _ in range(n))
    return d[int(0.025 * n)], d[int(0.975 * n) - 1]


def pair(a: dict, b: dict, tasks: list) -> dict:
    diffs = [a[t] - b[t] for t in tasks]
    lo, hi = boot(diffs)
    w, l = sum(x > 0 for x in diffs), sum(x < 0 for x in diffs)
    return {"diff": sum(diffs) / len(diffs), "ci95": [lo, hi], "wins": w, "losses": l, "p": round(F.sign_test(w, l), 4), "n": len(tasks)}


def fmt(x: dict) -> str:
    return f"{100 * x['diff']:+.1f} ({100 * x['ci95'][0]:+.1f}, {100 * x['ci95'][1]:+.1f}; {x['wins']}/{x['losses']}, p {x['p']:.3f})"


def main() -> int:
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    pairs = sys.argv[sys.argv.index("--pairs") + 1].split(",") if "--pairs" in sys.argv else []
    arms = dict(x.split("=", 1) for x in args if "=" in x and ":" not in x.split("=", 1)[0])
    data = {name: load(Path(folder)) for name, folder in arms.items()}
    report, md = {}, ["# Math pickers at r = 0.1 (greedy pick over the 3 runs, all 6 orderings)", "",
                      "Per problem: accuracy averaged over its 6 orderings (argmax per ordering). Overall = all problems (k = 0 counts 0, "
                      "k = 3 counts 1 whatever the pick), comparable with the synthesis arms' mean@5. Problems over the 72k guard are out of "
                      "every arm (dev 4, the 400: 3). Pairs: problem bootstrap 95 % CI, W/L = problems, sign-test p.", ""]
    for split, fsplit in SPLITS.items():
        per = {name: per_problem(rows, split) for name, rows in data.items()}
        per = {n: v for n, v in per.items() if v}
        if not per:
            continue
        common = sorted(set.intersection(*(set(v) for v in per.values())))
        meta = F.problems(fsplit)
        k_of = {t: meta[t]["k"] for t in common}
        groups = {f"k={k}": [t for t in common if k_of[t] == k] for k in range(4)}
        groups["k=1+2"] = groups["k=1"] + groups["k=2"]
        groups["overall"] = common
        rep = report.setdefault(split, {"problems": len(common), "arms": {}})
        label = "dev (200)" if split == "dev" else "dev_hard 400 at ≥ 9"
        files = F.DEV if fsplit == "dev" else F.HARD
        synth = {}
        for arm in SYNTH:
            ev = F.evaluate(meta, F.load_arm(files[arm], meta, [0, 1, 2, 3, 4]), [0, 1, 2, 3, 4])["per"]
            synth[arm] = {t: ev[t]["mean"] for t in common}
        n = {g: len(v) for g, v in groups.items()}
        md += [f"## {label}: {len(common)} problems in every arm", "",
               "Greedy accuracy (%; pickers: averaged over the 6 orderings; synthesis: mean@5).", "",
               f"| Method | What the 9B reads | Trained to pick? | Reader frozen? | Lone right run (k=1, n {n['k=1']}) | 2 of 3 right (k=2, n {n['k=2']}) | "
               f"Mixed (k=1+2, n {n['k=1+2']}) | Overall (n {n['overall']}) |", "|---|---|---|---|---|---|---|---|"]
        cols = ("k=1", "k=2", "k=1+2", "overall")
        for name in [x for x in NAMES if x in per or x in synth] + [x for x in per if x not in NAMES]:
            vals = ({t: per[name][t]["acc"] for t in common} if name in per else synth[name])
            m, reads, trained, _ = NAMES.get(name, (name, "?", "?", name))
            md.append(f"| {m} | {reads} | {trained} | {frozen(name)} | " + " | ".join(f"{100 * sum(vals[t] for t in groups[g]) / len(groups[g]):.1f}" for g in cols) + " |")
        md += ["", "Run IDs: " + "; ".join(f"{NAMES[x][0]} = `{x}`" for x in NAMES if x in per or x in synth) + ".", "",
               "Diagnostics (pickers):", "", "| Method | k=0 | k=3 | p(correct) k=1 / k=2 | AUROC max-p (k=1+2) | picks at 1 / 2 / 3 | "
               "k=1+2 acc over orderings min-max |", "|---|---|---|---|---|---|---|"]
        for name, pp in per.items():
            items = [x for t in common for x in pp[t]["items"]]
            k12 = [x for t in groups["k=1+2"] for x in pp[t]["items"]]
            acc = {g: sum(pp[t]["acc"] for t in v) / len(v) for g, v in groups.items() if v}
            pc = {k: (lambda xs: sum(xs) / len(xs) if xs else None)([x["p_correct"] for t in groups[f"k={k}"] for x in pp[t]["items"]]) for k in (1, 2)}
            au = auroc([x["maxp"] for x in k12 if x["right"]], [x["maxp"] for x in k12 if not x["right"]])
            share = [sum(x["pick"] == i for x in items) / len(items) for i in range(3)]
            by_perm = {}
            for t in groups["k=1+2"]:
                for x in pp[t]["items"]:
                    by_perm.setdefault(x["perm"], []).append(x["right"])
            spread = [sum(v) / len(v) for v in by_perm.values()]
            rep["arms"][name] = {"acc": acc, "p_correct": pc, "auroc_maxp_k12": au, "pick_share": share,
                                 "k12_acc_by_order": {p: sum(v) / len(v) for p, v in by_perm.items()}}
            md.append(f"| {short(name)} | " + " | ".join(f"{100 * acc[g]:.1f}" if g in acc else "-" for g in ("k=0", "k=3")) +
                      f" | {100 * pc[1]:.1f} / {100 * pc[2]:.1f} | {au:.3f} | " + " / ".join(f"{100 * s:.0f}" for s in share) +
                      f" | {100 * min(spread):.1f}-{100 * max(spread):.1f} |")
        acc_of = {n: {t: pp[t]["acc"] for t in common} for n, pp in per.items()}
        md += ["", "Pairs (accuracy averaged over orderings, per problem):", "", "| pair | k=1+2 | overall |", "|---|---|---|"]
        rep["pairs"] = {}
        for pr in pairs:
            a, b = pr.split(":")
            if a in acc_of and b in acc_of:
                x = {g: pair(acc_of[a], acc_of[b], groups[g]) for g in ("k=1+2", "overall")}
                rep["pairs"][pr] = x
                md.append(f"| {short(a)} − {short(b)} | {fmt(x['k=1+2'])} | {fmt(x['overall'])} |")
        # vs the synthesis arms (per-problem mean@5) on the same problems
        md += ["", "Pickers − synthesis (per-problem picker accuracy − synthesis mean@5), same problems:", "",
               "| pair | Lone right run (k=1) | 2 of 3 right (k=2) | Mixed (k=1+2) | Overall |", "|---|---|---|---|---|"]
        rep["vs_synth"] = {}
        for arm in SYNTH:
            sy = synth[arm]
            for name in acc_of:
                x = {g: pair(acc_of[name], sy, groups[g]) for g in cols}
                rep["vs_synth"][f"{name}:{arm}"] = x
                md.append(f"| {short(name)} − {short(arm)} | " + " | ".join(fmt(x[g]) for g in cols) + " |")
        md.append("")
    out = F.M / "scores/pickers"
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=1))
    (HERE.parent / "PICKERS.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
