"""
Math canonical dev (2026-11-25, coordinator: the two gaps), CPU on this host from the existing per-item picks: where does our picker
("Picker, trained: compressed (encoder only, reader frozen)", update 219) lose to the full-runs reader-LoRA picker (final) and to the
stage-1 ablation (update 73)? Per problem, on dev Mixed (k in {1, 2}), the same 567 common problems as CANONICAL_DEV.md.

  1. win / loss / tie problems and mean difference, by k and by band;
  2. by run length (rendered tokens, the Qwen3.5 tokenizer on each run's text): total of the 3 runs (quartiles), and the right run(s)
     vs the wrong run(s) (k=1: is the lone right run the longest / middle / shortest?; k=2: the lone wrong run's rank);
  3. consistency over the 6 orderings: fraction of problems whose 6 greedy picks name the same original run;
  4. calibration of p(correct label) (softmax over the 3 label log-probs): reliability bins of the pick's probability, ECE, AUROC;
  5. k=2 failures: the wrong pick is always the lone wrong run; how close is its final answer string to the right one (difflib ratio
     on whitespace-stripped strings), failed vs not-failed problems; and the position the picker chose.

    .venv/bin/python -I canon_errors.py OURS=DIR OTHER1=DIR OTHER2=DIR   (picks folders; first = ours)
      -> math/CANONICAL_DEV_ERRORS.md, scores/canonical/dev_errors.json
"""
import difflib
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import picker_report as P  # noqa: E402
import final_compare_report as F  # noqa: E402

M = F.M
GROUPS = {"7–8": ("7", "7.5", "8"), "8.5": ("8.5",), "≥ 9": ("9", "9.5", "10")}
LABEL = {"ours": "Picker, trained: compressed (encoder only, reader frozen), update 219",
         "full": "Picker, trained: full runs (reader LoRA), final",
         "abl": "Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), update 73",
         "res": "Picker, trained: results only (reader LoRA), update 73"}


def per_problem(folder: Path, split: str = "canon_dev") -> dict:
    rows = P.load(folder)
    out = defaultdict(list)
    for r in rows.values():
        if r["eval_split"] != split:
            continue
        s = P.item_stats(r)
        perm = [int(c) for c in r["perm"][1:]]            # position i holds original run perm[i]
        out[r["task_id"]].append({**s, "orig_pick": perm[s["pick"]], "pos": s["pick"]})
    return dict(out)


def fmt_d(xs: list) -> str:
    return f"{100 * sum(xs) / len(xs):+.1f}" if xs else "–"


def wl(a: dict, b: dict, ts: list) -> str:
    d = [a[t] - b[t] for t in ts]
    w, l = sum(x > 0 for x in d), sum(x < 0 for x in d)
    return f"{len(ts)} | {w} / {l} / {len(ts) - w - l} | {fmt_d(d)}"


def main() -> int:
    specs = dict(x.split("=", 1) for x in sys.argv[1:])
    arms = {n: per_problem(Path(p)) for n, p in specs.items()}
    meta = {r["task_id"]: r for r in map(json.loads, open(M / "data/problems_canon_dev.jsonl"))}
    common = sorted(set.intersection(*(set(v) for v in arms.values())))
    assert all(len(arms[n][t]) == 6 for n in arms for t in common)
    mixed = [t for t in common if meta[t]["k"] in (1, 2)]
    acc = {n: {t: sum(x["right"] for x in arms[n][t]) / 6 for t in common} for n in arms}
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-9B")
    runlen = {t: [len(tok.encode(run, add_special_tokens=False)) for run in meta[t]["runs"]] for t in mixed}
    band = {t: next(g for g, bs in GROUPS.items() if meta[t]["difficulty"] in bs) for t in mixed}
    rep, md = {"problems": len(common), "mixed": len(mixed)}, ["# Math canonical dev: where the compressed picker loses", ""]
    md += [f"Dev Mixed (k ∈ {{1, 2}}), {len(mixed)} of the {len(common)} common problems; per-problem accuracy = greedy pick averaged over the "
           "6 orderings, as in CANONICAL_DEV.md. Ours = " + LABEL["ours"] + ". W / L / T = problems where ours is higher / lower / equal; "
           "Δ = ours − other, in points. Run lengths: Qwen3.5 tokens of each run's text (the encoder reads each run at r = 1/10, so its "
           "rows are ≈ length / 10 and the compression is the same at every length).", ""]
    for other in [n for n in arms if n != "ours"]:
        a, b = acc["ours"], acc[other]
        md += [f"## Ours vs {LABEL[other]}", "", "| Slice | n | W / L / T | Δ |", "|---|---|---|---|"]
        md.append(f"| Mixed | {wl(a, b, mixed)} |")
        for k in (1, 2):
            md.append(f"| k = {k} | {wl(a, b, [t for t in mixed if meta[t]['k'] == k])} |")
        for g in GROUPS:
            for k in (1, 2):
                md.append(f"| {g}, k = {k} | {wl(a, b, [t for t in mixed if band[t] == g and meta[t]['k'] == k])} |")
        # length: total of the 3 runs, quartiles over Mixed
        tot = sorted(mixed, key=lambda t: sum(runlen[t]))
        q = [tot[i * len(tot) // 4:(i + 1) * len(tot) // 4] for i in range(4)]
        md += ["", "By total length of the 3 runs (quartiles over Mixed; tokens = range of the quartile):", "",
               "| Quartile | tokens | k=1 n | k=1 ours / other / Δ | k=2 n | k=2 ours / other / Δ |", "|---|---|---|---|---|---|"]
        for i, ts in enumerate(q):
            lo, hi = sum(runlen[ts[0]]), sum(runlen[ts[-1]])
            cells = []
            for k in (1, 2):
                s = [t for t in ts if meta[t]["k"] == k]
                cells += [str(len(s)), f"{100 * sum(a[t] for t in s) / len(s):.1f} / {100 * sum(b[t] for t in s) / len(s):.1f} / "
                          f"{fmt_d([a[t] - b[t] for t in s])}" if s else "–"]
            md.append(f"| Q{i + 1} | {lo:,}–{hi:,} | " + " | ".join(cells) + " |")
        # the odd run's length rank: k=1 the lone right run, k=2 the lone wrong run (1 = longest of the 3)
        md += ["", "By the length rank of the odd run out (k=1: the lone right run; k=2: the lone wrong run; rank 1 = the longest of the 3):", "",
               "| k | odd run's rank | n | ours | other | Δ |", "|---|---|---|---|---|---|"]
        for k in (1, 2):
            for rank in (1, 2, 3):
                s = []
                for t in mixed:
                    if meta[t]["k"] != k:
                        continue
                    odd = [i for i, r in enumerate(meta[t]["solver_right"]) if r == (k == 1)][0]
                    order = sorted(range(3), key=lambda i: -runlen[t][i])
                    if order.index(odd) + 1 == rank:
                        s.append(t)
                if s:
                    md.append(f"| {k} | {rank} | {len(s)} | {100 * sum(a[t] for t in s) / len(s):.1f} | {100 * sum(b[t] for t in s) / len(s):.1f} | "
                              f"{fmt_d([a[t] - b[t] for t in s])} |")
        md.append("")
    # 3-5 per arm
    md += ["## Per arm: consistency, calibration, k=2 failures", "",
           "| Arm | all 6 picks name the same run (k=1 / k=2) | all 6 orderings the same outcome (k=1 / k=2) | all 6 wrong (k=1 / k=2) | "
           "mean p(correct) (k=1 / k=2) | ECE | AUROC (pick prob., right vs wrong) | picks by position 1 / 2 / 3 (%) |", "|---|---|---|---|---|---|---|---|"]
    rep["arms"] = {}
    for n in arms:
        cons, pc, same, zero = {}, {}, {}, {}
        for k in (1, 2):
            ts = [t for t in mixed if meta[t]["k"] == k]
            cons[k] = sum(len({x["orig_pick"] for x in arms[n][t]}) == 1 for t in ts) / len(ts)
            same[k] = sum(acc[n][t] in (0, 1) for t in ts) / len(ts)
            zero[k] = sum(acc[n][t] == 0 for t in ts) / len(ts)
            pc[k] = sum(x["p_correct"] for t in ts for x in arms[n][t]) / (6 * len(ts))
        items = [x for t in mixed for x in arms[n][t]]
        bins = defaultdict(list)
        for x in items:
            bins[min(int(x["maxp"] * 10), 9)].append(x)
        ece = sum(len(v) / len(items) * abs(sum(x["maxp"] for x in v) / len(v) - sum(x["right"] for x in v) / len(v)) for v in bins.values())
        au = P.auroc([x["maxp"] for x in items if x["right"]], [x["maxp"] for x in items if not x["right"]])
        pos = Counter(x["pos"] for x in items)
        rep["arms"][n] = {"consistent": cons, "same_outcome": same, "all_wrong": zero, "p_correct": pc, "ece": ece, "auroc": au, "pos": dict(pos),
                          "reliability": {f"{b / 10:.1f}": [len(v), sum(x["maxp"] for x in v) / len(v), sum(x["right"] for x in v) / len(v)]
                                          for b, v in sorted(bins.items())}}
        md.append(f"| {LABEL[n]} | {100 * cons[1]:.1f} / {100 * cons[2]:.1f} | {100 * same[1]:.1f} / {100 * same[2]:.1f} | "
                  f"{100 * zero[1]:.1f} / {100 * zero[2]:.1f} | {pc[1]:.3f} / {pc[2]:.3f} | {ece:.3f} | {au:.3f} | "
                  + " / ".join(f"{100 * pos[i] / len(items):.1f}" for i in range(3)) + " |")
    md += ["", "Reliability (Mixed items; bin of the pick's probability: items / mean probability / accuracy):", "",
           "| Arm | " + " | ".join(f"{b / 10:.1f}–{(b + 1) / 10:.1f}" for b in range(3, 10)) + " |", "|---|" + "---|" * 7]
    for n in arms:
        r = rep["arms"][n]["reliability"]
        md.append(f"| {LABEL[n]} | " + " | ".join((lambda v: f"{v[0]} / {v[1]:.2f} / {v[2]:.2f}" if v else "–")(r.get(f"{b / 10:.1f}"))
                                                   for b in range(3, 10)) + " |")
    k2 = [t for t in mixed if meta[t]["k"] == 2]
    sim = {}
    for t in k2:
        res, right = meta[t]["solver_results"], meta[t]["solver_right"]
        wrong = [res[i] for i in range(3) if not right[i]][0]
        good = [res[i] for i in range(3) if right[i]][0]
        sim[t] = difflib.SequenceMatcher(None, "".join(str(wrong).split()), "".join(str(good).split())).ratio()
    md += ["", "k = 2 failures (a wrong pick on k = 2 is always the lone wrong run). Answer closeness = difflib ratio between the wrong "
           "run's final-answer string and a right run's (whitespace removed; 1 = identical strings, which math_equal would have merged):", "",
           "| Arm | k=2 problems with any wrong pick | their mean closeness | the others' mean closeness | failed with closeness ≥ 0.8 |",
           "|---|---|---|---|---|"]
    for n in arms:
        bad = [t for t in k2 if acc[n][t] < 1]
        ok = [t for t in k2 if acc[n][t] == 1]
        rep["arms"][n]["k2_fail"] = {"n": len(bad), "sim_bad": sum(sim[t] for t in bad) / max(len(bad), 1), "sim_ok": sum(sim[t] for t in ok) / max(len(ok), 1),
                                     "close": sum(sim[t] >= 0.8 for t in bad)}
        v = rep["arms"][n]["k2_fail"]
        md.append(f"| {LABEL[n]} | {len(bad)} of {len(k2)} | {v['sim_bad']:.2f} | {v['sim_ok']:.2f} | {v['close']} |")
    only = [t for t in k2 if acc["ours"][t] < 1 and all(acc[o][t] == 1 for o in arms if o != "ours")]
    md += ["", f"k = 2 problems where only ours has a wrong pick: {len(only)}; their mean closeness {sum(sim[t] for t in only) / max(len(only), 1):.2f}. "
           "Examples (task, wrong answer | right answer, ours' accuracy): "
           + "; ".join(f"{t}: `{[r for r, ok in zip(meta[t]['solver_results'], meta[t]['solver_right']) if not ok][0]}` | "
                       f"`{[r for r, ok in zip(meta[t]['solver_results'], meta[t]['solver_right']) if ok][0]}`, {100 * acc['ours'][t]:.0f}"
                       for t in sorted(only, key=lambda t: -sim[t])[:8]) + "."]
    # Coordinator's test (2026-11-25): the picker's view shows each run's "Final answer: X" as text, so on k = 2 the two right runs'
    # answers often agree as plain text (2 vs 1 visible without reading any run). Do the compressed runs make us pick the lone wrong
    # run even then?
    canon = lambda x: "".join(str(x).split())
    agree = {t: canon([r for r, ok in zip(meta[t]["solver_results"], meta[t]["solver_right"]) if ok][0])
             == canon([r for r, ok in zip(meta[t]["solver_results"], meta[t]["solver_right"]) if ok][1]) for t in k2}
    ag, dg = [t for t in k2 if agree[t]], [t for t in k2 if not agree[t]]
    md += ["", "k = 2 by whether the two right runs' final answers are the same text (whitespace removed), i.e. whether the 2-vs-1 "
           "majority is visible in the answer lines alone. Accuracy = mean over the 6 orderings, %; failures = problems with any wrong pick "
           "(always the lone wrong run):", "",
           f"| Arm | answers agree as text (n {len(ag)}): accuracy | failures | answers differ as text (n {len(dg)}): accuracy | failures |",
           "|---|---|---|---|---|"]
    for n in arms:
        a1 = 100 * sum(acc[n][t] for t in ag) / max(len(ag), 1)
        a2 = 100 * sum(acc[n][t] for t in dg) / max(len(dg), 1)
        f1, f2 = sum(acc[n][t] < 1 for t in ag), sum(acc[n][t] < 1 for t in dg)
        rep["arms"][n]["k2_text_agree"] = {"agree_n": len(ag), "agree_acc": a1, "agree_fail": f1, "differ_n": len(dg), "differ_acc": a2, "differ_fail": f2}
        md.append(f"| {LABEL[n]} | {a1:.1f} | {f1} | {a2:.1f} | {f2} |")
    rep["lengths"] = {t: runlen[t] for t in mixed}
    out = M / "scores/canonical"
    (out / "dev_errors.json").write_text(json.dumps(rep, indent=1))
    (HERE.parent / "CANONICAL_DEV_ERRORS.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
