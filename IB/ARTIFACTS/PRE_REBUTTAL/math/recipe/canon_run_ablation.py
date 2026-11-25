"""
Math canonical dev (2026-11-25, coordinator's diagnosis: "does our picker use the run content?"), CPU, existing picks only.

Run-substitution ablations (picker_build.py --ablate): the final-answer lines and the labels stay each agent's real ones, only the
runs change. "runs from another problem" (xprob): every run comes from a different dev problem (a seed-0 derangement), same position.
"runs swapped between agents" (swap): agent i shows the run of agent (i + 1) mod 3 of the same problem. If a picker reads only the
answer lines, both ablations leave it unchanged; the drop measures how much it uses the runs.

Groups as canon_majority.py: lone right run (k=1) split by whether the two wrong runs give the same final answer (math_equal), and
2 of 3 right (k=2). Accuracy = per problem, mean over its 6 orderings, %, on the problems every row has (the 72k guard can drop
different items once the runs change). For swap: what each pick follows, k=1 and k=2 separately: the agent holding a right answer,
the agent now showing a right run, both, or neither (a right run = a run whose own final answer is right).

    python -I canon_run_ablation.py --base NAME=DIR ... --ablated NAME=BASE:KIND:DIR ...   (KIND xprob | swap)
      -> math/CANONICAL_DEV_RUN_ABLATION.md, scores/canonical/dev_run_ablation.json
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import canon_errors as E  # noqa: E402
import canon_majority as CM  # noqa: E402
import final_compare_report as F  # noqa: E402

M = F.M
ART = HERE.parent
GROUPS = ("k=1, wrong pair agrees", "k=1, all three differ", "k=2")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", nargs="+", required=True, help="LABEL=DIR (unablated picks; label = plain row name)")
    ap.add_argument("--ablated", nargs="+", required=True, help="LABEL=BASE_LABEL:xprob|swap:DIR")
    ap.add_argument("--frozen", nargs="+", default=[], help="BASE_LABEL=yes|no (the Reader frozen? column)")
    a = ap.parse_args()
    meta = {r["task_id"]: r for r in map(json.loads, open(M / "data/problems_canon_dev.jsonl"))}
    rows, base_of, kind_of = {}, {}, {}
    for spec in a.base:
        label, d = spec.split("=", 1)
        rows[label] = E.per_problem(Path(d)); base_of[label] = label; kind_of[label] = "none"
    for spec in a.ablated:
        label, rest = spec.split("=", 1)
        base, kind, d = rest.rsplit(":", 2)
        rows[label] = E.per_problem(Path(d)); base_of[label] = base; kind_of[label] = kind
    frozen = dict(x.split("=", 1) for x in a.frozen)
    mixed = [t for t in meta if meta[t]["k"] in (1, 2)]
    common = sorted(t for t in mixed if all(t in r and len(r[t]) == 6 for r in rows.values()))
    group = {}
    for t in common:
        if meta[t]["k"] == 2:
            group[t] = "k=2"
            continue
        res, right = meta[t]["solver_results"], meta[t]["solver_right"]
        x, y = (res[i] for i in range(3) if not right[i])
        group[t] = GROUPS[0] if isinstance(x, str) and isinstance(y, str) and F.math_equal(x, y) else GROUPS[1]
    ts = {g: [t for t in common if group[t] == g] for g in GROUPS}
    acc = {n: {t: sum(x["right"] for x in r[t]) / 6 for t in common} for n, r in rows.items()}
    pct = lambda n, xs: 100 * sum(acc[n][t] for t in xs) / len(xs)
    out = {"common": len(common), "n": {g: len(v) for g, v in ts.items()}, "acc": {}, "follow": {}, "diff": {}}
    md = ["# Math canonical dev: does the picker use the runs? (run-substitution ablations)", "",
          "Dev only. The final-answer lines (`Final answer: X`) and the labels stay each agent's real ones; only the runs change. "
          "**Runs from another problem**: every run is replaced by the run at the same position of a different dev problem (a fixed "
          "seed-0 derangement over the Mixed problems). **Runs swapped between agents**: agent i shows the run of agent i+1 (mod 3) "
          "of the same problem. A picker that reads only the answer lines is unchanged by both.", "",
          f"Accuracy %, per problem the mean over its 6 orderings; the {len(common)} Mixed dev problems every row has "
          f"(of {len(mixed)}; the 72k guard drops a few once the runs change). Lone right run (k=1) is split as in "
          "`CANONICAL_DEV_MAJORITY.md` by whether the two wrong runs give the same final answer.", "",
          "| Picker | Reader frozen? | Runs shown | " + " | ".join(f"{g} (n {len(ts[g])})" for g in GROUPS) + f" | Mixed (n {len(common)}) |",
          "|---|---|---|---|---|---|---|"]
    shown = {"none": "the real runs", "xprob": "runs from another problem", "swap": "runs swapped between agents"}
    for n in rows:
        cells = [pct(n, ts[g]) for g in GROUPS] + [pct(n, common)]
        out["acc"][n] = dict(zip([*GROUPS, "Mixed"], cells))
        md.append(f"| {base_of[n]} | {frozen.get(base_of[n], '?')} | {shown[kind_of[n]]} | " + " | ".join(f"{c:.1f}" for c in cells) + " |")
    md += ["", "Change from the same picker with the real runs (points; problem bootstrap 95 % CI):", "",
           "| Picker | Runs shown | " + " | ".join(GROUPS) + " | Mixed |", "|---|---|---|---|---|---|"]
    for n in rows:
        if kind_of[n] == "none":
            continue
        cells = []
        for xs in (*ts.values(), common):
            d = [acc[n][t] - acc[base_of[n]][t] for t in xs]
            lo, hi = CM.boot(d)
            cells.append(f"{100 * sum(d) / len(d):+.1f} ({100 * lo:+.1f}, {100 * hi:+.1f})")
        out["diff"][n] = cells
        md.append(f"| {base_of[n]} | {shown[kind_of[n]]} | " + " | ".join(cells) + " |")
    swaps = [n for n in rows if kind_of[n] == "swap"]
    if swaps:
        md += ["", "**Runs swapped between agents: what the picks follow** (share of all picks, %). Right answer = the picked agent's "
               "own final answer is right (= accuracy); right run = the run the picked agent now shows is a run whose own answer is "
               "right. On k=1 the two never coincide; on k=2 one agent can have both.", "",
               "| Picker | Reader frozen? | k | right answer and right run | right answer only | right run only | neither |", "|---|---|---|---|---|---|---|"]
        for n in swaps:
            for k in (1, 2):
                c = {"both": 0, "answer": 0, "run": 0, "neither": 0}
                xs = [t for t in common if meta[t]["k"] == k]
                for t in xs:
                    right = meta[t]["solver_right"]
                    for x in rows[n][t]:
                        a_ = x["orig_pick"]
                        ans, run = bool(right[a_]), bool(right[(a_ + 1) % 3])
                        c["both" if ans and run else "answer" if ans else "run" if run else "neither"] += 1
                tot = sum(c.values())
                out["follow"][f"{n} k={k}"] = {kk: v / tot for kk, v in c.items()}
                md.append(f"| {base_of[n]} | {frozen.get(base_of[n], '?')} | {k} (n {len(xs)}) | " + " | ".join(
                    f"{100 * c[kk] / tot:.1f}" for kk in ("both", "answer", "run", "neither")) + " |")
    (ART / "CANONICAL_DEV_RUN_ABLATION.md").write_text("\n".join(md) + "\n")
    (M / "scores/canonical/dev_run_ablation.json").write_text(json.dumps(out, indent=1))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
