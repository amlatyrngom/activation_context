"""
Math canonical dev (2026-11-25, user: "diagnose the deeper reason we don't do as well as full context"), CPU, existing picks.

On a lone-right-run problem (k=1) the two wrong runs either give the same final answer (a wrong 2-vs-1 majority the picker must
overrule) or all three answers differ (no majority to follow). This splits every arm's k=1 accuracy by that, and reports how often
each picker names a run of the wrong majority. Answers are grouped with math_equal, as majority vote is. k=2 for reference.

    python -I canon_majority.py [--split dev|test] NAME=pick:DIR ... [NAME=synth:GEN+GEN]
      -> math/CANONICAL_<SPLIT>_MAJORITY.md, scores/canonical/<split>_majority.json (default dev; test added 2026-12-07 so the
         held-out test run never overwrites the dev files)
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import canon_errors as E  # noqa: E402
import canon_report as C  # noqa: E402
import final_compare_report as F  # noqa: E402

M = F.M
ART = HERE.parent


def boot(d: list, n: int = 10000) -> tuple:
    rng, m = random.Random(0), len(d)
    xs = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return xs[int(0.025 * n)], xs[int(0.975 * n)]


def main() -> int:
    argv = sys.argv[1:]
    split = argv[argv.index("--split") + 1] if "--split" in argv else "dev"
    assert split in ("dev", "test"), split
    meta = {r["task_id"]: r for r in map(json.loads, open(M / f"data/problems_canon_{split}.jsonl"))}
    picks, acc = {}, {}
    for spec in [x for x in argv if "=" in x and not x.startswith("--")]:
        name, rest = spec.split("=", 1)
        if rest.startswith("pick:"):
            picks[name] = E.per_problem(Path(rest[5:]), f"canon_{split}")
            acc[name] = {t: sum(x["right"] for x in v) / len(v) for t, v in picks[name].items()}
        else:                                              # synth:PATH+PATH (gen_*.jsonl, 5 seeds), scored as canon_report does
            paths = [Path(x) for x in rest[6:].split("+")]
            gens = C.load_synth(paths, set(meta))
            done = sorted({t for (t, _s) in gens if all((t, x) in gens for x in C.SEEDS)})
            ev = F.evaluate({t: meta[t] for t in done}, gens, C.SEEDS)
            acc[name] = {t: ev["per"][t]["mean"] for t in ev["per"]}
    common = sorted(set(meta).intersection(*(set(v) for v in acc.values())))
    k1 = [t for t in common if meta[t]["k"] == 1]
    k2 = [t for t in common if meta[t]["k"] == 2]
    kind = {}
    for t in k1:
        res, right = meta[t]["solver_results"], meta[t]["solver_right"]
        wrong = [i for i in range(3) if not right[i]]
        a, b = (res[i] for i in wrong)
        kind[t] = "wrong pair agrees" if isinstance(a, str) and isinstance(b, str) and F.math_equal(a, b) else "all three differ"
    groups = {g: [t for t in k1 if kind[t] == g] for g in ("wrong pair agrees", "all three differ")}
    out = {"n": {g: len(v) for g, v in groups.items()} | {"k=2": len(k2)}, "acc": {}, "follow": {}}
    md = [f"# Math canonical {split}: lone right run vs a wrong majority", "",
          f"Lone right run (k=1), {len(k1)} of the {len(common)} common {split} problems, split by whether the two wrong runs give the same "
          "final answer (math_equal, as majority vote groups answers). When they agree, the answer lines alone point to the wrong "
          "answer 2 to 1, so a picker must read the runs to overrule it. Accuracy = per problem, mean over the 6 orderings (pickers) "
          "or 5 seeds (synthesis), %. k=2 for reference.", "",
          "| Arm | k=1, wrong pair agrees (n " + str(len(groups["wrong pair agrees"])) + ") | k=1, all three differ (n "
          + str(len(groups["all three differ"])) + ") | k=2 (n " + str(len(k2)) + ") | picks a wrong-majority run (k=1, pair agrees) |",
          "|---|---|---|---|---|"]
    for name, a in acc.items():
        cells = [f"{100 * sum(a[t] for t in ts) / len(ts):.1f}" for ts in (*groups.values(), k2)]
        fol = "–"
        if name in picks:
            ts = groups["wrong pair agrees"]
            f = [sum(not meta[t]["solver_right"][x["orig_pick"]] for x in picks[name][t]) / 6 for t in ts]
            fol = f"{100 * sum(f) / len(f):.1f}"
            out["follow"][name] = sum(f) / len(f)
        out["acc"][name] = dict(zip([*groups, "k=2"], [float(c) for c in cells]))
        md.append(f"| {name} | {' | '.join(cells)} | {fol} |")
    names = list(acc)
    if len(names) > 1:
        md += ["", f"Differences, {names[0]} minus each arm (points; problem bootstrap 95 % CI):", "",
               "| Minus | k=1, wrong pair agrees | k=1, all three differ |", "|---|---|---|"]
        for other in names[1:]:
            cells = []
            for ts in groups.values():
                d = [acc[names[0]][t] - acc[other][t] for t in ts]
                lo, hi = boot(d)
                cells.append(f"{100 * sum(d) / len(d):+.1f} ({100 * lo:+.1f}, {100 * hi:+.1f})")
            md.append(f"| {other} | {' | '.join(cells)} |")
    (ART / f"CANONICAL_{split.upper()}_MAJORITY.md").write_text("\n".join(md) + "\n")
    (M / f"scores/canonical/{split}_majority.json").write_text(json.dumps(out, indent=1))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
