"""
Math canonical TEST report (2026-12-07; the held-out test the user authorized, read once). Same scoring as canon_report.py (it is
imported: synthesis mean@5 with final_compare_report's scorer, pickers greedy over the 6 orderings, majority vote with math_equal,
Overall reweighted to the split's natural k mix by band; Plain = the plain mean over the evaluated problems, added 2026-12-08
for the paper), on the frozen data/canonical_test.json. Every trained picker is the
checkpoint dev chose (CANONICAL_DEV.md); nothing is selected here. Run with python -I (it reads downloaded picks / generations).

Rows (run names): majority, random, any3, syn_full, syn_res, syn_sumres (K = 5), pk0_full, pk0_res, pk0_ac_lc (untuned pickers),
p3 (main: reconstruction -> reading stage with fixed questions -> picker, reader frozen; M_pk_rd_fixed_canon final), p0
(M_pk_ac_lc_canon update 219, no reading stage), pk_full (M_pk_full_canon final, reader LoRA), pk_res (M_pk_res_canon update 73,
reader LoRA). Pairs on Mixed (and k=1, k=2, Overall-free): P3 minus every other row, P0 minus each synthesis row; problem bootstrap
95 % CI (10,000), W/L problems, sign-test p (picker_report.pair). Dev vs test side by side from scores/canonical/dev.json.

    python -I test_report.py NAME=pick:DIR ... NAME=synth:GEN+GEN ...   -> math/CANONICAL_TEST.md, scores/canonical/test.json
    python -I test_report.py --split dev --out-md X.md --out-json X.json NAME=... (the same code on the dev outputs, to check that it
                                                                                   reproduces CANONICAL_DEV.md; never writes the dev files)

Completeness guards (2026-12-07, user/coordinator: a failure must never silently drop items or count as wrong; the report stops with
an error instead of being written):
  - every picker arm: every problem it holds has all 6 orderings (one row each, finite log-probs for the 3 labels, a reader input),
    and its problems are exactly the eval set minus that item arm's 72k-token guard list;
  - the 72k-token guard list comes from the frozen picker items (picker_v1/build_<arm>_canon_<split>.json, written by picker_build.py
    from the frozen inputs before any scoring): the dropped items must be exactly 6 x the lost problems and every recorded build
    failure must be the guard's "exceeding max_example_tokens" error; eval set minus `common` must equal the union of those lists;
  - every synthesis arm: all eval problems x 5 seeds, and 0 rows with an error / unknown finish or an empty output (length-capped
    rows are counted separately; they are the model's own output at the cap, as on dev);
  - reruns after infrastructure failures (OOM, preemption, node loss) are listed from math_test/reruns.json (arm, items, cause).
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import canon_report as C  # noqa: E402
import final_compare_report as F  # noqa: E402
import picker_report as P  # noqa: E402

M = F.M
T = M.parent / "math_test"
# name -> (Method, what the 9B reads, trained to pick?, reader frozen?, short name, dev run name)
ROWS = {
    "majority": ("Majority vote of the 3 runs", "final answers", "–", "–", "Majority vote", "majority"),
    "random": ("Random pick", "–", "–", "–", "Random pick", "random"),
    "any3": ("Any-of-3 ceiling", "–", "–", "–", "Any-of-3", "any3"),
    "syn_full": ("Synthesis: full runs (K = 5)", "full runs", "no", "yes (untuned)", "Synthesis (full runs)", "syn_full"),
    "syn_res": ("Synthesis: results only (K = 5)", "results only", "no", "yes (untuned)", "Synthesis (results only)", "syn_res"),
    "syn_sumres": ("Synthesis: results + summary (K = 5)", "results + summary", "no", "yes (untuned)", "Synthesis (results + summary)", "syn_sumres"),
    "pk0_full": ("Picker, untuned: full runs", "full runs", "no", "yes (untuned)", "Untuned picker (full runs)", "pk0_full"),
    "pk0_res": ("Picker, untuned: results only", "results only", "no", "yes (untuned)", "Untuned picker (results only)", "pk0_res"),
    "pk0_ac_lc": ("Picker, untuned: compressed (reconstruction encoder, not trained to pick)", "compressed runs",
                  "no (encoder = R_math_lcrec_final, trained only to reconstruct runs)", "yes (untuned)", "Untuned picker (compressed)", "pk0_ac_lc"),
    "p3": ("**Ours (P3): picker, trained: compressed, reading stage (fixed questions) first (encoder only, reader frozen), final**",
           "compressed runs", "yes (encoder only)", "**yes**", "Ours (P3)", "pk_rd_fixed_final"),
    "p0": ("Picker, trained: compressed, no reading stage (P0; encoder only, reader frozen), update 219 of 292", "compressed runs",
           "yes (encoder only)", "yes", "P0 (no reading stage)", "pk_ac_lc_u219"),
    "pk_full": ("Picker, trained: full runs (reader LoRA), final", "full runs", "yes (reader LoRA)", "no", "Trained picker (full runs, reader LoRA)", "pk_full_final"),
    "pk_res": ("Picker, trained: results only (reader LoRA), update 73 of 292", "results only", "yes (reader LoRA)", "no",
               "Trained picker (results only, reader LoRA)", "pk_res_u73"),
}
COLS = ("k=1", "k=2", "Mixed", "Overall", "Plain")
ITEM_ARM = {"pk0_full": "full", "pk_full": "full", "pk0_res": "res", "pk_res": "res", "pk0_ac_lc": "ac", "p3": "ac", "p0": "ac"}
PERMS = {"p012", "p021", "p102", "p120", "p201", "p210"}
GUARD = "exceeding max_example_tokens=72000"


class Incomplete(SystemExit):
    pass


def guard_lists(split: str, meta: dict, arms: set) -> dict:
    """The 72k-token guard's exclusion list per item arm, from the frozen picker items' build report."""
    out = {}
    for arm in sorted(arms):
        b = json.loads((M / f"data/picker_v1/build_{arm}_canon_{split}.json").read_text())["splits"][f"canon_{split}"]
        lost = set(b["problems_lost"])
        bad = [f for f in b["failures"] if GUARD not in f["error"]]
        if b["problems"] != len(meta) or b["items"] != 6 * len(meta) or b["dropped"] != 6 * len(lost) or b["built"] != 6 * (len(meta) - len(lost)) \
                or bad or len(b["failures"]) != min(20, b["dropped"]) or not lost <= set(meta):
            raise Incomplete(f"picker items {arm}/{split}: build report does not show a pure 72k-guard drop "
                             f"(problems {b['problems']}, items {b['items']}, built {b['built']}, dropped {b['dropped']}, lost {len(lost)}, other failures {bad[:2]})")
        out[arm] = lost
    return out


def check_picks(name: str, rows: dict, split: str, meta: dict, lost: set) -> dict:
    """All 6 orderings of every problem the arm should hold, each a complete row; returns the completeness record."""
    by = defaultdict(set)
    bad = []
    for r in rows.values():
        lp = r.get("logp")
        ok = (r.get("eval_split") == f"canon_{split}" and isinstance(lp, list) and len(lp) == 3
              and all(isinstance(x, (int, float)) and x == x and abs(x) != float("inf") for x in lp)
              and (r.get("student_tokens") or 0) > 0 and r.get("perm") in PERMS and len(r.get("solver_right") or []) == 3)
        if not ok:
            bad.append(r.get("item_id"))
        by[r["task_id"]].add(r["perm"])
    want = set(meta) - lost
    short = sorted(t for t in want if by.get(t, set()) != PERMS)
    extra = sorted(set(by) - want)
    rec = {"expected": 6 * len(want), "got": sum(len(v) for t, v in by.items() if t in want), "errors": len(bad), "problems": len(want),
           "problems_short": len(short), "unexpected_problems": len(extra), "guard_excluded": len(lost)}
    if bad or short or extra or len(rows) != rec["expected"]:
        raise Incomplete(f"picker arm {name}: {rec}; first bad rows {bad[:3]}, short problems {short[:3]}, unexpected {extra[:3]}")
    return rec


def check_synth(name: str, paths: list, meta: dict) -> dict:
    """Every eval problem x 5 seeds, no error / empty rows (all rows of the arm's files, not only the common problems)."""
    rows = C.load_synth(paths, set(meta))
    missing = sorted((t, s) for t in meta for s in C.SEEDS if (t, s) not in rows)
    err = [k for k, r in rows.items() if r.get("finish") not in ("stop", "length")]
    empty = [k for k, r in rows.items() if r.get("finish") in ("stop", "length") and (not (r.get("text") or "").strip() or not r.get("generated_tokens"))]
    rec = {"expected": len(meta) * len(C.SEEDS), "got": len(rows), "errors": len(err), "empty": len(empty),
           "length_capped": sum(r.get("finish") == "length" for r in rows.values())}
    if missing or err or empty:
        raise Incomplete(f"synthesis arm {name}: {rec}; missing {missing[:3]}, error rows {err[:3]}, empty rows {empty[:3]}")
    return rec


def main() -> int:
    argv = sys.argv[1:]
    opt = lambda k, d: argv[argv.index(k) + 1] if k in argv else d
    split = opt("--split", "test")
    assert split in ("test", "dev")
    out_md = Path(opt("--out-md", HERE.parent / "CANONICAL_TEST.md"))
    out_json = Path(opt("--out-json", M / "scores/canonical/test.json"))
    if split == "dev":
        assert out_md.name != "CANONICAL_DEV.md" and out_json.name != "dev.json", "the dev check never writes the dev report"
    specs = [x for x in argv if "=" in x and not x.startswith("--")]
    doc = json.loads((M / f"data/canonical_{split}.json").read_text())
    meta = {r["task_id"]: r for r in map(json.loads, open(M / f"data/problems_canon_{split}.jsonl"))}
    assert set(meta) == set(doc["eval"]), f"problems_canon_{split} != the frozen eval list"
    band = {t: r["difficulty"] for t, r in meta.items()}
    picks, synth, pick_cost, complete = {}, {}, {}, {}
    pick_names = [x.split("=", 1)[0] for x in specs if x.split("=", 1)[1].startswith("pick:")]
    lost = guard_lists(split, meta, {ITEM_ARM[n] for n in pick_names})
    for spec in specs:
        name, rest = spec.split("=", 1)
        assert name in ROWS, name
        kind, path = rest.split(":", 1)
        if kind == "pick":
            rows = P.load(Path(path))
            n_lines = sum(1 for x in open(Path(path) / "picks.jsonl") if x.strip())
            if n_lines != len(rows):
                raise Incomplete(f"picker arm {name}: {n_lines} lines but {len(rows)} distinct items (duplicate rows)")
            complete[name] = check_picks(name, rows, split, meta, lost[ITEM_ARM[name]])
            picks[name] = {t: d["acc"] for t, d in P.per_problem(rows, f"canon_{split}").items()}
            done = [json.loads(x) for g in sorted(Path(path).glob("score*.log")) for x in open(g) if x.startswith("{") and '"done": true' in x]
            toks = sorted(r["student_tokens"] for r in rows.values() if r.get("student_tokens") is not None)
            if done and done[-1]["scored_now"]:
                pick_cost[name] = {"s_per_item": done[-1]["wall_seconds"] / done[-1]["scored_now"], "items": done[-1]["scored_now"],
                                   "device": done[-1].get("device"), "reader_zero": done[-1].get("reader_zero"),
                                   "reader_tokens_median": toks[len(toks) // 2] if toks else None, "picks": len(rows)}
        else:
            synth[name] = [Path(p) for p in path.split("+")]
            complete[name] = check_synth(name, synth[name], meta)
    common = sorted(set(meta).intersection(*(set(v) for v in picks.values())) if picks else set(meta))
    guard_all = set().union(*lost.values()) if lost else set()
    if set(meta) - set(common) != guard_all:
        raise Incomplete(f"eval set minus the common problems ({len(set(meta) - set(common))}) != the 72k-guard list ({len(guard_all)}): "
                         f"{sorted((set(meta) - set(common)) ^ guard_all)[:5]}")
    acc, gen_stats, incomplete = {}, {}, {}
    for name, paths in synth.items():
        rows = C.load_synth(paths, set(common))
        assert len(rows) == len(common) * len(C.SEEDS)
        ev = F.evaluate({t: meta[t] for t in common}, rows, C.SEEDS)
        acc[name] = {t: ev["per"][t]["mean"] for t in common}
        secs = sorted(r["seconds"] for r in rows.values() if r.get("seconds") is not None)
        gen_stats[name] = {"gen_tokens_median": ev["gen_median"], "seconds_median": secs[len(secs) // 2] if secs else None,
                           "length_capped": sum(r["finish"] == "length" for r in rows.values()), "generations": len(rows)}
    acc |= {n: {t: v[t] for t in common} for n, v in picks.items()}
    k_of = {t: meta[t]["k"] for t in common}
    acc = {"majority": {t: F.vote(meta[t]["dataset_task"], meta[t]["solver_results"]) for t in common},
           "random": {t: k_of[t] / 3 for t in common}, "any3": {t: float(k_of[t] > 0) for t in common}} | acc
    groups = {"k=1": [t for t in common if k_of[t] == 1], "k=2": [t for t in common if k_of[t] == 2]}
    groups["Mixed"] = groups["k=1"] + groups["k=2"]
    natural = {b: {int(k): n for k, n in v.items()} for b, v in doc["natural_k"].items()}
    total = sum(sum(v.values()) for v in natural.values())

    def overall(vals: dict) -> float:
        cell, pooled = defaultdict(list), defaultdict(list)
        for t in common:
            cell[(band[t], k_of[t])].append(vals[t]); pooled[k_of[t]].append(vals[t])
        return sum(n / total * sum(cell.get((b, k)) or pooled[k]) / len(cell.get((b, k)) or pooled[k]) for b, v in natural.items() for k, n in v.items())

    order = [n for n in ROWS if n in acc]
    res = {n: {g: sum(acc[n][t] for t in ts) / len(ts) for g, ts in groups.items()} | {"Overall": overall(acc[n]), "Plain": sum(acc[n][t] for t in common) / len(common)} for n in order}
    n_by_k = {k: sum(k_of[t] == k for t in common) for k in range(4)}
    leak = json.loads((T / "leakage.json").read_text()) if split == "test" else None
    reruns = json.loads((T / "reruns.json").read_text()) if split == "test" and (T / "reruns.json").exists() else []
    head = "| Method | What the 9B reads | Trained to pick? | Reader frozen? | " + \
        f"Lone right run (k=1, n {len(groups['k=1'])}) | 2 of 3 right (k=2, n {len(groups['k=2'])}) | Mixed (k=1+2, n {len(groups['Mixed'])}) | Overall (n {len(common)}, reweighted) | Overall (n {len(common)}, plain mean) |"
    md = ["# Math canonical test: held-out report (read once)" if split == "test" else "# DEV CHECK of test_report.py (not a report)", "",
          "The held-out canonical test, run once on 2026-12-07 after the user's go-ahead (\"Oh we haven't done the held out test yet Okay you "
          "can do it now and get back to me with the results\"). Nothing was chosen on test: every trained picker is the checkpoint the "
          "canonical dev chose (`CANONICAL_DEV.md`), and every arm uses dev's settings and code path.", "",
          f"Frozen {split} eval set `data/canonical_{split}.json` (assignment sha256 `{doc['assignment_sha256'][:8]}…`; every Mixed problem + "
          f"{doc['k0']} at k = 0 + {doc['k3']} at k = 3). {len(common)} problems in every row (eval set {len(meta)}; {len(meta) - len(common)} "
          f"are out of every picker arm by the 72k-token guard): k = 0 / 1 / 2 / 3 = {n_by_k[0]} / {n_by_k[1]} / {n_by_k[2]} / {n_by_k[3]}.",
          "Accuracy in %. Pickers: greedy pick, averaged over the 6 orderings. Synthesis: mean@5. Overall: reweighted to the natural "
          f"{split} k mix by band, over all {total:,} problems assigned to {split} (k = 0 / 1 / 2 / 3 = "
          + " / ".join(f"{doc['natural_k_all'][str(k)]:,}" for k in range(4)) + "). Plain: the plain mean over the " + f"{len(common):,} evaluated problems (the paper's Overall since 2026-12-08).", "", head, "|---|---|---|---|---|---|---|---|---|"]
    for n in order:
        m, reads, how, frz = ROWS[n][:4]
        md.append(f"| {m} | {reads} | {how} | {frz} | " + " | ".join(f"{100 * res[n][g]:.1f}" for g in COLS) + " |")
    md += ["", "Main row (Ours, P3): reconstruction encoder `R_math_lcrec_final` → reading stage with fixed questions (`M_rd_fixed`, "
           "reader frozen) → picker training on the canonical train split (`M_pk_rd_fixed_canon`, final = dev's choice). P0 is the "
           "earlier main row without the reading stage (`M_pk_ac_lc_canon`, update 219 = dev's choice). The untuned compressed picker is "
           "the reconstruction encoder before any picker training. The reader-LoRA pickers are references, not the bar to beat "
           "(results only at update 73 = dev's choice; full runs final = dev's choice)."]
    # pairs
    pair_list = [("p3", n) for n in order if n != "p3"] + [("p0", s) for s in ("syn_full", "syn_res", "syn_sumres") if s in acc]
    rep = {"split": split, "completeness": complete, "guard_excluded": sorted(guard_all), "reruns": reruns, "problems": len(common), "n": {g: len(v) for g, v in groups.items()}, "rows": res, "pairs": {},
           "pick_cost": pick_cost, "gen_stats": gen_stats, "incomplete": incomplete, "leakage": leak}
    if "p3" in acc or "p0" in acc:
        md += ["", "**Paired differences** (row A minus row B, points; per-problem difference; problem bootstrap 95 % CI; W/L = problems "
               "where A is better / worse; sign-test p):", "", "| A − B | Mixed | k=1 | k=2 |", "|---|---|---|---|"]
        for a, b in pair_list:
            if a in acc and b in acc:
                x = {g: P.pair(acc[a], acc[b], groups[g]) for g in ("Mixed", "k=1", "k=2")}
                rep["pairs"][f"{a}:{b}"] = x
                md.append(f"| {ROWS[a][4]} − {ROWS[b][4]} | " + " | ".join(P.fmt(x[g]) for g in ("Mixed", "k=1", "k=2")) + " |")
    # completeness (every row's expected vs got; the report is not written unless all are complete)
    md += ["", f"**Completeness** (checked before anything is written; any gap or failed row stops the report): picker arms hold all 6 "
           f"orderings of every eval problem except the 72k-token guard's {len(guard_all)} (listed in the frozen picker items' build "
           "report), synthesis arms all eval problems × 5 seeds; 0 failed / empty rows everywhere.", "",
           "| Method | Unit | Expected | Got | Errors / empty | Length-capped | Guard-excluded problems |", "|---|---|---|---|---|---|---|"]
    for n in order:
        c = complete.get(n)
        if c is None:
            continue
        if "problems_short" in c:
            md.append(f"| {ROWS[n][4]} | picks (problem × ordering) | {c['expected']:,} | {c['got']:,} | {c['errors']} | – | {c['guard_excluded']} |")
        else:
            md.append(f"| {ROWS[n][4]} | generations (problem × seed) | {c['expected']:,} | {c['got']:,} | {c['errors']} / {c['empty']} | {c['length_capped']} | 0 |")
    notes = json.loads((T / "report_notes.json").read_text()) if split == "test" and (T / "report_notes.json").exists() else []
    rep["notes"] = notes
    if notes:
        md += ["", "How rows were run (deviations from a single uninterrupted job per row):", ""] + [f"- {x}" for x in notes]
    md += ["", "Reruns after infrastructure failures (every failed item of the arm rerun with the same settings; a resumed job keeps the "
           "rows already written and reruns the rest): " + ("; ".join(f"{x['arm']}: {x['items']} {x['unit']} ({x['cause']})" for x in reruns) or "none") + "."]
    # dev vs test
    dev = json.loads((M / "scores/canonical/dev.json").read_text())["rows"]
    if split == "dev":
        dev = {}
    md += [] if split == "dev" else ["", "**Dev vs test** (dev = `CANONICAL_DEV.md`, 567 common dev problems; the checkpoints were chosen on dev, so dev is "
           "slightly optimistic for the trained rows):", "",
           "| Method | Reader frozen? | Mixed, dev | Mixed, test | k=1, dev | k=1, test | k=2, dev | k=2, test | Overall, dev | Overall, test |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for n in (order if split == "test" else []):
        d = dev.get(ROWS[n][5])
        if d:
            md.append(f"| {ROWS[n][4]} | {ROWS[n][3]} | " + " | ".join(f"{100 * d[g]:.1f} | {100 * res[n][g]:.1f}" for g in ("Mixed", "k=1", "k=2", "Overall")) + " |")
    # by band
    md += ["", "Mixed by band (k=1+2):", "", "| Method | " + " | ".join(f"{g} (n {sum(band[t] in bs for t in groups['Mixed'])})" for g, bs in C.GROUPS.items()) + " |",
           "|---|" + "---|" * len(C.GROUPS)]
    rep["by_band"] = {}
    for n in order:
        cells = []
        for g, bs in C.GROUPS.items():
            ts = [t for t in groups["Mixed"] if band[t] in bs]
            v = sum(acc[n][t] for t in ts) / len(ts) if ts else None
            rep["by_band"].setdefault(n, {})[g] = v
            cells.append(f"{100 * v:.1f}" if v is not None else "–")
        md.append(f"| {ROWS[n][4]} | " + " | ".join(cells) + " |")
    maj1 = defaultdict(int)
    for t in groups["k=1"]:
        maj1[round(acc["majority"][t], 3)] += 1
    md += ["", "Majority vote on k=1 gets credit only from ties, split evenly (3 distinct answers → 1/3; an unanswered run plus a "
           "disagreement → 1/2), or when math_equal merges a wrong answer with the right one: k=1 credit "
           + "; ".join(f"{c:g}: {n}" for c, n in sorted(maj1.items())) + f" (of {len(groups['k=1'])})."]
    # leakage
    pk = leak["packets"] if leak else {}
    md += [] if not leak else ["", f"**Leakage asserts** (`recipe/test_leakage.py`, before any test eval; `math_test/leakage.json`): all {leak['test_assigned']:,} "
           f"problems assigned to test ({leak['test_eval_set']:,} in the eval set, {leak['eval_set_outside_test_assignment']} outside the "
           "assignment) vs the problems behind each training packet, by task id / normalised question text: "
           + "; ".join(f"{k} ({v['problems']:,} problems, {v['items']:,} items): {v['id_overlap']} / {v['text_overlap']}" for k, v in pk.items())
           + f"; the canonical train split ({leak['canonical_train_problems']['problems']:,} problems): "
           f"{leak['canonical_train_problems']['id_overlap']} / {leak['canonical_train_problems']['text_overlap']}. All zero: "
           f"{'yes' if leak['all_zero'] else 'NO'}."]
    if gen_stats:
        md += ["", "Synthesis generation, as run (batched vLLM on EC2 RTX PRO 6000 spot nodes; counted over the common problems × 5 seeds, so the "
               "length-capped counts here are a subset of the completeness table's, which covers every eval problem): "
               + "; ".join(f"{ROWS[n][4]}: median {e['gen_tokens_median']} generated tokens, {e['length_capped']} of {e['generations']} "
                           "length-capped" for n, e in gen_stats.items()) + "."]
    if pick_cost:
        md += ["", "Picker scoring runs (HF forward, one item = one ordering = one pick; wall seconds over the items scored in the last "
               "job; the device differs between rows, so these are not a speed comparison; dev's speed pass stands): "
               + "; ".join(f"{ROWS[n][4]}: {v['s_per_item']:.2f} s per pick on {v['device']}, {v['picks']:,} picks, median "
                           f"{v['reader_tokens_median']:,} reader input tokens, reader zero {v['reader_zero']}" for n, v in pick_cost.items()) + "."]
    if incomplete:
        md += ["", "Still running (not shown): " + "; ".join(f"{ROWS[n][0]} ({v})" for n, v in incomplete.items()) + "."]
    maj = ART_MAJ.read_text() if split == "test" and (ART_MAJ := HERE.parent / "CANONICAL_TEST_MAJORITY.md").exists() else None
    if maj:
        md += ["", "**Lone right run vs a wrong majority** (`recipe/canon_majority.py --split test`; full output "
               "`CANONICAL_TEST_MAJORITY.md`):", ""] + [ln for ln in maj.splitlines()[2:] if ln.strip() or True]
    md += ["", "Run IDs: " + "; ".join(f"{ROWS[n][4]} = `{n}` ({spec.split('=', 1)[1].split(':', 1)[0]})" for spec in specs for n in [spec.split('=', 1)[0]]) + "."]
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(rep, indent=1))
    out_md.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
