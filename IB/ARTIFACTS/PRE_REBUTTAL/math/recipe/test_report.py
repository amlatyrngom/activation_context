"""
Math canonical TEST report (2026-12-07; the held-out test the user authorized, read once). Same scoring as canon_report.py (it is
imported: synthesis mean@5 with final_compare_report's scorer, pickers greedy over the 6 orderings, majority vote with math_equal,
Overall reweighted to the split's natural k mix by band), on the frozen data/canonical_test.json. Every trained picker is the
checkpoint dev chose (CANONICAL_DEV.md); nothing is selected here. Run with python -I (it reads downloaded picks / generations).

Rows (run names): majority, random, any3, syn_full, syn_res, syn_sumres (K = 5), pk0_full, pk0_res, pk0_ac_lc (untuned pickers),
p3 (main: reconstruction -> reading stage with fixed questions -> picker, reader frozen; M_pk_rd_fixed_canon final), p0
(M_pk_ac_lc_canon update 219, no reading stage), pk_full (M_pk_full_canon final, reader LoRA), pk_res (M_pk_res_canon update 73,
reader LoRA). Pairs on Mixed (and k=1, k=2, Overall-free): P3 minus every other row, P0 minus each synthesis row; problem bootstrap
95 % CI (10,000), W/L problems, sign-test p (picker_report.pair). Dev vs test side by side from scores/canonical/dev.json.

    python -I test_report.py NAME=pick:DIR ... NAME=synth:GEN+GEN ...   -> math/CANONICAL_TEST.md, scores/canonical/test.json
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
COLS = ("k=1", "k=2", "Mixed", "Overall")


def main() -> int:
    specs = [x for x in sys.argv[1:] if "=" in x and not x.startswith("--")]
    doc = json.loads((M / "data/canonical_test.json").read_text())
    meta = {r["task_id"]: r for r in map(json.loads, open(M / "data/problems_canon_test.jsonl"))}
    assert set(meta) == set(doc["eval"]), "problems_canon_test != the frozen eval list"
    band = {t: r["difficulty"] for t, r in meta.items()}
    picks, synth, pick_cost = {}, {}, {}
    for spec in specs:
        name, rest = spec.split("=", 1)
        assert name in ROWS, name
        kind, path = rest.split(":", 1)
        if kind == "pick":
            rows = P.load(Path(path))
            assert all(r["eval_split"] == "canon_test" for r in rows.values())
            picks[name] = {t: d["acc"] for t, d in P.per_problem(rows, "canon_test").items()}
            done = [json.loads(x) for g in sorted(Path(path).glob("score*.log")) for x in open(g) if x.startswith("{") and '"done": true' in x]
            toks = sorted(r["student_tokens"] for r in rows.values() if r.get("student_tokens") is not None)
            if done and done[-1]["scored_now"]:
                pick_cost[name] = {"s_per_item": done[-1]["wall_seconds"] / done[-1]["scored_now"], "items": done[-1]["scored_now"],
                                   "device": done[-1].get("device"), "reader_zero": done[-1].get("reader_zero"),
                                   "reader_tokens_median": toks[len(toks) // 2] if toks else None, "picks": len(rows)}
        else:
            synth[name] = [Path(p) for p in path.split("+")]
    common = sorted(set(meta).intersection(*(set(v) for v in picks.values())) if picks else set(meta))
    acc, gen_stats, incomplete = {}, {}, {}
    for name, paths in synth.items():
        rows = C.load_synth(paths, set(common))
        if len(rows) < len(common) * len(C.SEEDS):
            incomplete[name] = f"{len(rows)} of {len(common) * len(C.SEEDS)} generations"
            continue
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
    res = {n: {g: sum(acc[n][t] for t in ts) / len(ts) for g, ts in groups.items()} | {"Overall": overall(acc[n])} for n in order}
    n_by_k = {k: sum(k_of[t] == k for t in common) for k in range(4)}
    leak = json.loads((T / "leakage.json").read_text())
    head = "| Method | What the 9B reads | Trained to pick? | Reader frozen? | " + \
        f"Lone right run (k=1, n {len(groups['k=1'])}) | 2 of 3 right (k=2, n {len(groups['k=2'])}) | Mixed (k=1+2, n {len(groups['Mixed'])}) | Overall (n {len(common)}, reweighted) |"
    md = ["# Math canonical test: held-out report (read once)", "",
          "The held-out canonical test, run once on 2026-12-07 after the user's go-ahead (\"Oh we haven't done the held out test yet Okay you "
          "can do it now and get back to me with the results\"). Nothing was chosen on test: every trained picker is the checkpoint the "
          "canonical dev chose (`CANONICAL_DEV.md`), and every arm uses dev's settings and code path.", "",
          f"Frozen test eval set `data/canonical_test.json` (assignment sha256 `{doc['assignment_sha256'][:8]}…`; every Mixed problem + "
          f"{doc['k0']} at k = 0 + {doc['k3']} at k = 3). {len(common)} problems in every row (eval set {len(meta)}; {len(meta) - len(common)} "
          f"are out of every picker arm by the 72k-token guard): k = 0 / 1 / 2 / 3 = {n_by_k[0]} / {n_by_k[1]} / {n_by_k[2]} / {n_by_k[3]}.",
          "Accuracy in %. Pickers: greedy pick, averaged over the 6 orderings. Synthesis: mean@5. Overall: reweighted to the natural test "
          f"k mix by band, over all {total:,} problems assigned to test (k = 0 / 1 / 2 / 3 = "
          + " / ".join(f"{doc['natural_k_all'][str(k)]:,}" for k in range(4)) + ").", "", head, "|---|---|---|---|---|---|---|---|"]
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
    rep = {"split": "test", "problems": len(common), "n": {g: len(v) for g, v in groups.items()}, "rows": res, "pairs": {},
           "pick_cost": pick_cost, "gen_stats": gen_stats, "incomplete": incomplete, "leakage": leak}
    if "p3" in acc or "p0" in acc:
        md += ["", "**Paired differences** (row A minus row B, points; per-problem difference; problem bootstrap 95 % CI; W/L = problems "
               "where A is better / worse; sign-test p):", "", "| A − B | Mixed | k=1 | k=2 |", "|---|---|---|---|"]
        for a, b in pair_list:
            if a in acc and b in acc:
                x = {g: P.pair(acc[a], acc[b], groups[g]) for g in ("Mixed", "k=1", "k=2")}
                rep["pairs"][f"{a}:{b}"] = x
                md.append(f"| {ROWS[a][4]} − {ROWS[b][4]} | " + " | ".join(P.fmt(x[g]) for g in ("Mixed", "k=1", "k=2")) + " |")
    # dev vs test
    dev = json.loads((M / "scores/canonical/dev.json").read_text())["rows"]
    md += ["", "**Dev vs test** (dev = `CANONICAL_DEV.md`, 567 common dev problems; the checkpoints were chosen on dev, so dev is "
           "slightly optimistic for the trained rows):", "",
           "| Method | Reader frozen? | Mixed, dev | Mixed, test | k=1, dev | k=1, test | k=2, dev | k=2, test | Overall, dev | Overall, test |",
           "|---|---|---|---|---|---|---|---|---|---|"]
    for n in order:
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
    pk = leak["packets"]
    md += ["", f"**Leakage asserts** (`recipe/test_leakage.py`, before any test eval; `math_test/leakage.json`): all {leak['test_assigned']:,} "
           f"problems assigned to test ({leak['test_eval_set']:,} in the eval set, {leak['eval_set_outside_test_assignment']} outside the "
           "assignment) vs the problems behind each training packet, by task id / normalised question text: "
           + "; ".join(f"{k} ({v['problems']:,} problems, {v['items']:,} items): {v['id_overlap']} / {v['text_overlap']}" for k, v in pk.items())
           + f"; the canonical train split ({leak['canonical_train_problems']['problems']:,} problems): "
           f"{leak['canonical_train_problems']['id_overlap']} / {leak['canonical_train_problems']['text_overlap']}. All zero: "
           f"{'yes' if leak['all_zero'] else 'NO'}."]
    if gen_stats:
        md += ["", "Synthesis generation, as run (batched vLLM; RTX PRO 6000 on EC2 or H200 on CSAIL, see the run list): "
               + "; ".join(f"{ROWS[n][4]}: median {e['gen_tokens_median']} generated tokens, {e['length_capped']} of {e['generations']} "
                           "length-capped" for n, e in gen_stats.items()) + "."]
    if pick_cost:
        md += ["", "Picker scoring runs (HF forward, one item = one ordering = one pick; wall seconds over the items scored in the last "
               "job; the device differs between rows, so these are not a speed comparison; dev's speed pass stands): "
               + "; ".join(f"{ROWS[n][4]}: {v['s_per_item']:.2f} s per pick on {v['device']}, {v['picks']:,} picks, median "
                           f"{v['reader_tokens_median']:,} reader input tokens, reader zero {v['reader_zero']}" for n, v in pick_cost.items()) + "."]
    if incomplete:
        md += ["", "Still running (not shown): " + "; ".join(f"{ROWS[n][0]} ({v})" for n, v in incomplete.items()) + "."]
    maj = ART_MAJ.read_text() if (ART_MAJ := HERE.parent / "CANONICAL_TEST_MAJORITY.md").exists() else None
    if maj:
        md += ["", "**Lone right run vs a wrong majority** (`recipe/canon_majority.py --split test`; full output "
               "`CANONICAL_TEST_MAJORITY.md`):", ""] + [ln for ln in maj.splitlines()[2:] if ln.strip() or True]
    md += ["", "Run IDs: " + "; ".join(f"{ROWS[n][4]} = `{n}` ({spec.split('=', 1)[1].split(':', 1)[0]})" for spec in specs for n in [spec.split('=', 1)[0]]) + "."]
    out = M / "scores/canonical"
    out.mkdir(parents=True, exist_ok=True)
    (out / "test.json").write_text(json.dumps(rep, indent=1))
    (HERE.parent / "CANONICAL_TEST.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
