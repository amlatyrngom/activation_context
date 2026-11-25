"""
Math canonical split (2026-11-24, CANONICAL_SPLIT.md): the canonical dev (or, after the user's review, test) report over whatever rows
exist so far: interim tables are posted as rows complete. Run with python -I (it reads downloaded picks / generations).

Rows:
  * free references, from the frozen solver triples: majority vote of the 3 runs' final answers (ties split evenly, as
    final_compare_report.vote), random pick (k / 3), any-of-3 ceiling (k > 0);
  * synthesis arms (gen_<arm>.jsonl, K = 5 seeds 0..4; mean@5 per problem; a length-capped generation counts wrong), scored with
    final_compare_report's scorer; an arm is shown only when every common problem has all 5 seeds (else it is listed as incomplete);
  * pickers (picker_score.py picks.jsonl): per problem, greedy accuracy averaged over its 6 orderings.
Columns: Lone right run (k=1), 2 of 3 right (k=2), Mixed (k=1+2; every Mixed problem of the split is in the eval set, so this is the
natural 1 : 2 ratio), Overall = the split's natural k mix by band: sum over (band, k) of N_bk / N x mean accuracy of the eval problems
in that cell (N from canonical_<split>.json natural_k over every problem assigned to the split; a cell without eval problems takes
the k's pooled mean). All rows use the same common problems (eval list minus problems absent from any picker arm: the 72k guard).
Pairs (--pairs A:B,...) on Mixed: per-problem difference, problem bootstrap 95 % CI (10,000), W/L problems, sign-test p.

    python -I canon_report.py --split dev [--interim] [--pairs A:B,...] NAME=KIND:PATH ...
      KIND = pick (folder with picks.jsonl) | synth (one or more gen_*.jsonl, '+'-joined)
      -> math/CANONICAL_<SPLIT>.md, scores/canonical/<split>.json
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import final_compare_report as F  # noqa: E402
import picker_report as P  # noqa: E402

M = F.M
SEEDS = [0, 1, 2, 3, 4]
GROUPS = {"7–8": ("7", "7.5", "8"), "8.5": ("8.5",), "≥ 9": ("9", "9.5", "10")}
# run name -> (Method, what the 9B reads, trained to pick?, reader frozen?, short name for pair lines)
NAMES = {
    "majority": ("Majority vote of the 3 runs", "final answers", "–", "–", "Majority vote"),
    "random": ("Random pick", "–", "–", "–", "Random pick"),
    "any3": ("Any-of-3 ceiling", "–", "–", "–", "Any-of-3"),
    "syn_full": ("Synthesis: full runs (K = 5)", "full runs", "no", "yes (untuned)", "Synthesis (full runs)"),
    "syn_res": ("Synthesis: results only (K = 5)", "results only", "no", "yes (untuned)", "Synthesis (results only)"),
    "syn_sumres": ("Synthesis: results + summary (K = 5)", "results + summary", "no", "yes (untuned)", "Synthesis (results + summary)"),
    "pk0_full": ("Picker, untuned: full runs", "full runs", "no", "yes (untuned)", "Untuned picker (full runs)"),
    "pk0_res": ("Picker, untuned: results only", "results only", "no", "yes (untuned)", "Untuned picker (results only)"),
    "pk0_ac_lc": ("Picker, untuned: compressed (reconstruction encoder, not trained to pick)", "compressed runs",
                  "no (encoder = R_math_lcrec_final, trained only to reconstruct runs)", "yes (untuned)", "Untuned picker (compressed)"),
}
# main pipeline (user, 2026-11-24): reconstruction encoder R_math_lcrec_final -> picker training; the stage-1-init arm is an appendix ablation
TAGS = (("u73", "update 73 of 292"), ("u146", "update 146 of 292"), ("u219", "update 219 of 292"), ("final", "final, update 292"))
for key, reads, how, frz, short in (("ac_lc", "compressed runs", "yes (encoder only)", "**yes**", "Trained picker (compressed)"),
                                    ("full", "full runs", "yes (reader LoRA)", "no", "Trained picker (full runs)"),
                                    ("res", "results only", "yes (reader LoRA)", "no", "Trained picker (results only)")):
    label = {"ac_lc": "compressed (encoder only, reader frozen)", "full": "full runs (reader LoRA)", "res": "results only (reader LoRA)"}[key]
    for tag, when in TAGS:
        NAMES[f"pk_{key}_{tag}"] = (f"Picker, trained: {label}, {when}", reads, how, frz, f"{short}, {when}")
# appendix ablation (extra stage-1 step): the same, started from the stage-1 encoder M_s1_r10_final
NAMES["pk0_ac"] = ("Picker, untuned: compressed (stage-1 encoder, not trained to pick) (extra stage-1 step)", "compressed runs",
                   "no (encoder = M_s1_r10_final, trained only to mimic full runs)", "yes (untuned)", "Untuned picker (compressed, stage-1)")
for tag, when in TAGS:
    NAMES[f"pk_ac_{tag}"] = (f"Picker, trained: compressed (encoder only, reader frozen) (extra stage-1 step), {when}", "compressed runs",
                             "yes (encoder only)", "yes", f"Trained picker (compressed, stage-1), {when}")
# reading-stage lineage arms (2026-11-25, READING_STAGE.md): each differs from the main compressed picker (P0) by one named change
LINEAGE = (("ac5_lc", "P2: compression 1/5", "compressed runs (1/5)", "compressed, P2 (r 1/5)"),
           ("ac_mix8", "P5: + 8 reading examples per update", "compressed runs", "compressed, P5 (reading mix)"),
           ("rd_fixed", "P3: reading stage (fixed questions) first", "compressed runs", "compressed, P3 (reading, fixed)"),
           ("rd_gen", "P4: reading stage (generated questions) first", "compressed runs", "compressed, P4 (reading, generated)"))
for key, change, reads, short in LINEAGE:
    for tag, when in TAGS:
        NAMES[f"pk_{key}_{tag}"] = (f"Picker, trained: compressed (encoder only, reader frozen) ({change}), {when}", reads,
                                    "yes (encoder only)", "yes", f"Trained picker ({short}), {when}")


def load_synth(paths: list, tasks: set) -> dict:
    rows = {}
    for path in paths:
        for line in open(path):
            if line.strip():
                r = json.loads(line)
                if r["task_id"] in tasks and r["seed"] in SEEDS:
                    rows[(r["task_id"], r["seed"])] = r          # a later row of a (task, seed) wins, as every loader reads them
    return rows


def main() -> int:
    argv = sys.argv[1:]
    split = argv[argv.index("--split") + 1]
    pairs = list(dict.fromkeys(argv[argv.index("--pairs") + 1].split(","))) if "--pairs" in argv else []   # a pair named twice is shown once
    interim = "--interim" in argv
    specs = [x for x in argv if "=" in x and not x.startswith("--")]
    doc = json.loads((M / f"data/canonical_{split}.json").read_text())
    meta = {r["task_id"]: r for r in map(json.loads, open(M / f"data/problems_canon_{split}.jsonl"))}
    assert set(meta) == set(doc["eval"]), "problems_canon file != the frozen eval list"
    band = {t: r["difficulty"] for t, r in meta.items()}
    picks, synth, incomplete, pick_speed = {}, {}, {}, {}
    for spec in specs:
        name, rest = spec.split("=", 1)
        kind, path = rest.split(":", 1)
        if kind == "pick":
            rows = P.load(Path(path))
            per = P.per_problem(rows, f"canon_{split}")
            picks[name] = {t: d["acc"] for t, d in per.items()}
            done = []                                       # picker_score.py's closing line: wall seconds over the items it scored
            for log in sorted(Path(path).glob("score*.log")):
                for line in open(log):
                    if line.startswith("{") and '"done": true' in line:
                        done.append(json.loads(line))
            toks = sorted(r["student_tokens"] for r in rows.values() if r.get("student_tokens") is not None)
            if done and done[-1]["scored_now"]:
                pick_speed[name] = {"s_per_item": done[-1]["wall_seconds"] / done[-1]["scored_now"], "items": done[-1]["scored_now"],
                                    "device": done[-1].get("device"), "reader_tokens_median": toks[len(toks) // 2] if toks else None}
        else:
            synth[name] = [Path(p) for p in path.split("+")]
    common = sorted(set(meta).intersection(*(set(v) for v in picks.values())) if picks else set(meta))
    acc, extra = {}, {}
    for name, paths in synth.items():
        sub = {t: meta[t] for t in common}
        rows = load_synth(paths, set(common))
        if len(rows) < len(common) * len(SEEDS):
            incomplete[name] = f"{len(rows)} of {len(common) * len(SEEDS)} generations"
            continue
        ev = F.evaluate(sub, rows, SEEDS)
        acc[name] = {t: ev["per"][t]["mean"] for t in common}
        secs = sorted(r["seconds"] for r in rows.values() if r.get("seconds") is not None)
        extra[name] = {"gen_tokens_median": ev["gen_median"], "seconds_median": secs[len(secs) // 2] if secs else None,
                       "length_capped": sum(r["finish"] == "length" for r in rows.values())}
    acc |= {n: {t: v[t] for t in common} for n, v in picks.items()}
    k_of = {t: meta[t]["k"] for t in common}
    free = {"majority": {t: F.vote(meta[t]["dataset_task"], meta[t]["solver_results"]) for t in common},
            "random": {t: k_of[t] / 3 for t in common}, "any3": {t: float(k_of[t] > 0) for t in common}}
    acc = free | acc
    groups = {"k=1": [t for t in common if k_of[t] == 1], "k=2": [t for t in common if k_of[t] == 2]}
    groups["Mixed"] = groups["k=1"] + groups["k=2"]
    natural = {b: {int(k): n for k, n in v.items()} for b, v in doc["natural_k"].items()}
    total = sum(sum(v.values()) for v in natural.values())

    def overall(vals: dict) -> float:
        cell, pooled = defaultdict(list), defaultdict(list)
        for t in common:
            cell[(band[t], k_of[t])].append(vals[t]); pooled[k_of[t]].append(vals[t])
        out = 0.0
        for b, v in natural.items():
            for k, n in v.items():
                xs = cell.get((b, k)) or pooled[k]
                out += n / total * sum(xs) / len(xs)
        return out

    n_by_k = {k: sum(k_of[t] == k for t in common) for k in range(4)}
    head = "Interim" if interim else "Final"
    md = [f"# Math canonical {split}: {head.lower()} report", "",
          f"{head} rows on the frozen canonical {split} (`data/canonical_{split}.json`, assignment sha256 "
          f"`{doc['assignment_sha256'][:8]}…`). {len(common)} problems in every row (eval set {len(meta)}; "
          f"{len(meta) - len(common)} are out of every picker arm by the 72k-token guard): k = 0 / 1 / 2 / 3 = "
          f"{n_by_k[0]} / {n_by_k[1]} / {n_by_k[2]} / {n_by_k[3]}.",
          "Accuracy in %. Pickers: greedy pick, averaged over the 6 orderings. Synthesis: mean@5. "
          f"Overall: reweighted to the natural {split} k mix by band, over all {total:,} problems assigned to {split} "
          f"(k = 0 / 1 / 2 / 3 = " + " / ".join(f"{doc['natural_k_all'][str(k)]:,}" for k in range(4)) + ").", ""]
    if interim:
        md += ["**Interim:** rows are added as they complete. No checkpoint is selected for any trained arm until all of its slots "
               "are scored; selection will use dev Mixed only, by the same rule for every arm.", ""]
    md += [f"| Method | What the 9B reads | Trained to pick? | Reader frozen? | Lone right run (k=1, n {len(groups['k=1'])}) | "
           f"2 of 3 right (k=2, n {len(groups['k=2'])}) | Mixed (k=1+2, n {len(groups['Mixed'])}) | Overall (n {len(common)}, reweighted) |",
           "|---|---|---|---|---|---|---|---|"]
    rep = {"split": split, "interim": interim, "problems": len(common), "rows": {}, "incomplete": incomplete, "speed": extra}
    for name in [x for x in NAMES if x in acc] + [x for x in acc if x not in NAMES]:
        v = acc[name]
        cols = {g: sum(v[t] for t in ts) / len(ts) for g, ts in groups.items()} | {"Overall": overall(v)}
        rep["rows"][name] = cols
        m, reads, how, frz, _ = NAMES.get(name, (name, "?", "?", "?", name))
        md.append(f"| {m} | {reads} | {how} | {frz} | " + " | ".join(f"{100 * cols[g]:.1f}" for g in ("k=1", "k=2", "Mixed", "Overall")) + " |")
    sel = {}                                                # slot selection: highest dev Mixed, the same rule for every trained arm
    for key, label in ((("ac_lc", "compressed (main)"), ("full", "full runs"), ("res", "results only"), ("ac", "compressed, extra stage-1 step"))
                       + tuple((k, s) for k, _, _, s in LINEAGE)):
        names = [f"pk_{key}_{tag}" for tag, _ in TAGS]
        if all(n in rep["rows"] for n in names):
            ms = {n: rep["rows"][n]["Mixed"] for n in names}
            best = max(ms.values())
            tied = [n for n in names if ms[n] == best]
            sel[key] = {"label": label, "chosen": tied[0], "tied": tied, "mixed": ms}
    rep["selection"] = sel
    if sel:
        md += ["", "**Slot selection** (highest canonical-dev Mixed, unrounded; the same rule for every trained arm; Mixed of updates 73 / "
               "146 / 219 / 292): " + "; ".join(
                   f"{v['label']}: " + " / ".join(f"{100 * v['mixed'][n]:.2f}" for n in v["mixed"]) + f" → {NAMES[v['chosen']][0].split(', ')[-1]}"
                   + (f" (exact tie with {', '.join(t for t in v['tied'][1:])}; the earliest update is taken)" if len(v["tied"]) > 1 else "")
                   for v in sel.values()) + "."]
    if sel and not interim:
        order = ["majority", "random", "any3", "syn_full", "syn_res", "syn_sumres", "pk0_full", "pk0_res", "pk0_ac_lc"]
        order += [sel[k]["chosen"] for k in ("ac_lc", "full", "res") if k in sel] + ["pk0_ac"] + ([sel["ac"]["chosen"]] if "ac" in sel else [])
        md += ["", "**Paper rows** (each trained arm at its selected slot; the full table above has every slot):", "",
               md[md.index("|---|---|---|---|---|---|---|---|") - 1], "|---|---|---|---|---|---|---|---|"]
        for name in [n for n in order if n in rep["rows"]]:
            cols = rep["rows"][name]; m, reads, how, frz, _ = NAMES[name]
            md.append(f"| {m} | {reads} | {how} | {frz} | " + " | ".join(f"{100 * cols[g]:.1f}" for g in ("k=1", "k=2", "Mixed", "Overall")) + " |")
    if "majority" in acc:
        maj1 = defaultdict(int)
        for t in groups["k=1"]:
            maj1[round(acc["majority"][t], 3)] += 1
        md += ["", "Majority vote: on k=1 the lone right answer never has a majority, so its credit comes only from ties, which are split "
               "evenly (3 distinct answers → 1/3; one unanswered run plus a disagreement → 1/2). k=1 problems here: "
               + "; ".join(f"credit {c:g}: {n}" for c, n in sorted(maj1.items())) + f" (of {len(groups['k=1'])}). "
               f"{maj1.get(0.333, 0)} k=1 problems have 3 distinct answers."
               + (f" Credit 1 on k=1 ({maj1[1.0]}) happens when the answer-equivalence check (math_equal, as in every majority row of "
                  "the recipe) merges a wrong answer with the right one, so the right answer's group has 2 votes." if maj1.get(1.0) else "")]
    md += ["", "Main pipeline: reconstruction encoder `R_math_lcrec_final` (FineWeb, then one pass on the 1,500 train problems' runs) "
           "→ picker training on the canonical train split. Picker, untuned: compressed is the same init as Picker, trained: compressed "
           "(encoder R_math_lcrec_final, reader frozen), i.e. our method before picker training."]
    if "pk0_ac" in acc or any(n.startswith("pk_ac_u") or n == "pk_ac_final" for n in acc):
        md += ["", "Rows marked (extra stage-1 step) are an appendix ablation: the same recipe started from the stage-1 encoder "
               "M_s1_r10_final (trained to mimic full runs), not the main row."]
    md += ["", "Run IDs: " + "; ".join(f"{NAMES.get(n, (n,))[0]} = `{n}`" for n in acc if n not in free) + "."]
    if incomplete:
        md += ["", "Still running (not shown): " + "; ".join(f"{NAMES.get(n, (n,))[0]} ({v})" for n, v in incomplete.items()) + "."]
    if extra:
        md += ["", "Synthesis generation, as run (batched vLLM on one RTX PRO 6000; not the speed pass): "
               + "; ".join(f"{NAMES[n][4]}: median {e['gen_tokens_median']} generated tokens, median {e['seconds_median']:.0f} s per "
                           f"generation, {e['length_capped']} length-capped" for n, e in extra.items()) + ". Speed per problem on a fixed "
               "sample (wall-clock, input and generated tokens, encoder and summary included) is the speed pass" + (" below." if "--speed" in argv else ", not yet run.")]
    if pick_speed:
        md += ["", "Picker cost, from each scoring run (HF forward on one RTX PRO 6000; wall seconds over the items scored, one item = one "
               "ordering of one problem, so one pick; includes the encoder pass for the compressed view): "
               + "; ".join(f"{NAMES.get(n, (n,) * 5)[4]}: {v['s_per_item']:.2f} s per pick, median {v['reader_tokens_median']:,} reader input "
                           f"tokens, 1 label token" for n, v in pick_speed.items()) + "."]
        build = M / f"data/picker_v1/build_ac_canon_{split}.json"
        if any("compressed" in NAMES.get(n, ("",))[0] for n in pick_speed) and build.exists():
            enc = json.loads(build.read_text())["splits"][f"canon_{split}"]["encoder_tokens_per_item"]
            md[-1] = md[-1][:-1] + f". The compressed view's encoder reads a median {enc['median']:,.0f} tokens per pick (p90 {enc['p90']:,})."
        rep["pick_speed"] = pick_speed
    if "--speed" in argv:                                   # the speed pass: fixed seeded sample (data/speed_<split>.json), one request at a time
        sdoc = json.loads((M / f"data/speed_{split}.json").read_text())
        summ = argv[argv.index("--summ") + 1].split(":") if "--summ" in argv else None     # "SECONDS:PROBLEMS" of the summaries job
        md += ["", f"**Speed pass** (synthesis, seed 0, on a seeded sample of {sdoc['n']} of the {sdoc['common']} common {split} problems, "
               "one request at a time, vLLM on one RTX PRO 6000; one generation per problem, so a K = 5 row costs 5 of these):", "",
               "| Method | n | Wall s per generation, median (mean) | Input tokens, median | Generated tokens, median | Segment s / requests |",
               "|---|---|---|---|---|---|"]
        rep["speed_pass"] = {}
        syn_sec = {}
        for spec in argv[argv.index("--speed") + 1].split(","):
            arm, folder = spec.split(":", 1)
            rows = [json.loads(x) for g in sorted(Path(folder).glob("gen_*.jsonl")) for x in open(g) if x.strip()]
            rows = [r for r in rows if r["task_id"] in set(sdoc["tasks"]) and r["seed"] == 0]
            tim = [json.loads(x) for x in open(Path(folder) / "timing.jsonl") if x.strip()]
            med = lambda xs: sorted(xs)[len(xs) // 2]
            sec = [r["seconds"] for r in rows]
            v = {"n": len(rows), "s_median": med(sec), "s_mean": sum(sec) / len(sec), "in_median": med([r["prompt_tokens"] for r in rows]),
                 "gen_median": med([r["generated_tokens"] for r in rows]), "segment_per_request": sum(t["segment_seconds"] for t in tim) / sum(t["requests"] for t in tim)}
            name = {"full": "syn_full", "results": "syn_res", "sumres": "syn_sumres"}[arm]
            note = ""
            if arm == "sumres" and summ:
                v["summary_s_per_problem_amortized"] = float(summ[0]) / int(summ[1])
                note = f" + summaries {v['summary_s_per_problem_amortized']:.2f} s per problem (amortized: the batched summaries job, {float(summ[0]):,.0f} s over {int(summ[1])} problems)"
            rep["speed_pass"][name] = v
            syn_sec[name] = ({r["task_id"]: r["seconds"] for r in rows}, v.get("summary_s_per_problem_amortized", 0.0))
            md.append(f"| {NAMES[name][4]} | {v['n']} | {v['s_median']:.1f} ({v['s_mean']:.1f}){note} | {v['in_median']:,} | {v['gen_median']:,} | "
                      f"{v['segment_per_request']:.1f} |")
        if "--pick-speed" in argv:                              # picker_speed.py: one pick at a time on the same 30 problems (HF, batch 1)
            notes = []
            for spec in argv[argv.index("--pick-speed") + 1].split(","):
                name, folder = spec.split(":", 1)
                rows = [json.loads(x) for x in open(Path(folder) / "speed.jsonl") if x.strip()]
                done = [json.loads(x) for g in sorted(Path(folder).glob("speed_*.log")) for x in open(g) if x.startswith('{"done"')]
                assert done, f"{folder}: picker_speed.py did not finish"
                rows = [r for r in rows if r["task_id"] in set(sdoc["tasks"])]
                rep.setdefault("pick_speed_pass", {})[name] = {"device": done[-1]["device"], "host": done[-1]["host"], "by_kernels": {}}
                for kern, label in (("det", "deterministic kernels, as scored"), ("nodet", "default kernels")):
                    head = [r for r in rows if r["kernels"] == kern and r["perm"] == "p012"]
                    every = [r for r in rows if r["kernels"] == kern]
                    if not head:
                        continue
                    assert len(head) == sdoc["n"] and all(r["encode_calls"] == 1 and r["encoded_runs"] == 3 for r in every), (name, kern)
                    med = lambda xs: sorted(xs)[len(xs) // 2]
                    sec = [r["seconds"] for r in head]
                    v = {"n": len(head), "s_median": med(sec), "s_mean": sum(sec) / len(sec), "in_median": med([r["student_tokens"] for r in head]),
                         "encoder_share": sum(r["encoder_seconds"] for r in head) / sum(sec),
                         "encoder_s_median": med([r["encoder_seconds"] for r in head]),
                         "all_orderings": {"n": len(every), "s_mean": sum(r["seconds"] for r in every) / len(every),
                                           "encoder_share": sum(r["encoder_seconds"] for r in every) / sum(r["seconds"] for r in every)},
                         "ratios": {}}
                    by_task = {r["task_id"]: r["seconds"] for r in head}
                    for syn, (ss, add) in syn_sec.items():      # synthesis s / picker s; paired problem bootstrap of the ratio of means (2,000, seed 0)
                        common_t = sorted(set(ss) & set(by_task))
                        ratio = lambda ts: (sum(ss[t] for t in ts) / len(ts) + add) / (sum(by_task[t] for t in ts) / len(ts))
                        rng = random.Random(0)
                        draws = sorted(ratio([rng.choice(common_t) for _ in common_t]) for _ in range(2000))
                        sv = rep["speed_pass"][syn]
                        v["ratios"][syn] = {"median": (sv["s_median"] + add) / v["s_median"], "mean": ratio(common_t),
                                            "mean_ci": [draws[49], draws[1949]], "n": len(common_t)}
                    rep["pick_speed_pass"][name]["by_kernels"][kern] = v
                    md.append(f"| {NAMES.get(name, (name,) * 5)[4]}: one pick, HF batch 1, {label} | {v['n']} | {v['s_median']:.2f} ({v['s_mean']:.2f}) | "
                              f"{v['in_median']:,} | none (reads the label log-probs) | {v['s_mean']:.2f} |")
                    notes.append(f"{label}: encoder pass {100 * v['encoder_share']:.0f} % of the wall time (median {v['encoder_s_median']:.2f} s per pick; "
                                 f"all {v['all_orderings']['n']} orderings: mean {v['all_orderings']['s_mean']:.2f} s, encoder {100 * v['all_orderings']['encoder_share']:.0f} %); "
                                 + "; ".join(f"{NAMES[syn][4]} / picker {r['median']:.1f}x on medians, {r['mean']:.1f}x on means "
                                             f"[{r['mean_ci'][0]:.1f}, {r['mean_ci'][1]:.1f}]" for syn, r in v["ratios"].items()))
                md += ["", f"Picker rows ({NAMES.get(name, (name,) * 5)[4]}, `{name}`; `picker_speed.py`, {done[-1]['device']}, EC2 node {done[-1]['host']}): "
                       "the same 30 problems, one request at a time, ordering p012 (one pick per problem); one pick = the encoder pass over the "
                       "3 runs (one encoder call) + one reader forward that reads the label log-probs of 1 / 2 / 3, timed end to end with CUDA "
                       "synchronized before and after (item -> example build -> encoder -> reader -> log-probs), model load and 3 warm-up picks "
                       "not timed. Engine: HF transformers, batch size 1 (the trainer's eval path the scored picks used), not vLLM: the vLLM "
                       "residual path serves generation only, and a teacher-forced label read through it would be new engine work. "
                       "Results + summary includes the amortized summaries. Ratios, synthesis seconds over picker seconds "
                       "(95 % CI: paired problem bootstrap of the ratio of means, 2,000 draws, seed 0): " + " ".join(f"{x}." for x in notes)]
        if pick_speed:
            md += ["", "Pickers, per problem (one pick = one ordering; the scoring runs above, HF forward, one item at a time on one RTX PRO 6000; "
                   "one label token generated): " + "; ".join(f"{NAMES.get(n, (n,) * 5)[4]}: {v['s_per_item']:.2f} s" for n, v in pick_speed.items()
                                                       if n in ("pk0_full", "pk0_res", "pk0_ac_lc", "pk_ac_lc_final", "pk_full_final", "pk_res_final")) + "."]
    md += ["", "Mixed by band (k=1+2; n per band in the header):", "",
           "| Method | " + " | ".join(f"{g} (n {sum(band[t] in bs for t in groups['Mixed'])})" for g, bs in GROUPS.items()) + " |",
           "|---|" + "---|" * len(GROUPS)]
    for name in [x for x in NAMES if x in acc] + [x for x in acc if x not in NAMES]:
        cells = []
        for g, bs in GROUPS.items():
            ts = [t for t in groups["Mixed"] if band[t] in bs]
            cells.append(f"{100 * sum(acc[name][t] for t in ts) / len(ts):.1f}" if ts else "–")
        md.append(f"| {NAMES.get(name, (name,))[0]} | " + " | ".join(cells) + " |")
    if pairs:
        md += ["", "Pairs on Mixed (per-problem difference; problem bootstrap 95 % CI; W/L problems; sign-test p):", "",
               "| pair | Mixed |", "|---|---|"]
        rep["pairs"] = {}
        for pr in pairs:
            a, b = pr.split(":")
            if a in acc and b in acc:
                x = P.pair(acc[a], acc[b], groups["Mixed"])
                rep["pairs"][pr] = x
                md.append(f"| {NAMES.get(a, (a,) * 5)[4]} − {NAMES.get(b, (b,) * 5)[4]} | {P.fmt(x)} |")
    out = M / "scores/canonical"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{split}.json").write_text(json.dumps(rep, indent=1))
    (HERE.parent / f"CANONICAL_{split.upper()}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
