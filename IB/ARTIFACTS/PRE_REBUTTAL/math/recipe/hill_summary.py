"""Hill-climb summary at r = 0.1, K = 5 (seeds 0-4): one table per split, the 400 per-k table, paired mean@5 vs s2hr and vs
results-only, scale pairs, and GPU-h per arm.

Reads scores/final_compare/{dev,ge9_400}_k5.json, which final_compare_report.py --seeds 0,1,2,3,4 writes (it pairs every arm
against results, sumres and s2hr). The scale pairs are computed here with the report's own scoring. GPU-h come from GPU_H below:
ORCD sacct -D ElapsedRaw over all segments (preempted / failed / cancelled attempts included), EC2 job wall from the run meta, CSAIL
sacct; each row cites its source in math/RECIPE_RUNS.md. Run with python -I; writes math/HILL_CLIMB_K5.md.
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import final_compare_report as F  # noqa: E402

ARMS = ["results", "sumres", "full", "ac_r10_s1", "ac_r10_s2hr", "ac_r10j_s1", "ac_r10_s2d", "ac_r10j_s2jd", "ac_r10j_s2j",
        "ac_r10_s2dp", "ac_r10j_L4s1", "ac_r10j_L9s1", "ac_r10_s2r", "ac_r10j_L4s2j"]
SCALE = [("ac_r10j_L4s1", "ac_r10j_s1"), ("ac_r10j_L9s1", "ac_r10j_s1"), ("ac_r10j_L9s1", "ac_r10j_L4s1"),
         ("ac_r10j_L4s2j", "ac_r10j_s2j"), ("ac_r10j_L4s2j", "ac_r10j_L4s1")]
# arm -> (own training / data, own evals K = 5, upstream it builds on). Numbers from RECIPE_RUNS.md and ORCD sacct (2026-11-22).
GPU_H = {
    "results": ("none (untuned 9B)", "ORCD 2.08 + 2.77 + 5.88 (seeds 0-2) + seeds 3-4 shared with 9B full: 2.03 + 2.89 + 4.88", "-"),
    "sumres": ("summary writing 0.56 (msum_*); summary model trained elsewhere, not counted", "ORCD 0.63 + 0.73 + 0.94 + 0.44 + 0.65 + 0.70 = 4.09", "-"),
    "full": ("none (untuned 9B)", "ORCD 0.69 + 0.56 + 0.92 (seeds 0-2) + the shared seeds 3-4 jobs above", "-"),
    "ac_r10_s1": ("ORCD 10.23", "ORCD 1.21 + 0.82 + 1.55 + 0.67 + 0.81 + 1.10 = 6.16", "lcrec 4.03; teacher samples 10.65"),
    "ac_r10_s2hr": ("ORCD 4.91", "ORCD 0.83 + 0.65 + 1.11 + 0.75 + 0.60 + 0.84 = 4.78", "s1"),
    "ac_r10j_s1": ("EC2 7.57", "ORCD 1.28 + 1.29 + 2.27 = 4.84", "lcrec; teacher samples"),
    "ac_r10_s2d": ("EC2 8.57; D generation CSAIL H200 4 x ~1.3 (+ ORCD 0.44 cancelled)", "EC2 ~1.1 + ORCD 1.13 + 1.61", "s1"),
    "ac_r10j_s2jd": ("EC2 6.54", "ORCD 1.08 + 1.01 + 1.62 = 3.71", "J s1; D generation"),
    "ac_r10j_s2j": ("EC2 3.44", "ORCD 1.04 + 1.09 + 1.53 = 3.66", "J s1"),
    "ac_r10_s2dp": ("ORCD 9.91; P sampling ORCD 4.11 + 4.14", "ORCD 1.10 + 0.99 + 1.76 = 3.85", "s1; s2hr (P sampler); D generation"),
    "ac_r10j_L4s1": ("EC2 R_L4_fw 4.85 + lcrec 5.00 + s1 ~11.7", "ORCD 1.50 + 1.33 + 2.38 = 5.21", "teacher samples"),
    "ac_r10j_L9s1": ("EC2 R_L9_fw 4.57 (last segment) + lcrec 6.18 + s1 10.14; smokes H200 0.27 + ORCD 0.10",
                     "ORCD 2.47 + 1.48 + 2.49 = 6.44 (v9 runs 1.29 + 1.32 + 2.23; the rest v8 attempts that failed)", "teacher samples"),
    "ac_r10_s2r": ("EC2 generation 13.76 + training 5.82", "ORCD 1.21 + 1.28 + 1.92 = 4.41", "s1"),
    "ac_r10j_L4s2j": ("EC2 5.72", "L4S2J_EVALS", "L4 s1"),
}
STOPPED = ("Stopped without evals (coordinator, 2026-11-22 01:19Z): L4 J + D stage 2 4.36 (EC2, 240 / 614 updates), L9 J + D stage 2 "
           "3.37 (EC2, capped, 195 / 557) and 2.85 (CSAIL H200, uncapped, 184 / 614).")


def pct(x):
    return f"{100 * x:.2f}"


def ci(x):
    return f"{100 * x['diff']:+.2f} ({100 * x['ci95'][0]:+.2f}, {100 * x['ci95'][1]:+.2f}; p {x['p']:.3f})"


def main() -> int:
    l4s2j_evals = sys.argv[1] if len(sys.argv) > 1 else "pending"
    J = {s: json.loads((F.OUT / f"{s}_k5.json").read_text())["arms"] for s in ("dev", "ge9_400")}
    arms = [a for a in ARMS if a in J["dev"] and a in J["ge9_400"]]
    md = ["# Math hill-climb at r = 0.1, K = 5 (seeds 0-4)", "",
          "Scorer: `final_compare_report.py` (lenient reading, length finish = wrong; mean / pass / maj over 5 seeds). dev = 200 problems; "
          "400 = dev_hard at difficulty ≥ 9 (100 v1 + 300 v2). Paired CIs: problem bootstrap 10,000, sign-test p. Test sets untouched.", "",
          "## Accuracy (mean / pass / maj@5, %)", "", "| arm | dev | 400 at ≥ 9 | 400 gen median |", "|---|---|---|---|"]
    for a in arms:
        d, h = J["dev"][a], J["ge9_400"][a]
        md.append(f"| {F.LABEL[a]} | {pct(d['mean@5'])} / {pct(d['pass@5'])} / {pct(d['maj@5'])} | "
                  f"{pct(h['mean@5'])} / {pct(h['pass@5'])} / {pct(h['maj@5'])} | {h['gen_median']:,} |")
    meta = F.problems("ge9_400")
    nk = {k: sum(m["k"] == k for m in meta.values()) for k in range(4)}
    md += ["", "## 400 at ≥ 9, mean@5 by k (solver runs right of 3)", "",
           "| arm | " + " | ".join(f"k={k} (n {nk[k]})" for k in range(4)) + " |", "|---|---|---|---|---|"]
    for a in arms:
        md.append(f"| {F.LABEL[a]} | " + " | ".join(f"{100 * J['ge9_400'][a]['mean@5_by_k'][str(k)]:.1f}" for k in range(4)) + " |")
    for ref in ("ac_r10_s2hr", "results"):
        md += ["", f"## Paired mean@5 − {F.LABEL[ref]} (95 % CI; sign-test p)", "", "| arm | dev | 400 at ≥ 9 |", "|---|---|---|"]
        for a in arms:
            if a != ref:
                md.append(f"| {F.LABEL[a]} | {ci(J['dev'][a][f'vs_{ref}']['mean'])} | {ci(J['ge9_400'][a][f'vs_{ref}']['mean'])} |")
    md += ["", "## Encoder-scale pairs (same scorer; mean / pass / maj@5)", "", "| pair | split | mean@5 | pass@5 | maj@5 |", "|---|---|---|---|---|"]
    for split, files in (("dev", F.DEV), ("ge9_400", F.HARD)):
        meta = F.problems(split)
        tasks = sorted(meta)
        ev = {}
        for a, b in SCALE:
            if a not in arms or b not in arms:
                continue
            for x in (a, b):
                if x not in ev:
                    rows = F.load_arm(files[x], meta, [0, 1, 2, 3, 4])
                    assert len(rows) == 5 * len(tasks), (split, x, len(rows))
                    ev[x] = F.evaluate(meta, rows, [0, 1, 2, 3, 4])
            p = F.paired(ev[a], ev[b], tasks, [0, 1, 2, 3, 4])
            md.append(f"| {F.LABEL[a]} − {F.LABEL[b]} | {'dev' if split == 'dev' else '400'} | " + " | ".join(ci(p[m]) for m in ("mean", "pass", "maj")) + " |")
    md += ["", "## GPU-h", "", "ORCD = sacct -D ElapsedRaw over every segment (preempted / failed / cancelled included); EC2 = job wall from the run "
           "meta; ~ = approximate in the log. Evals are dev + 400 (two shards), seeds 0-4. Upstream costs are listed once, at the arm that "
           "first paid them.", "", "| arm | own training / data | own evals | builds on |", "|---|---|---|---|"]
    for a in arms:
        tr, evs, up = GPU_H[a]
        md.append(f"| {F.LABEL[a]} | {tr} | {evs.replace('L4S2J_EVALS', l4s2j_evals)} | {up} |")
    md += ["", STOPPED, ""]
    out = HERE.parent / "HILL_CLIMB_K5.md"
    out.write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    sys.exit(main())
