"""
Math recipe summary tables (2026-11-19, CPU, existing score files only): prints the dev / dev_hard markdown tables of RECIPE_SUMMARY.md
from score_math.py outputs, so every number in the summary is read from a file.

  dev       scores/summary_dev_{std,lmx}_vs_{results,ac_r10_s1,ac_r5_s1}.json
  dev_hard  scores/devhard[_lmx]_{all,d8.5,ge9}_vs_{results,ac_r10_s1,ac_r5_s1}.json  (devhard_report_v6 runs)
std = all problems; lmx = sensitivity, label-mismatch problems excluded (scores/labelmismatch.json).
2026-11-20 additions:
  dev_hard 400 at >= 9 (v1's 100 + v2's 300)  scores/devhard400/s2h27/{all,yesno,other,lmx}_vs_{results,tg9_full,tg27_full,ac_r10_s2hr,ac_r5_s2hr}.json
                                              (devhard400_report.py with DEVHARD400_27B=1: every arm, the 27B-target stage 2 included)
  dev, 27B-target stage 2                     scores/dev_r{10,5}_s2h27_vs_{results,full,ac_r{10,5}_s2hr,ac_r{10,5}_s1}.json

    .venv/bin/python -I recipe_summary_tables.py
"""
import json
from pathlib import Path

S = Path(__file__).resolve().parents[5] / "IB/TMP/PRE_REBUTTAL/math_recipe/scores"
ARMS = [("results", "9B results-only", None), ("full", "9B full runs", None), ("ac_r10_s1", "AC r10 stage 1", None),
        ("ac_r10_s2rec", "AC r10 stage 2 (recipe)", "ac_r10_s1"), ("ac_r5_s1", "AC r5 stage 1", None), ("ac_r5_s2rec", "AC r5 stage 2 (recipe)", "ac_r5_s1")]
DEVHARD_NAME = {"ac_r10_s2rec": "ac_r10_s2hr", "ac_r5_s2rec": "ac_r5_s2hr"}


def diff(x) -> str:
    return f"{100 * x['diff']:+.2f} ({100 * x['ci95'][0]:+.2f}, {100 * x['ci95'][1]:+.2f}; p {x['p']:.3f})"


def table(files: dict, rename: dict, title: str) -> None:
    base = files["results"]
    sr = base["solver_references"]
    print(f"\n**{title}** — {base['tasks']} problems × 3 seeds; single solver {100 * sr['single']['all']:.2f}, majority of 3 "
          f"{100 * sr['majority']['all']:.2f}, any of 3 {100 * sr['any']['all']:.2f}\n")
    print("| arm | accuracy % | gen tokens median | − results-only (95 % CI; p) | stage 2 − own stage 1 (95 % CI; p) |")
    print("|---|---|---|---|---|")
    for key, label, s1 in ARMS:
        name = rename.get(key, key)
        v = base["arms"][name]
        vs_res = files["results"]["arms"][name].get("vs_results")
        vs_s1 = files[s1]["arms"][name].get(f"vs_{s1}") if s1 else None
        print(f"| {label} | {100 * v['lenient']:.2f} | {v['generated_tokens']['median']:,} | {diff(vs_res) if vs_res else '—'} | {diff(vs_s1) if vs_s1 else ''} |")


ARMS400 = [("results", "9B results-only", None), ("full", "9B full runs (math_eval)", None), ("tg9_full", "9B full runs (teacher-test path)", None),
           ("tg27_full", "27B full runs (teacher-test path)", None), ("ac_r10_s1", "AC r10 stage 1", None),
           ("ac_r10_s2hr", "AC r10 stage 2 (recipe)", None), ("ac_r10_s2h27", "AC r10 stage 2, 27B targets (ablation)", "ac_r10_s2hr"),
           ("ac_r5_s1", "AC r5 stage 1", None), ("ac_r5_s2hr", "AC r5 stage 2 (recipe)", None),
           ("ac_r5_s2h27", "AC r5 stage 2, 27B targets (ablation)", "ac_r5_s2hr")]


def table400(subset: str, title: str) -> None:
    d = S / "devhard400/s2h27"
    files = {ref: json.loads((d / f"{subset}_vs_{ref}.json").read_text()) for ref in ("results", "tg9_full", "tg27_full", "ac_r10_s2hr", "ac_r5_s2hr")}
    base = files["results"]
    sr = base["solver_references"]
    print(f"\n**{title}** — {base['tasks']} problems × 3 seeds; single solver {100 * sr['single']['all']:.2f}, majority of 3 "
          f"{100 * sr['majority']['all']:.2f}, any of 3 {100 * sr['any']['all']:.2f}\n")
    print("| arm | accuracy % | gen tokens median | − results-only | − 9B full (tg9) | − 27B full (tg27) | − recipe s2 (same ratio) |")
    print("|---|---|---|---|---|---|---|")
    for key, label, own in ARMS400:
        v = base["arms"][key]
        cells = []
        for ref in ("results", "tg9_full", "tg27_full"):
            x = files[ref]["arms"][key].get(f"vs_{ref}")
            cells.append(diff(x) if x else "—")
        x = files[own]["arms"][key].get(f"vs_{own}") if own else None
        cells.append(diff(x) if x else "")
        print(f"| {label} | {100 * v['lenient']:.2f} | {v['generated_tokens']['median']:,} | " + " | ".join(cells) + " |")


def dev27() -> None:
    print("\n**dev, stage 2 on 27B targets (ablation)** — 200 problems × 3 seeds\n")
    print("| arm | accuracy % | gen tokens median | − results-only | − 9B full | − recipe s2 (same ratio) | − own stage 1 |")
    print("|---|---|---|---|---|---|---|")
    for r in ("r10", "r5"):
        arm = f"ac_{r}_s2h27"
        files = {ref: json.loads((S / f"dev_{r}_s2h27_vs_{ref}.json").read_text()) for ref in ("results", "full", f"ac_{r}_s2hr", f"ac_{r}_s1")}
        v = files["results"]["arms"][arm]
        cells = [diff(files[ref]["arms"][arm][f"vs_{ref}"]) for ref in ("results", "full", f"ac_{r}_s2hr", f"ac_{r}_s1")]
        print(f"| AC {r} stage 2, 27B targets | {100 * v['lenient']:.2f} | {v['generated_tokens']['median']:,} | " + " | ".join(cells) + " |")


def main() -> int:
    for tag, label in (("std", "all problems"), ("lmx", "sensitivity: label-mismatch problems excluded")):
        files = {ref: json.loads((S / f"summary_dev_{tag}_vs_{ref}.json").read_text()) for ref in ("results", "ac_r10_s1", "ac_r5_s1")}
        table(files, {}, f"dev, {label}")
    for tag, label in (("", "all problems"), ("_lmx", "sensitivity: label-mismatch problems excluded")):
        for band, band_label in (("all", "all bands"), ("d8.5", "d8.5"), ("ge9", "≥ 9")):
            files = {ref: json.loads((S / f"devhard{tag}_{band}_vs_{ref}.json").read_text()) for ref in ("results", "ac_r10_s1", "ac_r5_s1")}
            table(files, DEVHARD_NAME, f"dev_hard {band_label}, {label}")
    dev27()
    for subset, label in (("all", "all"), ("yesno", "yes/no gold"), ("other", "other gold"), ("lmx", "sensitivity: label-mismatch problems excluded")):
        table400(subset, f"dev_hard 400 at ≥ 9 (v1 100 + v2 300), {label}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
