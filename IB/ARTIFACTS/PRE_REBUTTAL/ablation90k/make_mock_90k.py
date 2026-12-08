"""MOCK of a §3.5 "more data, frozen reader" panel (user asked to see it before deciding). Qwen3-4B -> Qwen3-4B, HotpotQA 20I
(top-20 BM25, both golds injected), one pass over ~90k training questions (11,200 updates x 8), greedy, strict parse.
(a) dev1000 accuracy every 800 updates, from ORCD eval summaries (orcd_dev1000_curves.txt, pulled 2026-12-08).
    KV frozen (S_kv_fr90k, CSAIL): the "evals" of its DONE record (csail_kv_done.jsonl, pulled 2026-12-08; seeds 1-2 there too).
    Input only, frozen (T_in_fr90k, stopped at ~19%) is left out of the curve axis and named in a note.
(b) test1000, final checkpoints: ORCD final_test/out/*.summary.json (text + LoRA: 3 seeds 76.1 / 77.4 / 76.0).
    uv run --no-project --with matplotlib --with numpy python IB/ARTIFACTS/PRE_REBUTTAL/ablation90k/make_mock_90k.py
"""
import sys
from collections import defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "PAPER_WRITING/figs_compact_1028"))
import make_r2_compact as M  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

cur = defaultdict(dict)
for line in open(HERE / "orcd_dev1000_curves.txt"):
    p = line.split()
    if len(p) >= 3 and "/eval/" in p[0] and p[1] == '"acc":':
        run, f = p[0].split("/eval/")
        step = 11200 if f.startswith("final") else int(f[1:6])
        cur[run][step] = float(p[2])
import json  # noqa: E402
for line in open(HERE / "csail_kv_done.jsonl"):
    if line.strip():
        d = json.loads(line)
        cur[d["run"]] = {(11200 if k == "final" else int(k[1:])): float(v) for k, v in d["evals"].items()}
LINES = [("X_text_90k", "Text + reader LoRA", M.G_DARK, "x", "-"),
         ("T_res_fr90k", "AC Input + Residuals, frozen reader", M.OURS, "o", "-"),
         ("S_kv_fr90k", "AC All-Layer KVs, frozen reader", M.OURS_MID, "s", (0, (3, 1.5))),
         ("T_in_L90k", "AC Input only, reader LoRA", "#F4A582", "^", "-")]


def main():
    M.OUT = HERE; M.setup()
    fig, (a, b) = plt.subplots(1, 2, figsize=(M.DCOL, 2.0), gridspec_kw=dict(width_ratios=[2.4, 1.2], wspace=0.3))
    M.clean(a)
    for run, lab, c, mk, ls in LINES:
        xs = sorted(s for s in cur[run] if s > 0)
        a.plot([s * 8 / 1000 for s in xs], [cur[run][s] for s in xs], color=c, marker=mk, ms=2.8, lw=1.1, ls=ls, label=lab)
    a.set_xlabel("Training Questions (K), one pass"); a.set_ylabel("Accuracy (%), dev 1,000"); a.set_ylim(55, 80)
    fin = cur["T_in_fr90k"]; last = max(fin)
    a.text(0.99, 0.03, f"AC Input only, frozen reader: {fin[last]:.1f}% at {last * 8 / 1000:.1f}K (stopped)",
           transform=a.transAxes, ha="right", va="bottom", fontsize=5.5, color="#888888")
    a.set_title("(a) Training with ~90k questions")
    a.legend(loc="lower right", bbox_to_anchor=(1, 0.1), fontsize=5.5, handlelength=2.2)
    M.clean(b)
    bars = [("Text +\nLoRA", 76.5, (76.0, 77.4), M.G_DARK), ("AC In+Res\nfrozen", 75.4, None, M.OURS),
            ("AC Input\nLoRA", 75.1, None, "#F4A582")]
    for i, (lab, v, rng, c) in enumerate(bars):
        b.bar(i, v, 0.6, color=c, zorder=2,
              **({} if rng is None else dict(yerr=[[v - rng[0]], [rng[1] - v]], capsize=2, error_kw=dict(lw=0.7))))
        b.text(i, (rng[1] if rng else v) + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5,
               color=M.OURS_DARK if "AC" in lab else "#333333", weight="bold" if "frozen" in lab else None)
    b.text(3, 70.6, "KV frozen:\ntest job\npending", ha="center", va="bottom", fontsize=5.5, color="#888888")
    b.set_xticks(range(4)); b.set_xticklabels([x[0] for x in bars] + ["AC KVs\nfrozen"], fontsize=5.5)
    b.set_ylim(70, 79); b.set_ylabel("Accuracy (%), test 1,000"); b.set_title("(b) Final, held-out test")
    fig.subplots_adjust(left=0.07, right=0.99, bottom=0.22, top=0.88)
    M.save(fig, "mock_sec35_90k")


if __name__ == "__main__":
    main()
