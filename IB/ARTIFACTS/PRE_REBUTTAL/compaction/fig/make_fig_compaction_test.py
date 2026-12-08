"""Paper §3.3 figure (fig_compaction.pdf) from the held-out eval-200 TEST (AGENT_EVAL_TEST200.md), same layout and style as the
submitted version (PAPER_WRITING/figs_compact_1028/make_r2_compact.py, compaction("callout")), with:
  - AC 1/10 only (S2_ce_r10_c20_s012 at ac_2000; AC 1/5 is not reported), seeds 2-4 pooled, 50k budget rule;
  - difficulty = the ORIGINAL 9B run's continuation tokens after the cut (index.json teacher.continuation_tokens; user 2026-12-08),
    P50 / P75 = the hardest 50 % / 25 % of the 200 tasks; values computed 2026-12-08 from the test rollouts with
    agent_eval/report.load (all-task values match AGENT_EVAL_TEST200.md);
  - timing from TIMING_NEW_RECIPE.md (dev-206, one RTX PRO 6000, one run at a time): text summary 6.16 [5.92, 6.40] s,
    AC encode without the cold-start encode 1.09 [1.09, 1.10] s -> 5.6x.
    .venv/bin/python IB/ARTIFACTS/PRE_REBUTTAL/compaction/fig/make_fig_compaction_test.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "PAPER_WRITING/figs_compact_1028"))
import make_r2_compact as M  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

GROUPS = ["Mean", "P50", "P75"]
CP = {"Full Context": ([69.0, 59.0, 56.7], [18.127, 24.696, 28.937]),
      "No Context": ([63.0, 51.3, 54.0], [32.277, 37.197, 37.929]),
      "Text Compaction": ([70.5, 58.3, 59.3], [21.062, 29.609, 33.420]),
      "AC 10×": ([69.5, 58.0, 58.7], [17.610, 24.357, 27.703])}
TIME = [("Text", 6.16, 5.92, 6.40), ("AC", 1.09, 1.09, 1.10)]


def main():
    M.OUT = HERE
    M.setup()
    fig = plt.figure(figsize=(M.DCOL, 1.6))
    gs = GridSpec(1, 3, width_ratios=[2.2, 2.2, 1.0], wspace=0.30, figure=fig)
    axes = [fig.add_subplot(gs[i]) for i in range(3)]
    sty = {"Full Context": dict(color=M.G_DARK), "No Context": dict(color="white", hatch="//////", edgecolor=M.G_MID),
           "Text Compaction": dict(color=M.G_MID), "AC 10×": dict(color=M.OURS)}
    w = 0.19
    for k, (ax, ylab, ylim) in enumerate(zip(axes[:2], ["Solved (%)", "Continuation Tokens (K)"], [(40, 77), (0, 45)])):
        M.clean(ax)
        for i, (arm, vals) in enumerate(CP.items()):
            xs = [g + (i - 1.5) * w for g in range(3)]
            kw = dict(sty[arm]); kw.setdefault("edgecolor", "white")
            ax.bar(xs, vals[k], w, label=arm, zorder=2, lw=0.5, **kw)
            for x, v in zip(xs, vals[k]):
                ours = arm.startswith("AC")
                ax.text(x, v + 0.5, f"{int(v + 0.5)}", ha="center", va="bottom", fontsize=6.5,
                        color=M.OURS_DARK if ours else "#444444", weight="bold" if ours else None)
        ax.set_xticks(range(3)); ax.set_xticklabels(GROUPS); ax.set_ylim(*ylim); ax.set_ylabel(ylab)
        ax.set_xlabel("Continuation Difficulty")
    axes[0].set_title("(a) Quality"); axes[1].set_title("(b) Cost to finish")
    ax = axes[2]; M.clean(ax)
    for i, (lab, m, lo, hi) in enumerate(TIME):
        ax.bar(i, m, 0.55, color=M.G_MID if i == 0 else M.OURS, zorder=2, yerr=[[m - lo], [hi - m]], capsize=2,
               error_kw=dict(lw=0.7, capthick=0.7))
        txt = "1.1 s\n5.6× faster" if i == 1 else f"{m:.1f} s"
        ax.text(i, hi + 0.45, txt, ha="center", va="bottom", linespacing=1.0,
                color=M.OURS_DARK if i == 1 else "#333333", weight="bold" if i == 1 else None)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Text", "AC"]); ax.set_ylim(0, 10); ax.set_yticks(range(0, 11, 2))
    ax.set_ylabel("Seconds"); ax.set_xlabel("Compaction"); ax.set_title("(c) Compaction time")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.0), handlelength=1.3, columnspacing=1.4)
    fig.subplots_adjust(left=0.06, right=0.995, bottom=0.24, top=0.77)
    M.save(fig, "fig_compaction_test")


if __name__ == "__main__":
    main()
