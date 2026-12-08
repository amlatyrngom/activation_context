"""Paper §3.4 figure (fig_multiagent.pdf) from the held-out math test (CANONICAL_TEST.md, 1,709 problems, 1,124 Mixed), in the
style of PAPER_WRITING/figs_compact_1028/make_r2_compact.py. Three layouts for the user to choose from:
  A  (a) accuracy at k=1 / k=2 / Mixed            + (b) seconds per decision
  B  (a) Mixed accuracy by difficulty band          + (b) seconds per decision
  C  (a) by k  + (b) Mixed by difficulty band       + (c) seconds per decision
Overall = plain mean over the 1,709 evaluated problems (k = 0 / 1 / 2 / 3 = 286 / 376 / 748 / 299; CANONICAL_TEST.md plain column).
Accuracy: pickers = greedy pick averaged over the 6 orderings; textual synthesis = mean@5 (CANONICAL_TEST.md tables).
Speed: CANONICAL_DEV.md speed pass (30 dev problems, one request at a time, one RTX PRO 6000): mean wall seconds per decision;
synthesis = one generation (results + summary adds the amortized summary, 2.46 s); AC = one pick of P0 u219 (same encoder and
reader as P3: test scoring 1.71 vs 1.72 s per pick). Results-only synthesis (255.1 s) is left out of the speed panel.
    uv run --no-project --with matplotlib --with numpy python IB/ARTIFACTS/PRE_REBUTTAL/math/fig/make_fig_multiagent_test.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "PAPER_WRITING/figs_compact_1028"))
import make_r2_compact as M  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402

K_GROUPS = ["$k=1$\n(n=376)", "$k=2$\n(n=748)", "Mixed\n(n=1,124)", "Overall\n(n=1,709)"]
BAND_GROUPS = ["7–8\n(n=639)", "8.5\n(n=379)", "≥ 9\n(n=106)"]
ARMS = {  # name: (by k: k=1, k=2, Mixed), (Mixed by band), style
    "Majority Vote": ([12.2, 98.4, 69.5, 63.2], [70.4, 67.2, 72.6], dict(color=M.G_LIGHT)),
    "Textual: Full Runs": ([52.6, 88.5, 76.5, 68.2], [78.9, 72.5, 76.2], dict(color=M.G_DARK)),
    "Textual: Results + Summary": ([57.3, 86.3, 76.6, 68.3], [78.1, 73.8, 78.1], dict(color=M.G_MID)),
    "Textual: Results Only": ([56.7, 87.5, 77.2, 68.6], [77.4, 76.7, 77.4], dict(color="white", hatch="//////", edgecolor=M.G_MID)),
    "AC (ours)": ([71.5, 94.2, 86.6, 74.4], [88.4, 83.1, 88.4], dict(color=M.OURS)),
    "Reference: Full Runs + Reader LoRA": ([77.2, 93.9, 88.3, 75.6], [90.1, 84.7, 90.3],
                                           dict(color="white", hatch="......", edgecolor=M.OURS_DARK)),
}
SPEED = [("Full\nRuns", 43.6, M.G_DARK), ("Res. +\nSum.", 87.0 + 2.46, M.G_MID), ("AC", 1.45, M.OURS)]


def bars(ax, which, groups, ylim, ylabel, title):
    M.clean(ax)
    n = len(ARMS); w = 0.8 / n
    for i, (arm, (byk, byband, sty)) in enumerate(ARMS.items()):
        vals = byk if which == "k" else byband
        xs = [g + (i - (n - 1) / 2) * w for g in range(len(groups))]
        kw = dict(sty); kw.setdefault("edgecolor", "white")
        ax.bar(xs, vals, w, label=arm, zorder=2, lw=0.5, **kw)
        for x, v in zip(xs, vals):
            ours = arm.startswith("AC")
            ax.text(x, v + 0.6, f"{int(v + 0.5)}", ha="center", va="bottom", fontsize=4.6,
                    color=M.OURS_DARK if ours else "#444444", weight="bold" if ours else None)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups); ax.set_ylim(*ylim); ax.set_ylabel(ylabel)
    ax.set_title(title)


def speed(ax, title):
    M.clean(ax)
    for i, (lab, s, c) in enumerate(SPEED):
        ax.bar(i, s, 0.6, color=c, zorder=2)
        txt = f"{s:.1f} s" if i < 2 else "1.5 s\n30–60×\nfaster"
        ax.text(i, s * 1.15, txt, ha="center", va="bottom", fontsize=6, linespacing=1.0,
                color=M.OURS_DARK if i == 2 else "#333333", weight="bold" if i == 2 else None)
    ax.set_yscale("log"); ax.set_ylim(0.5, 1000)
    ax.set_xticks(range(len(SPEED))); ax.set_xticklabels([s[0] for s in SPEED], fontsize=5)
    ax.set_ylabel("Seconds per Decision (log)"); ax.set_xlabel("Textual       Ours", fontsize=6); ax.set_title(title)


def layout(name, panels, ratios):
    M.setup()
    fig = plt.figure(figsize=(M.DCOL, 1.9))
    gs = GridSpec(1, len(panels), width_ratios=ratios, wspace=0.28, figure=fig)
    axes = [fig.add_subplot(gs[i]) for i in range(len(panels))]
    for ax, p in zip(axes, panels):
        p(ax)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.06), handlelength=1.3, columnspacing=1.2)
    fig.subplots_adjust(left=0.06, right=0.995, bottom=0.2, top=0.72)
    M.save(fig, name)


def main():
    M.OUT = HERE
    pk = lambda t: (lambda ax: bars(ax, "k", K_GROUPS, (0, 105), "Accuracy (%)", t))
    pb = lambda t: (lambda ax: bars(ax, "band", BAND_GROUPS, (60, 95), "Mixed Accuracy (%)", t))
    ps = lambda t: (lambda ax: speed(ax, t))
    layout("fig_multiagent_A_by_k", [pk("(a) By number of right runs"), ps("(b) Synthesis time")], [3.0, 1.2])
    layout("fig_multiagent_B_by_difficulty", [pb("(a) Mixed, by difficulty"), ps("(b) Synthesis time")], [3.0, 1.2])
    layout("fig_multiagent_C_both", [pk("(a) By number of right runs"), pb("(b) Mixed, by difficulty"),
                                     ps("(c) Synthesis time")], [3.3, 1.9, 1.0])


if __name__ == "__main__":
    main()
