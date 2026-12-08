"""MOCK: the paper's §3.5 figure (fig_sec45_v4.pdf = sec45_v4/make_sec45_v4.py variants("v2", "_paper_compact")) with only panel (b)
"Train the reader?" replaced by the ~90k-question runs (11,200 steps x 8; dev1000, strict parse, eval every 800 steps).
Panels (a), (c), (d) are drawn by the unchanged v4 code (4,000 steps x 8; dev200).
  (b) data: orcd_dev1000_curves.txt (X_text_90k seed 0, T_res_fr90k, T_in_L90k, T_in_fr90k) and csail_kv_done.jsonl (S_kv_fr90k seed 0).
  Version B (user, 12-08): includes the stopped Input-only frozen run (ends at its last eval, ~51k questions); no test box.
    uv run --no-project --python 3.13 --with matplotlib --with numpy python IB/ARTIFACTS/PRE_REBUTTAL/ablation90k/make_merged_sec35.py
"""
import inspect
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
V4 = ROOT / "IB/ARTIFACTS/PAPER_WRITING/sec45_v4"
sys.path.insert(0, str(V4))
import make_sec45_v4 as S  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# p_ttft reads /workspace/... (the container path when the figure was made); same files live under ROOT here.
src = inspect.getsource(S.p_ttft).replace("/workspace/", f"{ROOT}/")
exec(compile(src, S.__file__, "exec"), S.__dict__)

cur = defaultdict(dict)
for line in open(HERE / "orcd_dev1000_curves.txt"):
    p = line.split()
    if len(p) >= 3 and "/eval/" in p[0] and p[1] == '"acc":':
        run, f = p[0].split("/eval/")
        cur[run][11200 if f.startswith("final") else int(f[1:6])] = float(p[2])
for line in open(HERE / "csail_kv_done.jsonl"):
    if line.strip():
        d = json.loads(line)
        cur[d["run"]] = {(11200 if k == "final" else int(k[1:])): float(v) for k, v in d["evals"].items()}

COLOR = {m: c for m, _, c, _ in S.MODES}
MARK = {m: mk for m, _, _, mk in S.MODES}


def p_frozen90k(ax, with_in_frozen):
    def line(run, m, style, **kw):
        xs = sorted(s for s in cur[run] if s > 0)
        ax.plot(xs, [cur[run][s] for s in xs], color=COLOR[m], marker=MARK[m], ms=2.3, markevery=2, **{**style, **kw})
    xs = sorted(s for s in cur["X_text_90k"] if s > 0)
    ax.plot(xs, [cur["X_text_90k"][s] for s in xs], color=S.LORA_C, lw=1.0, ls=S.LORA_LS, zorder=1)
    line("T_in_L90k", "in", S.LS_FULL)
    line("T_res_fr90k", "res", S.LS_FROZEN)
    line("S_kv_fr90k", "kv", S.LS_FROZEN)
    if with_in_frozen:
        line("T_in_fr90k", "in", S.LS_FROZEN)
        last = max(cur["T_in_fr90k"])
        ax.text(last + 250, cur["T_in_fr90k"][last], "stopped", fontsize=S.SMALL - 1.5, style="italic", va="center", color="#777777")
    ax.set_xlim(-300, 11500); ax.set_ylim(0, 80); ax.set_xticks([0, 4000, 8000, 11200], ["0", "4k", "8k", "11.2k"])
    ax.set_title("Train the reader?"); ax.set_xlabel("Training steps (~90k questions)")
    S.style_key(ax, [("reader trained", S.LS_FULL), ("reader frozen", S.LS_FROZEN)], loc="lower right", anchor=(1.0, 0.0))


def build(with_in_frozen, name):
    fig, ax = plt.subplots(1, 4, figsize=(S.DCOL, S.V2_H), gridspec_kw=dict(wspace=0.3, width_ratios=[1, 1.15, 1, 1.2]))
    S.p_recipe(ax[0]); p_frozen90k(ax[1], with_in_frozen); S.p_size(ax[2], False); S.p_ttft(ax[3], compact=True)
    fig.subplots_adjust(wspace=0.3); ax[3].set_position(ax[3].get_position().translated(0.09, 0))
    for i, a in enumerate(ax):
        a.set_title(f"({'abcd'[i]}) {a.get_title()}")
    S.legend_v(fig, [], y=1 + 0.185 / S.V2_H, ncol=5)
    S.OUT = HERE
    S.save(fig, name)


if __name__ == "__main__":
    S.setup()
    S.SCHEME.update(S.SCHEMES["m2"]); S.KEY["style"] = "tri"
    S.V2_H, S.TTFT_XMAX = 1.6, 225
    build(True, "merged_sec35_B")
    print("ok")
