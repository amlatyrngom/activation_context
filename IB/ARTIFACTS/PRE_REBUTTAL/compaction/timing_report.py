"""
Compaction speed re-timed for the final recipe (2026-11-25, coordinator; dev only): the paper's panel (c) numbers, measured the paper's
way (kit make_fig_compaction.py, tag pc_timing_v1), one run at a time on one RTX PRO 6000 (agents per GPU 1):
  * text: `compact_seconds` = the last assistant turn's `turn_seconds` of each answered summary_write run (the summary write, the
    untuned 9B, uncapped summary);
  * AC: `ac_encode_seconds` = each ac run's note `ac_compact_seconds` (the encoder pass that replaces the prefix by rows).
Mean and 95 % bootstrap interval (2,000 draws, random.Random(0), as the kit); the ratio text / AC with its own bootstrap (the two
samples resampled independently). Run with python -I on downloaded files.

    python -I timing_report.py --summary-write ROLLOUTS.jsonl --ac-notes NOTES_DIR [--label ...] --out TIMING_NEW_RECIPE.md
"""
import argparse
import json
import random
from pathlib import Path


def interval(values, rng, draws=2000):
    mean = sum(values) / len(values)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(draws))
    return mean, means[int(0.025 * draws)], means[int(0.975 * draws)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary-write", type=Path, required=True)
    ap.add_argument("--ac-notes", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--setup", default="")
    a = ap.parse_args()
    text, out_tokens, prompt_tokens = [], [], []
    for line in open(a.summary_write):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("finish_reason") != "submitted":
            continue
        turns = [s for s in r["trajectory"] if s["role"] == "assistant"]
        t = (turns[-1].get("timing") or {}) if turns else {}
        if t.get("turn_seconds") is not None:
            text.append(float(t["turn_seconds"])); out_tokens.append(t.get("output_tokens") or 0); prompt_tokens.append(t.get("prompt_tokens") or 0)
    ac, rows, side = [], [], []
    for path in sorted(a.ac_notes.glob("*.json"), key=lambda q: (q.stat().st_mtime, q.name)):   # run order (note mtimes, kept by the tar copy)
        n = json.loads(path.read_text())
        if n.get("ac_compact_seconds") is not None:
            ac.append(float(n["ac_compact_seconds"])); rows.append(n.get("ac_rows") or 0); side.append(n.get("ac_side_tokens") or 0)
    rng = random.Random(0)
    tm, tl, th = interval(text, rng)
    am, al, ah = interval(ac, rng)
    ratios = sorted((sum(x := rng.choices(text, k=len(text))) / len(x)) / (sum(y := rng.choices(ac, k=len(ac))) / len(y)) for _ in range(2000))
    rm, rl, rh = tm / am, ratios[50], ratios[1949]
    warm = ac[1:]                                       # without the process's first encode (cold start: the first call builds kernels)
    wm, wl, wh = interval(warm, rng)
    wratios = sorted((sum(x := rng.choices(text, k=len(text))) / len(x)) / (sum(y := rng.choices(warm, k=len(warm))) / len(y)) for _ in range(2000))
    md = ["# Compaction speed, final recipe (dev-206, one run at a time)", "", a.setup, "",
          "| Compaction | Reader frozen? | Seconds per compaction, mean [95 % CI] | Runs | Notes |", "|---|---|---|---|---|",
          f"| Text summary write (untuned 9B, uncapped), `compact_seconds` | yes (untuned) | {tm:.2f} [{tl:.2f}, {th:.2f}] | {len(text)} | "
          f"mean {sum(out_tokens) / len(out_tokens):.0f} output tokens, {sum(prompt_tokens) / len(prompt_tokens):,.0f} prompt tokens |",
          f"| AC encode, `S2_ce_r10_c20_s012` at 1/10 (`ac_2000`, hidden residuals), `ac_encode_seconds` | yes | {am:.2f} [{al:.2f}, {ah:.2f}] | {len(ac)} | "
          f"mean {sum(rows) / len(rows):,.0f} rows from {sum(side) / len(side):,.0f} encoder tokens |",
          f"| AC encode, same runs without the first encode (cold start) | yes | {wm:.2f} [{wl:.2f}, {wh:.2f}] | {len(warm)} | "
          f"first encode of the process {ac[0]:.2f} s; the others {min(warm):.2f}–{max(warm):.2f} s |",
          "", f"**Ratio (text / AC): {rm:.1f}× [{rl:.1f}, {rh:.1f}]** with every encode; **{tm / wm:.1f}× [{wratios[50]:.1f}, {wratios[1949]:.1f}]** "
          "without the cold-start encode (bootstrap, the two samples resampled independently). The text writes have no cold start "
          "(vLLM warms up before the first request; no outlier among the 30).", "",
          "Paper (tag `pc_timing_v1`, frozen-100 set, old rows-only H8a pair, 30k budget): text 7.42 s [6.9, 7.9] (30 runs), AC 1.34 s "
          "[1.2, 1.5] (90 encodes over 3 sizes), 5.5×.", ""]
    a.out.write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
