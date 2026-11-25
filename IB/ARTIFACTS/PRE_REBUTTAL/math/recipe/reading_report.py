"""
Math reading stage (2026-11-25): the dev report of the held-out reading panel and the answer-fidelity probe, per encoder. Run with
python -I on this host (it reads downloaded eval outputs). Every number comes from the files named on the command line.

  panel   math_proxy_eval.py's panel.json of the reading panel (reading_build.py panel; groups rd/tNN, rd/gen, and rdnone/... = the
          same prompt with the run withheld): per question kind, token-weighted KL(9B full context || student) per answer token, the
          student's NLL per token of the 9B's own answer, and gap closed = (NLL_none - NLL_student) / (NLL_none - NLL_full), NLL_full =
          the 9B reading the full run(s) (the teacher), NLL_none = the 9B without the run. Templates 8 and 10 are held out of training.
  probeA  probe_gen.py's probe.jsonl: exact match (math_equal) of the greedy reply to "What is this run's final answer?" with the run's
          actual final answer; by k, band, and whether the run is right.
  probeB  picker_score.py's picks.jsonl on the yes / no items: accuracy of the larger of p(yes), p(no) (balanced: same / different
          pairs are equal in number), by k and band.

    python -I reading_report.py --out NAME panel:LABEL=DIR ... probeA:LABEL=DIR ... probeB:LABEL=DIR ...
      -> math/READING_STAGE_<NAME>.md, scores/reading/<NAME>.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import final_compare_report as F  # noqa: E402  (sets the kit paths; F.M)
from score_synth import math_equal  # noqa: E402

M = F.M
GROUPS = {"7–8": ("7", "7.5", "8"), "8.5": ("8.5",), "≥ 9": ("9", "9.5", "10")}
KINDS = [f"t{t:02d}" for t in range(1, 11)] + ["gen"]
KIND_NAME = {"t01": "1 explain turns i–j", "t02": "2 why the approach in turn j", "t03": "3 conclusion from turn j's result",
             "t04": "4 established by turn j", "t05": "5 approach and how it changed", "t06": "6 final answer and its chain",
             "t07": "7 assumptions", "t08": "8 what looks wrong (held out)", "t09": "9 how much to trust the answer",
             "t10": "10 where runs A and B diverge (held out)", "gen": "generated questions (dev spans)"}


def band(d: str) -> str:
    return next(g for g, bs in GROUPS.items() if d in bs)


def pct(xs) -> str:
    return f"{100 * sum(xs) / len(xs):.1f} (n {len(xs)})" if xs else "–"


def main() -> int:
    argv = sys.argv[1:]
    name = argv[argv.index("--out") + 1]
    specs = [x for x in argv if ":" in x and "=" in x]
    panel, probe_a, probe_b = {}, {}, {}
    for s in specs:
        kind, rest = s.split(":", 1)
        label, path = rest.split("=", 1)
        {"panel": panel, "probeA": probe_a, "probeB": probe_b}[kind][label] = Path(path)
    md, rep = [f"# Math reading stage: dev report ({name})", ""], {"panel": {}, "probeA": {}, "probeB": {}}
    if panel:
        md += ["## Held-out reading panel (dev runs)", "",
               "Per question kind: KL per answer token (9B with the full run(s) ‖ the 9B reading the encoder's rows) / gap closed "
               "((NLL without the run − NLL with the rows) / (NLL without the run − NLL with the full run)). Kinds 8 and 10 never train. "
               "Lower KL and higher gap closed are better; NLL per token of the 9B's own answer, full run: the teacher's.", ""]
        heads = [KIND_NAME[k] for k in KINDS]
        md += ["| Encoder | " + " | ".join(heads) + " |", "|---|" + "---|" * len(heads)]
        ref_row = None
        for label, folder in panel.items():
            g = json.loads((folder / "panel.json").read_text())["groups"]
            cells, rep["panel"][label] = [], {}
            for k in KINDS:
                s, n = g.get(f"rd/{k}"), g.get(f"rdnone/{k}")
                if not s:
                    cells.append("–")
                    continue
                full, none = s["teacher_nll_token"], (n or {}).get("nll_token")
                gap = (none - s["nll_token"]) / (none - full) if none is not None and none != full else None
                rep["panel"][label][k] = {"items": s["items"], "kl_token": s["kl_token"], "nll_token": s["nll_token"], "nll_full": full, "nll_none": none, "gap_closed": gap}
                cells.append(f"{s['kl_token']:.3f} / {gap:.2f}" if gap is not None else f"{s['kl_token']:.3f}")
            md.append(f"| {label} | " + " | ".join(cells) + " |")
            ref_row = ref_row or rep["panel"][label]
        if ref_row:
            md += ["", "References per kind (items; NLL per token with the full run / without the run): " + "; ".join(
                f"{KIND_NAME[k].split(' ')[0]}: {v['items']} items, {v['nll_full']:.3f} / {v['nll_none']:.3f}" for k, v in ref_row.items() if v["nll_none"] is not None), ""]
    if probe_a:
        md += ["## Probe A: the run's final answer from the run alone", "",
               "Greedy reply to \"What is this run's final answer?\", exact match (math_equal) with the run's actual final answer, in %. "
               "Runs of the 567 common dev problems that submitted an answer; the reader never sees the problem statement.", "",
               "What this measures: whether the compressed run ALONE conveys its final answer (the submit line is dropped from the run "
               "text). It does not explain the picker's errors: the picker's own view shows each run's `Final answer: X` as plain text "
               "after its compressed rows (`build_packets.synth_views`), so the picker never needs the encoder to carry the answer.", "",
               "| Encoder | all | k=0 | k=1 | k=2 | k=3 | Mixed runs, 7–8 | 8.5 | ≥ 9 | right runs | wrong runs |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for label, folder in probe_a.items():
            rows = [json.loads(x) for x in open(folder / "probe.jsonl") if x.strip()]
            for r in rows:
                try:
                    r["match"] = bool(math_equal(r["pred"], r["answer"]))
                except Exception:  # noqa: BLE001
                    r["match"] = False
            by = lambda f: [r["match"] for r in rows if f(r)]
            mixed = lambda r: r["k"] in (1, 2)
            cells = [pct(by(lambda r: True))] + [pct(by(lambda r, k=k: r["k"] == k)) for k in range(4)]
            cells += [pct(by(lambda r, g=g: mixed(r) and band(r["difficulty"]) == g)) for g in GROUPS]
            cells += [pct(by(lambda r: r["solver_right"])), pct(by(lambda r: not r["solver_right"]))]
            rep["probeA"][label] = {"n": len(rows), "match": sum(r["match"] for r in rows) / max(1, len(rows))}
            md.append(f"| {label} | " + " | ".join(cells) + " |")
        md.append("")
    if probe_b:
        md += ["## Probe B: do two runs reach the same final answer?", "",
               "Two runs of one dev Mixed problem; yes / no by the larger label log-prob; same and different pairs balanced overall "
               "(label = math_equal of the two final answers). Accuracy in %. As probe A, this is about what the rows alone carry: "
               "the pairs are shown without their `Final answer` lines.", "",
               "| Encoder | all | same pairs | different pairs | k=1 | k=2 | 7–8 | 8.5 | ≥ 9 |", "|---|---|---|---|---|---|---|---|---|"]
        for label, folder in probe_b.items():
            rows = [json.loads(x) for x in open(folder / "picks.jsonl") if x.strip()]
            for r in rows:
                pick = 0 if r["logp"][0] >= r["logp"][1] else 1
                r["ok"] = bool(r["solver_right"][pick])
                r["same"] = bool(r["solver_right"][0])
            meta = {}
            for line in open(M / "data/problems_canon_dev.jsonl"):
                p = json.loads(line)
                meta[p["task_id"]] = p["difficulty"]
            by = lambda f: [r["ok"] for r in rows if f(r)]
            cells = [pct(by(lambda r: True)), pct(by(lambda r: r["same"])), pct(by(lambda r: not r["same"])),
                     pct(by(lambda r: r["k"] == 1)), pct(by(lambda r: r["k"] == 2))] + [pct(by(lambda r, g=g: band(meta[r["task_id"]]) == g)) for g in GROUPS]
            rep["probeB"][label] = {"n": len(rows), "acc": sum(r["ok"] for r in rows) / max(1, len(rows))}
            md.append(f"| {label} | " + " | ".join(cells) + " |")
        md.append("")
    out = M / "scores/reading"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(rep, indent=1))
    (HERE.parent / f"READING_STAGE_{name.upper()}.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
