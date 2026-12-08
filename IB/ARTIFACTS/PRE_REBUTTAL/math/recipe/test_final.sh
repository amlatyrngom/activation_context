#!/bin/bash
# Math canonical TEST (2026-12-08): once every output is pulled (ALL_PULLED), (1) merge the split untuned full-runs picker (ORCD part +
# EC2 tail + EC2 gap) into one folder with disjointness / coverage asserts, (2) write the run notes, (3) the k=1 majority split
# (canon_majority.py --split test), (4) test_report.py (stops on any completeness failure). All downloaded data is parsed with -I.
set -euo pipefail
cd /home/ubuntu/activation_context
R=IB/ARTIFACTS/PRE_REBUTTAL/math/recipe; T=IB/TMP/PRE_REBUTTAL/math_test; C=IB/TMP/PRE_REBUTTAL/math_recipe/cluster
E=$C/ec2/eval; O=$C/orcd/eval; MG=$C/merged/eval/ct_pk0_full; PY=".venv/bin/python -I"
[ -f $T/ALL_PULLED ] || { echo "not all pulled"; exit 1; }
mkdir -p $MG
$PY - $T/split_pk0_full $O/ct_pk0_full $E/ct_pk0_full_tail $E/ct_pk0_full_gap $MG <<'EOF'
import json, re, shutil, sys
from pathlib import Path
D, orcd, tail, gap, out = (Path(x) for x in sys.argv[1:])
split = json.loads((D / "split.json").read_text()); K = split["K"]
order = json.loads((D / "order.json").read_text())
pos = {i: n for n, i in enumerate(order)}
parts = {"ORCD": orcd, "EC2 tail": tail} | ({"EC2 gap": gap} if gap.exists() else {})
rows, seen, notes, over = [], {}, {}, []
for label, d in parts.items():
    lines = [l for l in open(d / "picks.jsonl") if l.strip()]
    if label == "ORCD":   # the watcher missed its cancel threshold: the ORCD job also wrote rows at positions >= K, which the fixed
        over = [l for l in lines if pos[json.loads(l)["item_id"]] >= K]   # split boundary assigns to the EC2 tail; keep them aside
        lines = [l for l in lines if pos[json.loads(l)["item_id"]] < K]
    ids = [json.loads(l)["item_id"] for l in lines]
    assert len(ids) == len(set(ids)), f"{label}: duplicate rows"
    for i in ids:
        assert i not in seen, f"{i} scored twice ({seen[i]} and {label})"
        seen[i] = label
    rows += lines
    done = [json.loads(x) for g in sorted(d.glob("score*.log")) for x in open(g) if x.startswith("{") and '"done": true' in x]
    nodet = sorted(g.name for g in d.glob("score*_nodet.log"))
    gpus = sorted(set(re.findall(r"GPU '([^']*)'", (d / "job.log").read_text()))) if (d / "job.log").exists() else []
    starts = (d / "job.log").read_text().count(" start on ") if (d / "job.log").exists() else 0
    notes[label] = {"items": len(ids), "first": min(pos[i] for i in ids) if ids else None, "last": max(pos[i] for i in ids) if ids else None,
                    "device": done[-1]["device"] if done else None, "reader_zero": done[-1]["reader_zero"] if done else None, "nodet_logs": nodet, "job_gpus": gpus, "job_starts": starts}
    for g in d.glob("score*.log"):
        shutil.copy(g, out / f"{label.replace(' ', '_')}_{g.name}")
# cross-hardware check on the overlap (informational only; the merge uses the EC2 rows there, as the split fixed in advance)
tailrows = {json.loads(l)["item_id"]: json.loads(l) for l in open(tail / "picks.jsonl") if l.strip()}
ov = []
for l in over:
    a = json.loads(l); b = tailrows[a["item_id"]]
    ov.append({"item_id": a["item_id"], "same_pick": max(range(3), key=lambda j: a["logp"][j]) == max(range(3), key=lambda j: b["logp"][j]),
               "max_abs_logp_diff": max(abs(x - y) for x, y in zip(a["logp"], b["logp"]))})
notes["overlap"] = {"rows_left_out_of_ORCD_part": len(over), "positions": [min(pos[json.loads(l)["item_id"]] for l in over), max(pos[json.loads(l)["item_id"]] for l in over)] if over else None,
                    "same_pick": sum(x["same_pick"] for x in ov), "max_abs_logp_diff": max((x["max_abs_logp_diff"] for x in ov), default=None),
                    "mean_abs_logp_diff_max": sum(x["max_abs_logp_diff"] for x in ov) / len(ov) if ov else None}
(out / "overlap_rows_orcd.jsonl").write_text("".join(over))
assert set(seen) == set(order) and len(seen) == len(order), f"merged {len(seen)} of {len(order)} items"
assert notes["EC2 tail"]["first"] == K and notes["ORCD"]["last"] < K, notes
(out / "picks.jsonl").write_text("".join(rows))
(out / "split_parts.json").write_text(json.dumps(notes, indent=1))
print(json.dumps(notes, indent=1))
EOF
echo "merged: $(wc -l < $MG/picks.jsonl) picks"
