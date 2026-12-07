"""
C5 test (eval-200) leakage check, 2026-12-07, CPU on this host. Before the held-out eval-200 agent evals, re-assert that none of
eval-200's 200 tasks is in any training packet of the two reported AC pairs' lineage:
    R_res_rq9fr (FineWeb only) -> R_cmp_lcrec (packet lcrec_v1) -> S1_tv_kl_r{10,5}_c162024_s012 (packets
    s1kl_tv_r{10,5}_c162024_s012_x528_v1) -> S2_ce_r{10,5}_c20_s012 (packets s2ce_v1_r{10,5}),
(the packet paths are the ones in each run's run.json on S3), and that eval-200 is inside kit/exclude_h7.json (the 322 task-level
exclusions every packet build applied). Task ids are read both from item.info["task_id"] and from the item id
("<family>:<task>#s<seed>#c<cut>..."); every item of "train" and "held" is checked. The lcrec held panel (evaluation-only, never
trained on) is reported separately. Writes the counts as JSON and the gate file when every training overlap is 0.

    .venv/bin/python -I test200_leakage.py OUT_JSON GATE_FILE
"""
import json
import pickle
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
T = ROOT / "IB/TMP/PRE_REBUTTAL"
INDEX = ROOT / "IB/TMP/PAPER_COMPACTION/node_sync/pc-a_live/pc/prefixes_eval9c_200/index.json"
EXCLUDE = ROOT / "IB/TMP/PAPER_COMPACTION/kit/exclude_h7.json"
PACKETS = {
    "lcrec_v1 (R_cmp_lcrec)": T / "compaction_stage1/packets/lcrec_v1/items.pkl",
    "s1kl_tv_r10_c162024_s012_x528_v1 (stage 1, 1/10)": T / "compaction_stage1/packets/s1kl_tv_r10_c162024_s012_x528_v1/items.pkl",
    "s1kl_tv_r5_c162024_s012_x528_v1 (stage 1, 1/5)": T / "compaction_stage1/packets/s1kl_tv_r5_c162024_s012_x528_v1/items.pkl",
    "s2ce_v1_r10 (stage 2, 1/10)": T / "compaction_stage2/packets/s2ce_v1_r10/items.pkl",
    "s2ce_v1_r5 (stage 2, 1/5)": T / "compaction_stage2/packets/s2ce_v1_r5/items.pkl",
}
HELD_PANEL = T / "compaction_stage1/packets/lcrec_v1/held_panel.pkl"


def tasks_of(items) -> set:
    out = set()
    for it in items:
        info = getattr(it, "info", None) or {}
        if info.get("task_id"):
            out.add(info["task_id"])
        out.add(it.item_id.split(":", 1)[1].split("#", 1)[0])
    return out


def main() -> int:
    out_path, gate = Path(sys.argv[1]), Path(sys.argv[2])
    index = json.loads(INDEX.read_text())
    eval200 = {p["task_id"] for p in index["prefixes"]}
    assert len(eval200) == 200, len(eval200)
    excluded = set(json.loads(EXCLUDE.read_text())["task_ids"])
    report = {"eval200_tasks": len(eval200), "exclude_h7_tasks": len(excluded),
              "eval200_not_in_exclude_h7": len(eval200 - excluded), "packets": {}}
    for name, path in PACKETS.items():
        with open(path, "rb") as handle:
            doc = pickle.load(handle)
        groups = doc if isinstance(doc, dict) else {"train": doc}
        row = {"path": str(path.relative_to(ROOT)), "bytes": path.stat().st_size}
        for group, items in groups.items():
            tasks = tasks_of(items)
            row[group] = {"items": len(items), "tasks": len(tasks), "eval200_overlap": len(tasks & eval200),
                          "exclude_h7_overlap": len(tasks & excluded)}
        report["packets"][name] = row
        print(name, json.dumps(row), flush=True)
        del doc, groups
    with open(HELD_PANEL, "rb") as handle:
        panel = pickle.load(handle)
    items = panel.get("held", panel) if isinstance(panel, dict) else panel
    if isinstance(items, dict):
        items = [x for v in items.values() for x in v]
    tasks = tasks_of(items)
    report["lcrec_held_panel_eval_only"] = {"items": len(items), "tasks": len(tasks), "eval200_overlap": len(tasks & eval200)}
    ok = report["eval200_not_in_exclude_h7"] == 0 and all(
        g["eval200_overlap"] == 0 for row in report["packets"].values() for k, g in row.items() if isinstance(g, dict))
    report["all_training_overlaps_zero"] = ok
    out_path.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    if ok:
        gate.write_text("0 eval-200 tasks in the lcrec / stage-1 / stage-2 packets of S2_ce_r10_c20_s012 and S2_ce_r5_c20_s012\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
