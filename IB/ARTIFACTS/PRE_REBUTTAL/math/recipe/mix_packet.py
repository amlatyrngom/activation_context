"""
Math pickers (2026-11-25, READING_STAGE.md, arm "R -> picker + reading mix"): the canonical picker packet with reading-stage examples
added, so the only change to the picker run is an extra loss. Every picker item of the parent packet is kept unchanged, and the run
keeps its update count; each update gets PER_UPDATE more examples on average (EPU = 24 + PER_UPDATE). The added examples are drawn
uniformly (random.Random(SEED)) from a built reading packet (the fixed templates; train runs only). Picker training is SFT, so a
reading example's loss is the cross-entropy of the untuned 9B's own sampled answer: its gradient is a one-sample estimate of the
gradient of the KL to the 9B's answer distribution that the reading stage uses. The trainer averages the loss per example, so a
reading example weighs as much as a picker example: PER_UPDATE / (24 + PER_UPDATE) of each update's examples.

    python -I mix_packet.py --picker packets/m_pick_ac_canon --reading packets/m_read_fixedall_v1 --per-update 8 --out packets/NAME --dev-problems data/problems_canon_dev.jsonl
"""
import argparse
import hashlib
import json
import pickle
import random
import subprocess
from collections import Counter
from pathlib import Path

SEED = 20261125
EPU = 24


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--picker", type=Path, required=True)
    p.add_argument("--reading", type=Path, required=True)
    p.add_argument("--per-update", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--dev-problems", type=Path, required=True, help="data/problems_canon_dev.jsonl (no item may come from these)")
    a = p.parse_args()
    with open(a.picker / "items.pkl", "rb") as f:
        picker = pickle.load(f)["train"]
    with open(a.reading / "items.pkl", "rb") as f:
        reading = pickle.load(f)["train"]
    updates = len(picker) // EPU
    if updates * EPU != len(picker):
        raise SystemExit(f"{len(picker)} picker items is not a whole number of updates of {EPU}")
    n = updates * a.per_update
    picked = random.Random(f"{SEED}:mix:{a.per_update}").sample(reading, n)
    dev = {json.loads(line)["task_id"] for line in open(a.dev_problems)}
    if {x.info["task_id"] for x in picked} & dev or {x.info["task_id"] for x in picker} & dev:
        raise SystemExit("an item comes from a dev problem")
    items = list(picker) + picked
    a.out.mkdir(parents=True, exist_ok=False)
    with open(a.out / "items.pkl", "wb") as f:
        pickle.dump({"train": items, "held": []}, f)
    sha = hashlib.sha256((a.out / "items.pkl").read_bytes()).hexdigest()
    (a.out / "prepared.json").write_text(json.dumps({"training_examples": len(items), "held_examples": 0, "items_sha256": sha,
                                                     "builder": "math/recipe/mix_packet.py"}, indent=1))
    rep = {"picker_packet": str(a.picker), "reading_packet": str(a.reading), "picker_items": len(picker), "reading_items": n,
           "updates": updates, "examples_per_update": EPU + a.per_update, "reading_share": a.per_update / (EPU + a.per_update),
           "reading_templates": dict(Counter(str(x.info["template"]) for x in picked)), "reading_problems": len({x.info["task_id"] for x in picked}),
           "seed": f"{SEED}:mix:{a.per_update}", "items_sha256": sha,
           "loss": "sft (picker: the label; reading: the 9B's sampled answer tokens)"}
    (a.out / "build.json").write_text(json.dumps(rep, indent=1))
    subprocess.run("sha256sum items.pkl prepared.json build.json > SHA256SUMS", shell=True, cwd=a.out, check=True)
    print(json.dumps(rep), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
