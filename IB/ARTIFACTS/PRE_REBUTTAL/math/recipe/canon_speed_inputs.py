"""
Math canonical split (2026-11-24): the fixed problem sample for the speed pass (CANONICAL_SPLIT.md "Speed"): a seeded N of the split's
common eval problems (eval list minus the 72k-guard drops, i.e. problems present in every picker arm's items), copied verbatim from the
eval inputs (full / results, and results + summary). Every speed row runs on these problems, one request at a time.

    .venv/bin/python -I canon_speed_inputs.py dev [N=30]
      -> data/eval_inputs_canon_<split>_speed.jsonl, data/eval_inputs_canon_<split>_sumres_speed.jsonl (+ .sha256), data/speed_<split>.json
"""
import hashlib
import json
import pickle
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
M = HERE.parents[4] / "IB/TMP/PRE_REBUTTAL/math_recipe"
SEED = "20261124-speed"


def main() -> int:
    split, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 30
    D = M / "data"
    common = None
    for arm in ("full", "res", "ac"):
        items = pickle.load(open(D / f"picker_v1/{arm}_canon_{split}.pkl", "rb"))["items"]
        tasks = {i.info["task_id"] for i in items}
        common = tasks if common is None else common & tasks
    pick = sorted(random.Random(SEED).sample(sorted(common), n))
    out = {}
    for src, dst in ((f"eval_inputs_canon_{split}.jsonl", f"eval_inputs_canon_{split}_speed.jsonl"),
                     (f"eval_inputs_canon_{split}_sumres.jsonl", f"eval_inputs_canon_{split}_sumres_speed.jsonl")):
        rows = [line for line in open(D / src) if json.loads(line)["task_id"] in set(pick)]
        assert len(rows) == n, (src, len(rows))
        path = D / dst
        assert not path.exists(), f"{path} exists; never rewritten"
        path.write_text("".join(rows))
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        (D / (dst + ".sha256")).write_text(f"{sha}  {dst}\n")
        out[dst] = sha
    doc = {"split": split, "seed": SEED, "n": n, "common": len(common), "tasks": pick, "sha256": out}
    (D / f"speed_{split}.json").write_text(json.dumps(doc, indent=1))
    print(json.dumps({k: v for k, v in doc.items() if k != "tasks"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
