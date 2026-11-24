"""
Math canonical split (2026-11-24), step 1 on CPU: count the DeepMath pool at difficulty >= 7 by band, for the canonical dev / test /
train split (CANONICAL_SPLIT.md).

Categories per band:
  * locked_train   the recipe's 1,500 stage-1 training problems (M_s1_r10_final saw them): stay in train; their triples, by k;
  * resplit        problems with the recipe's 9B solver triples outside train: dev (tqa_dev_solve_v1), dev_hard v1 / v2 and the
                   picker draws v1a / v1b (no frozen model saw them; every picker is retrained); by k;
  * test_out       dmext / dmhard (secondary test; never train; not re-split);
  * untouched      in no split, no recipe sample and no excluded set (make_dev_hard.py's exclusion list, the same --used /
                   --used-ids files as dev_hard v2, plus v2, v1a, v1b): fresh draws for the solver;
  * used_elsewhere the rest (other trajectory-QA samples etc.): not drawn (kept out, as for dev_hard).

    .venv/bin/python -I IB/ARTIFACTS/PRE_REBUTTAL/math/recipe/canonical_pool.py > IB/TMP/PRE_REBUTTAL/math_recipe/canonical/pool_counts.json
"""
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))
T = ROOT / "IB/TMP/PRE_REBUTTAL/math_recipe"
D = T / "dev_hard"
BANDS = ("7", "7.5", "8", "8.5", "9", "9.5", "10")


def norm(text: str) -> str:
    return re.sub(r"\W+", " ", text.lower()).strip()


def band(task_id: str) -> str:
    d = task_id.split("-")[0][1:]
    return d


def load_pool():
    """(tasks, text, dataset_id, locked, test_out, teacher, probs {task: (source, k)}, taken ids, taken texts)."""
    from activation.dataset.loaders import DeepMathDataset
    deepmath = DeepMathDataset.load(None, 10 ** 6, seed=0, min_difficulty=6.0)
    tasks = deepmath.scorable_tasks
    text = lambda t: norm(tasks[t].task_datum.get("question") or tasks[t].agent_prompt)
    splits = json.loads((T / "data/splits.json").read_text())
    args = json.loads((D / "tqa_math_dev_hard_v2/sample.json").read_text())["args"]
    used = set(random.Random(args["at3_seed"]).sample(sorted(tasks), 100))
    for path in args["used"] + [str(D.relative_to(ROOT) / f"{x}/sample.json") for x in
                                ("tqa_math_dev_hard_v2", "tqa_math_pick_train_v1a", "tqa_math_pick_train_v1b")]:
        for entry in json.load(open(ROOT / path))["sample"].values():
            if entry["dataset_id"] == deepmath.dataset_id:
                used |= set(entry["task_ids"])
    for path in args["used_ids"]:
        used |= {line.strip() for line in open(ROOT / path) if line.strip()}
    teacher = {json.loads(line)["task_id"] for line in open(ROOT / args["teacher_prompts"]) if line.strip()}
    locked = set(splits["train"])
    test_out = set(splits["test"]["dmext"]) | set(splits["test"]["dmhard"])
    probs = {}
    for name in ("train", "dev", "devhard", "devhard_v2", "devhard_pick_a", "devhard_pick_b"):
        for line in open(T / f"data/problems_{name}.jsonl"):
            r = json.loads(line)
            probs[r["task_id"]] = (name, r["k"])
    assert locked <= set(probs) and teacher <= locked
    taken = locked | test_out | set(probs) | used | teacher
    taken_text = {text(t) for t in taken if t in tasks}
    return tasks, text, deepmath.dataset_id, locked, test_out, teacher, probs, taken, taken_text, used


def main() -> int:
    tasks, text, _, locked, test_out, teacher, probs, taken, taken_text, used = load_pool()
    out = defaultdict(lambda: defaultdict(Counter))
    for t, (name, k) in probs.items():
        if band(t) in BANDS:
            cat = "locked_train" if t in locked else "resplit"
            out[band(t)][cat][f"k{k}"] += 1
            out[band(t)][cat]["all"] += 1
            if cat == "resplit":
                out[band(t)]["resplit_by_source"][name] += 1
    for t in test_out:
        if band(t) in BANDS:
            out[band(t)]["test_out"]["all"] += 1
    seen = set()
    for t in sorted(tasks):
        b = band(t)
        if b not in BANDS or t in taken:
            continue
        if text(t) in taken_text or text(t) in seen:
            out[b]["used_elsewhere"]["text_dup"] += 1
            continue
        seen.add(text(t))
        out[b]["untouched"]["all"] += 1
    for t in used - locked - test_out - set(probs):
        if t in tasks and band(t) in BANDS:
            out[band(t)]["used_elsewhere"]["all"] += 1
    doc = {"pool": len(tasks), "bands": {b: {c: dict(v) for c, v in out[b].items()} for b in BANDS}}
    print(json.dumps(doc, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
