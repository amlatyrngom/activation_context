"""
Math canonical split (2026-11-24; CANONICAL_SPLIT.md). One pool at difficulty >= 7, dev and test drawn i.i.d. from it (band-
stratified, by a seeded rule that never looks at k or any eval), disjoint by task id and normalised text, frozen before any eval.

    draw      (CPU, once; refuses to redraw) -> canonical/assignment.json + the fresh draws' sample.json files, one per split x shard
              (PAPER_TRAJ_QA-shaped, for devhard_launch.sh). Pool = the recipe's re-splittable triples at >= 7 (dev, dev_hard v1 / v2,
              picker draws v1a / v1b) + fresh untouched draws (bands 7 / 7.5 / 8: DRAW_LOW each; 8.5 and >= 9: every untouched one).
              Per band: seeded shuffle of the sorted ids, first TEST_FRAC -> test, next DEV_FRAC -> dev, rest -> train; the
              problems we hill-climbed on (HILL: old dev 200, dev_hard v1 / v2) go to dev or train only (dev : train = 15 : 35).
    finalize  (CPU, after every fresh triple is built into problems_devhard_canon_*.jsonl) -> data/canonical_splits.json: per split
              the eval lists (dev / test: every k in {1, 2} + a seeded sample of K0 / K3 problems at k = 0 / 3), the natural k mix
              (all problems assigned to the split, by band) for reweighting Overall, and train = the 1,500 locked problems + the train
              share of the pool (pickers use its k in {1, 2}).

    .venv/bin/python -I canonical_split.py draw
    .venv/bin/python -I canonical_split.py finalize
"""
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import canonical_pool as CP  # noqa: E402

OUT = CP.T / "canonical"
SEED = 20261124
DRAW_LOW = {"7": 2000, "7.5": 2000, "8": 2000}          # fresh draws per low band (mixed rate there is ~ 14 %)
TEST_FRAC, DEV_FRAC = 0.50, 0.15
SHARDS = 4                                               # solver shards per split (one per EC2 GPU)
K0 = {"dev": 100, "test": 300}
K3 = {"dev": 100, "test": 300}
HILL = ("dev", "devhard", "devhard_v2")                # old dev 200 + the 400 (dev_hard v1 / v2): hill-climbed on, never test
VERSION = 2                                              # v1 (sha 1dc0552f...) let them into test; superseded before any run
ROLE = "math canonical split (2026-11-24): fresh triples for the canonical dev / test / train; split = canonical/assignment.json"


def draw() -> int:
    tasks, text, dataset_id, locked, test_out, teacher, probs, taken, taken_text, used = CP.load_pool()
    assert not (OUT / "assignment.json").exists(), "the canonical assignment is frozen; never redrawn"
    resplit = sorted(t for t, (src, _) in probs.items() if t not in locked and CP.band(t) in CP.BANDS)
    untouched = defaultdict(list)
    seen = set()
    for t in sorted(tasks):
        b = CP.band(t)
        if b in CP.BANDS and t not in taken and text(t) not in taken_text and text(t) not in seen:
            seen.add(text(t)); untouched[b].append(t)
    fresh = []
    for b in CP.BANDS:
        pool = random.Random(f"{SEED}-draw-{b}").sample(untouched[b], len(untouched[b]))
        fresh += pool[:DRAW_LOW[b]] if b in DRAW_LOW else pool
    fresh = sorted(fresh)
    assert not set(fresh) & set(resplit)
    # disjointness: ids and texts vs locked train, dmext / dmhard, the teacher test, every excluded set; no text repeated in the pool
    pool_ids = resplit + fresh
    texts = [text(t) for t in pool_ids]
    assert len(set(texts)) == len(texts), "a repeated question text inside the pool"
    for name, ids in (("locked_train", locked), ("dmext_dmhard", test_out), ("teacher_test", teacher)):
        assert not set(pool_ids) & ids and not set(texts) & {text(t) for t in ids if t in tasks}, name
    assert not set(fresh) & used
    assignment = {}
    hill = lambda t: t in probs and probs[t][0] in HILL
    for b in CP.BANDS:
        # problems we hill-climbed on (recipe / arm choices made on their scores) never go to test: dev or train only, at the
        # dev : train ratio of the rest; every other problem of the band: TEST_FRAC / DEV_FRAC / rest
        ids = sorted(t for t in pool_ids if CP.band(t) == b and not hill(t))
        order = random.Random(f"{SEED}-split-{b}").sample(ids, len(ids))
        n_test, n_dev = round(TEST_FRAC * len(ids)), round(DEV_FRAC * len(ids))
        split_of = {t: "test" if i < n_test else "dev" if i < n_test + n_dev else "train" for i, t in enumerate(order)}
        ids = sorted(t for t in pool_ids if CP.band(t) == b and hill(t))
        order = random.Random(f"{SEED}-split-hill-{b}").sample(ids, len(ids))
        n_dev = round(DEV_FRAC / (1 - TEST_FRAC) * len(ids))
        split_of |= {t: "dev" if i < n_dev else "train" for i, t in enumerate(order)}
        for t, split in split_of.items():
            assignment[t] = {"split": split, "band": b, "source": probs[t][0] if t in probs else "fresh",
                             "k": probs[t][1] if t in probs else None}
    assert not any(hill(t) and a["split"] == "test" for t, a in assignment.items())
    samples = {}
    for split in ("dev", "train", "test"):
        ids = sorted(t for t in fresh if assignment[t]["split"] == split)
        ids = random.Random(f"{SEED}-shard-{split}").sample(ids, len(ids))
        for s in range(SHARDS):
            chunk = sorted(ids[s::SHARDS])
            sid = f"tqa_math_canon_{split}_{s}"
            folder = CP.D / sid
            folder.mkdir(parents=True, exist_ok=True)
            out = folder / "sample.json"
            assert not out.exists(), f"{out} exists; a frozen sample is never redrawn"
            doc = {"args": {"seed": SEED, "split": split, "shard": s, "of": SHARDS}, "role": ROLE,
                   "sha256": {"deepmath": hashlib.sha256("\n".join(chunk).encode()).hexdigest()},
                   "difficulty": dict(sorted(Counter(CP.band(t) for t in chunk).items())),
                   "sample": {"deepmath": {"dataset_id": dataset_id, "pool": len(tasks), "task_ids": chunk,
                                           "loader_kwargs": {"min_difficulty": 6}, "max_examples": 10 ** 6}}}
            out.write_text(json.dumps(doc, indent=1))
            samples[sid] = {"problems": len(chunk), "rows": 3 * len(chunk), "sha256": doc["sha256"]["deepmath"]}
    OUT.mkdir(parents=True, exist_ok=True)
    body = json.dumps(assignment, sort_keys=True)
    doc = {"version": VERSION, "hill_sources": HILL, "seed": SEED, "test_frac": TEST_FRAC, "dev_frac": DEV_FRAC, "draw_low": DRAW_LOW, "k0": K0, "k3": K3,
           "sha256": hashlib.sha256(body.encode()).hexdigest(), "samples": samples, "assignment": assignment}
    (OUT / "assignment.json").write_text(json.dumps(doc, indent=1))
    summ = defaultdict(lambda: defaultdict(Counter))
    for t, a in assignment.items():
        summ[a["split"]][a["band"]]["fresh" if a["source"] == "fresh" else f"k{a['k']}"] += 1
    print(json.dumps({"assignment_sha256": doc["sha256"], "pool": len(pool_ids), "fresh": len(fresh), "resplit": len(resplit),
                      "by_split": {s: {b: dict(v) for b, v in sorted(summ[s].items(), key=lambda x: float(x[0]))} for s in summ},
                      "samples": samples}, indent=1))
    return 0


def finalize() -> int:
    doc = json.loads((OUT / "assignment.json").read_text())
    assert hashlib.sha256(json.dumps(doc["assignment"], sort_keys=True).encode()).hexdigest() == doc["sha256"]
    k_of = {}
    for path in sorted((CP.T / "data").glob("problems_*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            k_of.setdefault(r["task_id"], (r["k"], path.name))
    missing = [t for t in doc["assignment"] if t not in k_of]
    assert not missing, f"{len(missing)} pool problems without triples"
    splits = json.loads((CP.T / "data/splits.json").read_text())
    out = {"assignment_sha256": doc["sha256"], "splits": {}}
    for split in ("dev", "test"):
        ids = sorted(t for t, a in doc["assignment"].items() if a["split"] == split)
        mixed = [t for t in ids if k_of[t][0] in (1, 2)]
        pick = {}
        for k, n in ((0, doc["k0"][split]), (3, doc["k3"][split])):
            pool = sorted(t for t in ids if k_of[t][0] == k)
            pick[k] = sorted(random.Random(f"{SEED}-{split}-k{k}").sample(pool, min(n, len(pool))))
        natural = defaultdict(Counter)
        for t in ids:
            natural[doc["assignment"][t]["band"]][k_of[t][0]] += 1
        out["splits"][split] = {"eval": sorted(mixed + pick[0] + pick[3]), "mixed": len(mixed), "k0": len(pick[0]), "k3": len(pick[3]),
                                "assigned": len(ids), "natural_k": {b: dict(sorted(v.items())) for b, v in natural.items()},
                                "natural_k_all": dict(sorted(Counter(k_of[t][0] for t in ids).items()))}
    train = sorted(set(splits["train"]) | {t for t, a in doc["assignment"].items() if a["split"] == "train"})
    out["splits"]["train"] = {"problems": train, "mixed": sum(k_of[t][0] in (1, 2) for t in train if t in k_of), "n": len(train)}
    path = CP.T / "data/canonical_splits.json"
    assert not path.exists(), f"{path} exists; the canonical split is frozen"
    path.write_text(json.dumps(out, indent=1))
    print(json.dumps({s: {k: v for k, v in d.items() if k not in ("eval", "problems")} for s, d in out["splits"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit({"draw": draw, "finalize": finalize}[sys.argv[1]]())
