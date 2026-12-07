"""
Math canonical TEST leakage asserts (2026-12-07, CPU on this host, before any test eval). Every problem assigned to test
(canonical/assignment.json, split "test"; the eval set is a subset) is checked by task id and by normalised question text
(build_data.norm_question, the rule of every split assert) against the problems behind:
  (a) the picker training items: packets m_pick_{ac,full,res}_canon (the canonical train split, every trained picker arm);
  (b) R_math_lcrec_final's reconstruction material: packet m_lcrec_v1;
  (c) the reading-stage packet of P3 (M_rd_fixed -> M_pk_rd_fixed_canon): m_read_fixed_v1.
Packet task ids come from item.info["task_id"]; their question texts from the problem records that built them (every
data/problems_*.jsonl; a packet task without a record fails the check). Also checked: the test eval set (canonical_test.json) is
inside the test assignment, and canonical_train.json's problems vs test. Writes the counts as JSON; exit 1 on any overlap.

    .venv/bin/python -I test_leakage.py OUT_JSON
"""
import json
import pickle
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import build_data as B  # noqa: E402

M = HERE.parents[4] / "IB/TMP/PRE_REBUTTAL/math_recipe"
PACKETS = {"(a) picker train, compressed: m_pick_ac_canon": "m_pick_ac_canon",
           "(a) picker train, full runs: m_pick_full_canon": "m_pick_full_canon",
           "(a) picker train, results only: m_pick_res_canon": "m_pick_res_canon",
           "(b) reconstruction (R_math_lcrec_final): m_lcrec_v1": "m_lcrec_v1",
           "(c) reading stage, fixed questions (P3): m_read_fixed_v1": "m_read_fixed_v1"}


def text_of(record: dict) -> str:
    return B.norm_question({"agent_config": {"dataset_task": record["dataset_task"]}})


def main() -> int:
    out = Path(sys.argv[1])
    texts = {}
    for path in sorted((M / "data").glob("problems_*.jsonl")):
        for line in open(path):
            r = json.loads(line)
            t = text_of(r)
            assert texts.setdefault(r["task_id"], t) == t, f"{r['task_id']}: two texts"
    doc = json.loads((M / "canonical/assignment.json").read_text())
    test = sorted(t for t, a in doc["assignment"].items() if a["split"] == "test")
    missing = [t for t in test if t not in texts]
    assert not missing, f"{len(missing)} test problems without a record"
    test_ids, test_texts = set(test), {texts[t] for t in test}
    evalset = json.loads((M / "data/canonical_test.json").read_text())["eval"]
    train = json.loads((M / "data/canonical_train.json").read_text())["problems"]
    report = {"assignment_sha256": doc["sha256"], "test_assigned": len(test), "test_eval_set": len(evalset),
              "eval_set_outside_test_assignment": len(set(evalset) - test_ids), "test_distinct_texts": len(test_texts),
              "canonical_train_problems": {"problems": len(train), "id_overlap": len(set(train) & test_ids),
                                           "text_overlap": len({texts[t] for t in train} & test_texts)},
              "packets": {}}
    ok = report["eval_set_outside_test_assignment"] == 0 and report["canonical_train_problems"]["id_overlap"] == 0 \
        and report["canonical_train_problems"]["text_overlap"] == 0
    for name, packet in PACKETS.items():
        with open(M / "packets" / packet / "items.pkl", "rb") as handle:
            d = pickle.load(handle)
        items = [x for v in (d.values() if isinstance(d, dict) else [d]) for x in v]
        ids = {it.info["task_id"] for it in items}
        no_record = sorted(ids - set(texts))
        row = {"items": len(items), "problems": len(ids), "without_record": len(no_record),
               "id_overlap": len(ids & test_ids), "text_overlap": len({texts[t] for t in ids if t in texts} & test_texts)}
        report["packets"][name] = row
        ok &= row["without_record"] == 0 and row["id_overlap"] == 0 and row["text_overlap"] == 0
        print(name, json.dumps(row), flush=True)
        del d, items
    report["all_zero"] = ok
    out.write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
