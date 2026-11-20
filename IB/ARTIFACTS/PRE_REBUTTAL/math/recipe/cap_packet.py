"""
Arm L9 (2026-11-20, CPU, this host): a training packet with every item over CAP total encoder tokens dropped (the 9B encoder runs out of
memory on a 96 GB RTX PRO 6000 above ~41k tokens per item; coordinator: cap stage-1/2 training items at 40,960, eval uncapped).
Items keep their order and content; only the dropped ones leave. Writes OUT/{items.pkl, prepared.json, build.json, SHA256SUMS}
(build.json = the source's report + "cap": dropped counts overall, by k and among the k = 0/1/2 focus problems).

    .venv/bin/python cap_packet.py SRC_PACKET OUT_PACKET [--cap 40960]
"""
import argparse
import hashlib
import json
import pickle
from collections import Counter
from pathlib import Path


def total(item) -> int:
    s = item.info["side_tokens"]
    return sum(s) if isinstance(s, list) else int(s)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--cap", type=int, default=40_960)
    a = p.parse_args()
    if a.out.exists():
        raise SystemExit(f"{a.out} exists")
    data = pickle.load(open(a.src / "items.pkl", "rb"))
    assert not data.get("held"), "packets with held items are not handled"
    items = data["train"]
    keep = [i for i in items if total(i) <= a.cap]
    drop = [i for i in items if total(i) > a.cap]
    k_of = lambda i: i.info.get("k")
    focus = [i for i in items if k_of(i) in (0, 1, 2)]
    focus_drop = [i for i in drop if k_of(i) in (0, 1, 2)]
    probs = lambda xs: len({i.info["task_id"] for i in xs})
    gone = {i.info["task_id"] for i in drop} - {i.info["task_id"] for i in keep}
    cap = {"cap_total_encoder_tokens": a.cap, "source": a.src.name, "items_before": len(items), "items_after": len(keep),
           "dropped": len(drop), "dropped_share": len(drop) / len(items),
           "dropped_by_k": dict(sorted(Counter(str(k_of(i)) for i in drop).items())),
           "items_by_k": dict(sorted(Counter(str(k_of(i)) for i in items).items())),
           "focus_k012_items": len(focus), "focus_k012_dropped": len(focus_drop),
           "focus_k012_dropped_share": len(focus_drop) / max(1, len(focus)),
           "problems_before": probs(items), "problems_with_a_dropped_item": probs(drop), "problems_lost_entirely": len(gone),
           "focus_k012_problems": probs(focus), "focus_k012_problems_with_a_dropped_item": probs(focus_drop)}
    a.out.mkdir(parents=True)
    with open(a.out / "items.pkl", "wb") as f:
        pickle.dump({"train": keep, "held": []}, f, protocol=pickle.HIGHEST_PROTOCOL)
    sha = hashlib.sha256((a.out / "items.pkl").read_bytes()).hexdigest()
    report = json.loads((a.src / "build.json").read_text())
    updates = len(keep) // 8
    report.update({"items": len(keep), "items_sha256": sha, "updates_per_pass": updates, "leftover_items": len(keep) - 8 * updates, "cap": cap})
    prepared = json.loads((a.src / "prepared.json").read_text())
    prepared.update({"training_examples": len(keep), "items_sha256": sha, "builder": prepared["builder"] + f" + cap_packet.py --cap {a.cap}"})
    (a.out / "prepared.json").write_text(json.dumps(prepared, indent=1))
    (a.out / "build.json").write_text(json.dumps(report, indent=1))
    sums = [f"{hashlib.sha256((a.out / n).read_bytes()).hexdigest()}  {n}" for n in ("build.json", "items.pkl", "prepared.json")]
    (a.out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    print(json.dumps(cap, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
