"""
Host side (2026-11-20): delete superseded recovery slots of the math EC2 runs on S3. The node mirrors its run folder every 10 min
without deletions, and the trainer keeps only its newest slot locally, so S3 accumulates every epoch_*_step_* folder (~4.5 GB each
with optimizer.pt); a reclaimed node would restore them all. Keeps the newest KEEP slots per AC_MODELS/<name>/ (by step), never touches
anything else (ckpt/, teacher_snapshots/, logs, the slot pointers); asserts per key that it is a strictly older slot
of that run under cluster/ec2/runs/ and never a final / epoch checkpoint, an init, or a compaction / sec35 object.

    python3 math_ec2_prune.py [--keep 2] [--dry] [RUN ...]       (default: every run under cluster/ec2/runs/)
"""
import argparse
import re
from collections import defaultdict

import boto3

BUCKET = "general-bucket-aln"
ROOT = "activation-context-data/pre_rebuttal_20261109/math/recipe/cluster/ec2/runs/"
SLOT = re.compile(r"^(?P<run>[^/]+)/sync/AC_MODELS/(?P<model>[^/]+)/epoch_(?P<epoch>\d+)_step_(?P<step>\d+)/")


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="*")
    p.add_argument("--keep", type=int, default=2)
    p.add_argument("--dry", action="store_true")
    a = p.parse_args()
    assert a.keep >= 1
    s3 = boto3.client("s3")
    slots = defaultdict(lambda: defaultdict(list))            # (run, model) -> slot prefix -> keys
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=ROOT):
        for obj in page.get("Contents", []):
            rel = obj["Key"][len(ROOT):]
            m = SLOT.match(rel)
            if m and (not a.runs or m["run"] in a.runs):
                slots[(m["run"], m["model"])][(int(m["epoch"]), int(m["step"]), m.group(0))].append(obj["Key"])
    total = 0
    for (run, model), by_slot in sorted(slots.items()):
        order = sorted(by_slot)
        drop = order[:-a.keep]
        keys = [k for s in drop for k in by_slot[s]]
        kept = {s[2] for s in order[-a.keep:]}
        for k in keys:                                        # guard (coordinator 2026-11-20): only superseded mid-run slots of math EC2 runs
            rel = k[len(ROOT):]
            m = SLOT.match(rel)
            assert k.startswith(ROOT) and m and m["run"] == run and m.group(0) not in kept, k
            assert not any(x in k for x in ("/ckpt/", "/init/", "compaction", "sec35", "completed_epoch", "teacher_snapshots", "/DONE")), k
            assert int(m["step"]) < order[-1][1] or int(m["epoch"]) < order[-1][0], k   # strictly older than the run's latest slot
        total += len(keys)
        print(f"{run}/{model}: {len(order)} slots, keep {[s[1] for s in order[-a.keep:]]}, delete {[s[1] for s in drop]} ({len(keys)} objects)")
        if not a.dry:
            for i in range(0, len(keys), 1000):
                s3.delete_objects(Bucket=BUCKET, Delete={"Objects": [{"Key": k} for k in keys[i:i + 1000]], "Quiet": True})
    print(f"{'would delete' if a.dry else 'deleted'} {total} objects")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
