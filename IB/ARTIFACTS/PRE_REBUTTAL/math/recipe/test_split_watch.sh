#!/bin/bash
# Math canonical TEST (2026-12-07): the untuned full-runs picker split. ORCD job ct_pk0_full (32091762) scores the frozen
# full_canon_test.pkl in file order (checked: its picks are exactly the pkl's first items, in order); EC2 tS1 scores items[K:]
# (ct_pk0_full_tail). This watcher cancels the ORCD job by id once its picks reach K - 96: picker_score appends whole chunks of 48 in
# order, so the chunk in flight then ends below K and no item is ever scored twice. Items below K that the cancelled job had not
# written (at most two chunks) are scored by one more EC2 job (ct_pk0_full_gap). Guarded ORCD access only (exit 97: stop).
#   test_split_watch.sh        (log IB/TMP/PRE_REBUTTAL/math_test/logs/split_watch.log)
cd /home/ubuntu/activation_context
source IB/ARTIFACTS/PRE_REBUTTAL/sec35/jobs/cluster_lib.sh   # first: it sets its own S3 (sec35), which the S3 below must override
T=IB/TMP/PRE_REBUTTAL/math_test; D=$T/split_pk0_full; LOG=$T/logs/split_watch.log
J=32091762; W=/home/ngom/orcd/scratch/activation/math1; K=$(.venv/bin/python -I -c "import json,sys; print(json.load(open(sys.argv[1]))['K'])" $D/split.json)
S3=s3://general-bucket-aln/activation-context-data/pre_rebuttal_20261109/math/recipe/packets/picker_ct_gap
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
cluster orcd
say "watching ORCD $J; cancel at picks >= $((K - 96)) (K $K)"
while :; do
  n=$(remote 60 "wc -l < $W/eval/ct_pk0_full/picks.jsonl"); rc=$?
  [ $rc = 97 ] && { say "ORCD connection down (97): stop"; exit 97; }
  if [ $rc = 0 ] && [ -n "$n" ] && [ "$n" -ge $((K - 96)) ]; then
    q=$(remote 60 "squeue -h -j $J -u ngom -o '%i %j'"); [ $? = 97 ] && { say "ORCD down (97)"; exit 97; }
    if grep -q "^$J ct_pk0_full$" <<<"$q"; then remote 60 "scancel $J"; say "picks $n: scancel $J (ours, ct_pk0_full)"; else say "picks $n: $J not in squeue ($q)"; fi
    break
  fi
  sleep 20
done
for t in 1 2 3 4 5 6; do sleep 30; q=$(remote 60 "squeue -h -j $J -o '%i'" 2>/dev/null); [ -z "$q" ] && break; done
[ -z "$q" ] || { say "$J still listed after cancel: stop, check by hand"; exit 1; }
sleep 30
mkdir -p IB/TMP/PRE_REBUTTAL/math_recipe/cluster/orcd/eval/ct_pk0_full
xfer -a --exclude '*cache*' $H:$W/eval/ct_pk0_full/ IB/TMP/PRE_REBUTTAL/math_recipe/cluster/orcd/eval/ct_pk0_full/ || { say "pull failed"; exit 1; }
say "pulled ORCD ct_pk0_full ($(wc -l < IB/TMP/PRE_REBUTTAL/math_recipe/cluster/orcd/eval/ct_pk0_full/picks.jsonl) lines)"
# the gap: items[:K] the ORCD part lacks (and a hard stop if it wrote anything at or past K)
.venv/bin/python -I - $D IB/TMP/PRE_REBUTTAL/math_recipe/cluster/orcd/eval/ct_pk0_full/picks.jsonl >> $LOG 2>&1 <<'EOF' || { say "gap build failed"; exit 1; }
import hashlib, json, pickle, sys
sys.path[:0] = ["/home/ubuntu/activation_context", "/home/ubuntu/activation_context/IB/ARTIFACTS/PRE_REBUTTAL/math/recipe"]
from pathlib import Path
D, picks = Path(sys.argv[1]), Path(sys.argv[2])
K = json.loads((D / "split.json").read_text())["K"]
order = json.loads((D / "order.json").read_text())
got = [json.loads(l)["item_id"] for l in open(picks) if l.strip()]
assert len(got) == len(set(got)), "duplicate rows in the ORCD part"
assert not set(got) & set(order[K:]), "the ORCD part wrote items at or past K"
gap = [i for i in order[:K] if i not in set(got)]
print(f"ORCD part {len(got)} items, gap {len(gap)}")
(D / "gap.json").write_text(json.dumps(gap))
if gap:
    items = pickle.load(open("/home/ubuntu/activation_context/IB/TMP/PRE_REBUTTAL/math_recipe/data/picker_v1/full_canon_test.pkl", "rb"))["items"]
    want = set(gap); sub = [i for i in items if i.item_id in want]
    (D / "picker_ct_gap").mkdir(exist_ok=True)
    out = D / "picker_ct_gap/full_canon_test_gap.pkl"
    with open(out, "wb") as f:
        pickle.dump({"items": sub}, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(D / "picker_ct_gap/SHA256SUMS", "w") as f:
        f.write(hashlib.sha256(out.read_bytes()).hexdigest() + "  full_canon_test_gap.pkl\n")
EOF
GAP=$(.venv/bin/python -I -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" $D/gap.json)
[ "$GAP" = 0 ] && { date -u +%FT%TZ > $T/SPLIT_NO_GAP; say "no gap"; exit 0; }
aws s3 cp --quiet $D/picker_ct_gap/full_canon_test_gap.pkl $S3/full_canon_test_gap.pkl && aws s3 cp --quiet $D/picker_ct_gap/SHA256SUMS $S3/SHA256SUMS || { say "gap upload failed"; exit 1; }
LINE="eval ct_pk0_full_gap panel:picker_v1,panel:picker_ct_gap,init:M_s1_r10_final -- MATH_PICK_ZERO=1 pick ct_pk0_full_gap init/M_s1_r10_final ../picker_ct_gap/full_canon_test_gap"
F=IB/ARTIFACTS/PRE_REBUTTAL/math/recipe/test_jobs/ec2_gap.txt; echo "$LINE" > $F
# its own queue on tS1 once tS1's queue (the tail job) has finished (own packet folder picker_ct_gap, so the node fetches it fresh)
while ps -eo args | grep -q "^bash IB/ARTIFACTS/PRE_REBUTTAL/math/recipe/test_ec2_queue.sh tS1 "; do sleep 60; done
say "gap: $GAP items -> ct_pk0_full_gap on tS1"
exec bash IB/ARTIFACTS/PRE_REBUTTAL/math/recipe/test_ec2_queue.sh tS1 $F
