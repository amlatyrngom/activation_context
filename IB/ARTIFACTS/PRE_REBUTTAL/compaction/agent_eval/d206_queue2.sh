#!/bin/bash
# Generic dev-206 queue on an extra eval node (2026-11-20; d206_queue.sh is the dvB instance with its jobs inline).
#   d206_queue2.sh NODE WAIT_GONE JOBS_FILE
# Waits until the Sky cluster WAIT_GONE no longer exists (EC2 cap 4: NODE replaces it), then runs each line of JOBS_FILE
# ("DEVSET TAG VARIANTS AGENTS PAIR SEED"; "#" comments) through eval_keeper.sh, one at a time, spot-safe; after each job, drops
# saved_tensors of S3-done caches on the node. Before a job it waits while the PAIR's ckpt/final/meta.json is missing on S3
# (a run that is still training is queued, not skipped).
cd /home/ubuntu/activation_context
NODE=$1; WAIT_GONE=$2; JOBS_FILE=$3
AE=IB/ARTIFACTS/PRE_REBUTTAL/compaction/agent_eval
S3E=s3://general-bucket-aln/activation-context-data/pre_rebuttal_20261109/compaction/agent_eval_dev75/ROLLOUTS
S3R=s3://general-bucket-aln/activation-context-data/pre_rebuttal_20261109/compaction/stage1/runs
L=IB/TMP/PRE_REBUTTAL/cmp_agent_eval; LOG=$L/d206_queue_$NODE.log
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
clean_node() { local d n=0
  for d in $(timeout 120 ssh -n -o ConnectTimeout=20 $NODE 'ls /root/activation_artifacts/SYNC/ROLLOUTS' 2>/dev/null); do
    aws s3 ls $S3E/$d/DONE > /dev/null 2>&1 && aws s3 ls $S3E/$d/rollouts.jsonl > /dev/null 2>&1 || continue
    timeout 300 ssh -n -o ConnectTimeout=20 $NODE "rm -rf /root/activation_artifacts/SYNC/ROLLOUTS/$d/saved_tensors" 2>/dev/null && n=$((n+1))
  done
  say "clean_node: $n S3-done dirs; $(timeout 60 ssh -n -o ConnectTimeout=20 $NODE 'df -h / | tail -1' 2>/dev/null)"; }
say "queue start ($JOBS_FILE); waiting for $WAIT_GONE to be gone"
while .venv/bin/sky ls 2>/dev/null | grep -q "^$WAIT_GONE "; do sleep 300; done
say "$WAIT_GONE gone"
while read -r job <&3; do
  [ -z "$job" ] && continue; [ "${job:0:1}" = "#" ] && continue
  read -r _ _ _ _ PAIR _ <<< "$job"
  if [ "$PAIR" != "-" ]; then
    until aws s3 ls $S3R/$PAIR/sync/ckpt/final/meta.json > /dev/null 2>&1; do sleep 600; done
  fi
  say "job: $job"
  bash $AE/eval_keeper.sh $NODE "$job" < /dev/null
  clean_node
done 3< $JOBS_FILE   # fd 3: ssh / aws in the loop body read stdin and would eat the job list (bug, 2026-11-20)
say "queue finished"
