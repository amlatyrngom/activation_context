#!/bin/bash
# dev-206 evals on a second eval node, dvB (2026-11-20). dev-75 (3 seeds) resolves only ~5-pt trends (same-checkpoint reruns varied by
# up to 7 pts overall, 21 at P75), so the final comparisons go to dev-206: stage 2 vs stage 1 (S2M final vs Mfin, at 1/10) and AC vs
# full / none / summary. dvA's scheduler skips the dev-206 baselines while $AE/d206_on_dvB exists.
#   d206_queue.sh            waits until s2mf is gone (EC2 cap 4: dvB replaces s2mf), then runs the jobs in order on dvB
# Jobs run one at a time through eval_keeper.sh (spot-safe, resumes from S3); after each job, saved_tensors of S3-done caches are
# dropped on the node (as eval_scheduler.sh's clean_node).
cd /home/ubuntu/activation_context
NODE=dvB
AE=IB/ARTIFACTS/PRE_REBUTTAL/compaction/agent_eval
S3E=s3://general-bucket-aln/activation-context-data/pre_rebuttal_20261109/compaction/agent_eval_dev75/ROLLOUTS
L=IB/TMP/PRE_REBUTTAL/cmp_agent_eval; LOG=$L/d206_queue_$NODE.log
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
S2M=S2_ce_Mfin_r10_c20_s012; M=S1_tv_kl_both_c162024_s012
JOBS=()
for s in 2 3 4; do
  JOBS+=("prefixes_dev9_206 d206S2Mfin_s$s ac_2000 40 $S2M $s" "prefixes_dev9_206 d206Mfin_s$s ac_2000 40 $M $s")
done
# baselines last: dvA started d206base_s3 at 04:20Z before this queue existed; by the time dvB gets here it is done or resumable
JOBS+=("prefixes_dev9_206 d206base_s3 full,none,summary_write,summary 40 - 3" "prefixes_dev9_206 d206base_s4 full,none,summary_write,summary 40 - 4")
clean_node() { local d n=0
  for d in $(timeout 120 ssh -o ConnectTimeout=20 $NODE 'ls /root/activation_artifacts/SYNC/ROLLOUTS' 2>/dev/null); do
    aws s3 ls $S3E/$d/DONE > /dev/null 2>&1 && aws s3 ls $S3E/$d/rollouts.jsonl > /dev/null 2>&1 || continue
    timeout 300 ssh -o ConnectTimeout=20 $NODE "rm -rf /root/activation_artifacts/SYNC/ROLLOUTS/$d/saved_tensors" 2>/dev/null && n=$((n+1))
  done
  say "clean_node: $n S3-done dirs; $(timeout 60 ssh -o ConnectTimeout=20 $NODE 'df -h / | tail -1' 2>/dev/null)"; }
say "queue start; waiting for s2mf to be gone"
while .venv/bin/sky ls 2>/dev/null | grep -q "^s2mf "; do sleep 300; done
say "s2mf gone; ${#JOBS[@]} jobs"
for job in "${JOBS[@]}"; do
  say "job: $job"
  bash $AE/eval_keeper.sh $NODE "$job"
  clean_node
done
say "queue finished"
