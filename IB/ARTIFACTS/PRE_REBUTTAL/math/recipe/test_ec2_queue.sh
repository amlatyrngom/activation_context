#!/bin/bash
# Math canonical TEST (2026-12-07): a spot-safe FIFO queue of math_job.sh jobs on one EC2 node (one job at a time = one job per GPU).
# Each job runs through math_ec2_launch.sh (the node restores its output folder from S3, so a rerun after a spot reclaim resumes:
# math_eval skips ids already written, picker_score skips scored items). The host writes DONE_HOST into the job's S3 folder when the
# job exits 0; a job with that marker is skipped. A lost node is set up again (g7e.4xlarge spot).
#   test_ec2_queue.sh NODE JOBS_FILE
# JOBS_FILE lines:   WAIT <marker file under IB/TMP/PRE_REBUTTAL/math_test/>      (blocks until it exists)
#                    <KIND> <NAME> <FETCH> -- <math_job.sh arguments>               (as math_ec2_launch.sh; '#' = comment)
cd /home/ubuntu/activation_context
NODE=$1; JOBS=$2; BUNDLE=math_code_v15
T=IB/TMP/PRE_REBUTTAL/math_test; L=$T/logs; mkdir -p $L; LOG=$L/ec2_queue_$NODE.log
S3=s3://general-bucket-aln/activation-context-data/pre_rebuttal_20261109/math/recipe/cluster/ec2
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
ensure_node() {
  .venv/bin/sky ls 2>/dev/null | grep -q "^$NODE .* UP " && return 0
  for t in 1 2 3 4 5 6; do
    say "creating $NODE (attempt $t)"
    .venv/bin/python -m activation.cloud.sky setup --name $NODE --gpu rtx6000pro --spot --instance-type g7e.4xlarge >> $L/setup_$NODE.log 2>&1 && return 0
    sleep 300
  done; return 1
}
say "queue start ($JOBS)"
while read -r line <&3; do
  [ -z "$line" ] && continue; [ "${line:0:1}" = "#" ] && continue
  if [ "${line%% *}" = WAIT ]; then m=${line#WAIT }; say "waiting for $m"; until [ -f $T/$m ]; do sleep 60; done; say "$m present"; continue; fi
  read -r KIND NAME FETCH _ ARGS <<< "$line"
  for a in 1 2 3 4 5 6 7 8; do
    aws s3 ls $S3/$KIND/$NAME/DONE_HOST > /dev/null 2>&1 && { say "$KIND/$NAME DONE"; break; }
    ensure_node || { say "cannot create $NODE; giving up"; exit 1; }
    say "$KIND/$NAME attempt $a on $NODE: $ARGS"
    bash IB/ARTIFACTS/PRE_REBUTTAL/math/recipe/math_ec2_launch.sh $NODE $BUNDLE $KIND $NAME $FETCH -- $ARGS >> $L/exec_${NAME}.log 2>&1
    RC=$?; say "$KIND/$NAME attempt $a exit $RC"
    if [ $RC = 0 ] && grep -q "\[math ec2 $KIND/$NAME\] exit 0" $L/exec_${NAME}.log; then
      date -u +%FT%TZ | aws s3 cp --quiet - $S3/$KIND/$NAME/DONE_HOST; say "$KIND/$NAME DONE"; break; fi
    sleep 60
  done
done 3< $JOBS
say "queue finished"
