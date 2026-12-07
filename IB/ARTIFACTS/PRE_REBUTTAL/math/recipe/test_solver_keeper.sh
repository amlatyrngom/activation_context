#!/bin/bash
# Math canonical TEST solver shard on its own EC2 spot node (2026-12-07; user authorized the held-out test). Spot-safe: (re)creates
# the node when it is gone and reruns devhard_launch.sh (the node job resumes from its S3 rollout snapshot) until the shard's S3
# DONE marker exists. One node per shard, 1 GPU, so no job shares a GPU.
#   test_solver_keeper.sh NODE SHARD        e.g. test_solver_keeper.sh tS0 0
cd /home/ubuntu/activation_context
NODE=$1; SHARD=$2; ID=tqa_math_canon_test_$SHARD
S3=s3://general-bucket-aln/activation-context-data/pre_rebuttal_20261109/math/dev_hard/ROLLOUTS/$ID
L=IB/TMP/PRE_REBUTTAL/math_test/logs; mkdir -p $L; LOG=$L/solver_keeper_$NODE.log
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
EXPECTED=$(( 3 * $(.venv/bin/python -I -c "import json,sys; print(len(json.load(open(sys.argv[1]))['sample']['deepmath']['task_ids']))" IB/TMP/PRE_REBUTTAL/math_recipe/dev_hard/$ID/sample.json) ))
ensure_node() {
  .venv/bin/sky ls 2>/dev/null | grep -q "^$NODE .* UP " && return 0
  for t in 1 2 3 4 5 6; do
    say "creating $NODE (attempt $t)"
    .venv/bin/python -m activation.cloud.sky setup --name $NODE --gpu rtx6000pro --spot --instance-type g7e.4xlarge >> $L/setup_$NODE.log 2>&1 && return 0
    sleep 300
  done; return 1
}
for a in 1 2 3 4 5 6 7 8; do
  aws s3 ls $S3/DONE > /dev/null 2>&1 && { say "$ID DONE on S3"; exit 0; }
  ensure_node || { say "cannot create $NODE; giving up"; exit 1; }
  say "$ID attempt $a on $NODE ($EXPECTED rows)"
  bash IB/ARTIFACTS/PRE_REBUTTAL/math/recipe/devhard_launch.sh $NODE $ID $EXPECTED >> $L/exec_$ID.log 2>&1
  say "$ID attempt $a exit $?"
done
aws s3 ls $S3/DONE > /dev/null 2>&1 && { say "$ID DONE on S3"; exit 0; }
say "$ID not done after 8 attempts"; exit 1
