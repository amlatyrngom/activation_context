#!/bin/bash
# C5 test on eval-200 (2026-12-07, user-authorized; AGENT_EVAL_TEST200.md): one node's job list, run through d206_queue2.sh
# (eval_keeper.sh, spot-safe, resumes from S3) only after the leakage gate file exists (0 eval-200 tasks in the lcrec /
# stage-1 / stage-2 training packets, checked by ../test200_leakage.py).
#   t200_queue.sh NODE JOBS_FILE
cd /home/ubuntu/activation_context
GATE=IB/TMP/PRE_REBUTTAL/cmp_test200/LEAKAGE_OK
until [ -f $GATE ]; do sleep 60; done
exec bash IB/ARTIFACTS/PRE_REBUTTAL/compaction/agent_eval/d206_queue2.sh $1 none-cluster-t200 $2
