#!/bin/bash
# C5 held-out TEST (2026-12-07): once every eval-200 cache has its S3 DONE marker, pull the rollouts (own folder; parsed by report.py
# under python -I) and write AGENT_EVAL_TEST200.md (+ JSON) with dev-206 alongside. Log IB/TMP/PRE_REBUTTAL/cmp_test200/finish.log.
cd /home/ubuntu/activation_context
S3=s3://general-bucket-aln/activation-context-data/pre_rebuttal_20261109/compaction/agent_eval_dev75/ROLLOUTS
T=IB/TMP/PRE_REBUTTAL/cmp_test200; DL=$T/dl; LOG=$T/finish.log
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
C=(); for s in 2 3 4; do C+=(t200base_s${s}_full t200base_s${s}_none t200base_s${s}_summary_write t200base_s${s}_summary t200R10_s${s}_ac_2000 t200R5_s${s}_ac_4000); done
say "waiting for ${#C[@]} DONE markers"
for c in "${C[@]}"; do until aws s3 ls $S3/$c/DONE > /dev/null 2>&1; do sleep 120; done; say "$c DONE"; done
for c in "${C[@]}"; do aws s3 cp --quiet $S3/$c/rollouts.jsonl $DL/$c/rollouts.jsonl || { say "pull $c failed"; exit 1; }; done
.venv/bin/python -I IB/ARTIFACTS/PRE_REBUTTAL/compaction/test200_report.py $DL IB/ARTIFACTS/PRE_REBUTTAL/compaction/AGENT_EVAL_TEST200.md \
  $T/test200_report.json >> $LOG 2>&1 && say "REPORT_OK" || say "report FAILED"
