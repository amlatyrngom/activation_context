#!/bin/bash
# Math canonical TEST (2026-12-07): fetch one finished test solver shard from S3 (DONE marker required) into its own download folder
# and build its problems / prompts with build_dev_hard_data.py (suffix _canon_test_<s>), every problems_devhard*.jsonl built so far
# asserted disjoint (task id and normalised question text), as the dev / train shards were built.
#   test_shard_build.sh SHARD
set -euo pipefail
cd /home/ubuntu/activation_context
S=$1; ID=tqa_math_canon_test_$S; M=IB/TMP/PRE_REBUTTAL/math_recipe
S3=s3://general-bucket-aln/activation-context-data/pre_rebuttal_20261109/math/dev_hard/ROLLOUTS/$ID
aws s3 ls $S3/DONE > /dev/null || { echo "$ID: no DONE on S3"; exit 1; }
DL=$M/dev_hard/dl_canon_test_$S; mkdir -p $DL
[ -s $DL/rollouts.jsonl ] || aws s3 cp --quiet $S3/rollouts.jsonl $DL/rollouts.jsonl
EARLIER=$(ls $M/data/problems_devhard*.jsonl | grep -v "_canon_test_$S.jsonl")
.venv/bin/python -I IB/ARTIFACTS/PRE_REBUTTAL/math/recipe/build_dev_hard_data.py $M/dev_hard/$ID/sample.json $DL/rollouts.jsonl _canon_test_$S $EARLIER
