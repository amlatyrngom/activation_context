#!/bin/bash
# Math canonical TEST (2026-12-07, user-authorized): freeze the test eval set and build every test input on this host (CPU), with the
# dev code path, once all four test solver shards have their S3 DONE marker. Each step writes a marker under math_test/ and is skipped
# when its marker exists (the builders refuse to overwrite frozen files anyway). Uploads go to S3 math/recipe/ like dev's.
#   test_freeze.sh            (run in the background; log IB/TMP/PRE_REBUTTAL/math_test/logs/freeze.log)
# Stages: shards 0, 1 (2, 3 built earlier by test_shard_build.sh) -> finalize test -> eval set -> leakage asserts (stop on overlap)
# -> eval inputs (+ S3: synthesis full / results can start: marker INPUTS_UP) -> summary prompts (+ S3: SUMM_UP)
# -> picker items full, res, ac (+ S3 with picker_v1/SHA256SUMS: PICKER_UP).
set -uo pipefail
cd /home/ubuntu/activation_context
R=IB/ARTIFACTS/PRE_REBUTTAL/math/recipe; M=IB/TMP/PRE_REBUTTAL/math_recipe; T=IB/TMP/PRE_REBUTTAL/math_test; PY=".venv/bin/python -I"
S3=s3://general-bucket-aln/activation-context-data/pre_rebuttal_20261109/math
mkdir -p $T/logs; LOG=$T/logs/freeze.log
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
step() { local name=$1; shift; [ -f $T/$name ] && return 0; say "start $name"
  "$@" >> $T/logs/freeze_$name.log 2>&1 || { say "FAILED $name (see logs/freeze_$name.log)"; exit 1; }
  date -u +%FT%TZ > $T/$name; say "done $name"; }
put_data() { for f in "$@"; do aws s3 cp --quiet $M/data/$f $S3/recipe/data/$f && aws s3 cp --quiet $M/data/$f.sha256 $S3/recipe/data/$f.sha256 || return 1; done; }
say "waiting for the test solver shards"
for s in 0 1 2 3; do until aws s3 ls $S3/dev_hard/ROLLOUTS/tqa_math_canon_test_$s/DONE > /dev/null 2>&1; do sleep 120; done; done
say "all four test shards DONE on S3"
for s in 0 1 2 3; do [ -f $M/data/problems_devhard_canon_test_$s.jsonl ] && [ ! -f $T/SHARD_$s ] && date -u +%FT%TZ > $T/SHARD_$s
  step SHARD_$s bash $R/test_shard_build.sh $s; done
step FINALIZE $PY $R/canonical_split.py finalize test
step EVALSET $PY $R/canonical_evalset.py test
step LEAKAGE $PY $R/test_leakage.py $T/leakage.json
step INPUTS $PY $R/make_eval_inputs.py canon_test
step INPUTS_UP put_data eval_inputs_canon_test.jsonl
# two halves of the inputs (alternate problems in file order) so one long synthesis seed can run on two GPUs; rows unchanged
halves() { $PY -c "
import hashlib, sys
from pathlib import Path
d = Path(sys.argv[1]); lines = (d / 'eval_inputs_canon_test.jsonl').read_text().splitlines(keepends=True)
for h in (0, 1):
    out = d / f'eval_inputs_canon_test_h{h}.jsonl'; out.write_text(''.join(lines[h::2]))
    (d / (out.name + '.sha256')).write_text(hashlib.sha256(out.read_bytes()).hexdigest() + f'  {out.name}\\n')
print(len(lines))" $M/data && put_data eval_inputs_canon_test_h0.jsonl eval_inputs_canon_test_h1.jsonl; }
step INPUTS_HALVES halves
copy_summ() { cp $M/sumres/canon_test/prompts/math_sum_canon_test_summary_prompts.jsonl $M/data/ \
  && (cd $M/data && sha256sum math_sum_canon_test_summary_prompts.jsonl > math_sum_canon_test_summary_prompts.jsonl.sha256); }
step SUMM_PROMPTS $PY $R/build_sumres_prompts.py canon_test
step SUMM_COPY copy_summ
step SUMM_UP put_data math_sum_canon_test_summary_prompts.jsonl
for arm in res full ac; do step PICK_$arm $PY $R/picker_build.py --arms $arm --splits canon_test; done
pick_up() { (cd $M/data/picker_v1 && sha256sum *.pkl > SHA256SUMS) && for arm in res full ac; do
    aws s3 cp --quiet $M/data/picker_v1/${arm}_canon_test.pkl $S3/recipe/packets/picker_v1/${arm}_canon_test.pkl || return 1; done \
  && aws s3 cp --quiet $M/data/picker_v1/SHA256SUMS $S3/recipe/packets/picker_v1/SHA256SUMS \
  && for f in build_res_canon_test.json build_full_canon_test.json build_ac_canon_test.json; do aws s3 cp --quiet $M/data/picker_v1/$f $S3/recipe/data/picker_v1/$f; done; }
step PICKER_UP pick_up
# results + summary: wait for the summaries job (EC2 queue, S3 cluster/ec2/sumres/canon_test/, DONE_HOST), pull them into the
# split's sync root as build_sumres_inputs.py expects, build the sumres inputs, upload
SU=$S3/recipe/cluster/ec2/sumres/canon_test
until aws s3 ls $SU/DONE_HOST > /dev/null 2>&1; do sleep 120; done
pull_summ() { mkdir -p $M/sumres/canon_test/SYNC/ROLLOUTS/math_sum_canon_test_summaries \
  && aws s3 cp --quiet $SU/ROLLOUTS/math_sum_canon_test_summaries/rollouts.jsonl $M/sumres/canon_test/SYNC/ROLLOUTS/math_sum_canon_test_summaries/rollouts.jsonl; }
step SUMM_PULL pull_summ
step SUMRES_INPUTS $PY $R/build_sumres_inputs.py canon_test --check 5
step SUMRES_UP put_data eval_inputs_canon_test_sumres.jsonl
say "freeze pipeline finished"
