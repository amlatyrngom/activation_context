#!/bin/bash
# Math canonical TEST (2026-12-07) on ORCD (<= 4 GPUs), only through the user's shared connection (math_stage.sh -> cluster_lib.sh;
# exit 97 = down: stop, never retry). Four picker scorings, each on the pair dev scored on ORCD (weights checked 2026-12-07 12:1xZ:
# sha256 of ac_modules / side_lora / reader adapter identical to the CSAIL copies staged from this host / S3):
#   ct_pk_rd_fixed_final  P3  init/M_pk_rd_fixed_canon_final           ac_canon_test
#   ct_pk_ac_lc_u219      P0  init/M_pk_ac_lc_canon_u219               ac_canon_test
#   ct_pk_full_final      full-runs reader LoRA  runs/M_pk_full_canon/sync/ckpt/final   full_canon_test
#   ct_pk0_ac_lc          untuned compressed (MATH_PICK_ZERO=1)  init/R_math_lcrec_final   ac_canon_test
# After PICKER_UP: the three test pkls go to data/picker_v1/ and SHA256SUMS is replaced by this host's lines for every pkl that ORCD
# holds (so `sha256sum -c` there also re-checks the dev pkls against this host). Bundle math_code_v15 (as dev's final scorings).
cd /home/ubuntu/activation_context
R=IB/ARTIFACTS/PRE_REBUTTAL/math/recipe; M=IB/TMP/PRE_REBUTTAL/math_recipe; T=IB/TMP/PRE_REBUTTAL/math_test
LOG=$T/logs/orcd_submit.log; JOBS=$T/orcd_jobs.txt
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
B=math_code_v15; OW=/home/ngom/orcd/scratch/activation/math1
OPTS=(--partition=mit_preemptable --requeue --nodes=1 --gres=gpu:rtx_pro_6000:1 --cpus-per-task=8 --mem=96G --time=2-00:00:00)
down() { say "ORCD connection down (97): stop"; exit 97; }
submit() {   # submit NAME EXPORTS PAIR ITEMS
  local name=$1 exp=$2 pair=$3 items=$4 out rc id
  out=$(bash $R/math_stage.sh orcd sbatch $B --export=NIL,MATH_BUNDLE=$B$exp "${OPTS[@]}" --job-name=$name --output=$OW/logs/${name}_%j.out \
        jobs/math_job.sh pick $name $pair $items 2>>$LOG); rc=$?; [ $rc = 97 ] && down
  id=$(grep -o "Submitted batch job [0-9]*" <<<"$out" | awk '{print $4}')
  [ -n "$id" ] || { say "submit $name failed (rc $rc): $out"; exit 1; }
  echo "$name $id" >> $JOBS; say "submitted $name = $id"; }
stage() { bash $R/math_stage.sh orcd put "$1" "$2" >> $LOG 2>&1; local rc=$?; [ $rc = 97 ] && down; [ $rc = 0 ] || { say "stage $1 failed (rc $rc)"; exit 1; }; }

say "waiting for PICKER_UP"; until [ -f $T/PICKER_UP ]; do sleep 60; done
source IB/ARTIFACTS/PRE_REBUTTAL/sec35/jobs/cluster_lib.sh; cluster orcd
HAVE=$(remote 60 "ls $OW/data/picker_v1"); [ $? = 97 ] && down
TMPS=$T/picker_v1_orcd; mkdir -p $TMPS
(cd $M/data/picker_v1 && for f in $(grep -oE '[A-Za-z0-9_]+\.pkl' <<<"$HAVE") full_canon_test.pkl ac_canon_test.pkl; do
   grep -E "  $f$" SHA256SUMS; done | sort -u -k2) > $TMPS/SHA256SUMS
grep -q "  ac_canon_test.pkl$" $TMPS/SHA256SUMS && grep -q "  full_canon_test.pkl$" $TMPS/SHA256SUMS || { say "test lines missing"; exit 1; }
for a in full ac; do stage $M/data/picker_v1/${a}_canon_test.pkl data/picker_v1/${a}_canon_test.pkl; done
stage $TMPS/SHA256SUMS data/picker_v1/SHA256SUMS
say "staged ($(wc -l < $TMPS/SHA256SUMS) checksum lines)"
submit ct_pk_rd_fixed_final "" init/M_pk_rd_fixed_canon_final ac_canon_test
submit ct_pk_ac_lc_u219 "" init/M_pk_ac_lc_canon_u219 ac_canon_test
submit ct_pk_full_final "" runs/M_pk_full_canon/sync/ckpt/final full_canon_test
submit ct_pk0_ac_lc ",MATH_PICK_ZERO=1" init/R_math_lcrec_final ac_canon_test
say "all submitted"
