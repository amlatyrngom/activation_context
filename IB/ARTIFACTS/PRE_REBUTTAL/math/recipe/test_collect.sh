#!/bin/bash
# Math canonical TEST (2026-12-07): pull every finished test output to this host (read-only data; parsed later with python -I only,
# never executed), then mark ALL_PULLED. EC2 jobs: S3 cluster/ec2/eval/NAME/ once DONE_HOST exists. ORCD / CSAIL picker jobs: the
# job's W/eval/NAME/ through cluster_lib's guarded transport once its job.log says "exit 0" (exit 97 = connection down: stop, tell the
# coordinator, never retry), each into its own folder under cluster/<cl>/eval/ (CSAIL rule: its own folder, data only).
#   test_collect.sh       (background; log IB/TMP/PRE_REBUTTAL/math_test/logs/collect.log)
cd /home/ubuntu/activation_context
source IB/ARTIFACTS/PRE_REBUTTAL/sec35/jobs/cluster_lib.sh   # first: it sets its own S3 (sec35), which the S3 below must override
T=IB/TMP/PRE_REBUTTAL/math_test; L=IB/TMP/PRE_REBUTTAL/math_recipe/cluster; LOG=$T/logs/collect.log
S3=s3://general-bucket-aln/activation-context-data/pre_rebuttal_20261109/math/recipe/cluster
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
EC2=(); for s in 0 1 2 3 4; do EC2+=(ct_syn_full_s$s ct_syn_sumres_s$s ct_syn_res_s${s}h0 ct_syn_res_s${s}h1); done
# CSAIL went into a cluster-wide maintenance reservation (2026-12-07 08:00Z - 12-08 02:00Z), so its three pickers were cancelled by
# id while pending and run on ORCD (orcd_jobs.txt); nothing runs on CSAIL.
# 21:5xZ the untuned full-runs picker is split (test_split_watch.sh): ORCD ct_pk0_full is cancelled before item K and pulled by the
# watcher; EC2 scores the tail (ct_pk0_full_tail) and any gap (ct_pk0_full_gap, unless SPLIT_NO_GAP).
EC2+=(ct_pk0_full_tail)
ORCD=(ct_pk_rd_fixed_final ct_pk_ac_lc_u219 ct_pk_full_final ct_pk0_ac_lc ct_pk0_res ct_pk_res_u73)
CSAIL=()
declare -A GOT
pull_cl() {   # pull_cl CL W NAME -> 0 pulled, 1 not finished, 97 down
  local cl=$1 w=$2 n=$3 out rc; cluster $cl
  out=$(remote 120 "tail -n 3 $w/eval/$n/job.log 2>/dev/null"); rc=$?; [ $rc = 97 ] && return 97
  grep -q "\[math pick $n\] exit 0" <<<"$out" || return 1
  mkdir -p $L/$cl/eval/$n
  xfer -a --exclude '*cache*' $H:$w/eval/$n/ $L/$cl/eval/$n/; rc=$?; [ $rc = 97 ] && return 97; [ $rc = 0 ] || return 1
  aws s3 sync --quiet $L/$cl/eval/$n/ $S3/$cl/eval/$n/; return 0; }
say "start: ${#EC2[@]} EC2 jobs, ${#ORCD[@]} ORCD, ${#CSAIL[@]} CSAIL"
while [ ${#GOT[@]} -lt $(( ${#EC2[@]} + ${#ORCD[@]} + ${#CSAIL[@]} )) ] || ! { [ -f $T/SPLIT_NO_GAP ] || [ -n "${GOT[ct_pk0_full_gap]:-}" ]; }; do
  [ -f $T/split_pk0_full/gap.json ] && [ ! -f $T/SPLIT_NO_GAP ] && [ -z "${GOT[ct_pk0_full_gap]:-}" ] && aws s3 ls $S3/ec2/eval/ct_pk0_full_gap/DONE_HOST > /dev/null 2>&1 \
    && mkdir -p $L/ec2/eval/ct_pk0_full_gap && aws s3 sync --quiet --exclude 'DONE_HOST' $S3/ec2/eval/ct_pk0_full_gap/ $L/ec2/eval/ct_pk0_full_gap/ && GOT[ct_pk0_full_gap]=1 && say "pulled ec2 ct_pk0_full_gap"
  for n in "${EC2[@]}"; do [ -n "${GOT[$n]:-}" ] && continue
    aws s3 ls $S3/ec2/eval/$n/DONE_HOST > /dev/null 2>&1 || continue
    mkdir -p $L/ec2/eval/$n && aws s3 sync --quiet --exclude 'DONE_HOST' $S3/ec2/eval/$n/ $L/ec2/eval/$n/ && GOT[$n]=1 && say "pulled ec2 $n"; done
  for n in "${ORCD[@]}"; do [ -n "${GOT[$n]:-}" ] && continue
    pull_cl orcd /home/ngom/orcd/scratch/activation/math1 $n; rc=$?
    [ $rc = 97 ] && { say "ORCD connection down (97): stop"; exit 97; }; [ $rc = 0 ] && GOT[$n]=1 && say "pulled orcd $n"; done
  for n in "${CSAIL[@]}"; do [ -n "${GOT[$n]:-}" ] && continue
    pull_cl csail /data/scratch-fast/ngom/cmp_csail/math1 $n; rc=$?
    [ $rc = 97 ] && { say "CSAIL connection down (97): stop"; exit 97; }; [ $rc = 0 ] && GOT[$n]=1 && say "pulled csail $n"; done
  sleep 600
done
date -u +%FT%TZ > $T/ALL_PULLED; say "ALL_PULLED"
