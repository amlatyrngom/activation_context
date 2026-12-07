#!/bin/bash
# Math canonical TEST (2026-12-07) on CSAIL, only through the user's shared connection (math_stage.sh -> sec35/jobs/cluster_lib.sh;
# exit 97 = down: stop, never retry). Every input is uploaded from this host and sha256-compared; every sbatch passes math_stage.sh's
# pre-job check (job scripts and bundle = this host's, no shell startup files, venv / uv_python / HF cache unchanged since BUILT).
# quanta-h200 with --qos=quanta-main (requeues lab-free jobs; never more than 4 of our H200 jobs at once: each slot is a chain with
# afterany), quanta-gh200 for one HF picker chain (fresh aarch64 venv per TAG, math_gh200_job.sh).
#   phase 2 (after PICKER_UP and the init pairs staged): GH200 (HF only): the untuned full-runs picker; untuned results
#            only -> trained results only on a second GH200 (P3, P0, full-runs LoRA, untuned compressed: ORCD, test_orcd_submit.sh)
cd /home/ubuntu/activation_context
R=IB/ARTIFACTS/PRE_REBUTTAL/math/recipe; M=IB/TMP/PRE_REBUTTAL/math_recipe; T=IB/TMP/PRE_REBUTTAL/math_test
LOG=$T/logs/csail_submit.log; JOBS=$T/csail_jobs.txt
say() { echo "$(date -u +%FT%TZ) $*" >> $LOG; }
B=math_code_v15
H200=(--export=NIL --account=quanta --partition=quanta-h200 --qos=quanta-main --gpus=1 --requeue --time=2-00:00:00)
GH=(--export=NIL --account=quanta --partition=quanta-gh200 --qos=quanta-main --gpus=1 --requeue --time=2-00:00:00)
W=/data/scratch-fast/ngom/cmp_csail/math1
submit() {   # submit NAME [sbatch options...] -- job args...; prints the job id
  local name=$1; shift; local opts=(); while [ "$1" != -- ]; do opts+=("$1"); shift; done; shift
  local out; out=$(bash $R/math_stage.sh csail sbatch $B "${opts[@]}" -J $name --output=$W/logs/${name}_%j.out "$@" 2>>$LOG)
  local rc=$?; [ $rc = 97 ] && { say "CSAIL connection down (97): stop"; exit 97; }
  local id; id=$(grep -o "Submitted batch job [0-9]*" <<<"$out" | awk '{print $4}')
  [ -n "$id" ] || { say "submit $name failed (rc $rc): $(tail -n 1 <<<"$out")"; return 1; }
  echo "$name $id" >> $JOBS; say "submitted $name = $id"; echo $id; }
stage() { bash $R/math_stage.sh csail put "$1" "$2" >> $LOG 2>&1; local rc=$?; [ $rc = 97 ] && { say "CSAIL connection down (97): stop"; exit 97; }; [ $rc = 0 ] || { say "stage $1 failed (rc $rc)"; date -u +%FT%TZ > $T/CSAIL_GAVEUP; exit 1; }; }

# 14:54Z: CSAIL's slurm controller was unreachable (sbatch "Unable to contact slurm controller"; squeue timed out), so results-only
# synthesis s0-3 moved to EC2 as halves (test_jobs/ec2_*.txt) and nothing synthesis-related is submitted here any more. The three
# pickers wait here: sbatch failures other than 97 are retried every 5 min until DEADLINE; then CSAIL_GAVEUP is written and
# test_orcd_submit.sh chains the three on ORCD instead. CSAIL_PICKERS_OK when all three are submitted.
DEADLINE=$(date -u -d "2026-12-07 17:00" +%s)
say "phase 2: waiting for PICKER_UP and the staged init pairs"
until [ -f $T/PICKER_UP ] && grep -q ALL_STAGED $T/logs/stage_inits_csail.log 2>/dev/null; do sleep 60; done
TMPS=$T/picker_v1_csail; mkdir -p $TMPS
(cd $M/data/picker_v1 && grep -E "  (full|res|ac)_canon_test\.pkl$" SHA256SUMS) > $TMPS/SHA256SUMS
[ "$(wc -l < $TMPS/SHA256SUMS)" = 3 ] || { say "test lines missing in picker_v1/SHA256SUMS"; exit 1; }
for a in full res ac; do stage $M/data/picker_v1/${a}_canon_test.pkl data/picker_v1/${a}_canon_test.pkl; done
stage $TMPS/SHA256SUMS data/picker_v1/SHA256SUMS
P=(jobs/math_job.sh MATH_BUNDLE=$B)
G=(jobs/math_gh200_job.sh MATH_BUNDLE=$B)
# ORCD (test_orcd_submit.sh) scores P3, P0, the full-runs reader LoRA and the untuned compressed picker; CSAIL scores the untuned
# full-runs picker on a second GH200 (not behind an H200 synthesis seed: shorter critical path) and the two results-only pickers on the GH200
retry() { local rc; while :; do "$@"; rc=$?; [ $rc = 0 ] && return 0; [ $rc = 97 ] && { say "CSAIL connection down (97): stop"; exit 97; }; [ $(date +%s) -lt $DEADLINE ] || { say "CSAIL still not accepting jobs: giving up"; date -u +%FT%TZ > $T/CSAIL_GAVEUP; exit 1; }; sleep 300; done; }
G1=; sub_res0() { G1=$(submit ct_pk0_res "${GH[@]}" -- "${G[@]}" MATH_PICK_ZERO=1 ct_test pick ct_pk0_res init/M_s1_r10_final res_canon_test); }
retry sub_res0
retry submit ct_pk_res_u73 "${GH[@]}" --dependency=afterany:$G1 -- "${G[@]}" ct_test pick ct_pk_res_u73 init/M_pk_res_canon_u73 res_canon_test
retry submit ct_pk0_full "${GH[@]}" -- "${G[@]}" MATH_PICK_ZERO=1 ct_test_b pick ct_pk0_full init/M_s1_r10_final full_canon_test
date -u +%FT%TZ > $T/CSAIL_PICKERS_OK; say "all submitted"
