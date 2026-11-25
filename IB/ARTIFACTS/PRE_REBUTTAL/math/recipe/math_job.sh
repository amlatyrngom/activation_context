#!/bin/bash
#SBATCH --job-name=math
#SBATCH --cpus-per-task=8 --mem=96G --time=2-00:00:00
# Math synthesis clean recipe (§3.4, 2026-11-17): every GPU step of the recipe on ONE GPU (ORCD RTX PRO 6000, CSAIL H200 / GH200).
# Modes (first argument):
#   gen ARM CONDITION PROMPTS SEEDS SHARD      synth_gen.py: the teacher's syntheses (untuned 9B reading the three full runs; plain vLLM,
#                                              the teacher-test settings) of data/PROMPTS -> gen/ARM/gen_ARM.<shard>.jsonl (resumes)
#   train RUN PACKET INIT LOSS                 sec45_train.py --kind packet --mode res: reader FROZEN (MATH_READER_LR, default 0; the
#                                              hedge arm sets 2e-5), encoder 5e-5, warm-up 50, cosine, batch 8, one pass (every whole
#                                              batch of the packet), from init/INIT; LOSS kl | sft. In-run panel MATH_HELD (a pickle under
#                                              data/, default none) every MATH_REPORT updates; recovery slot every MATH_CKPT updates;
#                                              MATH_KEEP=all keeps every MATH_CKPT pair. Then the dev proxy of ckpt/final (MATH_PROXY=1).
#   proxy RUN STEP|final GROUPS                math_proxy_eval.py of runs/RUN/sync/ckpt/STEP on data/MATH_PANEL (GROUPS e.g. r10)
#   eval NAME PAIR ARMS INPUTS [SEEDS]        math_eval.py (dev evaluation, one code path for every arm: the harness's residual vLLM engine) of
#                                              the pair W/PAIR/{ac,reader} on data/INPUTS, arms e.g. results,full,ac_r10 -> eval/NAME/gen_<arm>.jsonl
#   summ SPLIT                                 gen_summaries_vllm.py (the paper's Results + Summary summaries, unchanged: untuned 9B, one
#                                              8,192-token turn, fp8 KV, resample at seed + 1000) of data/math_sum_SPLIT_summary_prompts.jsonl
#                                              -> sumres/SPLIT/ROLLOUTS/math_sum_SPLIT_summaries/rollouts.jsonl (resumes)
#   proxyref NAME                              the references once: init/NAME on the panel with mdev/none (--references): NLL_full,
#                                              NLL_none and the stored teacher targets data/teacher_mdev.pt
# Each step skips what exists, so a requeued job continues; training resumes exactly from its recovery slot.
# Layout under W: code/<MATH_BUNDLE>/, data/, init/<pair>/{ac,reader,DONE}, runs/<RUN>/, gen/<ARM>/, logs/.
#   ORCD : W=/home/ngom/orcd/scratch/activation/math1, the rq_v1 venv, the shared HF cache.
#   CSAIL: W=/data/scratch-fast/ngom/cmp_csail/math1, the fresh venv / HF cache of cmp_csail (csail_setup_job.sh, 2026-11-17; GH200:
#          MATH_PY = the per-job aarch64 venv of math_gh200_job.sh), per-job JIT caches.
set -uo pipefail
export PATH=${PATH:-/usr/local/bin:/usr/bin:/bin}
# CSAIL: `sbatch --export=NIL,VAR=...` gets the job held ("user env retrieval failed") or cancelled by root (2026-11-17 test 3099870),
# so settings come as leading MATH_*=value arguments (submit with plain --export=NIL); ORCD accepts both forms.
while [ $# -gt 0 ] && [[ $1 =~ ^MATH_[A-Z_]+=[A-Za-z0-9_./,:-]*$ ]]; do export "$1"; shift; done
MODE=${1:?mode}; shift
BUNDLE=${MATH_BUNDLE:?MATH_BUNDLE}
if [ -d /home/ngom/orcd/scratch/activation ]; then W=/home/ngom/orcd/scratch/activation/math1; PY=/home/ngom/orcd/scratch/activation/rq_v1/code/.venv/bin/python; HF=/home/ngom/orcd/scratch/activation/hf; export HOME=${HOME:-/home/ngom}; CSAIL=0
elif [ -d /data/scratch-fast/ngom ]; then CW=/data/scratch-fast/ngom/cmp_csail; W=$CW/math1; PY=$CW/venv/bin/python; HF=$CW/hf; export HOME=$CW/home; CSAIL=1
else W=$HOME/math1; PY=$HOME/sky_workdir/.venv/bin/python; HF=${HF_HOME:-$HOME/.cache/huggingface}; CSAIL=0; fi
PY=${MATH_PY:-$PY}; C=$W/code/$BUNDLE; JOB=${SLURM_JOB_ID:-local}
mkdir -p $W/logs $W/runs $W/gen
say() { echo "$(date -u +%FT%TZ) [math $MODE ${1:-}] ${*:2}"; }
[ -f $C/MANIFEST.json ] || { echo "bundle $C missing"; exit 2; }
export HF_HOME=$HF PYTHONUNBUFFERED=1 TZ=UTC TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
# per-job JIT caches: on ORCD node-local /tmp (2026-11-18: the shared scratch quota filled; caches piled up per job), removed at exit
if [ $CSAIL = 0 ] && [ -d /home/ngom/orcd/scratch/activation ] && [ -d /tmp ] && [ -w /tmp ]; then JC=/tmp/ngom_math_$JOB; trap 'rm -rf $JC' EXIT; else JC=$W/cache/$JOB; fi
mkdir -p $JC/triton $JC/inductor $JC/vllm $JC/xdg $JC/fi
export TRITON_CACHE_DIR=$JC/triton TORCHINDUCTOR_CACHE_DIR=$JC/inductor VLLM_CACHE_ROOT=$JC/vllm XDG_CACHE_HOME=$JC/xdg
# FlashInfer's JIT cache defaults to $HOME/.cache/flashinfer, shared by every job. MATH_FI_PER_JOB=1 puts it under JC instead. That is
# not the default: on 2026-11-24 every .so freshly JIT-built on ORCD failed to load (summ 30346043 / 30362676 / 30364198), while the
# shared cache's 2026-11-20 builds load. The summaries also need FLASHINFER_CUBINS_REPOSITORY pointed at an unreachable URL (as the
# 11-20 nodes had no route to NVIDIA's artifactory): otherwise vLLM picks the XQA decode kernel and builds a new .so.
[ "${MATH_FI_PER_JOB:-0}" = 1 ] && export FLASHINFER_WORKSPACE_BASE=$JC/fi
[ $CSAIL = 1 ] && export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$C:$C/kit:$C/rq_kit:$C/bench:$C/math CQA_BENCH=$C/bench SEC45_RQ_KIT=$C/rq_kit SEC45_KIT=$C/kit RQ_THINKING=0
export QA4B_READER=Qwen/Qwen3.5-9B QA4B_SIDE=Qwen/Qwen3.5-2B QA4B_RANK=128 SEC45_ENCODER=Qwen/Qwen3.5-2B SEC45_RES_LAYERS=all SEC45_LINEAR_SKIP=1 QA4B_KV=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
# MATH_ENCODER (2026-11-20, the 4B memory/time smoke only): another encoder base for a fresh pair (train with MATH_FRESH=1)
[ -n "${MATH_ENCODER:-}" ] && export QA4B_SIDE=$MATH_ENCODER SEC45_ENCODER=$MATH_ENCODER
# an encoder as wide as the reader (arm L, the 9B) uses the identity skip, not the linear one
[ "${MATH_ENCODER:-}" = "$QA4B_READER" ] && export SEC45_LINEAR_SKIP=0
# vLLM's FlashInfer top-k/top-p sampler JIT-compiles with nvcc, which the cluster nodes lack (ORCD 29462890: "Could not find nvcc");
# every generation of the recipe (teacher samples, every dev arm) uses vLLM's PyTorch sampler instead, on every cluster, so all arms
# share one sampler (the ORCD precedent of 2026-11-09: VLLM_USE_FLASHINFER_SAMPLER=0 + module cuda/13.0.1).
export VLLM_USE_FLASHINFER_SAMPLER=0
if [ $CSAIL = 0 ] && [ -d /home/ngom/orcd/scratch/activation ]; then set +u; [ -f /etc/profile.d/modules.sh ] && source /etc/profile.d/modules.sh; module load cuda/13.0.1 >/dev/null 2>&1 || true; set -u; fi
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
GPU="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)"
PANEL=$W/data/${MATH_PANEL:-m_dev_panel_v1}; TEACHER=$W/data/teacher_mdev.pt; REF=$W/data/proxy_ref_mdev.json
PROXY=($PY $C/math/math_proxy_eval.py --panel $PANEL --teacher-targets $TEACHER)

case $MODE in
gen)
  ARM=${1:?ARM}; COND=${2:?CONDITION}; PROMPTS=${3:?PROMPTS}; SEEDS=${4:-0,1,2}; SHARD=${5:-0/1}; O=$W/gen/$ARM; mkdir -p $O
  if [ -n "${SLURM_JOB_ID:-}" ]; then                          # several queued copies of one shard on this cluster: the first to start claims it
    CLAIM=$O/shard_${SHARD/\//of}.claim
    if ! mkdir $CLAIM 2>/dev/null; then other=$(cat $CLAIM/job 2>/dev/null)
      if [ -n "$other" ] && [ "$other" != "$SLURM_JOB_ID" ] && squeue -j $other -h -o %T 2>/dev/null | grep -qx RUNNING; then
        echo "gen/$ARM shard $SHARD is claimed by running job $other: this copy ($SLURM_JOB_ID) exits"; exit 0; fi; fi
    echo $SLURM_JOB_ID > $CLAIM/job
  fi
  exec > >(tee -a $O/job_${SHARD/\//of}.log) 2>&1
  say $ARM "start on $(hostname) job $JOB GPU '$GPU' prompts $PROMPTS condition $COND seeds $SEEDS shard $SHARD"
  (cd $W/data && sha256sum -c $PROMPTS.sha256) || { say $ARM "prompts checksum failed"; exit 2; }
  # compile parallelism capped (teacher_test/node_job.sh: the 27B NVFP4 JIT-compiles kernels; 9+ parallel cicc filled the host)
  export PATH=$(dirname $PY):$PATH                           # the venv's ninja for that JIT (2026-11-19: the 27B failed on "No such file: ninja")
  MAX_JOBS=3 FLASHINFER_NVCC_THREADS=1 $PY $C/math/synth_gen.py --prompts $W/data/$PROMPTS --out $O --arm $ARM --condition $COND --seeds $SEEDS --shard $SHARD \
    ${MATH_TASKS:+--tasks-file $W/data/$MATH_TASKS} ${MATH_GPU_UTIL:+--gpu-memory-utilization $MATH_GPU_UTIL} ${MATH_MODEL:+--model $MATH_MODEL}
  RC=$?; say $ARM "exit $RC; $(cat $O/gen_$ARM.${SHARD/\//of}.jsonl 2>/dev/null | wc -l) rows"; exit $RC;;
train)
  RUN=${1:?RUN}; PACKET=${2:?PACKET}; INIT=${3:?INIT}; LOSS=${4:?LOSS}
  D=$W/runs/$RUN; P=$W/data/packets/$PACKET; I=$W/init/$INIT; mkdir -p $D/logs $D/proxy
  if [ -n "${SLURM_JOB_ID:-}" ]; then                          # several queued copies of one run on this cluster (H200 / GH200): the first to start claims it
    CLAIM=$W/runs/$RUN.claim
    if ! mkdir $CLAIM 2>/dev/null; then other=$(cat $CLAIM/job 2>/dev/null)
      if [ -n "$other" ] && [ "$other" != "$SLURM_JOB_ID" ] && squeue -j $other -h -o %T 2>/dev/null | grep -qx RUNNING; then
        echo "runs/$RUN is claimed by running job $other: this copy ($SLURM_JOB_ID) exits"; exit 0; fi; fi
    echo $SLURM_JOB_ID > $CLAIM/job
  fi
  exec > >(tee -a $D/logs/job.log) 2>&1
  READER_LR=${MATH_READER_LR:-0}; REPORT=${MATH_REPORT:-40}; CKPT=${MATH_CKPT:-40}; KEEP=${MATH_KEEP:-final}
  START=(--pair $I/ac $I/reader); NEED=($I/ac/ac_modules.pt $I/reader/adapter_model.safetensors $I/DONE)
  [ "${MATH_FRESH:-0}" = 1 ] && { START=(--fresh); NEED=(); }   # fresh AC modules + zero adapters (the 4B smoke; INIT is ignored)
  # MATH_RECON=1 (2026-11-20, arm L): FineWeb passage reconstruction as R_res_rq9fr (sec35's generated R script): PACKET = the
  # fineweb_recon_v1 folder under W/data (material.json.gz + stats.json), 2,000 x 8 items, micro-batch 2, its default schedule; LOSS unused
  KINDARGS=(--kind packet --data $P --loss $LOSS --schedule cosine --micro-batch 1)
  if [ "${MATH_RECON:-0}" = 1 ]; then P=$W/data/$PACKET; STEPS=${MATH_STEPS:-2000}; N=$((STEPS * 8)); HELD=()
    KINDARGS=(--kind recon --data $P --penalty-weight 1.0 --micro-batch ${MATH_MICRO:-2})
    for f in $P/material.json.gz $P/stats.json "${NEED[@]}"; do [ -f $f ] || { say $RUN "missing $f"; exit 2; }; done
  else
  for f in $P/items.pkl $P/prepared.json "${NEED[@]}"; do [ -f $f ] || { say $RUN "missing $f"; exit 2; }; done
  (cd $P && sha256sum -c SHA256SUMS) || { say $RUN "packet checksum failed"; exit 2; }
  N=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['training_examples'])" $P/prepared.json); EPU=${MATH_EPU:-8}; STEPS=${MATH_STEPS:-$((N / EPU))}   # MATH_EPU (2026-11-24): examples per update (default 8)
  HELD=(); [ -n "${MATH_HELD:-}" ] && HELD=(--held-items $W/data/$MATH_HELD)
  fi
  say $RUN "start on $(hostname) job $JOB GPU '$GPU' x${MATH_NPROC:-1} packet $PACKET ($N items -> $STEPS updates of ${EPU:-8}) init $INIT${MATH_FRESH:+ (fresh: $QA4B_SIDE)} loss $LOSS reader_lr $READER_LR held ${MATH_HELD:-none}"
  if [ ! -f $D/sync/ckpt/final/meta.json ]; then
    # MATH_NPROC=N (2026-11-24): data-parallel on N GPUs of this node (torchrun; sec45_train --distributed): the same global batch of 8
    LAUNCH=($PY); DIST=(); NPROC=${MATH_NPROC:-1}
    # NCCL peer-to-peer hangs at the first collective on ORCD's RTX PRO 6000 nodes (PCIe, probe 30335231: default timed out, P2P off
    # 0.4 s): P2P off unless MATH_NCCL_P2P=1
    [ "$NPROC" -gt 1 ] && { LAUNCH=($PY -m torch.distributed.run --standalone --nproc_per_node $NPROC); DIST=(--distributed)
      [ "${MATH_NCCL_P2P:-0}" = 1 ] || export NCCL_P2P_DISABLE=1; }
    ACTIVATION_SYNC_ROOT=$D/sync "${LAUNCH[@]}" $C/kit/sec45_train.py "${KINDARGS[@]}" --mode res "${START[@]}" --name $RUN \
      --steps $STEPS --epu ${EPU:-8} --encoder-lr 5e-5 --reader-lr $READER_LR --warmup 50 --seed ${MATH_SEED:-0} "${DIST[@]}" \
      --resume-if-possible --report-every $REPORT --ckpt-every $CKPT --keep-steps $KEEP "${HELD[@]}" ${MATH_TEACHER:+--teacher-targets $W/data/$MATH_TEACHER} > $D/logs/train_$JOB.log 2>&1
    RC=$?; say $RUN "training exit $RC: $(tail -n 1 $D/logs/train_$JOB.log | cut -c1-500)"; [ $RC = 0 ] || exit $RC
  fi
  [ -f $D/sync/$RUN.stats.json ] && say $RUN "timing: $($PY -c "import json,sys; t=json.load(open(sys.argv[1]))['timing']; print(json.dumps({k: t.get(k) for k in ('updates', 'effective_seconds_per_update', 'seconds_per_update_median', 'peak_gb', 'wall_seconds', 'device')}))" $D/sync/$RUN.stats.json)"
  touch $D/TRAINED
  if [ "${MATH_PROXY:-1}" = 1 ] && [ -f $REF ] && [ -n "${MATH_GROUPS:-}" ]; then
    for Q in $D/sync/ckpt/final $D/sync/ckpt/step_*; do [ -d $Q/ac ] || continue; name=$(basename $Q); [ -f $D/proxy/$name.json ] && continue
      say $RUN "proxy $name"; "${PROXY[@]}" --pair $Q/ac $Q/reader --groups $MATH_GROUPS --references-from $REF --out $D/proxy/$name.json --label ${RUN}_$name > $D/logs/proxy_$name.log 2>&1 \
        || "${PROXY[@]}" --pair $Q/ac $Q/reader --groups $MATH_GROUPS --references-from $REF --out $D/proxy/$name.json --label ${RUN}_$name --no-deterministic > $D/logs/proxy_${name}_nodet.log 2>&1 \
        || say $RUN "proxy $name FAILED"; done
  fi
  say $RUN "end"; exit 0;;
proxy)
  RUN=${1:?RUN}; STEP=${2:?STEP}; GRP=${3:?GROUPS}; D=$W/runs/$RUN; Q=$D/sync/ckpt/$STEP; mkdir -p $D/proxy $D/logs
  exec > >(tee -a $D/logs/proxy_job.log) 2>&1
  [ -f $REF ] || { say $RUN "no $REF (run proxyref first)"; exit 2; }
  say $RUN "proxy $STEP on $(hostname) job $JOB GPU '$GPU'"
  "${PROXY[@]}" --pair $Q/ac $Q/reader --groups $GRP --references-from $REF --out $D/proxy/$STEP.json --label ${RUN}_$STEP > $D/logs/proxy_$STEP.log 2>&1 \
    || "${PROXY[@]}" --pair $Q/ac $Q/reader --groups $GRP --references-from $REF --out $D/proxy/$STEP.json --label ${RUN}_$STEP --no-deterministic > $D/logs/proxy_${STEP}_nodet.log 2>&1
  RC=$?; say $RUN "proxy exit $RC"; exit $RC;;
proxyref)
  NAME=${1:?NAME}; I=$W/init/$NAME; mkdir -p $W/runs/proxyref
  exec > >(tee -a $W/runs/proxyref/job.log) 2>&1
  [ -f $REF ] && { say ref "exists"; exit 0; }
  say ref "on $(hostname) job $JOB GPU '$GPU': $NAME on $PANEL with mdev/none"
  "${PROXY[@]}" --pair $I/ac $I/reader --groups r10,r5 --references --out $W/runs/proxyref/$NAME.json --label ref_$NAME > $W/runs/proxyref/proxy.log 2>&1 \
    || "${PROXY[@]}" --pair $I/ac $I/reader --groups r10,r5 --references --out $W/runs/proxyref/$NAME.json --label ref_$NAME --no-deterministic > $W/runs/proxyref/proxy_nodet.log 2>&1
  RC=$?; [ $RC = 0 ] && cp $W/runs/proxyref/$NAME.json $REF; say ref "exit $RC"; exit $RC;;
pick)
  # pick NAME PAIR ITEMS (2026-11-23, math pickers): picker_score.py of the pair W/PAIR on data/picker_v1/<ITEMS>.pkl (comma list), every
  # item's label log-probs -> eval/NAME/picks.jsonl (resumes). MATH_PICK_ZERO=1: assert the reader adapter is zero (the untuned arms).
  NAME=${1:?NAME}; PAIR=$W/${2:?PAIR}; ITEMS=${3:?ITEMS}; O=$W/eval/$NAME; mkdir -p $O
  exec > >(tee -a $O/job.log) 2>&1
  (cd $W/data/picker_v1 && sha256sum -c SHA256SUMS) || { say $NAME "picker items checksum failed"; exit 2; }
  FILES=$(for x in ${ITEMS//,/ }; do printf '%s,' $W/data/picker_v1/$x.pkl; done); FILES=${FILES%,}
  say $NAME "start on $(hostname) job $JOB GPU '$GPU' pair $PAIR items $ITEMS"
  ARGS=(--pair $PAIR/ac $PAIR/reader --items $FILES --out $O/picks.jsonl ${MATH_EVAL_LIMIT:+--limit $MATH_EVAL_LIMIT})
  [ "${MATH_PICK_ZERO:-0}" = 1 ] && ARGS+=(--expect-zero-reader)
  $PY $C/math/picker_score.py "${ARGS[@]}" > $O/score_$JOB.log 2>&1 || $PY $C/math/picker_score.py "${ARGS[@]}" --no-deterministic > $O/score_${JOB}_nodet.log 2>&1
  RC=$?; say $NAME "exit $RC: $(tail -n 1 $O/score_$JOB*.log | cut -c1-400)"; exit $RC;;
pspeed)
  # pspeed NAME PAIR ITEMS (2026-11-25, apples-to-apples picker speed pass, dev): picker_speed.py of the pair W/PAIR on
  # data/picker_v1/<ITEMS>.pkl restricted to data/speed_dev.json's 30 problems, one pick at a time (HF, batch 1) -> eval/NAME/speed.jsonl
  NAME=${1:?NAME}; PAIR=$W/${2:?PAIR}; ITEMS=${3:?ITEMS}; O=$W/eval/$NAME; mkdir -p $O
  exec > >(tee -a $O/job.log) 2>&1
  (cd $W/data/picker_v1 && grep "  $ITEMS.pkl$" SHA256SUMS | sha256sum -c) || { say $NAME "picker items checksum failed"; exit 2; }
  (cd $W/data && sha256sum -c speed_dev.json.sha256) || { say $NAME "speed_dev.json checksum failed"; exit 2; }
  say $NAME "start on $(hostname) job $JOB GPU '$GPU' pair $PAIR items $ITEMS"
  $PY $C/math/picker_speed.py --pair $PAIR/ac $PAIR/reader --items $W/data/picker_v1/$ITEMS.pkl --speed $W/data/speed_dev.json --out $O/speed.jsonl \
    ${MATH_SPEED_PASSES:+--passes $MATH_SPEED_PASSES} > $O/speed_$JOB.log 2>&1
  RC=$?; say $NAME "exit $RC: $(tail -n 1 $O/speed_$JOB.log | cut -c1-400)"; exit $RC;;
libcheck)
  # libcheck NAME PAIR PACKET OLD NEW N (2026-11-23): picker_libcheck.py (from bundle NEW) on the first N items of data/packets/PACKET
  # with bundle OLD's `activation` and then bundle NEW's; both outputs and whether they are identical -> eval/NAME/.
  NAME=${1:?NAME}; PAIR=$W/${2:?PAIR}; PACKET=${3:?PACKET}; OLD=${4:?OLD}; NEW=${5:?NEW}; N=${6:-4}; O=$W/eval/$NAME; mkdir -p $O
  exec > >(tee -a $O/job.log) 2>&1
  for B in $OLD $NEW; do [ -f $W/code/$B/MANIFEST.json ] || { say $NAME "bundle $B not on this node"; exit 2; }; done
  say $NAME "start on $(hostname) job $JOB GPU '$GPU' pair $PAIR packet $PACKET: $OLD vs $NEW, $N items"
  for B in $OLD $NEW; do X=$W/code/$B
    PYTHONPATH=$X:$X/kit:$X/rq_kit:$X/bench:$X/math CQA_BENCH=$X/bench SEC45_RQ_KIT=$X/rq_kit SEC45_KIT=$X/kit \
      $PY $W/code/$NEW/math/picker_libcheck.py --pair $PAIR/ac $PAIR/reader --packet $W/data/packets/$PACKET --n $N --out $O/$B.json > $O/$B.log 2>&1 \
      || { say $NAME "$B failed: $(tail -n 2 $O/$B.log | cut -c1-300)"; exit 1; }; done
  $PY -I -c "import json,sys; a,b=(json.load(open(f))['items'] for f in sys.argv[1:3]); print('IDENTICAL' if a==b else 'DIFFERENT', json.dumps(a), json.dumps(b))" $O/$OLD.json $O/$NEW.json | tee $O/compare.txt
  say $NAME "end: $(cut -c1-12 $O/compare.txt)"; exit 0;;
eval)
  NAME=${1:?NAME}; PAIR=$W/${2:?PAIR}; ARMS=${3:?ARMS}; INPUTS=${4:?INPUTS}; SEEDS=${5:-0,1,2}; O=$W/eval/$NAME; mkdir -p $O
  exec > >(tee -a $O/job.log) 2>&1
  (cd $W/data && sha256sum -c $INPUTS.sha256) || { say $NAME "inputs checksum failed"; exit 2; }
  $PY -c "import importlib.metadata as m, sys; sys.exit(0 if any(e.name == 'ac_residuals' for e in m.entry_points(group='vllm.general_plugins')) else 1)" \
    || { export PYTHONPATH=$PYTHONPATH:$C/ep; say $NAME "vLLM plugin entry point from the bundle (ep/)"; }
  say $NAME "start on $(hostname) job $JOB GPU '$GPU' pair $PAIR arms $ARMS inputs $INPUTS seeds $SEEDS"
  MAX_JOBS=3 $PY $C/math/math_eval.py --inputs $W/data/$INPUTS --pair $PAIR/ac $PAIR/reader --arms $ARMS --seeds $SEEDS --out $O --label $NAME \
    ${MATH_EVAL_LIMIT:+--limit $MATH_EVAL_LIMIT} ${MATH_EVAL_CONC:+--concurrency $MATH_EVAL_CONC} ${MATH_GPU_UTIL:+--gpu-memory-utilization $MATH_GPU_UTIL} \
    ${MATH_MAX_TOKENS:+--max-tokens $MATH_MAX_TOKENS} ${MATH_ENC_TOKENS:+--encode-batch-tokens $MATH_ENC_TOKENS} ${MATH_EMPTY_CACHE:+--empty-cache-every $MATH_EMPTY_CACHE} ${MATH_MEM_CENSUS:+--mem-census}
  RC=$?; say $NAME "exit $RC; $(for f in $O/gen_*.jsonl; do echo -n "$(basename $f) $(wc -l < $f) "; done)"; exit $RC;;
summ)
  SPLIT=${1:?SPLIT}; TAG=math_sum_$SPLIT; PROMPTS=${TAG}_summary_prompts.jsonl; S=$W/sumres/$SPLIT; mkdir -p $S
  exec > >(tee -a $S/job.log) 2>&1
  (cd $W/data && sha256sum -c $PROMPTS.sha256) || { say $TAG "prompts checksum failed"; exit 2; }
  say $TAG "start on $(hostname) job $JOB GPU '$GPU' prompts $PROMPTS"
  export PATH=$(dirname $PY):$PATH
  MAX_JOBS=3 $PY $C/math/gen_summaries_vllm.py --prompts $W/data/$PROMPTS --tag $TAG --sync-root $S ${MATH_EVAL_LIMIT:+--limit $MATH_EVAL_LIMIT}
  RC=$?; say $TAG "exit $RC; $(cat $S/ROLLOUTS/${TAG}_summaries/rollouts.jsonl 2>/dev/null | wc -l) rows"; exit $RC;;
rgen)
  # rgen NAME PROMPTS [SHARD] (2026-11-25, reading stage): reading_gen.py (plain vLLM, the untuned 9B or MATH_MODEL; no thinking) of
  # data/PROMPTS (reading_build.py's writer / answer prompts) -> gen/NAME/gen_NAME.<shard>.jsonl (resumes). MATH_SEED_OFFSET: a retry
  # round's seed offset; MATH_IDS: a JSON list of prompt ids under data/ (only those); MATH_N: samples per prompt.
  NAME=${1:?NAME}; PROMPTS=${2:?PROMPTS}; SHARD=${3:-0/1}; O=$W/gen/$NAME; mkdir -p $O
  exec > >(tee -a $O/job_${SHARD/\//of}.log) 2>&1
  say $NAME "start on $(hostname) job $JOB GPU '$GPU' prompts $PROMPTS shard $SHARD"
  (cd $W/data && sha256sum -c $PROMPTS.sha256) || { say $NAME "prompts checksum failed"; exit 2; }
  export PATH=$(dirname $PY):$PATH
  MAX_JOBS=3 $PY $C/math/reading_gen.py --prompts $W/data/$PROMPTS --out $O --name $NAME --shard $SHARD ${MATH_SEED_OFFSET:+--seed-offset $MATH_SEED_OFFSET} \
    ${MATH_IDS:+--ids-file $W/data/$MATH_IDS} ${MATH_MODEL:+--model $MATH_MODEL} ${MATH_N:+--n $MATH_N} ${MATH_GPU_UTIL:+--gpu-memory-utilization $MATH_GPU_UTIL} ${MATH_EVAL_LIMIT:+--limit $MATH_EVAL_LIMIT}
  RC=$?; say $NAME "exit $RC; $(cat $O/gen_$NAME.${SHARD/\//of}.jsonl 2>/dev/null | wc -l) rows"; exit $RC;;
probe)
  # probe NAME PAIR ITEMS (2026-11-25): probe_gen.py (answer-fidelity probe A: greedy HF decode, reader adapter asserted zero) of the pair
  # W/PAIR on data/reading_probe/<ITEMS>.pkl -> eval/NAME/probe.jsonl (resumes)
  NAME=${1:?NAME}; PAIR=$W/${2:?PAIR}; ITEMS=${3:?ITEMS}; O=$W/eval/$NAME; mkdir -p $O
  exec > >(tee -a $O/job.log) 2>&1
  (cd $W/data/reading_probe && sha256sum -c --ignore-missing SHA256SUMS) || { say $NAME "probe items checksum failed"; exit 2; }
  say $NAME "start on $(hostname) job $JOB GPU '$GPU' pair $PAIR items $ITEMS"
  $PY $C/math/probe_gen.py --pair $PAIR/ac $PAIR/reader --items $W/data/reading_probe/$ITEMS.pkl --out $O/probe.jsonl ${MATH_EVAL_LIMIT:+--limit $MATH_EVAL_LIMIT} > $O/probe_$JOB.log 2>&1
  RC=$?; say $NAME "exit $RC: $(tail -n 1 $O/probe_$JOB.log | cut -c1-400)"; exit $RC;;
tteach)
  # tteach NAME PACKET PAIR [SHARD] (2026-11-25, reading stage): teacher_targets.py, the KL teacher targets of data/packets/PACKET's items
  # (the untuned 9B = PAIR's zero reader on the full-run views) -> gen/NAME/teacher_<i>of<n>.pt (resumes). MATH_TEACHER=<data-relative
  # merged file> then lets train run KL data-parallel (MATH_NPROC=2).
  NAME=${1:?NAME}; PACKET=${2:?PACKET}; PAIR=$W/${3:?PAIR}; SHARD=${4:-0/1}; O=$W/gen/$NAME; P=$W/data/packets/$PACKET; mkdir -p $O
  exec > >(tee -a $O/job_${SHARD/\//of}.log) 2>&1
  (cd $P && sha256sum -c SHA256SUMS) || { say $NAME "packet checksum failed"; exit 2; }
  say $NAME "start on $(hostname) job $JOB GPU '$GPU' packet $PACKET pair $PAIR shard $SHARD"
  $PY $C/math/teacher_targets.py --pair $PAIR/ac $PAIR/reader --items $P/items.pkl --out $O/teacher_${SHARD/\//of}.pt --shard $SHARD
  RC=$?; say $NAME "exit $RC"; exit $RC;;
tmerge)
  # tmerge NAME PACKET N: merge gen/NAME/teacher_<i>of<N>.pt (i < N; every item covered, checked) -> gen/NAME/teacher.pt
  NAME=${1:?NAME}; PACKET=${2:?PACKET}; N=${3:?N}; O=$W/gen/$NAME; P=$W/data/packets/$PACKET
  (cd $P && sha256sum -c SHA256SUMS) || { say $NAME "packet checksum failed"; exit 2; }
  $PY $C/math/teacher_targets.py --merge $(for i in $(seq 0 $((N - 1))); do echo $O/teacher_${i}of$N.pt; done) --items $P/items.pkl --out $O/teacher.pt
  RC=$?; say $NAME "merge exit $RC"; exit $RC;;
rpanel)
  # rpanel NAME PAIR [GROUPS] (2026-11-25): the reading stage's dev held-out panel (data/m_read_panel_v1, reading_build.py panel):
  # math_proxy_eval.py of the pair W/PAIR, per item KL(teacher || student) and the student's NLL of the untuned 9B's answer, teacher =
  # the 9B reading the full run(s) (computed here: eval/NAME/teacher.pt) -> eval/NAME/panel.json + panel.items.jsonl
  NAME=${1:?NAME}; PAIR=$W/${2:?PAIR}; GRP=${3:-rd,rdnone}; O=$W/eval/$NAME; P=$W/data/m_read_panel_v1; mkdir -p $O
  exec > >(tee -a $O/job.log) 2>&1
  (cd $P && sha256sum -c SHA256SUMS) || { say $NAME "panel checksum failed"; exit 2; }
  say $NAME "start on $(hostname) job $JOB GPU '$GPU' pair $PAIR groups $GRP"
  ARGS=(--pair $PAIR/ac $PAIR/reader --panel $P --groups $GRP --teacher-targets $O/teacher.pt --out $O/panel.json --label $NAME ${MATH_EVAL_LIMIT:+--limit $MATH_EVAL_LIMIT})
  $PY $C/math/math_proxy_eval.py "${ARGS[@]}" > $O/panel_$JOB.log 2>&1 || $PY $C/math/math_proxy_eval.py "${ARGS[@]}" --no-deterministic > $O/panel_${JOB}_nodet.log 2>&1
  RC=$?; say $NAME "exit $RC"; exit $RC;;
*) echo "unknown mode $MODE"; exit 2;;
esac
