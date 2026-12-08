#!/bin/bash
# Select -> text on one SkyPilot EC2 GPU (2026-12-08), run as ONE sky job by select_launch.sh:  bash select_node.sh SPLIT LIMIT KS...
#   SPLIT dev1000 LIMIT 50 = the smoke test; SPLIT test1000 LIMIT 0 = the held-out read (all 1,000).
# Reads (never writes) S3 sec35/code (sec35_code_v5, the bundle of the untuned text test row), sec35/data/hotpot_tasks_bm25e_v1 and the
# scripts staged under sec35/select_test/code/; writes ONLY to S3 sec35/select_test/out/<SPLIT>/ (after every step). A rerun restores
# that folder first and skips finished files (select files, and the reader's per-question rows).
# Steps: (1) select_phase.py: the untuned Qwen3.5-2B (vLLM, greedy, cap 64) picks <= 2 of every 20 BM25 passages, both k in one process;
#        (2) per k, select_read.py: the untuned Qwen3.5-9B reads them as text (text_lora_eval_hf.py --base, batch 8, cap 1024).
set -uo pipefail
SPLIT=$1; LIMIT=$2; shift 2; KS="$*"
B=general-bucket-aln; S3=s3://$B/activation-context-data/pre_rebuttal_20261109/sec35; O=$S3/select_test
W=/root/seltest; PY=/opt/activation/.venv/bin/python; BUNDLE=sec35_code_v5.tar.gz; C=$W/code/${BUNDLE%.tar.gz}; D=$W/data/hotpot_tasks_bm25e_v1
OUT=$W/out/$SPLIT; mkdir -p $W/code $W/data $W/scripts $OUT
say() { echo "$(date -u +%FT%TZ) [select_node] $*"; }
(cd /root/sky_workdir && UV_PROJECT_ENVIRONMENT=/opt/activation/.venv /usr/local/bin/uv sync --frozen -q) || { say "uv sync failed"; exit 2; }
[ -x /root/s3venv/bin/python ] || { /usr/local/bin/uv venv -q /root/s3venv && /usr/local/bin/uv pip install -q --python /root/s3venv/bin/python boto3; }
X() { /root/s3venv/bin/python $W/scripts/s3x.py "$@"; }
/root/s3venv/bin/python - <<PYEOF || { say "s3x fetch failed"; exit 2; }
import boto3; boto3.client("s3").download_file("$B", "activation-context-data/pre_rebuttal_20261109/sec35/select_test/code/s3x.py", "$W/scripts/s3x.py")
PYEOF
X getdir $O/code/ $W/scripts/ || exit 2
for f in $BUNDLE $BUNDLE.sha256; do [ -f $W/code/$f ] || X get $S3/code/$f $W/code/$f || exit 2; done
(cd $W/code && sha256sum -c $BUNDLE.sha256) || exit 2
[ -f $C/MANIFEST.json ] || { mkdir -p $C.tmp && tar -xzf $W/code/$BUNDLE -C $C.tmp && mv -T $C.tmp $C; }
X getdir $S3/data/hotpot_tasks_bm25e_v1/ $D/ || exit 2
for m in Qwen/Qwen3.5-9B Qwen/Qwen3.5-2B; do
  for t in 1 2 3; do timeout 1800 env -u HF_TOKEN $PY -c "from huggingface_hub import snapshot_download as s; s('$m', token=False)" > /dev/null && break; done
done
X getdir $O/out/$SPLIT/ $OUT/ || true                       # resume
up() { X putdir $OUT/ $O/out/$SPLIT/ > /dev/null || say "upload failed"; }
export PYTHONUNBUFFERED=1 TZ=UTC TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True RQ_THINKING=0 \
       HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_WORKER_MULTIPROC_METHOD=spawn TRITON_CACHE_DIR=$W/triton_cache
unset HF_TOKEN HUGGING_FACE_HUB_TOKEN
LIM=(); [ "$LIMIT" != 0 ] && LIM=(--limit $LIMIT)
say "start on $(hostname) GPU '$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)' split $SPLIT limit $LIMIT ks $KS"
FAIL=0
PYTHONPATH=$C/rq_kit $PY $W/scripts/select_phase.py --data $D --split $SPLIT --ks $KS --out-dir $OUT "${LIM[@]}" 2>&1 | tee -a $OUT/select_phase.log
[ ${PIPESTATUS[0]} = 0 ] || { say "select phase FAILED"; up; exit 1; }
up
for k in $KS; do T=$OUT/select_r.$SPLIT.k$k; [ -f $T.summary.json ] && continue
  say "read k=$k"
  PYTHONPATH=$C/text_lora:$C:$C/kit:$C/rq_kit RQ_KIT=$C/rq_kit SEC45_RQ_KIT=$C/rq_kit CQA_BENCH=$C/bench TEXT_MODEL_ID=Qwen/Qwen3.5-9B $PY $W/scripts/select_read.py $OUT/$SPLIT.sel${k}r.select.jsonl \
    --data $D --split $SPLIT --base --max-new 1024 --batch 8 --out $T.jsonl --label select_r_k$k "${LIM[@]}" > $T.log 2>&1 || { FAIL=1; say "read k=$k FAILED"; }
  tail -1 $T.log; up
done
say "end (fail=$FAIL)"; echo "[select_node $SPLIT] exit $FAIL"; exit $FAIL
