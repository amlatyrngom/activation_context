#!/bin/bash
# Math recipe on a SkyPilot EC2 (spot) RTX PRO 6000 node (2026-11-20; run ON the node by math_ec2_launch.sh, as one sky job):
#   bash math_ec2_node.sh BUNDLE KIND NAME FETCH -- <math_job.sh arguments>
#     KIND / NAME  the output folder W/KIND/NAME (KIND = runs | eval | gen) mirrored to S3 math/recipe/cluster/ec2/KIND/NAME/
#     FETCH        comma-separated inputs from S3 math/recipe/: packet:P (packets/P -> data/packets/P), panel:P (packets/P -> data/P),
#                  data:F (data/F [+ F.sha256] -> data/F), init:I (init/I -> init/I), proxyref (proxyref/* -> data/), none
# Prep as sec35/jobs/ec2_prep.sh: the project venv synced to the lock, boto3 in its own venv, the code bundle from S3 (sha256 of the
# tarball and of every file against MANIFEST.json), Qwen3.5-9B / 2B (MATH_MODELS) into the HF cache. Then W/KIND/NAME is restored
# from S3 (a reclaimed spot node's last upload, the recovery slot with optimizer.pt included), math_job.sh runs with W=/root/math1
# (its EC2 branch; MATH_PY = the image venv), and the folder goes to S3 every 10 min and at the end. Nothing here prints credentials.
set -uo pipefail
BUNDLE=$1; KIND=$2; NAME=$3; FETCH=$4; shift 4; [ "${1:-}" = "--" ] && shift
S3=s3://general-bucket-aln/activation-context-data/pre_rebuttal_20261109/math/recipe
W=/root/math1; PY=/opt/activation/.venv/bin/python; S3PY=/root/s3venv/bin/python; HERE=$W/node
mkdir -p $W/code $W/data/packets $W/init $W/jobs $W/$KIND/$NAME $W/logs
LOG=$W/logs/node_${KIND}_${NAME}.log
say() { echo "$(date -u +%FT%TZ) [math ec2 $KIND/$NAME] $*" | tee -a $LOG; }
X() { $S3PY $HERE/s3x.py "$@"; }
say "prep on $(hostname): GPU $(nvidia-smi --query-gpu=name,memory.used --format=csv,noheader | head -1)"
(cd /root/sky_workdir && UV_PROJECT_ENVIRONMENT=/opt/activation/.venv /usr/local/bin/uv sync --frozen -q) || { say "uv sync failed"; exit 2; }
X get $S3/code/math_job.sh $W/jobs/math_job.sh || { say "no math_job.sh on S3"; exit 2; }
if [ ! -f $W/code/$BUNDLE/MANIFEST.json ]; then
  for f in $BUNDLE.tar.gz $BUNDLE.tar.gz.sha256; do X get $S3/code/$f $W/code/$f || { say "no $f on S3"; exit 2; }; done
  (cd $W/code && [ "$(sha256sum < $BUNDLE.tar.gz | cut -c1-64)" = "$(cut -c1-64 $BUNDLE.tar.gz.sha256)" ]) || { say "bundle sha256 mismatch"; exit 2; }
  rm -rf $W/code/$BUNDLE.tmp && mkdir -p $W/code/$BUNDLE.tmp && tar -xzf $W/code/$BUNDLE.tar.gz -C $W/code/$BUNDLE.tmp || exit 2
  $PY -I -c "
import hashlib, json, sys
from pathlib import Path
root = Path(sys.argv[1]); files = json.loads((root / 'MANIFEST.json').read_text())['files']
bad = [n for n, h in files.items() if hashlib.sha256((root / n).read_bytes()).hexdigest() != h]
sys.exit(f'{len(bad)} files differ from MANIFEST.json: {bad[:3]}' if bad else 0)" $W/code/$BUNDLE.tmp || { say "bundle MANIFEST check failed"; exit 2; }
  mv -T $W/code/$BUNDLE.tmp $W/code/$BUNDLE
fi
for item in ${FETCH//,/ }; do
  case $item in
    none) ;;
    packet:*) p=${item#packet:}; [ -f $W/data/packets/$p/SHA256SUMS ] || X getdir $S3/packets/$p/ $W/data/packets/$p/; (cd $W/data/packets/$p && sha256sum -c --quiet SHA256SUMS) || { say "packet $p checksum failed"; exit 2; };;
    panel:*) p=${item#panel:}; [ -f $W/data/$p/SHA256SUMS ] || X getdir $S3/packets/$p/ $W/data/$p/; (cd $W/data/$p && sha256sum -c --quiet SHA256SUMS) || { say "panel $p checksum failed"; exit 2; };;
    data:*) f=${item#data:}; [ -f $W/data/$f ] || X get $S3/data/$f $W/data/$f || { say "no data/$f on S3"; exit 2; }
            [ -f $W/data/$f.sha256 ] || X get $S3/data/$f.sha256 $W/data/$f.sha256 || true
            [ -f $W/data/$f.sha256 ] && { (cd $W/data && sha256sum -c --quiet $f.sha256) || { say "data/$f checksum failed"; exit 2; }; };;
    init:*) i=${item#init:}; [ -f $W/init/$i/DONE ] || X getdir $S3/init/$i/ $W/init/$i/ || { say "no init/$i on S3"; exit 2; };;
    proxyref) for f in teacher_mdev.pt teacher_mdev.json proxy_ref_mdev.json; do [ -f $W/data/$f ] || X get $S3/proxyref/$f $W/data/$f; done;;
    *) say "unknown fetch item $item"; exit 2;;
  esac
done
for m in ${MATH_MODELS:-Qwen/Qwen3.5-9B Qwen/Qwen3.5-2B}; do
  for t in 1 2 3; do timeout 2400 env -u HF_TOKEN $PY -c "from huggingface_hub import snapshot_download as s; s('$m', token=False)" > /dev/null 2>&1 && break; done
done
D=$W/$KIND/$NAME
export S3X_ALLOW_OPTIMIZER=1
X getdir $S3/cluster/ec2/$KIND/$NAME/ $D/ > /dev/null 2>&1 && say "restored $(ls $D | wc -l) entries from S3" || true
up() { X putdir $D $S3/cluster/ec2/$KIND/$NAME/ > /dev/null 2>&1; X put $LOG $S3/cluster/ec2/logs/$(basename $LOG) > /dev/null 2>&1; }
( while sleep 600; do up; done ) & LOOP=$!
trap 'kill $LOOP 2>/dev/null; up' EXIT
say "run: math_job.sh MATH_BUNDLE=$BUNDLE MATH_PY=$PY $*"
bash $W/jobs/math_job.sh MATH_BUNDLE=$BUNDLE MATH_PY=$PY "$@" >> $LOG 2>&1
RC=$?
kill $LOOP 2>/dev/null; up
say "exit $RC (uploaded to $S3/cluster/ec2/$KIND/$NAME/)"
exit $RC
