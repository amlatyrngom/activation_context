#!/bin/bash
# Host side (2026-11-20): publish an EC2 run's final pair as a math init on S3 (S3 -> S3 copy; nothing is executed):
#   math_ec2_init.sh RUN      cluster/ec2/runs/RUN/sync/ckpt/final/{ac,reader,meta.json} -> init/RUN_final/ + DONE
# Refuses unless meta.json says valid and complete. The folder layout is the one math_job.sh's train mode reads (ac/, reader/, DONE).
set -euo pipefail
RUN=$1
S3=s3://general-bucket-aln/activation-context-data/pre_rebuttal_20261109/math/recipe
SRC=$S3/cluster/ec2/runs/$RUN/sync/ckpt/final; DST=$S3/init/${RUN}_final
aws s3 ls $DST/DONE > /dev/null 2>&1 && { echo "$DST exists"; exit 0; }
META=$(aws s3 cp --quiet $SRC/meta.json -)
python3 -I -c "import json,sys; m=json.loads(sys.argv[1]); sys.exit(0 if m.get('valid') is True and m.get('stop_reason') == 'complete' else f'not a valid complete final: {m}')" "$META"
for f in ac/ac_modules.pt reader/adapter_model.safetensors; do aws s3 ls $SRC/$f > /dev/null || { echo "missing $SRC/$f"; exit 2; }; done
aws s3 cp --quiet --recursive $SRC/ $DST/
date -u +%FT%TZ | aws s3 cp --quiet - $DST/DONE
echo "published $DST ($(aws s3 ls --recursive $DST/ | wc -l) files): $META"
