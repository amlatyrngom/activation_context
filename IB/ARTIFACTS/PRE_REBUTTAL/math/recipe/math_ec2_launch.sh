#!/bin/bash
# Host side (2026-11-20): run one math_job.sh job on a SkyPilot EC2 node as one sky job (math_ec2_node.sh on the node).
#   math_ec2_launch.sh NODE BUNDLE KIND NAME FETCH -- <math_job.sh arguments>
#   e.g. math_ec2_launch.sh mL1 math_code_v8 runs M_9b_smoke16 packet:m_s1j_smoke16_v1 -- MATH_FRESH=1 MATH_ENCODER=Qwen/Qwen3.5-9B \
#          MATH_PROXY=0 MATH_REPORT=1000 MATH_CKPT=1000 train M_9b_smoke16 m_s1j_smoke16_v1 none kl
# Stages on S3 math/recipe/code/: the node script, math_job.sh, s3x.py and the bundle (+ sha256), all from this host; the node checks
# the bundle against its MANIFEST. MATH_MODELS (env) = the HF models the node fetches (default the 9B and the 2B). Node names must not start with dv or cmp (the compaction nodes); keep `sky ls` at 4 or fewer.
set -euo pipefail
NODE=$1; BUNDLE=$2; KIND=$3; NAME=$4; FETCH=$5; shift 5; [ "${1:-}" = "--" ] && shift
case $NODE in dv*|cmp*) echo "refusing node name $NODE (compaction's)"; exit 2;; esac
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(git -C $HERE rev-parse --show-toplevel)
K=activation-context-data/pre_rebuttal_20261109/math/recipe/code
CODE=$ROOT/IB/TMP/PRE_REBUTTAL/math_recipe/code
aws s3 cp --quiet $HERE/math_ec2_node.sh s3://general-bucket-aln/$K/math_ec2_node.sh
aws s3 cp --quiet $HERE/math_job.sh s3://general-bucket-aln/$K/math_job.sh
aws s3 cp --quiet $ROOT/IB/ARTIFACTS/PRE_REBUTTAL/sec35/kit/s3x.py s3://general-bucket-aln/$K/s3x.py
for f in $BUNDLE.tar.gz $BUNDLE.tar.gz.sha256; do
  aws s3 ls s3://general-bucket-aln/$K/$f > /dev/null 2>&1 || aws s3 cp --quiet $CODE/$f s3://general-bucket-aln/$K/$f; done
BOOT="[ -x /root/s3venv/bin/python ] || { /usr/local/bin/uv venv -q /root/s3venv && /usr/local/bin/uv pip install -q --python /root/s3venv/bin/python boto3; }; \
mkdir -p /root/math1/node && /root/s3venv/bin/python -c \"import boto3; c = boto3.client('s3'); \
[c.download_file('general-bucket-aln', '$K/' + f, '/root/math1/node/' + f) for f in ('math_ec2_node.sh', 's3x.py')]\" \
&& MATH_MODELS='${MATH_MODELS:-Qwen/Qwen3.5-9B Qwen/Qwen3.5-2B}' bash /root/math1/node/math_ec2_node.sh $BUNDLE $KIND $NAME $FETCH -- $*"
cd $ROOT && exec .venv/bin/python -m activation.cloud.sky exec $NODE -- bash -c "$BOOT"
