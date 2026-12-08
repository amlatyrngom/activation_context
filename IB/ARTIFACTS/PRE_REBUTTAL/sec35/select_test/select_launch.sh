#!/bin/bash
# Host side (2026-12-08): stage the select -> text scripts on S3 sec35/select_test/code/ and run select_node.sh on a SkyPilot EC2 node as
# ONE sky job (so the 30-min idle autodown counts it).  select_launch.sh NODE SPLIT LIMIT KS...
#   e.g. select_launch.sh selA dev1000 50 100 200     (smoke)      select_launch.sh selA test1000 0 100 200     (held-out read)
# Create the node first:  .venv/bin/python -m activation.cloud.sky setup --name selA --gpu rtx6000pro --spot --instance-type g7e.4xlarge
set -euo pipefail
NODE=$1; shift
HERE=$(cd "$(dirname "$0")" && pwd); ROOT=$(git -C $HERE rev-parse --show-toplevel)
B=general-bucket-aln; K=activation-context-data/pre_rebuttal_20261109/sec35/select_test/code
for f in select_node.sh select_phase.py select_read.py; do aws s3 cp --quiet $HERE/$f s3://$B/$K/$f; done
aws s3 cp --quiet $ROOT/IB/ARTIFACTS/PRE_REBUTTAL/sec35/kit/s3x.py s3://$B/$K/s3x.py
BOOT="[ -x /root/s3venv/bin/python ] || { /usr/local/bin/uv venv -q /root/s3venv && /usr/local/bin/uv pip install -q --python /root/s3venv/bin/python boto3; }; \
mkdir -p /root/seltest/scripts && /root/s3venv/bin/python -c \"import boto3; boto3.client('s3').download_file('$B', '$K/select_node.sh', '/root/seltest/node.sh')\" \
&& bash /root/seltest/node.sh $*"
cd $ROOT && exec .venv/bin/python -m activation.cloud.sky exec $NODE -- bash -c "$BOOT"
