#!/usr/bin/env bash
# Run from the fork. Use the existing NVMe cache locations on rigga.
set -eo pipefail
cd "$(dirname "$0")/.."
export TMPDIR="$PWD/ddp_runs/tmp"
mkdir -p "$TMPDIR"
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.11 .venv
fi
uv pip install --python .venv/bin/python --no-cache torch==2.9.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python --no-cache transformers==4.57.3 huggingface-hub==0.36.2 numpy==1.26.4 wandb==0.22.2 protobuf==6.33.6
uv pip check --python .venv/bin/python
uv pip freeze --python .venv/bin/python > ddp_runs/environment.txt
.venv/bin/python chains/check_ddp.py
df -h .
