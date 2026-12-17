#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p ddp_runs/{tmp,wiki}
export TMPDIR="$PWD/ddp_runs/tmp"
# Preserve the user's existing Hub credentials while placing downloads on NVMe.
export HF_HUB_CACHE="$PWD/ddp_runs/wiki/hf"
export HF_XET_CACHE="$PWD/ddp_runs/wiki/xet"
export HF_HUB_DISABLE_XET=1
if ! .venv/bin/python -c 'import pyarrow.parquet' 2>/dev/null; then
    uv pip install --python .venv/bin/python --no-deps pyarrow==20.0.0
fi
.venv/bin/python -u chains/eval_wiki.py "$@" 2>&1 | tee -a ddp_runs/wiki/eval.log
