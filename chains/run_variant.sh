#!/usr/bin/env bash
# Run one independent arm from the pinned original cache, with the same settings.
set -euo pipefail
cd "$(dirname "$0")/.."
variant=${1:?Usage: bash chains/run_variant.sh original|dropped|pruned|random|keep-flagged GPU}
gpu=${2:?Specify one physical GPU index}
case "$variant" in original|dropped|pruned|random|keep-flagged) ;; *) exit 2 ;; esac
[[ "$gpu" =~ ^[0-9]+$ ]] || exit 2
mkdir -p ddp_runs/tmp
export TMPDIR="$PWD/ddp_runs/tmp"
export CUDA_VISIBLE_DEVICES="$gpu"
export WANDB_PROJECT="${WANDB_PROJECT:-chopper-reproduction}"
export USE_TF=0
# Lock the variant while writing its checkpoints.
exec 9>"ddp_runs/$variant.lock"
flock -n 9 || { echo "Another $variant launcher holds this lock"; exit 1; }
.venv/bin/python -u chains/train_ddp.py "$variant" --from-original \
    --gpus 1 --microbatch 4 --accum 1 --packed --vectorize-labels \
    --checkpoint-above 32768 --fused-adamw --wandb \
    2>&1 | tee -a "ddp_runs/$variant-optimized.log"
