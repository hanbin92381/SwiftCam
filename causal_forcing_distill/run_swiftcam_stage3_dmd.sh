#!/usr/bin/env bash
set -euo pipefail

# Run from causal_forcing_distill/.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export PYTHONPATH="..:${PYTHONPATH:-}"
export OMP_NUM_THREADS=4
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export PYTHONUNBUFFERED=1

RUN_NAME="swiftcam_stage3_$(date +%Y%m%d_%H%M%S)"
LOG_DIR="logs/${RUN_NAME}"
MASTER_PORT=29652

IFS=',' read -r -a GPUS <<< "${CUDA_VISIBLE_DEVICES}"
NPROC_PER_NODE=${#GPUS[@]}

mkdir -p "${LOG_DIR}"
cp configs/swiftcam_stage3_dmd_chunkwise.yaml "${LOG_DIR}/config.yaml"

printf '\n===== %s =====\n' "$(date '+%F %T')" | tee -a "${LOG_DIR}/train.log"
torchrun \
  --standalone \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_port="${MASTER_PORT}" \
  train.py \
  --config_path configs/swiftcam_stage3_dmd_chunkwise.yaml \
  --logdir "${LOG_DIR}" \
  --wandb-save-dir "${LOG_DIR}/wandb" \
  --disable-wandb \
  --no_visualize 2>&1 | tee -a "${LOG_DIR}/train.log"
