#!/usr/bin/env bash
set -euo pipefail

# Paths
DATASET_ROOT="./datasets/SyncMotion"
MODEL_ROOT="./models/pretrained/Wan-AI/Wan2.1-T2V-1.3B"

# Caching
F=81
H=480
W=832

python -m src.cache \
    --dataset_path "${DATASET_ROOT}" \
    --dataset_type syncmotion \
    --metadata_file_name manifest.csv \
    --text_encoder_path "${MODEL_ROOT}/models_t5_umt5-xxl-enc-bf16.pth" \
    --vae_path "${MODEL_ROOT}/Wan2.1_VAE.pth" \
    --num_frames "${F}" \
    --height "${H}" \
    --width "${W}" \
    --dataloader_num_workers 2
