#!/usr/bin/env bash
set -euo pipefail

# Paths
DATASET_ROOT="./datasets/SyncMotion"
MODEL_ROOT="./models/pretrained/Wan-AI/Wan2.1-T2V-1.3B"
RESUME="./models/train/SwiftCam-MultiCam-1.3B/<timestamp>/checkpoints/step5000.ckpt"
OUTPUT_ROOT="./models/train"
PROJECT_NAME="SwiftCam-SyncMotion-1.3B"
RUN_NAME=$(date +%Y%m%d_%H%M%S)

# Training
BS=2
ACCUM=1
LR=1e-4
MAX_STEPS=10000
SAVE_FREQ=5000

# Camera control
ROPE_TYPE="fbank_patch_prope"
CAMERA_REFERENCE_MODE="per_frame"
FBANK_PAIRS=16
TRANSLATION_SCALE=10

python -m src.train \
    --dataset_path "${DATASET_ROOT}" \
    --dataset_type syncmotion \
    --metadata_file_name manifest.csv \
    --dit_path "${MODEL_ROOT}/diffusion_pytorch_model.safetensors" \
    --resume_ckpt_path "${RESUME}" \
    --output_path "${OUTPUT_ROOT}" \
    --project_name "${PROJECT_NAME}" \
    --run_name "${RUN_NAME}" \
    --batch_size "${BS}" \
    --accumulate_grad_batches "${ACCUM}" \
    --learning_rate "${LR}" \
    --max_steps "${MAX_STEPS}" \
    --save_every_n_steps "${SAVE_FREQ}" \
    --dataloader_num_workers 2 \
    --use_gradient_checkpointing \
    --translation_scale "${TRANSLATION_SCALE}" \
    --rope_type "${ROPE_TYPE}" \
    --camera_reference_mode "${CAMERA_REFERENCE_MODE}" \
    --fbank_pairs "${FBANK_PAIRS}" \
    --fbank_apply_vo \
    --no_control_adapter_add_tokens
