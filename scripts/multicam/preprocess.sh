#!/usr/bin/env bash
set -euo pipefail

# Paths
DATASET_ROOT="./datasets/KlingTeam/MultiCamVideo-Dataset/MultiCamVideo-Dataset"
QWEN_MODEL_PATH="./models/pretrained/Qwen/Qwen2.5-VL-7B-Instruct"

torchrun --nproc-per-node=gpu \
    preprocess/multicam/generate_captions.py \
    --dataset_root "${DATASET_ROOT}" \
    --qwen_model_path "${QWEN_MODEL_PATH}"

python preprocess/multicam/build_metadata.py \
    --dataset_root "${DATASET_ROOT}"
