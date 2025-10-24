#!/bin/bash
echo "Job started at $(date)"

MODEL_PATH="Your Model Path"
IMG_PATH="ScreenSpot-Pro/images"
TEST_JSON="ScreenSpot-Pro/annotations/merged.json"
TEST_NAME="VPSG"

SEEDS="15 23 42"
ALPHA_DIGIT=0.55         # digit token guidance 权重
DECAY=0.4                # coefficient decay

CUDA_VISIBLE_DEVICES=0 python main.py \
    --model_path "${MODEL_PATH}" \
    --image_path "${IMG_PATH}" \
    --test_json "${TEST_JSON}" \
    --test_name "${TEST_NAME}" \
    --seeds ${SEEDS} \
    --alpha_digit ${ALPHA_DIGIT} \
    --decay ${DECAY}

echo "Job ended at $(date)"