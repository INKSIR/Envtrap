#!/usr/bin/env bash
set -euo pipefail

export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

ROOT="/data/LFT-W01_data/lhs_data/MEM/openpi"
MODEL_DIR="/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen3-VL-8B-Instruct"
DATASET="/data/LFT-W01_data/lhs_data/MEM/openpi/data/1_cookies_tomato_basket_1080p/long_horizon_sft_experiments_v2/768x432/swift_compiled_data.jsonl"
SWIFT_PY="/data/LFT-W01_data/.conda/envs/swift_env/bin/python"
SWIFT_SFT="/data/LFT-W01_data/.conda/envs/swift_env/lib/python3.10/site-packages/swift/cli/sft.py"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="${ROOT}/output/task1_qwen3_vl_768_lora_freezevit_${STAMP}"

echo "[INFO] output_dir=${OUT_DIR}"
echo "[INFO] model=${MODEL_DIR}"
echo "[INFO] dataset=${DATASET}"
echo "[INFO] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "[INFO] PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF}"

"${SWIFT_PY}" "${SWIFT_SFT}" \
  --model "${MODEL_DIR}" \
  --train_type lora \
  --quant_bits 4 \
  --device_map auto \
  --dataset "${DATASET}" \
  --output_dir "${OUT_DIR}" \
  --num_train_epochs 10 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --lora_rank 8 \
  --lora_alpha 16 \
  --freeze_vit true \
  --gradient_checkpointing true \
  --save_steps 50 \
  --logging_steps 5 \
  --save_total_limit 2 \
  --dataloader_num_workers 2 \
  --max_length 4096 \
  --split_dataset_ratio 0.05 \
  --eval_strategy steps \
  --eval_steps 20 \
  --predict_with_generate true
