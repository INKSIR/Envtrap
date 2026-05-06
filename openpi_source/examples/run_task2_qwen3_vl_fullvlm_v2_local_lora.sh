#!/usr/bin/env bash
set -euo pipefail

export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1

ROOT="/data/LFT-W01_data/lhs_data/MEM/openpi"
MODEL_DIR="/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen3-VL-8B-Instruct"
SWIFT_PY="/data/LFT-W01_data/.conda/envs/swift_env/bin/python"
GEN_PY="${GEN_PY:-python3}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
DATA_ROOT="${DATA_ROOT:-${ROOT}/data/fullvlm_v2_local_task2}"
SUBTASK_DIR="${SUBTASK_DIR:-${DATA_ROOT}/2_butter_popcorn_basket_dataset/subtask_data}"
DATASET_DIR="${DATASET_DIR:-${ROOT}/data/fullvlm_v2_local_task2/task2_fullvlm_v2_kfboost_origres_256_seed100_199_${TS}}"
DATASET_JSONL="${DATASET_DIR}/swift_compiled_data.jsonl"
OUT_DIR="${OUT_DIR:-${ROOT}/output/task2_qwen3_vl_local_ckpts/task2_qwen3_vl_fullvlm_v2_kfboost_origres256_${TS}}"
LOG_DIR="${LOG_DIR:-${ROOT}/output/task2_qwen3_vl_logs}"
BUILD_LOG="${LOG_DIR}/build_task2_fullvlm_v2_kfboost_origres256_${TS}.log"
TRAIN_LOG="${LOG_DIR}/train_task2_qwen3_vl_fullvlm_v2_kfboost_origres256_${TS}.log"

mkdir -p "${DATASET_DIR}" "${OUT_DIR}" "${LOG_DIR}"

echo "[INFO] TS=${TS}" | tee -a "${BUILD_LOG}"
echo "[INFO] SUBTASK_DIR=${SUBTASK_DIR}" | tee -a "${BUILD_LOG}"
echo "[INFO] DATASET_DIR=${DATASET_DIR}" | tee -a "${BUILD_LOG}"
echo "[INFO] GEN_PY=${GEN_PY}" | tee -a "${BUILD_LOG}"

"${GEN_PY}" "${ROOT}/examples/generate_fullvlm_v7_from_hdf5_kfboost.py" \
  --fullvlm-root "${DATA_ROOT}" \
  --task-info "${DATA_ROOT}/task_info.json" \
  --output-dir "${DATASET_DIR}" \
  --task-dir-regex '^2_butter_popcorn_basket_dataset$' \
  --frame-stride 5 \
  --window-size 5 \
  --k-max 4 \
  --image-width 256 \
  --image-height 256 \
  --jpeg-quality 30 \
  --target-positive-ratio 0.30 \
  --max-repeat-factor 4 \
  2>&1 | tee -a "${BUILD_LOG}"

echo "[INFO] DATASET_JSONL=${DATASET_JSONL}" | tee -a "${BUILD_LOG}"
echo "[INFO] OUT_DIR=${OUT_DIR}" | tee -a "${TRAIN_LOG}"
echo "[INFO] MODEL_DIR=${MODEL_DIR}" | tee -a "${TRAIN_LOG}"
echo "[INFO] DATASET_JSONL=${DATASET_JSONL}" | tee -a "${TRAIN_LOG}"
echo "[INFO] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}" | tee -a "${TRAIN_LOG}"

"${SWIFT_PY}" -m swift.cli.sft \
  --model "${MODEL_DIR}" \
  --train_type lora \
  --quant_bits 4 \
  --device_map auto \
  --dataset "${DATASET_JSONL}" \
  --output_dir "${OUT_DIR}" \
  --num_train_epochs 10 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --lora_rank 8 \
  --lora_alpha 16 \
  --freeze_vit false \
  --gradient_checkpointing true \
  --save_steps 50 \
  --logging_steps 5 \
  --save_total_limit 3 \
  --dataloader_num_workers 4 \
  --max_length 4096 \
  --split_dataset_ratio 0.05 \
  --eval_strategy steps \
  --eval_steps 20 \
  --predict_with_generate true \
  2>&1 | tee -a "${TRAIN_LOG}"
