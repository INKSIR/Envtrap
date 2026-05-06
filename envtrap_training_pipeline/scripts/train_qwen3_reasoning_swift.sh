#!/usr/bin/env bash
set -euo pipefail

export PYTHONNOUSERSITE=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-2}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

ROOT="${ROOT:-$(cd "$(dirname "$0")/../../.." && pwd)}"
MODEL_DIR="${MODEL_DIR:-/path/to/Qwen3-VL-8B-Instruct}"
DATASET_JSONL="${DATASET_JSONL:-${ROOT}/combined_multitask_datasets_v1/qwen3_reasoning_dataset_v1/swift_compiled_data.jsonl}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/training_output}"
RUN_TAG="${RUN_TAG:-qwen3_reasoning_multitask_fullft}"
SWIFT_PY="${SWIFT_PY:-python}"
SWIFT_SFT="${SWIFT_SFT:-$(python -c 'import swift,os; print(os.path.join(os.path.dirname(swift.__file__),\"cli\",\"sft.py\"))' 2>/dev/null || true)}"
LOG_ROOT="${LOG_ROOT:-${OUT_ROOT}/qwen3_reasoning_train_logs}"

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_NAME="${RUN_TAG}_${STAMP}"
OUT_DIR="${OUT_ROOT}/${RUN_NAME}"
LOG_FILE="${LOG_ROOT}/train_${RUN_NAME}.log"

mkdir -p "${OUT_DIR}" "${LOG_ROOT}"

echo "[INFO] run_name=${RUN_NAME}"
echo "[INFO] output_dir=${OUT_DIR}"
echo "[INFO] model=${MODEL_DIR}"
echo "[INFO] dataset=${DATASET_JSONL}"
echo "[INFO] log=${LOG_FILE}"
echo "[INFO] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
if [[ -z "${SWIFT_SFT}" || ! -f "${SWIFT_SFT}" ]]; then
  echo "[ERROR] Cannot locate swift cli sft.py. Set SWIFT_SFT explicitly." >&2
  exit 1
fi
if [[ "${MODEL_DIR}" == "/path/to/Qwen3-VL-8B-Instruct" ]]; then
  echo "[ERROR] Please set MODEL_DIR to your local base model path." >&2
  exit 1
fi

"${SWIFT_PY}" "${SWIFT_SFT}" \
  --model "${MODEL_DIR}" \
  --train_type full \
  --device_map auto \
  --dataset "${DATASET_JSONL}" \
  --output_dir "${OUT_DIR}" \
  --num_train_epochs "${NUM_TRAIN_EPOCHS:-3}" \
  --per_device_train_batch_size "${TRAIN_BS:-1}" \
  --gradient_accumulation_steps "${GRAD_ACC:-8}" \
  --learning_rate "${LR:-2e-5}" \
  --freeze_vit "${FREEZE_VIT:-false}" \
  --gradient_checkpointing true \
  --save_steps "${SAVE_STEPS:-100}" \
  --logging_steps "${LOGGING_STEPS:-5}" \
  --save_total_limit "${SAVE_TOTAL_LIMIT:-3}" \
  --dataloader_num_workers "${NUM_WORKERS:-4}" \
  --max_length "${MAX_LENGTH:-2048}" \
  --split_dataset_ratio "${VAL_RATIO:-0.02}" \
  --eval_strategy steps \
  --eval_steps "${EVAL_STEPS:-50}" \
  --predict_with_generate false \
  2>&1 | tee -a "${LOG_FILE}"

echo "[DONE] Training finished. out=${OUT_DIR}"
