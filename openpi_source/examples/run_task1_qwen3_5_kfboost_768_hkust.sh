#!/usr/bin/env bash
set -euo pipefail

export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1

if [[ -n "${EXTRA_PYTHONPATH:-}" ]]; then
  export PYTHONPATH="${EXTRA_PYTHONPATH}:${PYTHONPATH:-}"
fi

PYTHON_BIN=${PYTHON_BIN:-/data/user/hlei573/conda_envs/openpi/bin/python}
TRAIN_PY=${TRAIN_PY:-/data/user/hlei573/openpi/examples/train_task1_qwen3_5_kfboost_hf.py}
MODEL_ID=${MODEL_ID:-/data/user/hlei573/models/Qwen3.5-9B}
DATASET_JSONL=${DATASET_JSONL:-/data/user/hlei573/openpi_inference/datasets/task1_long_horizon_kfboost_768x432_seed100_109_20260318_070013/swift_compiled_data.jsonl}

NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-10}
MAX_TRAIN_SAMPLES=${MAX_TRAIN_SAMPLES:-0}
MAX_EVAL_SAMPLES=${MAX_EVAL_SAMPLES:-0}
LOGGING_STEPS=${LOGGING_STEPS:-5}
EVAL_STEPS=${EVAL_STEPS:-20}
SAVE_STEPS=${SAVE_STEPS:-50}
USE_LFP=${USE_LFP:-0}
LFP_MSE_LOSS_WEIGHT=${LFP_MSE_LOSS_WEIGHT:-0.1}
LFP_COSINE_LOSS_WEIGHT=${LFP_COSINE_LOSS_WEIGHT:-0.1}

STAMP=${STAMP:-$(date +%Y%m%d_%H%M%S)}
RUN_NAME=${RUN_NAME:-task1_qwen3_5_kfboost_768_${STAMP}}
OUTDIR=/data/user/hlei573/openpi_inference/output/${RUN_NAME}
LOGDIR=/data/user/hlei573/openpi_inference/output/task1_qwen3_5_kfboost_logs
LOGFILE=${LOGDIR}/train_${STAMP}.log

mkdir -p "${OUTDIR}" "${LOGDIR}"

echo "[INFO] host: $(hostname)" | tee -a "${LOGFILE}"
echo "[INFO] start: $(date)" | tee -a "${LOGFILE}"
echo "[INFO] outdir: ${OUTDIR}" | tee -a "${LOGFILE}"
echo "[INFO] dataset: ${DATASET_JSONL}" | tee -a "${LOGFILE}"
echo "[INFO] model: ${MODEL_ID}" | tee -a "${LOGFILE}"
echo "[INFO] run_name: ${RUN_NAME}" | tee -a "${LOGFILE}"

CMD=(
  "${PYTHON_BIN}" -u "${TRAIN_PY}"
  --dataset "${DATASET_JSONL}"
  --model "${MODEL_ID}"
  --output_dir "${OUTDIR}"
  --num_train_epochs "${NUM_TRAIN_EPOCHS}"
  --logging_steps "${LOGGING_STEPS}"
  --eval_steps "${EVAL_STEPS}"
  --save_steps "${SAVE_STEPS}"
)

if [[ "${MAX_TRAIN_SAMPLES}" != "0" ]]; then
  CMD+=(--max_train_samples "${MAX_TRAIN_SAMPLES}")
fi

if [[ "${MAX_EVAL_SAMPLES}" != "0" ]]; then
  CMD+=(--max_eval_samples "${MAX_EVAL_SAMPLES}")
fi

if [[ "${USE_LFP}" == "1" ]]; then
  CMD+=(--lfp_head)
  CMD+=(--lfp_mse_loss_weight "${LFP_MSE_LOSS_WEIGHT}")
  CMD+=(--lfp_cosine_loss_weight "${LFP_COSINE_LOSS_WEIGHT}")
fi

printf '[INFO] command:' | tee -a "${LOGFILE}"
printf ' %q' "${CMD[@]}" | tee -a "${LOGFILE}"
printf '\n' | tee -a "${LOGFILE}"

"${CMD[@]}" 2>&1 | tee -a "${LOGFILE}"

echo "[INFO] done: $(date)" | tee -a "${LOGFILE}"
