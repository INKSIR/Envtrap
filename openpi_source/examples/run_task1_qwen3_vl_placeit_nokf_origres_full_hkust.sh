#!/usr/bin/env bash
set -euo pipefail

export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export PYTHONUNBUFFERED=1

OPENPI_ROOT=${OPENPI_ROOT:-/data/user/hlei573/openpi}
PYTHON_BIN=${PYTHON_BIN:-/data/user/hlei573/conda_envs/openpi/bin/python}
MODEL_ID=${MODEL_ID:-/data/user/hlei573/models/Qwen3-VL-8B-Instruct}
DATASET_JSONL=${DATASET_JSONL:-/data/user/hlei573/openpi_inference/datasets/task1_subtask_placeit_nokf_origres_256x512/swift_compiled_data.jsonl}

NUM_TRAIN_EPOCHS=${NUM_TRAIN_EPOCHS:-10}
PER_DEVICE_TRAIN_BATCH_SIZE=${PER_DEVICE_TRAIN_BATCH_SIZE:-1}
GRADIENT_ACCUMULATION_STEPS=${GRADIENT_ACCUMULATION_STEPS:-8}
LEARNING_RATE=${LEARNING_RATE:-1e-5}
SAVE_STEPS=${SAVE_STEPS:-50}
LOGGING_STEPS=${LOGGING_STEPS:-5}
EVAL_STEPS=${EVAL_STEPS:-100}
MAX_LENGTH=${MAX_LENGTH:-2048}
DEEPSPEED_STAGE=${DEEPSPEED_STAGE:-zero3}
NUM_GPUS=${NUM_GPUS:-4}

STAMP=${STAMP:-$(date +%Y%m%d_%H%M%S)}
RUN_NAME=${RUN_NAME:-task1_qwen3_vl_placeit_nokf_origres_full_${STAMP}}
OUTDIR=${OUTDIR:-/data/user/hlei573/openpi_inference/output/${RUN_NAME}}
LOGDIR=${LOGDIR:-/data/user/hlei573/openpi_inference/output/task1_qwen3_vl_placeit_nokf_origres_full_logs}
LOGFILE=${LOGFILE:-${LOGDIR}/train_${STAMP}.log}
JOB_NAME=${JOB_NAME:-q3vl_t1_placeit}

mkdir -p "${OUTDIR}" "${LOGDIR}"

cd "${OPENPI_ROOT}"
echo "[INFO] host: $(hostname)" | tee -a "${LOGFILE}"
echo "[INFO] start: $(date)" | tee -a "${LOGFILE}"
echo "[INFO] outdir: ${OUTDIR}" | tee -a "${LOGFILE}"
echo "[INFO] dataset: ${DATASET_JSONL}" | tee -a "${LOGFILE}"
echo "[INFO] model: ${MODEL_ID}" | tee -a "${LOGFILE}"
echo "[INFO] train_type: full" | tee -a "${LOGFILE}"
echo "[INFO] deepspeed: ${DEEPSPEED_STAGE}" | tee -a "${LOGFILE}"
echo "[INFO] learning_rate: ${LEARNING_RATE}" | tee -a "${LOGFILE}"

srun -p acd_u --gres=gpu:${NUM_GPUS} --cpus-per-task=32 --mem=240G --time=24:00:00 --job-name="${JOB_NAME}" \
  "${PYTHON_BIN}" -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node="${NUM_GPUS}" -m swift.cli.sft \
  --model "${MODEL_ID}" \
  --train_type full \
  --deepspeed "${DEEPSPEED_STAGE}" \
  --torch_dtype bfloat16 \
  --dataset "${DATASET_JSONL}" \
  --output_dir "${OUTDIR}" \
  --num_train_epochs "${NUM_TRAIN_EPOCHS}" \
  --per_device_train_batch_size "${PER_DEVICE_TRAIN_BATCH_SIZE}" \
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}" \
  --learning_rate "${LEARNING_RATE}" \
  --freeze_llm false \
  --freeze_vit false \
  --freeze_aligner false \
  --gradient_checkpointing true \
  --save_steps "${SAVE_STEPS}" \
  --logging_steps "${LOGGING_STEPS}" \
  --save_total_limit 2 \
  --dataloader_num_workers 8 \
  --max_length "${MAX_LENGTH}" \
  --split_dataset_ratio 0.05 \
  --eval_strategy steps \
  --eval_steps "${EVAL_STEPS}" \
  --predict_with_generate true \
  2>&1 | tee -a "${LOGFILE}"

echo "[INFO] done: $(date)" | tee -a "${LOGFILE}"
