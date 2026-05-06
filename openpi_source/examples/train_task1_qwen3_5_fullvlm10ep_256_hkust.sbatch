#!/usr/bin/env bash
#SBATCH -p acd_u
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=180G
#SBATCH --time=24:00:00
#SBATCH --job-name=q35_t1_256

set -euo pipefail

export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

OPENPI_ROOT=/data/user/hlei573/openpi
PYTHON_BIN=/data/user/hlei573/conda_envs/openpi/bin/python
MODEL_ID=${MODEL_ID:-/data/user/hlei573/models/Qwen3.5-9B}
DATASET_DIR=${DATASET_DIR:-/data/user/hlei573/openpi_inference/datasets/fullvlm_task1_10ep_256}
DATASET_JSONL=${DATASET_JSONL:-${DATASET_DIR}/swift_compiled_data.jsonl}

STAMP=${STAMP:-$(date +%Y%m%d_%H%M%S)}
RUN_NAME=${RUN_NAME:-task1_fullvlm10ep_qwen3_5_256_openvit_${STAMP}}
OUTDIR=/data/user/hlei573/openpi_inference/output/${RUN_NAME}
LOGDIR=/data/user/hlei573/openpi_inference/output/task1_qwen3_5_fullvlm10ep_logs
LOGFILE=${LOGDIR}/train_${STAMP}.log

mkdir -p "${OUTDIR}" "${LOGDIR}"

cd "${OPENPI_ROOT}"
echo "[INFO] host: $(hostname)" | tee -a "${LOGFILE}"
echo "[INFO] start: $(date)" | tee -a "${LOGFILE}"
echo "[INFO] job_id: ${SLURM_JOB_ID:-none}" | tee -a "${LOGFILE}"
echo "[INFO] outdir: ${OUTDIR}" | tee -a "${LOGFILE}"
echo "[INFO] dataset: ${DATASET_JSONL}" | tee -a "${LOGFILE}"
echo "[INFO] model: ${MODEL_ID}" | tee -a "${LOGFILE}"

"${PYTHON_BIN}" -m swift.cli.sft \
  --model "${MODEL_ID}" \
  --train_type lora \
  --quant_bits 4 \
  --dataset "${DATASET_JSONL}" \
  --output_dir "${OUTDIR}" \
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
  --save_total_limit 2 \
  --dataloader_num_workers 4 \
  --max_length 4096 \
  --split_dataset_ratio 0.05 \
  --eval_strategy steps \
  --eval_steps 20 \
  --predict_with_generate true \
  2>&1 | tee -a "${LOGFILE}"

echo "[INFO] done: $(date)" | tee -a "${LOGFILE}"
