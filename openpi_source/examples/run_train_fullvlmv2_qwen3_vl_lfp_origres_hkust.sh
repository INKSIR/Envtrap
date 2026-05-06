#!/usr/bin/env bash
set -euo pipefail

TS="${1:-$(date +%Y%m%d_%H%M%S)}"

ROOT=/data/user/hlei573/openpi_inference
OPENPI=/data/user/hlei573/openpi
PY=/data/user/hlei573/conda_envs/qwen35_train/bin/python
TRAIN_PY=${OPENPI}/examples/train_task1_qwen3_5_kfboost_hf.py
MODEL_ID=/data/user/hlei573/models/Qwen3-VL-8B-Instruct
DATASET_JSONL=/data/user/hlei573/openpi_inference/datasets/task1_fullvlm_v2_kfboost_origres_256_seed100_199_20260329_032652/swift_compiled_data.jsonl

RUN_NAME=task1_qwen3_vl_fullvlm_v2_kfboost_origres256_lfphead_b2a4_${TS}
OUTDIR=${ROOT}/output/${RUN_NAME}
LOGDIR=${ROOT}/output/task1_fullvlm_v2_train_logs
LOGFILE=${LOGDIR}/train_${RUN_NAME}.log

mkdir -p "${OUTDIR}" "${LOGDIR}"

export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1
export WANDB_DISABLED=true

echo "[INFO] host=$(hostname)"
echo "[INFO] ts=${TS}"
echo "[INFO] model=${MODEL_ID}"
echo "[INFO] dataset=${DATASET_JSONL}"
echo "[INFO] outdir=${OUTDIR}"
echo "[INFO] logfile=${LOGFILE}"

cd "${OPENPI}"

"${PY}" -u "${TRAIN_PY}" \
  --dataset "${DATASET_JSONL}" \
  --model "${MODEL_ID}" \
  --output_dir "${OUTDIR}" \
  --num_train_epochs 10 \
  --per_device_train_batch_size 2 \
  --per_device_eval_batch_size 2 \
  --gradient_accumulation_steps 4 \
  --learning_rate 1e-4 \
  --logging_steps 1 \
  --eval_steps 20 \
  --save_steps 50 \
  --max_length 4096 \
  --dataloader_num_workers 8 \
  --lora_rank 8 \
  --lora_alpha 16 \
  --save_total_limit 3 \
  --lfp_head \
  --lfp_mse_loss_weight 0.1 \
  --lfp_cosine_loss_weight 0.1 \
  2>&1 | tee -a "${LOGFILE}"
