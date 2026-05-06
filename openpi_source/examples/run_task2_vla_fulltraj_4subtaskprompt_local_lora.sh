#!/usr/bin/env bash
set -euo pipefail

export PYTHONNOUSERSITE=1
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"

ROOT="/data/LFT-W01_data/lhs_data/MEM/openpi"
VENV_DIR="${VENV_DIR:-${ROOT}/.venv}"
PY_BIN="${PY_BIN:-${VENV_DIR}/bin/python}"
TFDS_BIN="${TFDS_BIN:-${VENV_DIR}/bin/tfds}"
REMOTE_HOST="${REMOTE_HOST:-hlei573@10.120.48.26}"
REMOTE_DATA_DIR="${REMOTE_DATA_DIR:-/data/user/hlei573/data/full_trajectory_v2/2_butter_popcorn_basket_dataset}"
LOCAL_DATA_ROOT="${LOCAL_DATA_ROOT:-${ROOT}/data/full_trajectory_v2_local_task2}"
LOCAL_DATA_DIR="${LOCAL_DATA_ROOT}/2_butter_popcorn_basket_dataset"
LOCAL_HDF5_GLOB="${LOCAL_DATA_DIR}/*.hdf5"

TFDS_DATA_DIR="${TFDS_DATA_DIR:-${ROOT}/tensorflow_datasets}"
RAW_DATASET_NAME="${RAW_DATASET_NAME:-fullvlm_task2_fulltraj_4subtaskprompt_dataset}"
REPO_ID="${REPO_ID:-lhs/fullvlm_task2_fulltraj_4subtaskprompt}"
CONFIG_NAME="${CONFIG_NAME:-pi05_libero_task2_fulltraj_4subtaskprompt_lora}"

HF_HOME="${HF_HOME:-/data/LFT-W01_data/.cache/huggingface}"
HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-${HF_HOME}/lerobot}"

TS="${TS:-$(date +%Y%m%d_%H%M%S)}"
EXP_NAME="${EXP_NAME:-task2_fulltraj_4subtaskprompt_${TS}}"
CHECKPOINT_ROOT="${ROOT}/checkpoints/${CONFIG_NAME}/${EXP_NAME}"
LOG_DIR="${ROOT}/output/pi05_task2_logs"
COPY_LOG="${LOG_DIR}/copy_${CONFIG_NAME}_${TS}.log"
BUILD_LOG="${LOG_DIR}/build_${RAW_DATASET_NAME}_${TS}.log"
CONVERT_LOG="${LOG_DIR}/convert_${REPO_ID//\//_}_${TS}.log"
NORM_LOG="${LOG_DIR}/compute_norm_stats_${CONFIG_NAME}_${TS}.log"
TRAIN_LOG="${LOG_DIR}/train_${CONFIG_NAME}_${EXP_NAME}_${TS}.log"
RUN_META="${LOG_DIR}/run_${CONFIG_NAME}_${TS}.env"

mkdir -p "${LOCAL_DATA_DIR}" "${TFDS_DATA_DIR}" "${HF_LEROBOT_HOME}" "${LOG_DIR}"

echo "ROOT=${ROOT}" | tee "${RUN_META}"
echo "VENV_DIR=${VENV_DIR}" | tee -a "${RUN_META}"
echo "PY_BIN=${PY_BIN}" | tee -a "${RUN_META}"
echo "TFDS_BIN=${TFDS_BIN}" | tee -a "${RUN_META}"
echo "REMOTE_HOST=${REMOTE_HOST}" | tee -a "${RUN_META}"
echo "REMOTE_DATA_DIR=${REMOTE_DATA_DIR}" | tee -a "${RUN_META}"
echo "LOCAL_DATA_DIR=${LOCAL_DATA_DIR}" | tee -a "${RUN_META}"
echo "TFDS_DATA_DIR=${TFDS_DATA_DIR}" | tee -a "${RUN_META}"
echo "RAW_DATASET_NAME=${RAW_DATASET_NAME}" | tee -a "${RUN_META}"
echo "REPO_ID=${REPO_ID}" | tee -a "${RUN_META}"
echo "CONFIG_NAME=${CONFIG_NAME}" | tee -a "${RUN_META}"
echo "EXP_NAME=${EXP_NAME}" | tee -a "${RUN_META}"
echo "CHECKPOINT_ROOT=${CHECKPOINT_ROOT}" | tee -a "${RUN_META}"
echo "COPY_LOG=${COPY_LOG}" | tee -a "${RUN_META}"
echo "BUILD_LOG=${BUILD_LOG}" | tee -a "${RUN_META}"
echo "CONVERT_LOG=${CONVERT_LOG}" | tee -a "${RUN_META}"
echo "NORM_LOG=${NORM_LOG}" | tee -a "${RUN_META}"
echo "TRAIN_LOG=${TRAIN_LOG}" | tee -a "${RUN_META}"

echo "[INFO] Syncing task2 full trajectory HDF5 from HKUST" | tee "${COPY_LOG}"
rsync -av --ignore-existing "${REMOTE_HOST}:${REMOTE_DATA_DIR}/" "${LOCAL_DATA_DIR}/" 2>&1 | tee -a "${COPY_LOG}"

if ! find "${LOCAL_DATA_DIR}" -maxdepth 1 -type f -name '*.hdf5' | grep -q .; then
  echo "[ERROR] No HDF5 files found in ${LOCAL_DATA_DIR}" | tee -a "${COPY_LOG}"
  exit 1
fi

if [ ! -x "${PY_BIN}" ]; then
  echo "[ERROR] Python binary not executable: ${PY_BIN}" | tee -a "${RUN_META}"
  exit 1
fi

if [ ! -x "${TFDS_BIN}" ]; then
  echo "[ERROR] TFDS binary not executable: ${TFDS_BIN}" | tee -a "${RUN_META}"
  exit 1
fi

echo "[INFO] Building TFDS dataset ${RAW_DATASET_NAME}" | tee "${BUILD_LOG}"
(
  cd "${ROOT}/RoboCerebra/rlds_dataset_builder/RoboCerebraDataset"
  FULLVLM_TASK2_FULLTRAJ_GLOB="${LOCAL_HDF5_GLOB}" \
  TFDS_DATA_DIR="${TFDS_DATA_DIR}" \
  HF_LEROBOT_HOME="${HF_LEROBOT_HOME}" \
  "${TFDS_BIN}" build "${RAW_DATASET_NAME}" --overwrite --data_dir "${TFDS_DATA_DIR}"
) 2>&1 | tee -a "${BUILD_LOG}"

echo "[INFO] Converting TFDS to LeRobot repo ${REPO_ID}" | tee "${CONVERT_LOG}"
(
  cd "${ROOT}"
  TFDS_DATA_DIR="${TFDS_DATA_DIR}" \
  HF_LEROBOT_HOME="${HF_LEROBOT_HOME}" \
  "${PY_BIN}" examples/libero/convert_libero_data_to_lerobot.py \
    --data_dir "${TFDS_DATA_DIR}" \
    --repo_name "${REPO_ID}" \
    --raw_dataset_names "${RAW_DATASET_NAME}"
) 2>&1 | tee -a "${CONVERT_LOG}"

if [ ! -d "${HF_LEROBOT_HOME}/${REPO_ID}" ]; then
  echo "[ERROR] LeRobot dataset missing: ${HF_LEROBOT_HOME}/${REPO_ID}" | tee -a "${CONVERT_LOG}"
  exit 1
fi

echo "[INFO] Computing norm stats for ${CONFIG_NAME}" | tee "${NORM_LOG}"
(
  cd "${ROOT}"
  HF_LEROBOT_HOME="${HF_LEROBOT_HOME}" \
  "${PY_BIN}" scripts/compute_norm_stats.py --config-name "${CONFIG_NAME}"
) 2>&1 | tee -a "${NORM_LOG}"

echo "[INFO] Launching training for ${CONFIG_NAME} / ${EXP_NAME}" | tee "${TRAIN_LOG}"
nohup bash -lc "
  set -euo pipefail
  cd '${ROOT}'
  export CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}'
  export XLA_PYTHON_CLIENT_MEM_FRACTION='${XLA_PYTHON_CLIENT_MEM_FRACTION}'
  export HF_LEROBOT_HOME='${HF_LEROBOT_HOME}'
  export PYTHONNOUSERSITE=1
  export PYTHONUNBUFFERED=1
  '${PY_BIN}' scripts/train.py '${CONFIG_NAME}' --exp-name='${EXP_NAME}' --overwrite
" >> "${TRAIN_LOG}" 2>&1 &
TRAIN_PID=$!
echo "TRAIN_PID=${TRAIN_PID}" | tee -a "${RUN_META}"

LOSS_LINE=""
DEADLINE=$(( $(date +%s) + ${MONITOR_TIMEOUT_SECS:-3600} ))
while [ "$(date +%s)" -lt "${DEADLINE}" ]; do
  if grep -m1 -E "'loss':|train_loss" "${TRAIN_LOG}" >/dev/null 2>&1; then
    LOSS_LINE="$(grep -m1 -E "'loss':|train_loss" "${TRAIN_LOG}")"
    echo "[INFO] First loss observed: ${LOSS_LINE}" | tee -a "${TRAIN_LOG}" "${RUN_META}"
    exit 0
  fi
  if ! kill -0 "${TRAIN_PID}" >/dev/null 2>&1; then
    echo "[ERROR] Training process exited before loss appeared" | tee -a "${TRAIN_LOG}"
    exit 1
  fi
  sleep 10
done

echo "[ERROR] Timed out waiting for first loss in ${TRAIN_LOG}" | tee -a "${TRAIN_LOG}"
exit 1
