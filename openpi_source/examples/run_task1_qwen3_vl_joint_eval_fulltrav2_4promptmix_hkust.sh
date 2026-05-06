#!/usr/bin/env bash
set -euo pipefail

OPENPI_ROOT=/data/user/hlei573/openpi
INFER_ROOT=/data/user/hlei573/openpi_inference
OPENPI_PYTHON=${OPENPI_ROOT}/.venv/bin/python3
INFER_PYTHON=${INFER_ROOT}/.venv/bin/python
EVAL_PY=${OPENPI_ROOT}/examples/robocerebra_drawer_hkust/eval_task1_qwen3_async_openpi_inference_vla_cam.py

RUN_ID=${RUN_ID:?RUN_ID is required}
LORA_PATH=${LORA_PATH:?LORA_PATH is required}
PORT=${PORT:-8014}
LOG_BASE=${INFER_ROOT}/logs_task1_async
RUN_ROOT=${LOG_BASE}/task1_sync/${RUN_ID}

VLA_CONFIG=${VLA_CONFIG:-pi05_libero_fulltrav2_4promptmix_dataset}
VLA_POLICY=${VLA_POLICY:-/data/user/hlei573/openpi/checkpoints/pi05_libero_fulltrav2_4promptmix_dataset/fulltrav2_4promptmix_nowandb_20260327_181220/10000}
BDDL=${BDDL:-/data/user/hlei573/RoboMemArena_github/bddl/1_cookies_tomato_basket.bddl}
BASE_MODEL_DIR=${BASE_MODEL_DIR:-/data/user/hlei573/models/Qwen3-VL-8B-Instruct}
VLM_INPUT_PROFILE=${VLM_INPUT_PROFILE:-fullvlm_256}
VLM_PROMPT_PROFILE=${VLM_PROMPT_PROFILE:-task1_kf5}
VLA_RESIZE_SIZE=${VLA_RESIZE_SIZE:-224}
NUM_TRIALS_PER_TASK=${NUM_TRIALS_PER_TASK:-1}
MAX_STEPS=${MAX_STEPS:-2000}
REPLAN_STEPS=${REPLAN_STEPS:-10}

mkdir -p "${RUN_ROOT}"

export OPENPI_ROOT
export TARGET_LIBERO_PATH=/data/user/hlei573/RoboMemArena_github/LIBERO/libero
export PYOPENGL_PLATFORM=egl
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
export USE_TF=0
export TRANSFORMERS_NO_TF=1

VLA_LOG=${RUN_ROOT}/vla_server.log
EVAL_LOG=${RUN_ROOT}/eval.launch.log
DRIVER_LOG=${RUN_ROOT}/driver.log

cd "${OPENPI_ROOT}"

echo "[INFO] RUN_ID=${RUN_ID}" | tee -a "${DRIVER_LOG}"
echo "[INFO] RUN_ROOT=${RUN_ROOT}" | tee -a "${DRIVER_LOG}"
echo "[INFO] LORA_PATH=${LORA_PATH}" | tee -a "${DRIVER_LOG}"
echo "[INFO] Starting VLA server on port ${PORT} using ${VLA_POLICY}" | tee -a "${DRIVER_LOG}"

CUDA_VISIBLE_DEVICES=0 "${OPENPI_PYTHON}" -u scripts/serve_policy.py --port "${PORT}" \
  policy:checkpoint \
  --policy.config="${VLA_CONFIG}" \
  --policy.dir="${VLA_POLICY}" \
  > "${VLA_LOG}" 2>&1 &
VLA_PID=$!

cleanup() {
  kill "${VLA_PID}" >/dev/null 2>&1 || true
}
trap cleanup EXIT

for _ in $(seq 1 180); do
  if ! kill -0 "${VLA_PID}" 2>/dev/null; then
    echo "[ERROR] VLA server exited early. See ${VLA_LOG}" | tee -a "${DRIVER_LOG}"
    tail -n 80 "${VLA_LOG}" || true
    exit 1
  fi
  if python3 - <<PY
import socket
s = socket.socket()
try:
    s.settimeout(1.0)
    s.connect(("127.0.0.1", ${PORT}))
    raise SystemExit(0)
except Exception:
    raise SystemExit(1)
finally:
    s.close()
PY
  then
    echo "[INFO] VLA server ready." | tee -a "${DRIVER_LOG}"
    break
  fi
  sleep 2
done

python3 - <<PY
import socket
s = socket.socket()
try:
    s.settimeout(1.0)
    s.connect(("127.0.0.1", ${PORT}))
    raise SystemExit(0)
except Exception:
    raise SystemExit(1)
finally:
    s.close()
PY

echo "[INFO] Starting joint eval with ${LORA_PATH}" | tee -a "${DRIVER_LOG}"
cd "${INFER_ROOT}"
CUDA_VISIBLE_DEVICES=1 "${INFER_PYTHON}" -u "${EVAL_PY}" \
  --host 127.0.0.1 \
  --port "${PORT}" \
  --bddl-file "${BDDL}" \
  --base-model-dir "${BASE_MODEL_DIR}" \
  --lora-path "${LORA_PATH}" \
  --vlm-model-type qwen3_vl \
  --vlm-device cuda:0 \
  --vlm-input-profile "${VLM_INPUT_PROFILE}" \
  --vlm-prompt-profile "${VLM_PROMPT_PROFILE}" \
  --resize-size "${VLA_RESIZE_SIZE}" \
  --num-trials-per-task "${NUM_TRIALS_PER_TASK}" \
  --max-steps "${MAX_STEPS}" \
  --replan-steps "${REPLAN_STEPS}" \
  --log-base "${LOG_BASE}" \
  --run-id "${RUN_ID}" \
  > "${EVAL_LOG}" 2>&1

status=$?
echo "[INFO] Eval exit status=${status}" | tee -a "${DRIVER_LOG}"
echo "[INFO] Logs: ${EVAL_LOG} ${VLA_LOG}" | tee -a "${DRIVER_LOG}"
exit ${status}
