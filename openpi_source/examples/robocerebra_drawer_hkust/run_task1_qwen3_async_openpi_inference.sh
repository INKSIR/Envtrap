#!/bin/bash
set -euo pipefail

OPENPI_ROOT="${OPENPI_ROOT:-/data/user/hlei573/openpi}"
INFER_ROOT="${INFER_ROOT:-/data/user/hlei573/openpi_inference}"
LIBERO_ROOT="${TARGET_LIBERO_PATH:-/data/user/hlei573/RoboMemArena_github/LIBERO/libero}"
RUN_ID="${RUN_ID:-task1_qwen3_openvit_vlm1_vla10_$(date +%Y%m%d_%H%M%S)}"
LOG_BASE="${LOG_BASE:-/data/user/hlei573/openpi_inference/logs_task1_async}"
RUN_ROOT="${LOG_BASE}/task1_sync/${RUN_ID}"
VLA_HOST="${VLA_HOST:-127.0.0.1}"
VLA_PORT="${VLA_PORT:-8010}"
REPLAN_STEPS="${REPLAN_STEPS:-10}"
NUM_TRIALS_PER_TASK="${NUM_TRIALS_PER_TASK:-3}"
MAX_STEPS="${MAX_STEPS:-2000}"

OPENPI_PYTHON="${OPENPI_ROOT}/.venv/bin/python3"
INFER_PYTHON="${INFER_ROOT}/.venv/bin/python"
EVAL_SCRIPT="${INFER_ROOT}/eval_task1_qwen3_async_hkust.py"

mkdir -p "${RUN_ROOT}"

export OPENPI_ROOT
export TARGET_LIBERO_PATH="${LIBERO_ROOT}"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export USE_TF=0
export TRANSFORMERS_NO_TF=1
export VLA_HOST
export VLA_PORT
export PYTHONUNBUFFERED=1

VLA_LOG="${RUN_ROOT}/vla_server.log"
EVAL_LOG="${RUN_ROOT}/eval.log"

cd "${OPENPI_ROOT}"

echo "[INFO] RUN_ID=${RUN_ID}"
echo "[INFO] RUN_ROOT=${RUN_ROOT}"
echo "[INFO] Starting dedicated VLA server on ${VLA_HOST}:${VLA_PORT} (GPU0) ..."

CUDA_VISIBLE_DEVICES=0 "${OPENPI_PYTHON}" -u scripts/serve_policy.py --port "${VLA_PORT}" \
  policy:checkpoint --policy.config=pi05_libero_fullvlm_dataset \
  --policy.dir=/data/user/hlei573/openpi/checkpoints/pi05_libero_fullvlm_dataset/pi05_libero_fullvlm_dataset1/35999 \
  > "${VLA_LOG}" 2>&1 &
VLA_PID=$!

cleanup() {
  kill "${VLA_PID}" 2>/dev/null || true
}
trap cleanup EXIT

echo "[INFO] Waiting for VLA server ..."
for i in $(seq 1 180); do
  if ! kill -0 "${VLA_PID}" 2>/dev/null; then
    echo "[ERROR] VLA server process exited before opening the port. See ${VLA_LOG}"
    tail -n 80 "${VLA_LOG}" 2>/dev/null || true
    exit 1
  fi
  if python3 - <<'PY'
import socket
import os
s = socket.socket()
try:
    s.settimeout(1.0)
    s.connect((os.environ["VLA_HOST"], int(os.environ["VLA_PORT"])))
    raise SystemExit(0)
except Exception:
    raise SystemExit(1)
finally:
    s.close()
PY
  then
    echo "[INFO] VLA server is ready."
    break
  fi
  sleep 2
done

if ! python3 - <<'PY'
import socket
import os
s = socket.socket()
try:
    s.settimeout(1.0)
    s.connect((os.environ["VLA_HOST"], int(os.environ["VLA_PORT"])))
    raise SystemExit(0)
except Exception:
    raise SystemExit(1)
finally:
    s.close()
PY
then
  echo "[ERROR] VLA server failed to start. See ${VLA_LOG}"
  tail -n 80 "${VLA_LOG}" 2>/dev/null || true
  exit 1
fi

echo "[INFO] Starting async Qwen3 eval on GPU1 ..."
cd "${INFER_ROOT}"
CUDA_VISIBLE_DEVICES=1 "${INFER_PYTHON}" "${EVAL_SCRIPT}" \
  --host "${VLA_HOST}" \
  --port "${VLA_PORT}" \
  --run-id "${RUN_ID}" \
  --log-base "${LOG_BASE}" \
  --bddl-file /data/user/hlei573/RoboMemArena_github/bddl/1_cookies_tomato_basket.bddl \
  --base-model-dir /data/user/hlei573/models/Qwen3-VL-8B-Instruct \
  --lora-path /data/user/hlei573/openpi/output/task1_qwen3_vl_768_hkust_openvit_20260318_010236/v0-20260318-010340/checkpoint-190 \
  --vlm-model-type qwen3_vl \
  --vlm-device cuda:0 \
  --env-img-height 480 \
  --env-img-width 640 \
  --vlm-render-height 720 \
  --vlm-render-width 1280 \
  --vlm-resize-for-training \
  --vlm-train-width 768 \
  --vlm-train-height 432 \
  --replan-steps "${REPLAN_STEPS}" \
  --n-recent 5 \
  --k-max 4 \
  --vlm-interval 5 \
  --num-trials-per-task "${NUM_TRIALS_PER_TASK}" \
  --max-steps "${MAX_STEPS}" \
  > "${EVAL_LOG}" 2>&1

echo "[INFO] Eval finished. Logs:"
echo "[INFO]   ${EVAL_LOG}"
echo "[INFO]   ${VLA_LOG}"
echo "[INFO] Videos:"
echo "[INFO]   ${RUN_ROOT}/videos"
