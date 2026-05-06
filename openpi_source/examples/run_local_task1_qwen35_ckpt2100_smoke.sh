#!/bin/bash
set -euo pipefail

OPENPI_ROOT="/data/LFT-W01_data/lhs_data/MEM/openpi"
VENV="${OPENPI_ROOT}/.venv/bin/python"
RUN_ID="${RUN_ID:-task1_q35_ckpt2100_sm_r5_local_20260323_015536}"
LOG_BASE="${LOG_BASE:-/data/LFT-W01_data/lhs_data/MEM/openpi/output/logs_task1_async}"
RUN_ROOT="${LOG_BASE}/task1_sync/${RUN_ID}"
VLA_PORT="${VLA_PORT:-8012}"

mkdir -p "${RUN_ROOT}"

export PYTHONPATH="${OPENPI_ROOT}/examples/robocerebra_drawer:${OPENPI_ROOT}/examples/robocerebra_drawer/high_qwen:${OPENPI_ROOT}/third_party/libero:${OPENPI_ROOT}:${PYTHONPATH:-}"
export TARGET_LIBERO_PATH="${OPENPI_ROOT}/third_party/libero"
export PYOPENGL_PLATFORM=egl
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1

pkill -f "serve_policy.py --port ${VLA_PORT}" 2>/dev/null || true
sleep 2

CUDA_VISIBLE_DEVICES=0 nohup "${VENV}" "${OPENPI_ROOT}/scripts/serve_policy.py" \
  --port "${VLA_PORT}" \
  policy:checkpoint \
  --policy.config=pi05_libero_fullvlm_lora \
  --policy.dir="${OPENPI_ROOT}/checkpoints/pi05_libero_fullvlm_lora/pi05_libero_fullvlm_lora/149999" \
  > "${RUN_ROOT}/vla_server.log" 2>&1 &
VLA_PID=$!
echo "VLA_PID=${VLA_PID}"

cleanup() {
  kill "${VLA_PID}" 2>/dev/null || true
  wait "${VLA_PID}" 2>/dev/null || true
}
trap cleanup EXIT

for i in $(seq 1 90); do
  if curl -s "http://127.0.0.1:${VLA_PORT}/healthz" 2>/dev/null | grep -q "OK"; then
    echo "VLA_READY=1"
    break
  fi
  sleep 2
  if [ "${i}" -eq 90 ]; then
    echo "VLA_READY=0"
    tail -n 80 "${RUN_ROOT}/vla_server.log" || true
    exit 1
  fi
done

CUDA_VISIBLE_DEVICES=1 "${VENV}" \
  "${OPENPI_ROOT}/examples/robocerebra_drawer_hkust/eval_task1_qwen3_async_openpi_inference_vla_cam_state_machine.py" \
  --args.host 127.0.0.1 \
  --args.port "${VLA_PORT}" \
  --args.bddl-file /data/LFT-W01_data/lhs_data/MEM/case2/task1.bddl \
  --args.base-model-dir /data/LFT-W01_data/lhs_data/MEM/data/models/Qwen3.5-9B \
  --args.lora-path /data/LFT-W01_data/lhs_data/MEM/openpi/output/task1_qwen3_5_local_ckpts/task1_qwen3_5_kfboost_768_20260322_082146_checkpoint-2100 \
  --args.vlm-model-type qwen3_5 \
  --args.vlm-device cuda:0 \
  --args.replan-steps 5 \
  --args.vlm-interval 5 \
  --args.n-recent 5 \
  --args.k-max 4 \
  --args.num-trials-per-task 1 \
  --args.log-base "${LOG_BASE}" \
  --args.run-id "${RUN_ID}" 2>&1 | tee "${RUN_ROOT}/eval.launch.log"
