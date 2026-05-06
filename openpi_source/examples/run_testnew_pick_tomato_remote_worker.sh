#!/usr/bin/env bash
set -euo pipefail

OPENPI_ROOT=${OPENPI_ROOT:-/data/user/hlei573/openpi}
RUN_ID=${RUN_ID:-testnew_picktomato_$(date +%Y%m%d_%H%M%S)}
RUN_ROOT=${RUN_ROOT:-/data/user/hlei573/openpi_inference/testnew_runs/${RUN_ID}}
VIDEO_DIR=${VIDEO_DIR:-${RUN_ROOT}/videos}
VLA_PORT=${VLA_PORT:-8067}

mkdir -p "$VIDEO_DIR"

export PYOPENGL_PLATFORM=egl
export MUJOCO_GL=egl
export TARGET_LIBERO_PATH=${TARGET_LIBERO_PATH:-/data/user/hlei573/RoboMemArena_github/LIBERO/libero}
export PYTHONUNBUFFERED=1

cd "$OPENPI_ROOT"
. "$OPENPI_ROOT/.venv/bin/activate"

echo "[INFO] RUN_ID=$RUN_ID"
echo "[INFO] RUN_ROOT=$RUN_ROOT"
echo "[INFO] VLA_PORT=$VLA_PORT"

CUDA_VISIBLE_DEVICES=0 python -u scripts/serve_policy.py --port "$VLA_PORT" \
  policy:checkpoint --policy.config=pi05_libero_fullvlm_dataset \
  --policy.dir=/data/user/hlei573/openpi/checkpoints/pi05_libero_fullvlm_dataset/pi05_libero_fullvlm_dataset1/35999 \
  > "$RUN_ROOT/vla_server.log" 2>&1 &
VLA_PID=$!

cleanup() {
  kill "$VLA_PID" 2>/dev/null || true
}
trap cleanup EXIT

READY=0
for i in $(seq 1 180); do
  if ! kill -0 "$VLA_PID" 2>/dev/null; then
    echo "[ERROR] VLA server exited early"
    tail -n 80 "$RUN_ROOT/vla_server.log" || true
    exit 1
  fi
  if bash -lc "echo > /dev/tcp/127.0.0.1/${VLA_PORT}" >/dev/null 2>&1; then
    READY=1
    echo "[INFO] VLA server ready"
    break
  fi
  sleep 2
done

if [ "$READY" != "1" ]; then
  echo "[ERROR] VLA server not ready in time"
  tail -n 80 "$RUN_ROOT/vla_server.log" || true
  exit 1
fi

CUDA_VISIBLE_DEVICES=0 python -u examples/robocerebra/robocerebra/testnew.py \
  --args.host 127.0.0.1 \
  --args.port "$VLA_PORT" \
  --args.resize-size 224 \
  --args.replan-steps 5 \
  --args.num-steps-wait 10 \
  --args.num-trials-per-task 1 \
  --args.max-steps 500 \
  --args.seed 100 \
  --args.bddl-file /data/user/hlei573/Memory_Execution/case2/task1.bddl \
  --args.prompt "pick tomato sauce" \
  --args.video-out-path "$VIDEO_DIR" \
  > "$RUN_ROOT/testnew.log" 2>&1

echo "[INFO] done"
