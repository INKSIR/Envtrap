#!/usr/bin/env bash
set -euo pipefail

REMOTE="${REMOTE:-hlei573@10.120.48.26}"
KEY="${KEY:-$HOME/.ssh/id_ed25519_cursor}"
REMOTE_OPENPI="${REMOTE_OPENPI:-/data/user/hlei573/openpi}"
REMOTE_INFER="${REMOTE_INFER:-/data/user/hlei573/openpi_inference}"
REMOTE_EVAL_PY="${REMOTE_EVAL_PY:-/data/user/hlei573/openpi/examples/robocerebra_drawer/eval_task38_fullvlm_sync.py}"
REMOTE_RUNNER="${REMOTE_RUNNER:-/data/user/hlei573/openpi_inference/task38_eval/run_task38_fullvlm_v7_batch.sh}"

scp -i "$KEY" -o StrictHostKeyChecking=no \
  /data/LFT-W01_data/lhs_data/MEM/openpi/examples/robocerebra_drawer/eval_task38_fullvlm_sync.py \
  "${REMOTE}:${REMOTE_EVAL_PY}"

ssh -i "$KEY" -o StrictHostKeyChecking=no "$REMOTE" "mkdir -p ${REMOTE_INFER}/task38_eval"

ssh -i "$KEY" -o StrictHostKeyChecking=no "$REMOTE" "cat > ${REMOTE_RUNNER} <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

OPENPI_ROOT=/data/user/hlei573/openpi
INFER_ROOT=/data/user/hlei573/openpi_inference
OPENPI_PYTHON=\${OPENPI_ROOT}/.venv/bin/python3
INFER_PYTHON=\${INFER_ROOT}/.venv/bin/python
cd \${OPENPI_ROOT}

export PYOPENGL_PLATFORM=egl
export MUJOCO_GL=egl
export PYTHONUNBUFFERED=1
export TARGET_LIBERO_PATH=/data/user/hlei573/RoboMemArena_github/LIBERO/libero
export USE_TF=0
export TRANSFORMERS_NO_TF=1
export OPENPI_ROOT=\${OPENPI_ROOT}

RUN_TS=\$(date +%Y%m%d_%H%M%S)
LOG_ROOT=\${INFER_ROOT}/task38_eval/fullvlm_v7_batch_\${RUN_TS}
mkdir -p "\${LOG_ROOT}"

PORT=8071
VLA_POLICY=/data/user/hlei573/openpi/checkpoints/pi05_libero_fullvlm_dataset/pi05_libero_fullvlm_dataset1/35999
VLA_CONFIG=pi05_libero_fullvlm_dataset
BDDL=/data/user/hlei573/Memory_Execution_v2/Memory_Execution/case2/task38.bddl
BASE_MODEL=/data/user/hlei573/models/Qwen3-VL-8B-Instruct
EVAL_PY=\${OPENPI_ROOT}/examples/robocerebra_drawer/eval_task38_fullvlm_sync.py

\${OPENPI_PYTHON} -u scripts/serve_policy.py --port \${PORT} \
  policy:checkpoint \
  --policy.config=\${VLA_CONFIG} \
  --policy.dir=\${VLA_POLICY} \
  > "\${LOG_ROOT}/vla_server.log" 2>&1 &
VLA_PID=\$!
trap 'kill \${VLA_PID} >/dev/null 2>&1 || true' EXIT
sleep 20

declare -a CKPTS=(
  /data/user/hlei573/openpi_inference/output/fullvlm_v7_qwen3_vl_4gpu_openvit_20260318_080811/v0-20260318-081025/checkpoint-5600
  /data/user/hlei573/openpi_inference/output/fullvlm_v7_qwen3_vl_4gpu_openvit_20260318_080811/v0-20260318-081025/checkpoint-6000
)

for CKPT in "\${CKPTS[@]}"; do
  NAME=\$(basename "\${CKPT}")
  RUN_ID=task38_fullvlm_v7_\${NAME}_\${RUN_TS}
  \${INFER_PYTHON} -u "\${EVAL_PY}" \
    --bddl-file "\${BDDL}" \
    --host 127.0.0.1 \
    --port \${PORT} \
    --base-model-dir "\${BASE_MODEL}" \
    --lora-path "\${CKPT}" \
    --vlm-device cuda:0 \
    --num-trials-per-task 1 \
    --max-steps 600 \
    --replan-steps 5 \
    --vlm-interval 5 \
    --log-base "\${LOG_ROOT}/logs" \
    --video-out-path "\${LOG_ROOT}/videos/\${NAME}" \
    --run-id "\${RUN_ID}" \
    > "\${LOG_ROOT}/\${NAME}.log" 2>&1
done

echo "LOG_ROOT=\${LOG_ROOT}"
EOF
chmod +x ${REMOTE_RUNNER}"

/home/LFT-W01/.codex/skills/hkust-srun-runner/scripts/remote_srun.sh \
  --job-name task38_fullvlm_v7 \
  --workdir /data/user/hlei573/openpi \
  -- bash -lc "${REMOTE_RUNNER}"
