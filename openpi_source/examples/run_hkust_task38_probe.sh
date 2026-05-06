#!/usr/bin/env bash
set -euo pipefail

REMOTE="${REMOTE:-hlei573@10.120.48.26}"
KEY="${KEY:-$HOME/.ssh/id_ed25519_cursor}"
REMOTE_OPENPI="${REMOTE_OPENPI:-/data/user/hlei573/openpi}"
REMOTE_SCRIPT="${REMOTE_SCRIPT:-/data/user/hlei573/openpi/examples/task38_env_probe.py}"
TASK38_BDDL="${TASK38_BDDL:-/data/user/hlei573/Memory_Execution/case2/task38.bddl}"

scp -i "$KEY" -o StrictHostKeyChecking=no \
  /data/LFT-W01_data/lhs_data/MEM/openpi/examples/robocerebra_drawer/task38_env_probe.py \
  "${REMOTE}:${REMOTE_SCRIPT}"

ssh -i "$KEY" -o StrictHostKeyChecking=no "$REMOTE" \
  "srun -p acd_u --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=00:20:00 --job-name=task38_probe bash -lc '
    cd ${REMOTE_OPENPI}
    export PYOPENGL_PLATFORM=egl
    export MUJOCO_GL=egl
    export PYTHONUNBUFFERED=1
    export TASK38_BDDL=${TASK38_BDDL}
    . ${REMOTE_OPENPI}/.venv/bin/activate
    python ${REMOTE_SCRIPT}
  '"
