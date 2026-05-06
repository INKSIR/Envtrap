#!/usr/bin/env bash
set -euo pipefail

REPO=/data/user/wsong890/lifuhao/openpi-main
LOGDIR=/data/user/hlei573/sf_anygrasp/train8_logs
RUNNER=$REPO/examples/aloha_real/run_pi05_cook_bread_and_corn_multitask_v1.sh
mkdir -p "$LOGDIR"

TS=$(date +%Y%m%d_%H%M%S)
EXP_NAME="run_${TS}"
SESSION="pi05_cook_bread_corn_${TS}"
LOG="${LOGDIR}/pi05_cook_bread_and_corn_multitask_v1_${TS}.log"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "tmux session already exists: $SESSION" >&2
  exit 1
fi

tmux new-session -d -s "$SESSION" bash -lc \
  "sg irpn -c \"srun -p acd_u --gres=gpu:2 -c 16 --mem=128G -t 7-0 --job-name=pi05_cbcm bash '$RUNNER' '$EXP_NAME'\" 2>&1 | tee -a '$LOG'"

echo "Started tmux session: $SESSION"
echo "Experiment name: $EXP_NAME"
echo "Log file: $LOG"
echo "Attach: tmux attach -t $SESSION"
