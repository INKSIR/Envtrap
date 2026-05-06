#!/usr/bin/env bash
set -euo pipefail

REPO=/data/user/wsong890/lifuhao/openpi-main
VENV=/data/user/hlei573/openpi/.venv/bin/activate
EXP_NAME="${1:?usage: run_pi05_cook_bread_and_corn_multitask_v1.sh <exp_name>}"

cd "$REPO"
source "$VENV"

export PYTHONUNBUFFERED=1
export JAXTYPING_DISABLE=1
export HF_HUB_OFFLINE=1
export PYTHONPATH="$REPO/packages/openpi-client/src:$REPO/src"

torchrun --standalone --nnodes=1 --nproc_per_node=2 scripts/train_pytorch.py \
  pi05_cook_bread_and_corn_multitask_v1 \
  --exp-name "$EXP_NAME"
