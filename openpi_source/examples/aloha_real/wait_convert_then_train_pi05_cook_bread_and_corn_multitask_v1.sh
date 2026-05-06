#!/usr/bin/env bash
set -euo pipefail

CONV_JOBID="${1:?usage: wait_convert_then_train_pi05_cook_bread_and_corn_multitask_v1.sh <slurm_jobid>}"
REPO=/data/user/wsong890/lifuhao/openpi-main
VENV=/data/user/hlei573/openpi/.venv/bin/activate
SCRIPT_DIR=/data/user/hlei573/sf_anygrasp/scripts
LOGDIR=/data/user/hlei573/sf_anygrasp/train8_logs
mkdir -p "$LOGDIR"

TS=$(date +%Y%m%d_%H%M%S)
WAITLOG="${LOGDIR}/pi05_cook_bread_and_corn_pipeline_${TS}.log"
NORMLOG="${LOGDIR}/pi05_cook_bread_and_corn_norm_${TS}.log"

echo "Watching conversion job: $CONV_JOBID" | tee -a "$WAITLOG"
while true; do
  if ! squeue -j "$CONV_JOBID" -h | grep -q .; then
    break
  fi
  date -Is | tee -a "$WAITLOG"
  squeue -j "$CONV_JOBID" -o "%.18i %.9P %.12j %.8u %.2t %.10M %.6D %R" | tee -a "$WAITLOG"
  sleep 60
done

echo "Conversion job $CONV_JOBID finished. Starting norm stats..." | tee -a "$WAITLOG"
sg irpn -c "
  srun -p acd_u --gres=gpu:1 -c 8 --mem=128G -t 04:00:00 --job-name=pi05_cbcm_norm \
    bash -lc 'cd $REPO && source $VENV && export PYTHONUNBUFFERED=1 JAXTYPING_DISABLE=1 HF_HUB_OFFLINE=1 PYTHONPATH=$REPO/packages/openpi-client/src:$REPO/src && python scripts/compute_norm_stats.py --config-name pi05_cook_bread_and_corn_multitask_v1'
" 2>&1 | tee -a "$NORMLOG"

echo "Norm stats done. Launching training..." | tee -a "$WAITLOG"
bash "$SCRIPT_DIR/launch_pi05_cook_bread_and_corn_multitask_v1_tmux.sh" 2>&1 | tee -a "$WAITLOG"
