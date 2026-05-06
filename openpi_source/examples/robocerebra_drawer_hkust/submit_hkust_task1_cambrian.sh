#!/bin/bash
# SBATCH Task1 评估 — Cambrian-S-7B（HKUST）
# 使用 openpi .venv，PYTHONPATH 加入 cambrian-s 以支持 Cambrian
#SBATCH --job-name=eval_task1_cambrian
#SBATCH --partition=acd_u
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=/data/user/hlei573/openpi/eval_task1_cambrian_%j.out

cd /data/user/hlei573/openpi
VENV=/data/user/hlei573/openpi/.venv/bin/python3
# 与 submit_hkust_task1 保持一致，cambrian-s 放最后避免干扰 libero
export PYTHONPATH="/data/user/hlei573/RoboMemArena_github/LIBERO/libero:$(pwd):/data/user/hlei573/cambrian-s:${PYTHONPATH:-}"
export TARGET_LIBERO_PATH=/data/user/hlei573/RoboMemArena_github/LIBERO/libero

LOG=/data/user/hlei573/openpi/data/robocerebra/logs_task1_sync
mkdir -p $LOG

pkill -f serve_policy 2>/dev/null; sleep 2
echo "[VLA] starting..."
CUDA_VISIBLE_DEVICES=0 $VENV scripts/serve_policy.py --port 8000 \
    policy:checkpoint --policy.config=pi05_libero_fullvlm_dataset \
    --policy.dir=/data/user/hlei573/openpi/checkpoints/pi05_libero_fullvlm_dataset/pi05_libero_fullvlm_dataset1/35999 \
    > /data/user/hlei573/openpi/vla_server.log 2>&1 &
VLA=$!

for i in $(seq 1 30); do
    sleep 5
    grep -qi "Starting server\|Serving\|Listening\|Accepting" /data/user/hlei573/openpi/vla_server.log 2>/dev/null && echo "VLA ready" && break
done

echo "[G1] Task1 Cambrian-S-7B..."
CUDA_VISIBLE_DEVICES=1 $VENV examples/robocerebra_drawer/eval_task1_sync.py \
    --bddl_file /data/user/hlei573/RoboMemArena_github/bddl/1_cookies_tomato_basket.bddl \
    --base_model_dir /data/user/hlei573/models/Cambrian-S-7B \
    --vlm_model_type cambrian_s \
    --vlm_device cuda:0 \
    --lora_path none \
    --num_trials_per_task 3 \
    --max_steps 2000 \
    --log_base $LOG \
    --run_id cambrian_g1_$(date +%H%M%S) \
    > /data/user/hlei573/openpi/eval_task1_cambrian_g1.log 2>&1 &
G1=$!

sleep 20
echo "[G2] Task1 Cambrian-S-7B..."
CUDA_VISIBLE_DEVICES=2 $VENV examples/robocerebra_drawer/eval_task1_sync.py \
    --bddl_file /data/user/hlei573/RoboMemArena_github/bddl/1_cookies_tomato_basket.bddl \
    --base_model_dir /data/user/hlei573/models/Cambrian-S-7B \
    --vlm_model_type cambrian_s \
    --vlm_device cuda:0 \
    --lora_path none \
    --num_trials_per_task 3 \
    --max_steps 2000 \
    --log_base $LOG \
    --run_id cambrian_g2_$(date +%H%M%S) \
    > /data/user/hlei573/openpi/eval_task1_cambrian_g2.log 2>&1 &
G2=$!

wait $G1; wait $G2
kill $VLA 2>/dev/null
echo "Task1 Cambrian 评估完成"
