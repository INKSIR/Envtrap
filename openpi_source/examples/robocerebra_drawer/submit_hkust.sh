#!/bin/bash
#SBATCH --job-name=eval_q35
#SBATCH --partition=acd_u
#SBATCH --gres=gpu:3
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=4:00:00
#SBATCH --output=/data/user/hlei573/openpi/eval_q35_%j.out

cd /data/user/hlei573/openpi
VENV=/data/user/hlei573/openpi/.venv/bin/python3
export PYTHONPATH="/data/user/hlei573/RoboCerebra/LIBERO/libero:$(pwd):${PYTHONPATH:-}"
export TARGET_LIBERO_PATH=/data/user/hlei573/RoboCerebra/LIBERO/libero

LOG=/data/user/hlei573/openpi/data/robocerebra/logs_task9_sync
mkdir -p $LOG

pkill -f serve_policy 2>/dev/null; sleep 2
echo "[VLA] starting..."
CUDA_VISIBLE_DEVICES=0 $VENV scripts/serve_policy.py --port 8000 \
    policy:checkpoint --policy.config=pi05_libero_fullvlm_dataset \
    --policy.dir=/data/user/hlei573/openpi/checkpoints/pi05_libero_fullvlm_dataset/pi05_libero_fullvlm_dataset1/35999 \
    > /data/user/hlei573/openpi/vla_server.log 2>&1 &
VLA=$!

# 等待服务端就绪
for i in $(seq 1 30); do
    sleep 5
    grep -qi "Starting server\|Serving\|Listening\|Accepting" /data/user/hlei573/openpi/vla_server.log 2>/dev/null && echo "VLA ready" && break
done

echo "[G1] starting Task9 (Qwen3-VL)..."
CUDA_VISIBLE_DEVICES=1 $VENV examples/robocerebra_drawer/eval_task9_sync.py \
    --bddl-file /data/user/hlei573/Memory_Execution/case2/task9.bddl \
    --base-model-dir /data/user/hlei573/models/Qwen3-VL-8B-Instruct \
    --vlm-model-type qwen3_vl \
    --vlm-device cuda:0 \
    --lora-path none \
    --num-trials-per-task 3 \
    --max-steps 300 \
    --log-base $LOG \
    --run-id g1_$(date +%H%M%S) \
    > /data/user/hlei573/openpi/eval_g1.log 2>&1 &
G1=$!

sleep 20
echo "[G2] starting Task9 (Qwen3-VL)..."
CUDA_VISIBLE_DEVICES=2 $VENV examples/robocerebra_drawer/eval_task9_sync.py \
    --bddl-file /data/user/hlei573/Memory_Execution/case2/task9.bddl \
    --base-model-dir /data/user/hlei573/models/Qwen3-VL-8B-Instruct \
    --vlm-model-type qwen3_vl \
    --vlm-device cuda:0 \
    --lora-path none \
    --num-trials-per-task 3 \
    --max-steps 300 \
    --log-base $LOG \
    --run-id g2_$(date +%H%M%S) \
    > /data/user/hlei573/openpi/eval_g2.log 2>&1 &
G2=$!

wait $G1; wait $G2
kill $VLA 2>/dev/null
echo "全部完成"
