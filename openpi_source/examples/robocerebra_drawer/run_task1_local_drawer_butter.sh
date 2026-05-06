#!/bin/bash
# 本机运行 Task1 评估 — 使用 HKUST 训练的 drawer_butter VLM LoRA
set -e
OPENPI_ROOT="/data/LFT-W01_data/lhs_data/MEM/openpi"
cd "$OPENPI_ROOT"

export PYTHONPATH="${OPENPI_ROOT}/third_party/libero:${OPENPI_ROOT}:${PYTHONPATH:-}"
export TARGET_LIBERO_PATH="${OPENPI_ROOT}/third_party/libero"
VENV="${OPENPI_ROOT}/.venv/bin/python"

LOG_BASE="/data/LFT-W01_data/lhs_data/MEM/openpi/data/robocerebra/logs_task1_sync"
RUN_ID="task1_drawer_butter_$(date +%Y%m%d_%H%M%S)"
echo "[INFO] run_id=$RUN_ID, log dir: $LOG_BASE/task1_sync/$RUN_ID"

pkill -f serve_policy 2>/dev/null || true
sleep 2

echo "[INFO] 启动 VLA Server (GPU 0)..."
CUDA_VISIBLE_DEVICES=0 nohup $VENV scripts/serve_policy.py \
    --port 8000 \
    policy:checkpoint \
    --policy.config=pi05_libero_fullvlm_lora \
    --policy.dir=${OPENPI_ROOT}/checkpoints/pi05_libero_fullvlm_lora/pi05_libero_fullvlm_lora/40000 \
    > /tmp/vla_server.log 2>&1 &
VLA_PID=$!

echo "[INFO] 等待 VLA Server..."
for i in $(seq 1 60); do
    if curl -s http://127.0.0.1:8000/healthz 2>/dev/null | grep -q "OK"; then
        echo "[INFO] VLA Server 已就绪"
        break
    fi
    sleep 2
    if [ $i -eq 60 ]; then
        echo "[ERROR] VLA Server 启动超时"
        tail -50 /tmp/vla_server.log
        exit 1
    fi
done

echo "[INFO] 运行 Task1 评估 (HKUST drawer_butter VLM LoRA)..."
CUDA_VISIBLE_DEVICES=1 $VENV examples/robocerebra_drawer/eval_task1_sync.py \
    --base_model_dir /data/LFT-W01_data/lhs_data/MEM/data/models/Qwen2.5-VL-7B-Instruct \
    --vlm_model_type qwen2_5_vl \
    --vlm_device cuda:0 \
    --lora_path /data/LFT-W01_data/lhs_data/MEM/openpi/output/drawer_butter_vlm_lora/v1-20260120-140315/checkpoint-3000 \
    --bddl_file /data/LFT-W01_data/lhs_data/MEM/case2/task1.bddl \
    --log_base "$LOG_BASE" \
    --run_id "$RUN_ID" \
    --num_trials_per_task 3

echo "[INFO] 评估完成"
kill $VLA_PID 2>/dev/null || true
echo ""
echo "========== LOG 目录 =========="
echo "$LOG_BASE/task1_sync/$RUN_ID"
echo "============================="
