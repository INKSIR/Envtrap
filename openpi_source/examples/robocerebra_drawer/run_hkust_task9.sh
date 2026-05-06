#!/bin/bash
# HKUST 机器上运行 Task9 评估
# 用法: 先 srun 申请 2 块 GPU，再在此脚本所在目录执行 ./run_hkust_task9.sh

set -e
OPENPI_ROOT="/data/user/hlei573/openpi"
cd "$OPENPI_ROOT"

# Libero 路径：优先 RoboCerebra/LIBERO，否则 third_party/libero
if [ -d "${OPENPI_ROOT}/RoboCerebra/LIBERO" ]; then
    export PYTHONPATH="${OPENPI_ROOT}/RoboCerebra/LIBERO:${OPENPI_ROOT}:${PYTHONPATH:-}"
else
    export PYTHONPATH="${OPENPI_ROOT}/third_party/libero:${OPENPI_ROOT}:${PYTHONPATH:-}"
fi

# 清理旧的 VLA server
pkill -f websocket_policy_server 2>/dev/null || true
pkill -f serve_policy 2>/dev/null || true
sleep 2

# 1. 启动 VLA Server (GPU 0)，使用指定 checkpoint
# 使用 pi05_libero_fullvlm_lora 作为 config（架构相同），dir 指向你的 checkpoint
echo "[INFO] 启动 VLA Server (GPU 0)..."
CUDA_VISIBLE_DEVICES=0 nohup python scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_libero_fullvlm_lora \
    --policy.dir=/data/user/hlei573/openpi/checkpoints/pi05_libero_fullvlm_dataset/pi05_libero_fullvlm_dataset1/35999 \
    --port 8000 \
    > vla_server.log 2>&1 &
VLA_PID=$!
echo "[INFO] VLA Server PID: $VLA_PID"

# 等待 server 就绪
echo "[INFO] 等待 VLA Server 启动..."
for i in {1..60}; do
    if curl -s http://127.0.0.1:8000/healthz 2>/dev/null | grep -q "OK"; then
        echo "[INFO] VLA Server 已就绪"
        break
    fi
    sleep 2
    if [ $i -eq 60 ]; then
        echo "[ERROR] VLA Server 启动超时"
        tail -50 vla_server.log
        exit 1
    fi
done

# 2. 运行评估 (VLM 使用 GPU 1)
echo "[INFO] 运行 Task9 评估..."
python examples/robocerebra_drawer/eval_task9_sync.py \
    --base_model_dir /data/user/hlei573/models/Qwen3.5-9B \
    --vlm_device cuda:1 \
    --lora_path none \
    --bddl_file /data/user/hlei573/openpi/data/robocerebra/task9.bddl \
    --log_base /data/user/hlei573/openpi/data/robocerebra/logs_task9_sync \
    --num_trials_per_task 3

echo "[INFO] 评估完成"
kill $VLA_PID 2>/dev/null || true
