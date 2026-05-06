#!/bin/bash
# 本机运行 Task1 评估 — Qwen3-VL + VLM LoRA 权重
set -e
OPENPI_ROOT="/data/LFT-W01_data/lhs_data/MEM/openpi"
cd "$OPENPI_ROOT"

export PYTHONPATH="${OPENPI_ROOT}:${PYTHONPATH:-}"
# 默认走 uv/.venv 环境内已安装的 libero。
# 如需强制指定，再手动 export TARGET_LIBERO_PATH=...
unset TARGET_LIBERO_PATH
VENV="${OPENPI_ROOT}/.venv/bin/python"

LOG_BASE="${OPENPI_ROOT}/data/robocerebra/logs_task1_async"
RUN_ID="task1_lora_$(date +%Y%m%d_%H%M%S)"
echo "[INFO] run_id=$RUN_ID"

pkill -f serve_policy 2>/dev/null || true
sleep 2

echo "[INFO] 启动 VLA Server (GPU 0)..."
CUDA_VISIBLE_DEVICES=0 nohup $VENV scripts/serve_policy.py \
    --port 8000 \
    policy:checkpoint \
    --policy.config=pi05_libero_fullvlm_lora \
    --policy.dir=${OPENPI_ROOT}/checkpoints/pi05_libero_fullvlm_lora/pi05_libero_fullvlm_lora/149999 \
    > /tmp/vla_server.log 2>&1 &
VLA_PID=$!

echo "[INFO] 等待 VLA Server..."
for i in $(seq 1 60); do
    sleep 3
    if grep -qi "listening\|starting server\|websocket\|accepting" /tmp/vla_server.log 2>/dev/null; then
        echo "[INFO] VLA Server 已就绪（${i}*3s）"
        break
    fi
    echo "  ${i}*3s..."
    if [ $i -eq 60 ]; then
        echo "[ERROR] VLA Server 启动超时"
        tail -50 /tmp/vla_server.log
        exit 1
    fi
done

echo "[INFO] 运行 Task1 评估 (Qwen3-VL + LoRA)..."
CUDA_VISIBLE_DEVICES=1 $VENV examples/robocerebra_drawer/eval_task1_qwen3_lora_sync.py \
    --base-model-dir /data/LFT-W01_data/lhs_data/MEM/data/models/Qwen3-VL-8B-Instruct \
    --vlm-model-type qwen3_vl \
    --vlm-device cuda:0 \
    --lora-path ${OPENPI_ROOT}/output/vlm_v6_h100_lora/checkpoint-6967 \
    --bddl-file /data/LFT-W01_data/lhs_data/MEM/case2/task1.bddl \
    --env-img-width 768 \
    --env-img-height 432 \
    --async-vlm true \
    --vlm-queue-size 1 \
    --log-base "$LOG_BASE" \
    --run-id "$RUN_ID" \
    --num-trials-per-task 3

echo "[INFO] 评估完成"
kill $VLA_PID 2>/dev/null || true
echo ""
echo "========== LOG 目录 =========="
echo "$LOG_BASE/task1_sync/$RUN_ID"
echo "=============================="
