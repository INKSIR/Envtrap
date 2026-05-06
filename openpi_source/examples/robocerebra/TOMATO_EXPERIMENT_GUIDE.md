# Tomato/BBQ Task 实验文档

## 概述

使用训练好的本地 VLM (Qwen2.5-VL LoRA) 和 Pi0.5 VLA 完成番茄酱/BBQ 酱的倒酱任务。

### 系统架构

```
┌ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┐
│              High-Level Planner (Local VLM)                 │
│           Qwen2.5-VL-7B + LoRA (训练后)                      │
│  输入: 长期记忆关键帧 + 短期视频窗口                           │
│  输出: 当前子任务 (current_primitive)                        │
└ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┬ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ┘
                      │ subtask prompt
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                    Low-Level Policy                          │
│                  Pi0.5 VLA (训练后)                          │
│  输出: 7-DoF 动作序列                                        │
└─────────────────────────────────────────────────────────────┘
```

---

## 快速开始

### 1. 启动 VLA 服务器 (GPU 0)

```bash
cd /data/LFT-W01_data/lhs_data/MEM/openpi

# 使用训练好的 Pi0.5 checkpoint
CUDA_VISIBLE_DEVICES=0 uv run scripts/serve_policy.py \
    policy:checkpoint \
    --policy.config=pi05_libero_vlm_lora \
    --policy.checkpoint=/data/LFT-W01_data/lhs_data/MEM/openpi/checkpoints/pi05_libero_vlm_lora/XXXX_step/params
```

### 2. 运行评估脚本 (GPU 1)

```bash
cd /data/LFT-W01_data/lhs_data/MEM/openpi/examples/robocerebra

CUDA_VISIBLE_DEVICES=1 uv run tomato_vlm_test.py \
    --vlm_device cuda:0 \
    --num_trials_per_task 5
```

---

## 关键配置

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `vlm_base_model` | `Qwen2.5-VL-7B-Instruct` | VLM 基座模型 |
| `vlm_lora_path` | `v6-20260115-032009` | 训练好的 LoRA 权重 |
| `vlm_device` | `cuda:1` | VLM 使用的 GPU |
| `hl_interval` | 4 | 高层更新间隔 (越小越快) |
| `n_recent` | 8 | 短期记忆帧数 |
| `k_max` | 8 | 最大关键帧数 (精选) |
| `task_dir` | `case10` | 场景文件目录 |

---

## 关键特性

### 1. 选择性关键帧标记
- VLM 输出 `keyframe_positions` 标记重要帧
- 基于运动学选择关键时刻
- 最多保留 8 个关键帧

### 2. 高频 HL 更新
- `hl_interval=4` 每 4 步更新一次子任务
- 异步推理，不阻塞低层执行

### 3. Buffer 机制
- 后台线程持续运行 VLM 推理
- 主线程非阻塞获取最新子任务

---

## 文件结构

```
examples/robocerebra/
├── tomato_vlm_test.py          # 主评估脚本
├── high_qwen/
│   ├── __init__.py
│   └── local_vlm_planner.py    # 本地 VLM 规划器
├── robocerebra_adapter.py      # 观测数据转换
└── data/tomato_task/videos/    # 输出视频
```

---

## 模型路径

| 模型 | 路径 |
|------|------|
| VLM 基座 | `/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen2.5-VL-7B-Instruct` |
| VLM LoRA | `/data/LFT-W01_data/lhs_data/MEM/openpi/output/memer_qwen2.5_vl_lora/v6-20260115-032009` |
| VLA Checkpoint | `/data/LFT-W01_data/lhs_data/MEM/openpi/checkpoints/pi05_libero_vlm_lora/` |
| 场景文件 | `/data/LFT-W01_data/lhs_data/MEM/openpi/RoboCerebra_Bench/Ideal/case10` |
