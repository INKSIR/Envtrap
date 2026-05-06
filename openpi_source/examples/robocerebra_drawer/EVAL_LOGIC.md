# 抽屉任务评估逻辑说明 (High-Level + Low-Level Integration)

## 整体架构

```
┌─────────────────────────────────────────────────────────────────┐
│                     LIBERO 仿真环境                              │
│  ┌─────────────────┐    ┌─────────────────┐                     │
│  │   Main Camera   │    │  Wrist Camera   │                     │
│  │   (agentview)   │    │ (robot0_eye_... │                     │
│  └────────┬────────┘    └────────┬────────┘                     │
│           │                      │                              │
└───────────┼──────────────────────┼──────────────────────────────┘
            │ RGB 图像              │ RGB 图像
            ▼                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                    高层规划器 (LoRA VLM)                         │
│  ┌────────────────────────────────────────────────────────┐     │
│  │  MemPlannerLoRA (Qwen2.5-VL-7B + LoRA)                 │     │
│  │                                                         │     │
│  │  输入:                                                  │     │
│  │  - Historical Keyframes (长期记忆, 最多 8 帧)           │     │
│  │  - Recent Frames (短期窗口, 8 连续帧)                   │     │
│  │                                                         │     │
│  │  输出:                                                  │     │
│  │  - current_primitive: 当前子任务 (如 "open upper drawer")│     │
│  │  - keyframe_positions: 关键帧位置                       │     │
│  └────────────────────────────────────────────────────────┘     │
│           │                                                      │
│           │ subtask prompt (每 8 步更新一次)                     │
└───────────┼──────────────────────────────────────────────────────┘
            ▼
┌─────────────────────────────────────────────────────────────────┐
│                    低层策略 (pi-0.5)                             │
│  ┌────────────────────────────────────────────────────────┐     │
│  │  Pi-0.5 VLA (Vision-Language-Action Model)             │     │
│  │                                                         │     │
│  │  输入:                                                  │     │
│  │  - Main + Wrist RGB 图像 (224x224)                      │     │
│  │  - Subtask prompt (来自高层)                            │     │
│  │  - Proprio state (关节角度等)                           │     │
│  │                                                         │     │
│  │  输出:                                                  │     │
│  │  - Action chunk (10个动作, 每次执行 8 个)               │     │
│  └────────────────────────────────────────────────────────┘     │
│           │                                                      │
│           │ 7-DOF action [x, y, z, rx, ry, rz, gripper]         │
└───────────┼──────────────────────────────────────────────────────┘
            ▼
     ┌──────────────┐
     │   env.step   │ ──► 执行动作, 更新环境状态
     └──────────────┘
```

---

## 执行流程 (异步模式)

### 1. 初始化阶段

```python
# 1.1 启动 pi0.5 server (终端1, GPU0)
CUDA_VISIBLE_DEVICES=0 uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_libero_vlm_dataset \
  --policy.dir=/path/to/pi05_checkpoint

# 1.2 连接 pi0.5 client
client = WebsocketClientPolicy(host="0.0.0.0", port=8000)

# 1.3 初始化高层 VLM planner (GPU1, 异步模式)
planner = MemPlannerLoRA(
    base_model_dir="Qwen2.5-VL-7B-Instruct",
    lora_path="checkpoint-3000",
    device="cuda:1"
)
# 内部启动后台线程，VLM 尽可能快地更新 subtask_buffer
```

### 2. 异步架构

```
┌─────────────────────────────────────────────────────────────────┐
│                        主线程 (VLA Loop)                         │
│                                                                  │
│   while t < max_steps:                                          │
│       1. push_rgb(main, wrist)  ──► 放入 frame_queue            │
│       2. subtask = buffer.read()  ◄── 从 buffer 读取 (非阻塞)    │
│       3. actions = pi05.infer(subtask)                          │
│       4. env.step(action)                                       │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
                              ▲
                              │ frame_queue (size=1, 最新帧)
                              │ subtask_buffer (单值, 最新子任务)
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│                     后台线程 (VLM Worker)                        │
│                                                                  │
│   while running:                                                │
│       1. frame = frame_queue.get()  # 阻塞等待新帧              │
│       2. subtask = vlm.infer(frame)  # ~1秒推理                  │
│       3. buffer.write(subtask)  # 更新 buffer                    │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

**关键点**:
- VLM 在后台线程尽可能快地运行
- frame_queue 只保留最新一帧 (旧帧被丢弃)
- subtask_buffer 只存储一个值 (最新子任务)
- VLA 每步从 buffer 读取，完全不阻塞

### 3. 高层 VLM 推理细节

**输入 Prompt 格式** (与训练数据一致):
```
[System Prompt]
You are a robotic planning assistant...
AVAILABLE SUBTASKS:
1. open the upper drawer
2. close the upper drawer
...
9. close the upper drawer finally

[User Prompt]
Global Task: Starting from the upper drawer, open and close all three drawers...
Here are 7 historical keyframes: <image> <image> ...
Here is the recent video context (8 consecutive frames): <image> <image> ...
Based on the visual information, determine the current subtask.
```

**输出格式**:
```json
{
  "current_primitive": "open the middle drawer",
  "keyframe_positions": [3, 5]
}
```

### 4. 记忆更新机制

```
Keyframe Selection (Single-Linkage Clustering):
- 每次 infer() 后, 模型输出 keyframe_positions
- 使用 d_merge=6 进行时间维度聚类
- 保留最多 k_max=8 个关键帧
- 新关键帧保存到 run_dir/keyframes/
```

---

## 文件说明

| 文件 | 作用 |
|------|------|
| `eval_lora_vlm.py` | 评估主入口, 协调高低层 |
| `high_qwen/lora_planner.py` | 高层 VLM 规划器 (LoRA) |
| `robocerebra_adapter.py` | obs → pi0.5 输入格式转换 |
| `task_runner.py` | LIBERO 环境设置 |

---

## 运行命令

```bash
# 终端1: 启动 pi0.5 server
cd /data/LFT-W01_data/lhs_data/MEM/openpi
CUDA_VISIBLE_DEVICES=0 uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_libero_vlm_dataset \
  --policy.dir=/data/LFT-W01_data/lhs_data/MEM/openpi/checkpoints/pi05_libero_vlm_dataset_from_hkust/30000

# 终端2: 启动评估
cd /data/LFT-W01_data/lhs_data/MEM/openpi/examples/robocerebra_drawer
uv run eval_lora_vlm.py \
  --task_types Memory_Execution \
  --case_names case2 \
  --vlm_device cuda:1 \
  --num_trials_per_task 5
```

---

## 关键参数

| 参数 | 默认值 | 说明 |
|------|-------|------|
| `hl_interval` | 8 | 高层推理间隔 (步数) |
| `replan_steps` | 8 | 每次使用的动作数 |
| `n_recent` | 8 | 短期窗口大小 |
| `k_max` | 8 | 最大关键帧数 |
| `max_steps` | 3000 | Episode 最大步数 |
