# Drawer Task 实验文档

## 目录
1. [任务概述](#任务概述)
2. [系统架构](#系统架构)
3. [环境配置](#环境配置)
4. [代码结构](#代码结构)
5. [运行实验](#运行实验)
6. [关键参数](#关键参数)
7. [常见问题](#常见问题)

---

## 任务概述

**Drawer Task (抽屉搜索任务)**：机器人需要探索多个抽屉，找到包含物品的抽屉，然后将黄油放入该抽屉。

### 任务流程
1. 打开上层抽屉 → 检查是否有物品
2. 如果有物品 → 放入黄油（任务完成）
3. 如果为空 → 关闭上层抽屉
4. 打开中层抽屉 → 重复上述搜索逻辑

### 核心挑战
- **长时记忆**：需要记住已检查过的抽屉状态
- **状态判断**：通过视觉判断抽屉是否打开/关闭、是否有物品
- **顺序执行**：严格按照 open → check → close/place 的顺序执行

---

## 系统架构

```
┌─────────────────────────────────────────────────────────────┐
│                    High-Level Planner                        │
│              (GPT-4 / Qwen VLM / Kimi)                       │
│  输入: 主视角 + 腕部相机图像                                    │
│  输出: 当前子任务 (current_subtask)                            │
└─────────────────────┬───────────────────────────────────────┘
                      │ 子任务 prompt
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                    Low-Level Policy                          │
│                      (Pi0.5 VLA)                             │
│  输入: 图像 + 子任务 prompt                                    │
│  输出: 动作序列 (7-DoF)                                        │
└─────────────────────┬───────────────────────────────────────┘
                      │ actions
                      ▼
┌─────────────────────────────────────────────────────────────┐
│                    LIBERO Simulation                         │
│                   (MuJoCo + Robosuite)                       │
└─────────────────────────────────────────────────────────────┘
```

---

## 环境配置

### 1. 启动 VLA 服务器

```bash
# 在一个 tmux 窗口中
cd /data/LFT-W01_data/lhs_data/MEM/openpi
uv run scripts/serve_policy.py \
    policy:checkpoint \
    --policy.config=pi05_libero_drawer_dataset \
    --policy.checkpoint=/data/LFT-W01_data/lhs_data/MEM/openpi/checkpoints/pi05_libero_drawer_dataset/XX_step/params
```

### 2. 运行评估脚本

```bash
cd /data/LFT-W01_data/lhs_data/MEM/openpi/examples/robocerebra_drawer

# GPT API 版本
uv run gpt_test.py \
    --task_dir /data/LFT-W01_data/lhs_data/MEM/openpi/RoboCerebra_Bench/Memory_Execution/case2 \
    --num_trials_per_task 5

# Qwen 本地版本
uv run qwen_test.py ...

# Kimi API 版本
uv run kimi_test.py ...
```

---

## 代码结构

```
robocerebra_drawer/
├── gpt_test.py              # GPT API + Pi0.5 主评估脚本
├── qwen_test.py             # 本地 Qwen VLM 版本
├── kimi_test.py             # Kimi API 版本
│
├── high_qwen/               # 高层规划器目录
│   ├── gpt_planner.py       # GPT API 高层规划器
│   └── planner.py           # 本地 Qwen 规划器
│
├── robocerebra_adapter.py   # 观测数据转换
├── robocerebra_logging.py   # 日志工具
├── utils.py                 # 通用工具函数
│
├── config.py                # 配置文件
├── episode.py               # Episode 执行逻辑
├── task_runner.py           # 任务运行器
│
└── data/                    # 输出数据目录
    └── drawer_task/
        └── videos/          # 评估视频
```

---

## 运行实验

### 方式 1：使用 GPT-4 API (推荐)

```bash
cd /data/LFT-W01_data/lhs_data/MEM/openpi/examples/robocerebra_drawer

CUDA_VISIBLE_DEVICES=0 uv run gpt_test.py \
    --host 0.0.0.0 \
    --port 8000 \
    --task_dir /data/LFT-W01_data/lhs_data/MEM/openpi/RoboCerebra_Bench/Memory_Execution/case2 \
    --prompt "Explore the drawers to find which one contains items, then place the butter into the drawer that has items" \
    --num_trials_per_task 5 \
    --max_steps 2000
```

### 方式 2：使用本地 Qwen VLM

```bash
# 确保已加载 Qwen 模型
CUDA_VISIBLE_DEVICES=1 uv run qwen_test.py \
    --vlm_model_path /path/to/qwen/model \
    ...
```

### 输出文件

```
data/drawer_task/videos/eval_with_gpt/
├── ep0_seed100/
│   ├── keyframes/           # 关键帧图像
│   ├── gpt_trace.jsonl      # GPT API 调用日志
│   └── qwen_memer.log       # 运行日志
├── xxx_seed100_ep0_success.mp4      # 主视角视频
└── xxx_seed100_ep0_success_wrist.mp4 # 腕部相机视频
```

---

## 关键参数

### 评估参数 (Args)

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `host` | `0.0.0.0` | VLA 服务器地址 |
| `port` | `8000` | VLA 服务器端口 |
| `replan_steps` | 8 | Pi0 重规划周期 |
| `hl_interval` | 8 | 高层规划器更新周期 |
| `n_recent` | 8 | 短期记忆帧数 |
| `k_max` | 16 | 最大关键帧数量 |
| `max_steps` | 2000 | 最大步数 |
| `num_trials_per_task` | 5 | 每个任务的试验次数 |

### 高层规划器参数

| 参数 | 说明 |
|------|------|
| `n_recent` | 短期窗口大小，用于观察当前状态 |
| `d_merge` | 单链接合并距离，用于关键帧聚类 |
| `k_max` | 长期记忆最大关键帧数 |

---

## 常见问题

### 1. LIBERO 路径问题

**症状**：`ImportError` 或使用了错误的 LIBERO 版本

**解决**：确保脚本开头有以下代码：
```python
TARGET_LIBERO_PATH = "/data/LFT-W01_data/lhs_data/MEM/openpi/RoboCerebra/LIBERO"
sys.path.insert(0, TARGET_LIBERO_PATH)
```

### 2. OpenGL 渲染问题

**症状**：`GLError` 或无法创建渲染窗口

**解决**：设置环境变量：
```python
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["MUJOCO_GL"] = "egl"
```

### 3. GPT API 调用失败

**症状**：API 返回空或错误

**检查**：
- API Key 是否有效
- 网络是否可达
- 查看 `gpt_trace.jsonl` 日志

### 4. 子任务判断错误

**现象**：GPT 判断抽屉状态不准确

**改进方法**：
- 优化 System Prompt 中的视觉定义
- 使用 WRIST VIEW 判断抽屉内部状态
- 增加历史上下文 `[HISTORY]`

---

## 实验记录

### API 对比实验

| 高层规划器 | 成功率 | 平均步数 | 备注 |
|-----------|--------|----------|------|
| GPT-4 | ~60% | 800-1200 | 稳定但慢 |
| Qwen 本地 | ~40% | 600-1000 | 快但判断差 |
| Kimi | ~50% | 700-1100 | 有推理能力 |

### 关键发现

1. **腕部相机至关重要**：判断抽屉内部是否有物品必须依赖 WRIST VIEW
2. **关闭动作容易遗漏**：需要在 prompt 中强调 "必须关闭已检查的空抽屉"
3. **状态锁定有帮助**：防止 VLM 频繁切换子任务

---

## 相关文件

- 场景定义：`/data/LFT-W01_data/lhs_data/MEM/openpi/RoboCerebra_Bench/Memory_Execution/case2/`
- 训练数据：`/home/LFT-W01/.cache/huggingface/lerobot/lhs/`
- VLA Checkpoint：`/data/LFT-W01_data/lhs_data/MEM/openpi/checkpoints/pi05_libero_drawer_dataset/`
