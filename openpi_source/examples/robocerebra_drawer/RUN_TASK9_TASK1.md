# Task9 / Task1 同步评估运行说明

VLM+VLA 同频评估，统一使用 **Qwen3-VL-8B-Instruct** 作为视觉语言模型。

---

## 目录结构（统一格式）

```
data/robocerebra/
├── logs_task9_sync/
│   └── task9_sync/
│       └── <run_id>/
│           ├── ep0/, ep1/, ep2/
│           │   ├── sync_vlm_trace.jsonl
│           │   ├── sync_vlm.log
│           │   └── vlm_frames/
│           └── videos/
│               └── task9_success|failure_ep<N>.mp4
│
└── logs_task1_sync/
    └── task1_sync/
        └── <run_id>/
            ├── ep0/, ep1/, ep2/
            └── videos/
                └── task1_success|failure_ep<N>.mp4
```

---

## 本机运行

### 前置条件

- 至少 2 块 GPU（VLA 用 GPU 0，VLM 用 GPU 1）
- Qwen3-VL 模型：`/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen3-VL-8B-Instruct`
- BDDL：`/data/LFT-W01_data/lhs_data/MEM/case2/task9.bddl`、`task1.bddl`

### Task9：抽屉 + 放黄油

```bash
cd /data/LFT-W01_data/lhs_data/MEM/openpi
bash examples/robocerebra_drawer/run_task9_local.sh
```

- 日志：`logs_task9_sync/task9_sync/max2k_YYYYMMDD_HHMMSS/`

### Task1：cookies + tomato sauce 放入 basket

```bash
cd /data/LFT-W01_data/lhs_data/MEM/openpi
bash examples/robocerebra_drawer/run_task1_local.sh
```

- 日志：`logs_task1_sync/task1_sync/task1_YYYYMMDD_HHMMSS/`

---

## HKUST 集群提交

### Task9

```bash
ssh -i ~/.ssh/id_ed25519_cursor hlei573@10.120.48.26 \
  'cd /data/user/hlei573/openpi && sbatch examples/robocerebra_drawer/submit_hkust.sh'
```

### Task1

```bash
ssh -i ~/.ssh/id_ed25519_cursor hlei573@10.120.48.26 \
  'cd /data/user/hlei573/openpi && sbatch examples/robocerebra_drawer/submit_hkust_task1.sh'
```

### HKUST 路径（全路径）

| 项目 | 路径 |
|------|------|
| openpi 根目录 | `/data/user/hlei573/openpi` |
| Qwen3-VL 模型 | `/data/user/hlei573/models/Qwen3-VL-8B-Instruct` |
| BDDL (Task9) | `/data/user/hlei573/Memory_Execution/case2/task9.bddl` |
| BDDL (Task1) | `/data/user/hlei573/RoboMemArena_github/bddl/1_cookies_tomato_basket.bddl` |
| LIBERO | `/data/user/hlei573/RoboCerebra/LIBERO/libero` |
| VLA checkpoint (Task9/1) | `/data/user/hlei573/openpi/checkpoints/pi05_libero_fullvlm_dataset/pi05_libero_fullvlm_dataset1/35999` |
| SBATCH 输出 | `/data/user/hlei573/openpi/eval_task1_%j.out`（Task1）、`eval_q35_%j.out`（Task9） |
| VLA server 日志 | `/data/user/hlei573/openpi/vla_server.log` |
| G1/G2 评估日志 | `/data/user/hlei573/openpi/eval_task1_g1.log`、`eval_task1_g2.log` |
| Task9 日志目录 | `/data/user/hlei573/openpi/data/robocerebra/logs_task9_sync/task9_sync/` |
| Task1 日志目录 | `/data/user/hlei573/openpi/data/robocerebra/logs_task1_sync/task1_sync/` |

### HKUST 常用命令

```bash
# 查看队列
ssh hlei573@10.120.48.26 'squeue -u hlei573'

# 查看 Task1 SBATCH 输出（替换 JOBID）
ssh hlei573@10.120.48.26 'tail -f /data/user/hlei573/openpi/eval_task1_JOBID.out'

# 查看 G1/G2 详细日志
ssh hlei573@10.120.48.26 'tail -100 /data/user/hlei573/openpi/eval_task1_g1.log'

# 列出 Task1 运行结果
ssh hlei573@10.120.48.26 'ls /data/user/hlei573/openpi/data/robocerebra/logs_task1_sync/task1_sync/'
```

---

## 命令行手动运行

如需自定义参数，可直接调用 Python：

```bash
# 先启动 VLA Server（另开终端）
CUDA_VISIBLE_DEVICES=0 python scripts/serve_policy.py --port 8000 \
  policy:checkpoint --policy.config=pi05_libero_fullvlm_lora \
  --policy.dir=checkpoints/pi05_libero_fullvlm_lora/pi05_libero_fullvlm_lora/40000

# Task9
CUDA_VISIBLE_DEVICES=1 python examples/robocerebra_drawer/eval_task9_sync.py \
  --base_model_dir /path/to/Qwen3-VL-8B-Instruct \
  --vlm_model_type qwen3_vl \
  --bddl_file /path/to/task9.bddl \
  --log_base /path/to/robocerebra/logs_task9_sync \
  --run_id my_run

# Task1
CUDA_VISIBLE_DEVICES=1 python examples/robocerebra_drawer/eval_task1_sync.py \
  --base_model_dir /path/to/Qwen3-VL-8B-Instruct \
  --vlm_model_type qwen3_vl \
  --bddl_file /path/to/task1.bddl \
  --log_base /path/to/robocerebra/logs_task1_sync \
  --run_id my_run
```

---

## 任务说明

| 任务 | 描述 | 子任务序列 |
|------|------|-----------|
| **Task9** | 开关抽屉 + 放黄油到中间抽屉 | open top → close top → open middle → close middle → open bottom → close bottom → open middle again → place butter → close middle final |
| **Task1** | cookies 和 tomato sauce 放入 basket，先放饼干 | pick cookies → place cookies into basket → pick tomato sauce → place tomato sauce into basket |

---

## 常用参数

| 参数 | 默认 | 说明 |
|------|------|------|
| `--max_steps` | 2000 | 每 episode 最大步数 |
| `--num_trials_per_task` | 3 | trial 数量 |
| `--vlm_interval` | 5 | 每 N 步做一次 VLM 推理 |
