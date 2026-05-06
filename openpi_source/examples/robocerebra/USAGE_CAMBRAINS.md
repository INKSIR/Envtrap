# RoboCerebra VLM 推理代码使用说明 (Cambrains)

## 环境

- **机器**: hkust (`10.120.48.26`, 用户 `hlei573`)
- **Conda 环境**: `msswift`（包含 ms-swift 3.12.4、transformers、torch）
- **提交方式**: Slurm (`sbatch` / `srun`，分区 `acd_u`，每节点 8 卡 H100)

---

## 路径速查

| 资源 | 路径 |
|---|---|
| 推理代码 | `/data/user/hlei573/openpi_cambrains/examples/robocerebra/` |
| Qwen3-VL 模型（零样本） | `/data/user/hlei573/models/Qwen3-VL-8B-Instruct/` |
| v6 训练数据 | `/data/user/hlei573/data/fullvlm/merged_sft_output_v6_jpeg/` |
| 训练好的 LoRA 权重 | `/data/user/hlei573/vlm_training/output_v6_qwen3/` |

---

## 快速测试 VLM 子任务预测（零样本，不需要仿真环境）

### 1. 修改模型路径

编辑 `qwenvl.py`，将模型路径改为 Qwen3-VL：

```python
# qwenvl.py 第 17 行
model_id: str = "/data/user/hlei573/models/Qwen3-VL-8B-Instruct"
```

注意：同时需要将模型类改为 Qwen3：
```python
from transformers import AutoProcessor, Qwen2VLForConditionalGeneration
# 改为：
from transformers import AutoProcessor, AutoModelForVision2Seq
model = AutoModelForVision2Seq.from_pretrained(model_id, ...)
```

### 2. 离线视频测试（不需要仿真）

`test_vlm_video.py` 可以对录制好的视频进行离线 VLM 预测测试：

```bash
conda activate msswift

python test_vlm_video.py \
    --video_path /path/to/recorded_rollout.mp4 \
    --model_path /data/user/hlei573/models/Qwen3-VL-8B-Instruct \
    --task drawer_butter
```

### 3. 抽屉任务（Task 8）子任务列表

```python
SUBTASKS_DRAWER_BUTTER = [
    "open top drawer",
    "pick up butter",
    "put butter into drawer",
    "close top drawer",
]
```

系统提示词（System Prompt）格式见 `qwenvl.py` 中的 `SYSTEM_PROMPT_TEMPLATE`，
模型需输出：
```json
{"current_primitive": "pick up butter", "keyframe_positions": [2, 4]}
```

---

## 完整仿真评估（需要 LIBERO 环境）

```bash
# 提交 Slurm 任务
sbatch <<EOF
#!/bin/bash
#SBATCH -p acd_u
#SBATCH --gres=gpu:1
#SBATCH -t 2:00:00
conda activate msswift
cd /data/user/hlei573/openpi_cambrains/examples/robocerebra
python eval_pi05.py --task_id 8 --num_episodes 10
EOF
```

---

## 训练好的 LoRA 推理（训练完成后使用）

训练完成后，LoRA 权重在：
```
/data/user/hlei573/vlm_training/output_v6_qwen3/v0-YYYYMMDD-HHMMSS/checkpoint-XXXX/
```

加载方式（ms-swift 推理）：
```bash
conda activate msswift
swift infer \
    --model /data/user/hlei573/models/Qwen3-VL-8B-Instruct \
    --adapters /data/user/hlei573/vlm_training/output_v6_qwen3/v0-.../checkpoint-XXXX \
    --model_type qwen3_vl
```
