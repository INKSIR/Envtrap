# HKUST 机器直接执行版：Qwen3-VL 早餐任务训练手册（详细）

## 1. 这份手册解决什么
- 在 **HKUST 机器**上，把 `/data/user/hlei573/data/cook_bread_and_corn` 构造成 Qwen3-VL 训练集并启动训练。
- 输出 `swift_compiled_data.jsonl`，格式与我们之前 fullvlm/task1 体系一致。
- 明确区分 3 版训练数据：
1. `kfboost`：带关键帧监督（`keyframe_positions`）。
2. `nokf`：不带关键帧监督（仅 `current_primitive`）。
3. `kfboost_lfp`：在 `kfboost` 提示词基础上加 LFP 风格约束文案。
- 目标是“可直接给 HKUST agent 执行”，所以这里所有路径都写绝对路径。

## 2. 固定机器与固定路径（不要改）
- SSH 主机：`hlei573@10.120.48.26`
- 代码根目录：`/data/user/hlei573/openpi_inference`
- Python（二进制必须用这个，避免 h5py/numpy ABI 问题）：
  - `/data/user/hlei573/conda_envs/openpi/bin/python`
- Qwen3 模型目录：
  - `/data/user/hlei573/models/Qwen3-VL-8B-Instruct`
- 原始数据根目录：
  - `/data/user/hlei573/data/cook_bread_and_corn`
- 训练输出根目录：
  - `/data/user/hlei573/openpi_inference/output`
- 构建后的数据集根目录（本手册）：
  - `/data/user/hlei573/openpi_inference/datasets`

## 3. 数据结构（已验证）
- 有效 episode：`0,1,5,6,7,8,9,13,14,17,18,19`（共 12 个）。
- 每个 episode 下有：
  - `subtask_0 ... subtask_7`
  - `demonstration`
  - `cam_high/frame_000000.png ...`
- 子任务元数据文件：
  - `/data/user/hlei573/data/cook_bread_and_corn/episode_<id>/subtask_<k>/meta.json`
- 子任务 hdf5 文件：
  - `/data/user/hlei573/data/cook_bread_and_corn/episode_<id>/subtask_<k>/subtask_<k>.hdf5`
- 全流程 demonstration hdf5 文件：
  - `/data/user/hlei573/data/cook_bread_and_corn/episode_<id>/demonstration/demonstration.hdf5`

## 4. 子任务标签映射（固定）
- `subtask_0` -> `pick up the left bread slice and place it in the frying pan`
- `subtask_1` -> `pour tomato sauce`
- `subtask_2` -> `move the bread slice from the pan to the plate`
- `subtask_3` -> `put the corn into the pot`
- `subtask_4` -> `pick up the right bread slice and place it in the frying pan`
- `subtask_5` -> `pour tomato sauce`
- `subtask_6` -> `move the bread slice from the pan to the plate`
- `subtask_7` -> `move the corn from the pot to the plate`

## 5. 固定全局任务与场景描述文案（放进 user prompt）
- Global task（英文，固定）：
  - `Watch the full demonstration of making breakfast and infer the current primitive action from recent visual history.`
- Scene description（英文，固定）：
  - `The manipulation happens on a tabletop.`
  - `The red-labeled cylindrical bottle is tomato sauce.`
  - `The silver flat pan is the frying pan.`
  - `The pot in front of the pan is the cooking pot.`
  - `Two bread slices are on the right bread rack.`
  - `One corn is at the lower-left area of the table.`

## 6. 先申请计算节点（不要在 login 节点跑）
```bash
ssh hlei573@10.120.48.26

# 申请新节点（内存大、1 卡先起，先做数据构建+验证+LoRA）
srun -p acd_u --gres=gpu:1 --cpus-per-task=8 --mem=180G --time=24:00:00 --job-name=q3vl_breakfast --pty bash

# 进入项目
cd /data/user/hlei573/openpi_inference

# 环境检查
/data/user/hlei573/conda_envs/openpi/bin/python -V
nvidia-smi
pwd
```

## 7. 建目录与日志目录
```bash
export ROOT=/data/user/hlei573/openpi_inference
export DATA_ROOT=/data/user/hlei573/data/cook_bread_and_corn
export DATASET_ROOT=${ROOT}/datasets
export LOG_ROOT=${ROOT}/output/breakfast_qwen3_logs
export SCRIPT_ROOT=${ROOT}/scripts

mkdir -p "${DATASET_ROOT}" "${LOG_ROOT}" "${SCRIPT_ROOT}"
```

## 8. 生成数据脚本（放这个文件）
- 脚本路径固定为：
  - `/data/user/hlei573/openpi_inference/scripts/build_breakfast_qwen3_dataset.py`
- 这个脚本职责：
1. 读取 12 个 episode 的 `subtask_0..7` 元数据与帧。
2. 构建 `window_size=5` recent 窗口，`sample_stride=5`。
3. `kfboost` 模式：输出 `current_primitive + keyframe_positions`。
4. `nokf` 模式：只输出 `current_primitive`。
5. `kfboost_lfp`：与 `kfboost` 同结构，但 system/user 指令文案加强“先压缩历史再决策”风格。
6. 输出 Swift 可训练 JSONL，字段含 `qid/messages/images/metadata`。

## 9. 直接运行数据构建（3 份都产出）
```bash
cd /data/user/hlei573/openpi_inference

export PY=/data/user/hlei573/conda_envs/openpi/bin/python
export BUILD_TS=$(date +%Y%m%d_%H%M%S)

# kfboost
${PY} /data/user/hlei573/openpi_inference/scripts/build_breakfast_qwen3_dataset.py \
  --data-root /data/user/hlei573/data/cook_bread_and_corn \
  --out-dir /data/user/hlei573/openpi_inference/datasets/breakfast_kfboost_${BUILD_TS} \
  --mode kfboost \
  --window-size 5 \
  --sample-stride 5 \
  --max-memory-frames 4 \
  2>&1 | tee /data/user/hlei573/openpi_inference/output/breakfast_qwen3_logs/build_kfboost_${BUILD_TS}.log

# no-kf
${PY} /data/user/hlei573/openpi_inference/scripts/build_breakfast_qwen3_dataset.py \
  --data-root /data/user/hlei573/data/cook_bread_and_corn \
  --out-dir /data/user/hlei573/openpi_inference/datasets/breakfast_nokf_${BUILD_TS} \
  --mode nokf \
  --window-size 5 \
  --sample-stride 5 \
  --max-memory-frames 4 \
  2>&1 | tee /data/user/hlei573/openpi_inference/output/breakfast_qwen3_logs/build_nokf_${BUILD_TS}.log

# kfboost + lfp prompt
${PY} /data/user/hlei573/openpi_inference/scripts/build_breakfast_qwen3_dataset.py \
  --data-root /data/user/hlei573/data/cook_bread_and_corn \
  --out-dir /data/user/hlei573/openpi_inference/datasets/breakfast_kfboost_lfp_${BUILD_TS} \
  --mode kfboost_lfp \
  --window-size 5 \
  --sample-stride 5 \
  --max-memory-frames 4 \
  2>&1 | tee /data/user/hlei573/openpi_inference/output/breakfast_qwen3_logs/build_kfboost_lfp_${BUILD_TS}.log
```

## 10. 构建后强制校验（必须通过再训练）
```bash
export PY=/data/user/hlei573/conda_envs/openpi/bin/python
export D1=/data/user/hlei573/openpi_inference/datasets/breakfast_kfboost_${BUILD_TS}/swift_compiled_data.jsonl
export D2=/data/user/hlei573/openpi_inference/datasets/breakfast_nokf_${BUILD_TS}/swift_compiled_data.jsonl
export D3=/data/user/hlei573/openpi_inference/datasets/breakfast_kfboost_lfp_${BUILD_TS}/swift_compiled_data.jsonl

# 1) 文件存在且非空
ls -lh "${D1}" "${D2}" "${D3}"
wc -l "${D1}" "${D2}" "${D3}"

# 2) 抽样检查 assistant 是否纯 JSON、字段是否齐
${PY} - <<'PY'
import json, random, os
paths = [os.environ["D1"], os.environ["D2"], os.environ["D3"]]
allowed = {
    "pick up the left bread slice and place it in the frying pan",
    "pour tomato sauce",
    "move the bread slice from the pan to the plate",
    "put the corn into the pot",
    "pick up the right bread slice and place it in the frying pan",
    "move the corn from the pot to the plate",
}
for p in paths:
    lines = open(p, "r", encoding="utf-8").read().strip().splitlines()
    idxs = sorted(set([0, len(lines)//2, len(lines)-1] + random.sample(range(len(lines)), min(10, len(lines)))))
    ok = 0
    for i in idxs:
        obj = json.loads(lines[i])
        text = obj["messages"][-1]["content"]
        out = json.loads(text)
        cp = out["current_primitive"]
        assert cp in allowed, (p, i, cp)
        if "keyframe_positions" in out:
            for v in out["keyframe_positions"]:
                assert 1 <= int(v) <= 5, (p, i, out)
        ok += 1
    print(f"[OK] {p} checked {ok} samples")
PY
```

## 11. 训练命令（先 LoRA，看到 loss 后才离开）
```bash
cd /data/user/hlei573/openpi_inference
export PY=/data/user/hlei573/conda_envs/openpi/bin/python
export WANDB_DISABLED=true
export SWIFT_OUTPUT=/data/user/hlei573/openpi_inference/output
export RUN_TS=$(date +%Y%m%d_%H%M%S)

# 选择要训练的数据（先 kfboost）
export DATASET_JSONL=/data/user/hlei573/openpi_inference/datasets/breakfast_kfboost_${BUILD_TS}/swift_compiled_data.jsonl
export RUN_NAME=breakfast_qwen3_vl_kfboost_lora_${RUN_TS}
export OUTDIR=/data/user/hlei573/openpi_inference/output/${RUN_NAME}
export LOGFILE=/data/user/hlei573/openpi_inference/output/breakfast_qwen3_logs/train_${RUN_NAME}.log

mkdir -p "${OUTDIR}" "$(dirname "${LOGFILE}")"

${PY} -m swift.cli.sft \
  --model /data/user/hlei573/models/Qwen3-VL-8B-Instruct \
  --train_type lora \
  --quant_bits 4 \
  --dataset "${DATASET_JSONL}" \
  --output_dir "${OUTDIR}" \
  --num_train_epochs 10 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --learning_rate 1e-4 \
  --lora_rank 8 \
  --lora_alpha 16 \
  --freeze_vit false \
  --gradient_checkpointing true \
  --save_steps 50 \
  --logging_steps 5 \
  --save_total_limit 3 \
  --dataloader_num_workers 4 \
  --max_length 4096 \
  --split_dataset_ratio 0.05 \
  --eval_strategy steps \
  --eval_steps 20 \
  --predict_with_generate true \
  2>&1 | tee -a "${LOGFILE}"
```

## 12. “看到 loss 才退出监控”的执行法
```bash
# 另开一个终端或 tmux pane
tail -f /data/user/hlei573/openpi_inference/output/breakfast_qwen3_logs/train_<RUN_NAME>.log
```

- 满足下列任一行就算“起训成功，可退出盯盘”：
  - 包含 `loss=`
  - 包含 `train_loss`
  - 包含 `global_step` 且同步出现 loss 字段

## 13. 三版训练建议顺序
1. `kfboost` 先跑，确认 loss 正常。
2. `nokf` 复用同一套训练超参，只换 `--dataset` 与 `RUN_NAME`。
3. `kfboost_lfp` 最后跑，便于和前两版做 ablation 对比。

## 14. 常见坑与强制规则
- 必须用 `/data/user/hlei573/conda_envs/openpi/bin/python`，不要用系统 `python`。
- 不在 login 节点跑训练；至少 `srun ... --pty bash` 进计算节点后再跑。
- 这轮按你的要求：**不做额外 resize**，使用原始帧分辨率。
- 数据完整性检查时注意：
  - `episode_19/subtask_4` 的 `meta.json` 区间与后续子任务可能存在重叠/异常，构建器要按 `meta + hdf5` 双重检查合法帧范围。
- assistant 必须是严格 JSON 字符串，不能带解释文本。

## 15. 训练结束后回传最小信息（给你看）
- 数据集路径（3 个）：
  - `.../breakfast_kfboost_<ts>/swift_compiled_data.jsonl`
  - `.../breakfast_nokf_<ts>/swift_compiled_data.jsonl`
  - `.../breakfast_kfboost_lfp_<ts>/swift_compiled_data.jsonl`
- 训练日志路径：
  - `/data/user/hlei573/openpi_inference/output/breakfast_qwen3_logs/train_<run_name>.log`
- 第一条 loss 原文（复制 1 行即可）。
- 输出 ckpt 目录：
  - `/data/user/hlei573/openpi_inference/output/<run_name>/`

## 16. 和 VLA 流程的边界（避免混淆）
- 这份手册是 **Qwen3-VL 子任务建模训练**。
- 不涉及 `RoboCerebraDataset_dataset_builder.py` 与 `convert_libero_data_to_lerobot.py` 那套 VLA 数据链。
- 如果后续要做 VLM+VLA 联合评估，再单独接你已有 `eval_task1_sync_*` 脚本。
