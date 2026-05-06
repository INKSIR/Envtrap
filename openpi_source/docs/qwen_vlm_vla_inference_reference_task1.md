# Qwen 新模型的 VLM+VLA 推理参考（Task1，训练对齐版）

## 1. 目标
- 给“新训练的 Qwen VLM + 现有 VLA”一套可直接复用的推理命令。
- 重点是输入/输出格式严格对齐训练数据分布，避免评测侧引入额外偏差。
- 本参考只用原始 VLM 输出，不用状态机脚本。

## 2. 使用哪个评测脚本
- 使用：
  - `/data/user/hlei573/openpi/examples/robocerebra_drawer_hkust/eval_task1_qwen3_async_openpi_inference_vla_cam.py`
- 不使用：
  - 任何 `_state_machine.py` 版本（避免状态机干预 VLM 原始输出）。

## 3. 训练-推理对齐规则

### 3.1 如果你的 Qwen 是 `kf5` 数据训的（5 recent + keyframe_positions）
- 参数必须对齐：
  - `--vlm-prompt-profile task1_kf5`
  - `--vlm-input-profile fullvlm_256`（对应 256 训练分辨率链路）
- 对应子任务集合：
  - `pick cookies`
  - `place cookies into basket`
  - `pick tomato sauce`
  - `place tomato into basket`

### 3.2 如果你的 Qwen 是 `no-kf/single-frame` 数据训的
- 参数必须对齐：
  - `--vlm-prompt-profile task1_placeit_nokf`
  - `--vlm-input-profile fullvlm_256`
- 该 profile 会自动切到：
  - 单帧输入（`n_recent=1`）
  - 不使用 keyframe memory
- 对应子任务集合：
  - `pick the cookies`
  - `place it into the basket`
  - `pick the tomato sauce`

## 4. 先起 VLA policy server（终端 A）

在 OpenPI 根目录执行（按你实际 ckpt 改 `policy.config` / `policy.dir`）：

```bash
cd /data/user/hlei573/openpi
CUDA_VISIBLE_DEVICES=0 uv run scripts/serve_policy.py policy:checkpoint \
  --policy.config=pi05_libero_fullvlm_dataset \
  --policy.dir=/data/user/hlei573/openpi/checkpoints/pi05_libero_fullvlm_dataset/pi05_libero_fullvlm_dataset/35999
```

## 5. 再跑联合推理（终端 B）

### 5.1 `kf5` 版本（与 kf 训练数据一致）
```bash
cd /data/user/hlei573/openpi
TARGET_LIBERO_PATH=/data/user/hlei573/RoboMemArena_github/LIBERO/libero \
CUDA_VISIBLE_DEVICES=1 uv run python examples/robocerebra_drawer_hkust/eval_task1_qwen3_async_openpi_inference_vla_cam.py \
  --host 127.0.0.1 \
  --port 8000 \
  --bddl-file /data/user/hlei573/RoboMemArena_github/bddl/1_cookies_tomato_basket.bddl \
  --base-model-dir /data/user/hlei573/models/Qwen3-VL-8B-Instruct \
  --lora-path /path/to/your/new_qwen_kf_ckpt \
  --vlm-model-type qwen3_vl \
  --vlm-device cuda:1 \
  --vlm-input-profile fullvlm_256 \
  --vlm-prompt-profile task1_kf5 \
  --num-trials-per-task 1 \
  --max-steps 2000 \
  --replan-steps 10
```

### 5.2 `no-kf/single-frame` 版本（与 no-kf 训练数据一致）
```bash
cd /data/user/hlei573/openpi
TARGET_LIBERO_PATH=/data/user/hlei573/RoboMemArena_github/LIBERO/libero \
CUDA_VISIBLE_DEVICES=1 uv run python examples/robocerebra_drawer_hkust/eval_task1_qwen3_async_openpi_inference_vla_cam.py \
  --host 127.0.0.1 \
  --port 8000 \
  --bddl-file /data/user/hlei573/RoboMemArena_github/bddl/1_cookies_tomato_basket.bddl \
  --base-model-dir /data/user/hlei573/models/Qwen3-VL-8B-Instruct \
  --lora-path /path/to/your/new_qwen_nokf_ckpt \
  --vlm-model-type qwen3_vl \
  --vlm-device cuda:1 \
  --vlm-input-profile fullvlm_256 \
  --vlm-prompt-profile task1_placeit_nokf \
  --num-trials-per-task 1 \
  --max-steps 2000 \
  --replan-steps 10
```

## 6. 日志与原始输出看哪里
- 每次 run 目录：
  - `.../logs_task1_async/task1_sync/<run_id>/`
- 每个 episode 的 VLM trace：
  - `.../ep*/sync_vlm_trace.jsonl`
- 关键字段：
  - `out_text`：VLM 原始文本（当前脚本里会截断到前 600 字符）
  - `subtask`：脚本最终采用的子任务
- 如果要看完整 raw text，需要把脚本里 `out_text.strip()[:600]` 改成不截断。

## 7. 最小检查清单（跑前）
- VLM 的 `prompt_profile` 和训练集版本一致。
- `vlm_input_profile=fullvlm_256`（你这批训练是 256 链路）。
- BDDL 与之前基线一致（建议 `1_cookies_tomato_basket.bddl`）。
- VLA server 与 eval 的 `host/port` 一致。
