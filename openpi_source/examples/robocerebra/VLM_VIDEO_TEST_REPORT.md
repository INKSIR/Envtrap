# VLM 视频推理测试报告

## 目标

使用训练好的 VLM LoRA 模型对录制的长任务视频进行推理，验证模型是否能正确识别当前子任务并标记关键帧。

## 测试设置

| 项目 | 配置 |
|------|------|
| 测试视频 | `long_task_full_seed0.avi` (1553 帧, 20 FPS, ~78 秒) |
| 基座模型 | Qwen2.5-VL-7B-Instruct |
| LoRA 权重 | `checkpoint-360` (360 步训练) |
| 采样间隔 | 每 50 帧推理一次 |

## 测试脚本

**路径**: `test_vlm_video.py`

**功能**:
1. 读取视频提取帧
2. 维护短期记忆（最近 8 帧滑动窗口）
3. 维护长期记忆（最多 8 个关键帧）
4. 调用 VLM 推理当前子任务和关键帧位置
5. 统计输出结果

---

## 实验结果

### 1. 基座模型（无 LoRA）

```
=== Summary ===
  Put the tomato sauce in the basket: 12 frames
  Put the bottle in the basket: 11 frames
  Pour the tomato sauce in the pan: 3 frames
  Put the tomato sauce bottle in the basket: 3 frames
  pick_tomato_sauce: 1 frames
  Pour the sauce in the container: 1 frames
  Pour the sauce in the cup: 1 frames

Total keyframes accumulated: 8
```

**观察**:
- ✅ 输出多样的子任务描述
- ✅ 能够标记关键帧（积累到 8 个）
- ❌ 子任务名称不精确（与训练模板不匹配）

### 2. LoRA 模型（360 步）

```
=== Summary ===
  pick up the tomato sauce, pour it twice and put it into the basket, 
  then pick up the BBQ sauce, pour it twice and put it into the same container.: 32 frames

Total keyframes accumulated: 7
```

**观察**:
- ❌ `current_primitive` 输出整个任务描述而非具体子任务
- ✅ 输出格式正确（JSON with `current_primitive` + `keyframe_positions`）
- ⚠️ 关键帧标记较少

---

## 问题分析

### 根本原因

**LoRA 训练步数不足**（360 步），模型没有学会：
1. 从视觉信息判断当前处于哪个子任务阶段
2. 区分 8 个不同的子任务

### 对比

| 指标 | 基座模型 | LoRA 模型 |
|------|---------|----------|
| 子任务多样性 | ✅ 7 种不同输出 | ❌ 1 种（重复整个任务）|
| 输出格式 | 自由格式 | ✅ 符合训练格式 |
| 关键帧积累 | 8 个 | 7 个 |

### 训练数据格式

训练时的输入/输出格式：
```
Input:
  Global Task: Pick up the tomato sauce, pour it twice...
  Here are N historical keyframes: <image> <image>...
  Current Instruction: pick up the tomato sauce bottle from the basket
  Here is the recent video context (8 frames): <image>...

Output:
  {"current_primitive": "pick up the tomato sauce bottle from the basket", 
   "keyframe_positions": [1, 3]}
```

---

## 结论与建议

### 当前状态

LoRA 模型学会了**输出格式**，但没有学会**语义理解**（区分具体子任务）。

### 建议改进

1. **增加训练步数** - 至少 1000-2000 步
2. **增加训练数据** - 当前只有 1 个 seed 的 8 个子任务
3. **调整 LoRA 配置** - 增加 `r` 值或降低 learning rate

---

## 文件列表

| 文件 | 说明 |
|------|------|
| `test_vlm_video.py` | 视频推理测试脚本 |
| `vlm_video_test_base_model.json` | 基座模型测试结果 |
| `vlm_video_test_lora_v3.json` | LoRA 模型测试结果 |
