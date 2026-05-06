# Task1 Qwen3-VL + VLA 联合测评运行说明与历史记录

## 1. 这份文档解决什么

- 记录 Task1 `cookies + tomato + basket` 这条 Qwen3-VL + VLA 联合测评链路在 HKUST 上的当前可运行方法。
- 说明当前真正使用的脚本、模型、BDD L、图像输入处理和资源需求。
- 汇总这轮已经验证过的运行历史，避免重复踩坑。

## 2. 当前任务边界

- 任务：`task1`
- BDDL：
  - `/data/user/hlei573/RoboMemArena_github/bddl/1_cookies_tomato_basket.bddl`
- VLA 固定使用：
  - config: `pi05_libero_fulltrav2_4promptmix_dataset`
  - checkpoint: `/data/user/hlei573/openpi/checkpoints/pi05_libero_fulltrav2_4promptmix_dataset/fulltrav2_4promptmix_nowandb_20260327_181220/10000`
- VLM 底模固定使用：
  - `/data/user/hlei573/models/Qwen3-VL-8B-Instruct`
- 联测脚本固定使用：
  - `/data/user/hlei573/openpi/examples/robocerebra_drawer_hkust/eval_task1_qwen3_async_openpi_inference_vla_cam.py`
- HKUST 上的 launcher：
  - `/data/user/hlei573/openpi_inference/task1_eval/run_task1_qwen3_vl_joint_eval_fulltrav2_4promptmix_hkust.sh`

## 3. 当前这条链路的核心要求

### 3.1 评测参数要求

- `--vlm-input-profile fullvlm_256`
- `--vlm-prompt-profile task1_kf5`
- `--max-steps 2000`
- `--replan-steps 10`
- `--num-trials-per-task 1`

这些设置是为了和当前这批 fullvlm_v2 的 256 分辨率训练链路保持一致，而不是随便选的。

### 3.2 资源要求

- 训练可以单卡跑。
- 联合测评建议直接用 `2 GPU`：
  - `GPU0` 跑 VLA server
  - `GPU1` 跑 VLM eval
- 不建议在 login 节点直接起联合测评。
  - 已经验证过：login 节点直接起 VLA server 有概率被系统 kill。
  - 正常做法是在 `srun` GPU 节点上起。

## 4. 图片输入处理到底是什么

这一部分是当前最重要的口径。

### 4.1 VLA 侧

- 环境初始化时，`OffScreenRenderEnv` 使用：
  - `camera_widths=640`
  - `camera_heights=480`
- 对应代码：
  - [eval_task1_qwen3_async_openpi_inference_vla_cam.py](/data/LFT-W01_data/lhs_data/MEM/openpi/examples/robocerebra_drawer_hkust/eval_task1_qwen3_async_openpi_inference_vla_cam.py#L1221)
- VLA 预处理链路是：
  - `obs_to_pi_element -> flipud + resize_size=224`
- 对应日志说明：
  - [eval_task1_qwen3_async_openpi_inference_vla_cam.py](/data/LFT-W01_data/lhs_data/MEM/openpi/examples/robocerebra_drawer_hkust/eval_task1_qwen3_async_openpi_inference_vla_cam.py#L1140)

### 4.2 VLM 侧

- 当前 joint eval 的 VLM 默认不是单独用 openpi 固定相机位姿。
- 当前脚本里 `_resolve_openpi_agentview_pose()` 直接返回 `None`，所以这版评测实际走的是 RoboMemArena 默认 `agentview`。
- 也就是说：
  - 当前 VLM 和 VLA 用的是同一个默认相机视角
  - 不是某个额外 override 的相机
- 相关代码：
  - [eval_task1_qwen3_async_openpi_inference_vla_cam.py](/data/LFT-W01_data/lhs_data/MEM/openpi/examples/robocerebra_drawer_hkust/eval_task1_qwen3_async_openpi_inference_vla_cam.py#L203)
  - [eval_task1_qwen3_async_openpi_inference_vla_cam.py](/data/LFT-W01_data/lhs_data/MEM/openpi/examples/robocerebra_drawer_hkust/eval_task1_qwen3_async_openpi_inference_vla_cam.py#L1246)

VLM 图像处理链路如下：

1. 从 `obs["agentview_image"]` 或 `obs["agentview_rgb"]` 取图。
2. 转成标准 `uint8 HWC`。
3. `np.flipud`，因为 LIBERO / robosuite 原始渲染上下是倒的。
4. 如果 `vlm_input_profile=fullvlm_256`：
   - 先按 fullvlm 训练风格，用 `PIL + LANCZOS` resize 成 `256x256`
   - 再按训练尺寸 resize 到 `256x256`
   - 因为目标还是 `256x256`，第二步实际上是 no-op

对应代码：

- 取图与 `flipud`：
  - [eval_task1_qwen3_async_openpi_inference_vla_cam.py](/data/LFT-W01_data/lhs_data/MEM/openpi/examples/robocerebra_drawer_hkust/eval_task1_qwen3_async_openpi_inference_vla_cam.py#L249)
- `fullvlm_256` profile：
  - [eval_task1_qwen3_async_openpi_inference_vla_cam.py](/data/LFT-W01_data/lhs_data/MEM/openpi/examples/robocerebra_drawer_hkust/eval_task1_qwen3_async_openpi_inference_vla_cam.py#L285)
- resize 实现：
  - [eval_task1_qwen3_async_openpi_inference_vla_cam.py](/data/LFT-W01_data/lhs_data/MEM/openpi/examples/robocerebra_drawer_hkust/eval_task1_qwen3_async_openpi_inference_vla_cam.py#L576)

### 4.3 这是不是之前成功过的那条链路

是。

最近成功的那次 `checkpoint-2150` 联测，和最近失败的 `checkpoint-2200` 联测，用的是同一套图像输入处理：

- 同一个评测脚本
- 同一个 `fullvlm_256`
- 同一个 `task1_kf5`
- 同一个 BDDL
- 同一个 VLA checkpoint

所以这轮里，`2150 -> 1/1` 和 `2200 -> 0/1` 的差异，不是图像预处理链路改了，而更可能是：

- VLM checkpoint 本身差异
- 单条 rollout 的随机性
- 长时程决策在单 trial 下的波动

## 5. 这轮真正跑通的命令口径

### 5.1 直接 launcher 口径

在 HKUST 上：

```bash
cd /data/user/hlei573/openpi_inference

export RUN_ID=task1_qwen3_vl_lfp2150_fulltrav2_4promptmix_vla10000_$(date +%Y%m%d_%H%M%S)
export LORA_PATH=/data/user/hlei573/openpi_inference/output/task1_qwen3_vl_fullvlm_v2_kfboost_origres256_lfphead_b2a4_20260407_115510/checkpoint-2150
export PORT=8015

bash /data/user/hlei573/openpi_inference/task1_eval/run_task1_qwen3_vl_joint_eval_fulltrav2_4promptmix_hkust.sh
```

这个 launcher 默认就是：

- `VLM_INPUT_PROFILE=fullvlm_256`
- `VLM_PROMPT_PROFILE=task1_kf5`
- `MAX_STEPS=2000`
- `REPLAN_STEPS=10`

见：
- [run_task1_qwen3_vl_joint_eval_fulltrav2_4promptmix_hkust.sh](/data/LFT-W01_data/lhs_data/MEM/openpi/examples/run_task1_qwen3_vl_joint_eval_fulltrav2_4promptmix_hkust.sh#L16)

### 5.2 推荐的 `srun` 口径

如果不想被 login 节点 kill，建议直接：

```bash
ssh hlei573@10.120.48.26

srun -A d_tonggehuang_team -p acd_u --gres=gpu:2 --cpus-per-task=8 --mem=80G --time=01:00:00 --job-name=t1eval bash

cd /data/user/hlei573/openpi_inference

export RUN_ID=task1_qwen3_vl_lfp2200_fulltrav2_4promptmix_vla10000_srun_$(date +%Y%m%d_%H%M%S)
export LORA_PATH=/data/user/hlei573/openpi_inference/output/task1_qwen3_vl_fullvlm_v2_kfboost_origres256_lfphead_b2a4_20260407_115510/checkpoint-2200
export PORT=8017

bash /data/user/hlei573/openpi_inference/task1_eval/run_task1_qwen3_vl_joint_eval_fulltrav2_4promptmix_hkust.sh
```

## 6. 这轮历史过程总结

### 6.1 需求背景

这轮需求是：

- 用同一个 VLA 轨迹基线：
  - `fulltrav2_4promptmix ... /10000`
- 对新训的 Qwen3-VL LoRA 做 task1 的 VLM+VLA 联合测评
- 保持：
  - 同一份 BDDL
  - 同一份 joint eval 脚本
  - 同一套 `fullvlm_256 + task1_kf5`
  - 同一套 `max_steps=2000`
- 对比不同训练阶段 checkpoint，以及后续 `LFP / non-LFP` 对照

### 6.2 已踩过的坑

1. 早期 `lfp1750` 评测失败，不是环境问题，而是 LoRA 底模不匹配：
   - adapter 指向的是 `Qwen3.5-9B`
   - 联测底模用的是 `Qwen3-VL-8B-Instruct`

2. 训练脚本里模型类解析也出过问题：
   - 一开始把 `Qwen3-VL` 错当成纯文本模型类加载
   - 后来改成按 config 自动解析 vision / vl 相关模型类后，训练才真正跑通

3. `checkpoint-2200` 第一把不是模型坏了，而是起在 login 节点：
   - VLA server 启动早退
   - `serve_policy.py` 进程被系统直接 `Killed`
   - 换到 `srun` 节点后，评测正常完成

### 6.3 这轮关键结果

- `checkpoint-2100`：
  - `success_rate=0/1`
- `checkpoint-2150`：
  - `success_rate=1/1`
- `checkpoint-2200`：
  - login 节点那把无效，被 kill
  - `srun` 重跑后 `success_rate=0/1`
- `non-LFP checkpoint-1950`：
  - `success_rate=0/1`
  - 使用的是和上面 LFP 对照完全相同的 joint eval 口径：
    - 同一个 VLA checkpoint
    - 同一个 BDDL
    - 同一个 `fullvlm_256`
    - 同一个 `task1_kf5`
    - 同一个 `max_steps=2000`
    - 同一个 `replan_steps=10`

当前从单条 trial 看，`2150` 是这轮里表现最好的一个点。

## 7. 这轮最重要的日志与视频

### 7.1 训练

- 当前有效训练 job：
  - `256547`
- 输出目录：
  - `/data/user/hlei573/openpi_inference/output/task1_qwen3_vl_fullvlm_v2_kfboost_origres256_lfphead_b2a4_20260407_115510`
- 训练日志：
  - `/data/user/hlei573/openpi_inference/output/task1_fullvlm_v2_train_logs/train_task1_qwen3_vl_fullvlm_v2_kfboost_origres256_lfphead_b2a4_20260407_115510.log`

### 7.2 成功样例

- run id：
  - `task1_qwen3_vl_lfp2150_fulltrav2_4promptmix_vla10000_20260407_180619`
- 评测日志：
  - `/data/user/hlei573/openpi_inference/logs_task1_async/task1_sync/task1_qwen3_vl_lfp2150_fulltrav2_4promptmix_vla10000_20260407_180619/eval.launch.log`
- 视频：
  - `/data/user/hlei573/openpi_inference/logs_task1_async/task1_sync/task1_qwen3_vl_lfp2150_fulltrav2_4promptmix_vla10000_20260407_180619/videos/task1_success_ep0.mp4`

### 7.3 失败样例

- run id：
  - `task1_qwen3_vl_lfp2200_fulltrav2_4promptmix_vla10000_srun_20260407_181634`
- 评测日志：
  - `/data/user/hlei573/openpi_inference/logs_task1_async/task1_sync/task1_qwen3_vl_lfp2200_fulltrav2_4promptmix_vla10000_srun_20260407_181634/eval.launch.log`
- 视频：
  - `/data/user/hlei573/openpi_inference/logs_task1_async/task1_sync/task1_qwen3_vl_lfp2200_fulltrav2_4promptmix_vla10000_srun_20260407_181634/videos/task1_failure_ep0.mp4`

### 7.4 non-LFP 对照样例

- run id：
  - `task1_qwen3_vl_nolfp1950_fulltrav2_4promptmix_vla10000_srun_20260407_183526`
- non-LFP checkpoint：
  - `/data/user/hlei573/openpi_inference/output/task1_qwen3_vl_fullvlm_v2_kfboost_origres256_20260406_175437/v0-20260406-175530/checkpoint-1950`
- 评测日志：
  - `/data/user/hlei573/openpi_inference/logs_task1_async/task1_sync/task1_qwen3_vl_nolfp1950_fulltrav2_4promptmix_vla10000_srun_20260407_183526/eval.launch.log`
- 视频：
  - `/data/user/hlei573/openpi_inference/logs_task1_async/task1_sync/task1_qwen3_vl_nolfp1950_fulltrav2_4promptmix_vla10000_srun_20260407_183526/videos/task1_failure_ep0.mp4`

## 8. 还有哪些历史资料值得一起看

这些文档目前主要在本机 `LFT-4090-3（40903）` 上维护，但内容记录的是 HKUST 实验：

- `/data/LFT-W01_data/lhs_data/MEM/openpi/data/fullvlm/fullvlm_hkust_experiment_registry.md`
- `/data/LFT-W01_data/lhs_data/MEM/openpi/data/fullvlm/task1_long_horizon_requirements.md`
- `/data/LFT-W01_data/lhs_data/MEM/openpi/docs/qwen_vlm_vla_inference_reference_task1.md`

如果之后要把这三份也同步到 HKUST 本机路径，可以再单独做一次整理；当前这份文档已经把最关键的运行口径和历史结论提炼出来了。

## 9. 当前建议

如果只是要继续往下做对照实验，建议按这个顺序：

1. 先固定 VLA，不换。
2. 联测只换 VLM checkpoint。
3. 每次都保持：
   - `fullvlm_256`
   - `task1_kf5`
   - `max_steps=2000`
   - 同一个 BDDL
4. 所有正式联测都用 `srun` 跑，不要直接在 login 节点起 VLA server。

当前从已有结果看：

- 可以优先保留 `checkpoint-2150` 作为这轮 LFP 版本的参考点。
- `2200` 已经验证过，在相同 joint eval 设置下这单条 trial 没比 `2150` 更好。
- 当前已补上的 matched 对照里，`non-LFP checkpoint-1950` 也是 `0/1`，所以至少在这次同口径单条测试中，没有比 `LFP checkpoint-2150` 更好。
