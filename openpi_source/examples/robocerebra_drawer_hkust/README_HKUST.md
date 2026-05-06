# HKUST 专用 Task1 评估文件

本目录存放用于 **HKUST 机器** 的 Task1 评估脚本，包含 Cambrian-S-7B 支持。

**不要修改本机 `robocerebra_drawer/` 下的代码**，所有 HKUST 相关改动放在此处。

## 同步到 HKUST

```bash
# 复制到 HKUST（覆盖 robocerebra_drawer 下对应文件）
scp -i ~/.ssh/id_ed25519_cursor eval_task1_sync.py submit_hkust_task1_cambrian.sh \
  hlei573@10.120.48.26:/data/user/hlei573/openpi/examples/robocerebra_drawer/
```

## HKUST 路径

| 项目 | 路径 |
|------|------|
| openpi | `/data/user/hlei573/openpi` |
| Cambrian-S-7B | `/data/user/hlei573/models/Cambrian-S-7B` |
| BDDL Task1 | `/data/user/hlei573/RoboMemArena_github/bddl/1_cookies_tomato_basket.bddl` |
| 日志目录 | `/data/user/hlei573/openpi/data/robocerebra/logs_task1_sync/task1_sync/` |

## 同步到 HKUST 后运行 Cambrian-S-7B 测试

```bash
# 1. 本机执行：复制文件到 HKUST
cd /data/LFT-W01_data/lhs_data/MEM/openpi/examples
scp -i ~/.ssh/id_ed25519_cursor robocerebra_drawer_hkust/eval_task1_sync.py robocerebra_drawer_hkust/submit_hkust_task1_cambrian.sh \
  hlei573@10.120.48.26:/data/user/hlei573/openpi/examples/robocerebra_drawer/

# 2. 提交任务
ssh -i ~/.ssh/id_ed25519_cursor hlei573@10.120.48.26 \
  'cd /data/user/hlei573/openpi && sbatch examples/robocerebra_drawer/submit_hkust_task1_cambrian.sh'
```

提交脚本使用 `conda activate msswift`（含 cambrian 库）。若 msswift 缺少 openpi/libero 依赖，需在 openpi 的 venv 中安装 cambrian 并改用该 venv。
