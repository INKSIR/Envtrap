"""
Minimal pi0 evaluation loop on RoboCerebra (or any image-state-action env).
Modified: Fixed seed 12345 & Save Wrist Camera Video.
"""
from __future__ import annotations
import os  # <--- 记得在文件最开头导入 os
import sys
sys.path.insert(0, "/data/user/hlei573/RoboCerebra/LIBERO")

import dataclasses
import logging
import pathlib
from collections import deque
from typing import Optional

import imageio
import numpy as np
import tqdm
import tyro

# ---- OpenPI (client) ----
from openpi_client import websocket_client_policy as _websocket_client_policy

# ---- adapter (obs -> pi0 element) ----
# 直接复用你已有的 robocerebra_adapter
from robocerebra_adapter import obs_to_pi_element


# 按你环境来的 LIBERO dummy action（占位动作，用来等环境稳定）
LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]


@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8000

    resize_size: int = 224             # pi0 默认 224
    replan_steps: int = 5              # 每次调用 pi0，拿前 replan_steps 步
    num_steps_wait: int = 10           # 开始前先走几步 dummy action 让场景稳定
    num_trials_per_task: int = 10
    max_steps: int = 1500

    video_out_path: str = "data/pi0/videos/yyylksfkeeadddkjnb1233242346688332bbddff2211ddww11001133000011110011221211000111111331113300110099009900901133322222311121111122121111"
    seed: int = 42

    # 单个任务目录（RoboCerebra case）
    task_dir: str = "/data/user/hlei573/RoboCerebra/RoboCerebra_Bench/Ideal/case10"
    # prompt: str = "move bbq sauce to wooden tray"
    prompt: str = "pick up the cookies from  the coffee table"


def _seed_everywhere(seed: int) -> None:
    np.random.seed(seed)
    # 如果有 torch 也建议加上 torch.manual_seed(seed)


def run_episode(
    env,
    client: _websocket_client_policy.WebsocketClientPolicy,
    prompt: str,
    resize_size: int,
    replan_steps: int,
    num_steps_wait: int,
    max_steps: int,
) -> tuple[bool, list[np.ndarray], list[np.ndarray]]: 
    """单次 episode：跑一条轨迹并返回 (是否成功, 主视角录像, 腕部录像)."""

    obs = env.reset()
    
    replay: list[np.ndarray] = []
    replay_wrist: list[np.ndarray] = []
    action_plan: deque[np.ndarray] = deque()
    
    # 创建 debug 输出目录
    debug_dir = "debug_eval_inputs"
    os.makedirs(debug_dir, exist_ok=True)
    
    t = 0
    try:
        while t < max_steps + num_steps_wait:
            if t < num_steps_wait:
                obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue

            # 1. 处理主视角 (AgentView) 用于推理
            # 这里拿到的 element 就是模型最终看到的 "真理"
            element = obs_to_pi_element(obs, resize_size=resize_size, prompt=prompt)
            rgb = element["observation/image"]
            replay.append(rgb)

            # ========================================================
            # 📸 🔥🔥🔥 DEBUG 核心：保存输入图像供人工检查 🔥🔥🔥
            # ========================================================
            # 只保存前 5 帧，避免磁盘爆炸
            if t < num_steps_wait + 5: 
                print(f"📸 [Debug] Saving inference input at step {t}...")
                
                # 1. 保存主视角 (Base Image)
                # 检查点：看图片是不是正的（非倒立）？左右是不是对的？
                base_save_path = os.path.join(debug_dir, f"step_{t}_base_input.png")
                imageio.imwrite(base_save_path, rgb)

                # 2. 保存腕部视角 (Wrist Image) - 如果有的话
                if "observation/wrist_image" in element:
                    wrist_img = element["observation/wrist_image"]
                    wrist_save_path = os.path.join(debug_dir, f"step_{t}_wrist_input.png")
                    imageio.imwrite(wrist_save_path, wrist_img)
            # ========================================================

            # 2. 🔥 处理腕部视角 (Eye-in-hand) 用于保存视频
            # (这部分是你原来的注释，如果需要存视频记得取消注释并加上 flipud)
            # if "robot0_eye_in_hand_image" in obs:
            #     wrist_img = obs["robot0_eye_in_hand_image"]
            #     wrist_img = np.flipud(wrist_img)
            #     replay_wrist.append(wrist_img)

            if not action_plan:
                # 这里的 element 已经包含了刚才保存的图片
                out = client.infer(element)
                actions = np.asarray(out["actions"])
                assert actions.ndim == 2, f"Unexpected actions shape: {actions.shape}"
                action_plan.extend(actions[:replan_steps])

            # 4) 取出一个 action 执行
            action = action_plan.popleft()            
            
            obs, _, done, info = env.step(action.tolist())

            if done:
                return True, replay, replay_wrist 

            t += 1

    except Exception as e:
        logging.exception(f"Episode failed: {e}")
        return False, replay, replay_wrist

    return False, replay, replay_wrist


def eval_pi0(args: Args) -> None:
    _seed_everywhere(args.seed)
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    # 连接 pi0 policy 服务器
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    from pathlib import Path
    args.task_dir = Path(args.task_dir)

    # 加载 RoboCerebra 的单个任务环境
    from task_runner import setup_task_environment
    env, bddl_file_path, error = setup_task_environment(args.task_dir, log_file=None)
    if error:
        raise RuntimeError(f"setup_task_environment error: {error}")

    succ_cnt = 0
    for ep in tqdm.tqdm(range(args.num_trials_per_task), desc="pi0_eval"):
        # =======================================================
    # 🔥🔥🔥 [Debug] 打印环境来源与相机位置 🔥🔥🔥
    # =======================================================
        import libero
        import inspect
        import os

        print("\n" + "!"*60)
        print("🕵️‍♂️ 环境真相调查 (Environment Investigation)")
        print("!"*60)
        
        # 1. 查 LIBERO 包的路径 (是谁在做饭？)
        libero_loc = os.path.dirname(inspect.getfile(libero))
        print(f"📂 LIBERO 加载路径:\n   -> {libero_loc}")
        
        if "anygrasp" in libero_loc:
            print("💡 [引擎判定]: AnyGrasp 修改版 (预期相机: 1.28)")
        else:
            print("💡 [引擎判定]: RoboCerebra/标准版 (预期相机: 0.66)")

        # 2. 查相机实际坐标 (饭做成什么样了？)
        # 必须先 reset 确保物理引擎已加载
        env.reset() 
        xml = env.sim.model.get_xml()

        try:
            # 获取 agentview 的 ID
            cam_id = env.sim.model.camera_name2id("agentview")
            # 获取真实坐标
            real_pos = env.sim.model.cam_pos[cam_id]
            
            print("-" * 60)
            print(f"📸 当前 AgentView 相机坐标: {real_pos}")
            
            if real_pos[0] > 1.0:
                print("✅ 状态: [平视/远景] (X ≈ 1.28)")
                print("   结论: 环境与训练数据一致，无需修改。")
            else:
                print("❌ 状态: [俯视/近景] (X ≈ 0.66)")
                print("   结论: 环境与训练数据不一致！❌")
                print("   👉 必须在 run_episode 里强制运行 'env.sim.model.cam_pos = ...' 修复代码！")
                
        except Exception as e:
            print(f"⚠️ 无法读取相机: {e}")
            
        print("!"*60 + "\n")
        # =======================================================
            # 🔥🔥🔥 强制固定 Seed 为 12345 🔥🔥🔥
        fixed_seed = 0
        _seed_everywhere(fixed_seed)
        try:
            # 尝试设置环境 seed，Libero/Robosuite 通常支持这个
            env.seed(fixed_seed)
        except AttributeError:
            pass

        # 运行 Episode
        success, replay, replay_wrist = run_episode(
            env,
            client,
            args.prompt,
            resize_size=args.resize_size,
            replan_steps=args.replan_steps,
            num_steps_wait=args.num_steps_wait,
            max_steps=args.max_steps,
        )

        suffix = "success" if success else "failure"
        
        # 1. 保存主视角视频
        out_name = f"pi0_{pathlib.Path(args.task_dir).name}_{suffix}_ep{ep}.mp4"
        imageio.mimwrite(
            pathlib.Path(args.video_out_path) / out_name,
            [np.asarray(x) for x in replay],
            fps=10,
        )

        # 2. 🔥 保存腕部视角视频
        if replay_wrist:
            out_name_wrist = f"pi0_{pathlib.Path(args.task_dir).name}_{suffix}_ep{ep}_wrist.mp4"
            imageio.mimwrite(
                pathlib.Path(args.video_out_path) / out_name_wrist,
                [np.asarray(x) for x in replay_wrist],
                fps=10,
            )

        succ_cnt += int(success)

    logging.info(
        f"[{args.task_dir}] success_rate={succ_cnt}/{args.num_trials_per_task} "
        f"({succ_cnt/args.num_trials_per_task:.2%})"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_pi0)