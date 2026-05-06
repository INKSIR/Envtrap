"""
Minimal pi0 evaluation loop on RoboCerebra.
Final Integrated Version:
1. Forces Env Resolution to 640x480 (Matches Training Data).
2. Forces Camera Pose to match Data Collection (Using extracted coordinates).
3. Fixes Video Overwriting (Adds episode index to filename).
4. Auto-increments Seed for variety.
"""
from __future__ import annotations
import os
import dataclasses
import logging
import pathlib
from collections import deque
from pathlib import Path

import imageio
import numpy as np
import tqdm
import tyro

# ---- Libero Imports ----
from libero.libero.envs import OffScreenRenderEnv

# ---- OpenPI (client) ----
from openpi_client import websocket_client_policy as _websocket_client_policy

# ---- adapter ----
# ⚠️ 请务必确保 robocerebra_adapter.py 已经是修正版 (只做 flipud + squish resize)
from robocerebra_adapter import obs_to_pi_element


# LIBERO dummy action
LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]


@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8000

    resize_size: int = 224
    replan_steps: int = 5
    num_steps_wait: int = 10
    num_trials_per_task: int = 10
    max_steps: int = 600

    video_out_path: str = "data/pi0/videos/eval_output15"
    # 起始 Seed，后续会自动 +1
    seed: int = 100

    # 任务目录
    task_dir: str = "/data/user/hlei573/RoboCerebra/RoboCerebra_Bench/Ideal/case10"
    prompt: str ="Pick up the tomato sauce"


def _seed_everywhere(seed: int) -> None:
    np.random.seed(seed)


def run_episode(
    env,
    client: _websocket_client_policy.WebsocketClientPolicy,
    prompt: str,
    resize_size: int,
    replan_steps: int,
    num_steps_wait: int,
    max_steps: int,
) -> tuple[bool, list[np.ndarray], list[np.ndarray]]: 

    obs = env.reset()
    
    # ==========================================================
    # 🔧 核心修正：强制对齐相机位姿 (Force Camera Alignment)
    # ==========================================================
    try:
        cam_id = env.sim.model.camera_name2id("agentview")
        
        # 🔥 使用你提取的真实坐标 (精确对齐采集视角)
        target_pos = np.array([1.2879197620252156, 0.0, 1.6155250360558635])
        target_quat = np.array([0.6380177212293417, 0.30484971880648903, 0.30484983801576876, 0.6380177212293417])
        
        env.sim.model.cam_pos[cam_id] = target_pos
        env.sim.model.cam_quat[cam_id] = target_quat
        
        # 必须刷新物理引擎才能生效
        env.sim.forward()
        
        # 再次获取 observation 以更新画面 (走一步空操作)
        obs, _, _, _ = env.step([0.] * 7)
        
    except Exception as e:
        logging.warning(f"⚠️ Failed to force camera pose: {e}")
    # ==========================================================
    
    replay: list[np.ndarray] = []
    replay_wrist: list[np.ndarray] = []
    action_plan: deque[np.ndarray] = deque()
    
    debug_dir = "debug_eval_inputs"
    os.makedirs(debug_dir, exist_ok=True)
    
    t = 0
    try:
        while t < max_steps + num_steps_wait:
            if t < num_steps_wait:
                obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue

            # 1. 处理主视角
            element = obs_to_pi_element(obs, resize_size=resize_size, prompt=prompt)
            rgb = element["observation/image"]
            replay.append(rgb)
            
            if "observation/wrist_image" in element:
                replay_wrist.append(element["observation/wrist_image"])

            # 2. 保存 Debug 图片 (只存前5步，用于人工检查)
            if t < num_steps_wait + 5: 
                print(f"📸 [Debug] Saving inference input at step {t}...")
                imageio.imwrite(os.path.join(debug_dir, f"step_{t}_base_input.png"), rgb)
                if "observation/wrist_image" in element:
                    imageio.imwrite(os.path.join(debug_dir, f"step_{t}_wrist_input.png"), element["observation/wrist_image"])

            if not action_plan:
                out = client.infer(element)
                actions = np.asarray(out["actions"])
                action_plan.extend(actions[:replan_steps])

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
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    args.task_dir = Path(args.task_dir)

    # 1. 找到 BDDL 文件
    bddl_files = list(args.task_dir.glob("*.bddl"))
    if not bddl_files:
        raise RuntimeError(f"No BDDL file found in {args.task_dir}")
    
    print(f"🌍 Initializing Env with 640x480 to match Training Data...")
    
    # 2. 初始化环境 (强制 640x480，解决长宽比和视野范围问题)
    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_files[0]),
        camera_heights=480,   # 🔥 强制高度 480
        camera_widths=640,    # 🔥 强制宽度 640
        camera_depths=True,   
        ignore_done=True
    )

    succ_cnt = 0
    for ep in tqdm.tqdm(range(args.num_trials_per_task), desc="pi0_eval"):
        
        # 🔥 修改点：Seed 随 ep 递增，确保每次测试场景不同
        current_seed = args.seed + ep
        _seed_everywhere(current_seed)
        
        try:
            env.seed(current_seed)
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
        
        # 🔥 修改点：文件名包含 _ep{ep}，防止覆盖
        out_name = f"pi0_{args.task_dir.name}_seed{current_seed}_ep{ep}_{suffix}.mp4"
        imageio.mimwrite(
            pathlib.Path(args.video_out_path) / out_name,
            [np.asarray(x) for x in replay],
            fps=10,
        )
        
        if replay_wrist:
            out_name_wrist = f"pi0_{args.task_dir.name}_seed{current_seed}_ep{ep}_{suffix}_wrist.mp4"
            imageio.mimwrite(
                pathlib.Path(args.video_out_path) / out_name_wrist,
                [np.asarray(x) for x in replay_wrist],
                fps=10,
            )

        succ_cnt += int(success)
        print(f"Episode {ep} (Seed {current_seed}): {suffix}")

    logging.info(f"Final Success Rate: {succ_cnt}/{args.num_trials_per_task} ({succ_cnt/args.num_trials_per_task:.2%})")
    env.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_pi0)