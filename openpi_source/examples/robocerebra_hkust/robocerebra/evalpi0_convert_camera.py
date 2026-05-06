"""
Custom Task Evaluation Script for OpenPI.
Combines Official Libero Logic + User's Custom Task/Prompt.
Modified: SEED FIXED TO 0 (Always same environment).
"""

import collections
import dataclasses
import logging
import math
import pathlib
import os
import glob
import imageio
import numpy as np
import tqdm
import tyro

# 引入 Libero 和 OpenPI 依赖
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import image_tools
from openpi_client import websocket_client_policy as _websocket_client_policy

# Libero 的空动作
LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]
LIBERO_ENV_RESOLUTION = 256

@dataclasses.dataclass
class Args:
    # --- 模型服务参数 ---
    host: str = "0.0.0.0"
    port: int = 8000
    
    # --- 🔥 你的自定义任务参数 🔥 ---
    # 你的任务文件夹路径
    task_dir: str = "/data/user/hlei573/RoboCerebra/RoboCerebra_Bench/Ideal/case10"
    # 你的自定义指令
    prompt: str = "pick  tomato  basket"
    # prompt: str = "move bbq sauce to wooden tray"
    # --- 评测参数 ---
    resize_size: int = 224
    replan_steps: int = 5    
    num_steps_wait: int = 10 
    num_trials_per_task: int = 5 # 测5次 (因为Seed固定，这5次是一模一样的)
    max_steps: int = 2000     

    # --- 输出 ---
    video_out_path: str = "/data/user/hlei573/eval_videos_output19" 
    
    # 🔥 Seed 固定为 0
    seed: int = 100

def _quat2axisangle(quat):
    """Copied from robosuite utils."""
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den

def get_custom_env(task_dir_path, resolution, seed):
    path_obj = pathlib.Path(task_dir_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"找不到任务目录: {task_dir_path}")

    bddl_files = list(path_obj.glob("*.bddl"))
    if not bddl_files:
        raise FileNotFoundError(f"在 {task_dir_path} 下没找到 .bddl 文件！")
    
    bddl_file = bddl_files[0]
    print(f"📄 加载 BDDL 文件: {bddl_file}")

    env_args = {
        "bddl_file_name": str(bddl_file),
        "camera_heights": resolution,
        "camera_widths": resolution
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    return env

def eval_custom(args: Args) -> None:
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    print(f"🔌 连接模型服务: {args.host}:{args.port}...")
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    print(f"🛠️  初始化自定义环境: {args.task_dir}")
    print(f"🗣️  使用 Prompt: {args.prompt}")
    print(f"🔒  Seed 模式: 固定为 {args.seed}")

    # 初始化环境
    env = get_custom_env(args.task_dir, LIBERO_ENV_RESOLUTION, args.seed)

    success_count = 0
    
    for ep in tqdm.tqdm(range(args.num_trials_per_task), desc="Evaluating"):
        
        # 🔥🔥🔥 强制固定 Seed 🔥🔥🔥
        # 每次循环都重置为 args.seed (即 0)
        current_seed = args.seed 
        np.random.seed(current_seed)
        try:
            env.seed(current_seed)
        except AttributeError:
            pass
        
        # 重置环境 (因为 Seed 没变，每次重置后的场景应该是一样的)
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
        action_plan = collections.deque()
        
        replay_images = []
        done = False
        t = 0

        while t < args.max_steps + args.num_steps_wait:
            try:
                if t < args.num_steps_wait:
                    obs, reward, done, info = env.step(LIBERO_DUMMY_ACTION)
                    t += 1
                    continue

                # 🔥🔥🔥 核心：图像旋转 180 度 🔥🔥🔥
                # 找到这两行：
                # img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                # wrist_img = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
                

# 🔥🔥🔥 替换为下面这两行 🔥🔥🔥
                img = np.flipud(obs["agentview_image"])
                wrist_img = np.flipud(obs["robot0_eye_in_hand_image"])
                
                # Resize
                img = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(img, args.resize_size, args.resize_size)
                )
                wrist_img = image_tools.convert_to_uint8(
                    image_tools.resize_with_pad(wrist_img, args.resize_size, args.resize_size)
                )

                # 保存
                replay_images.append(img)

                if not action_plan:
                    element = {
                        "observation/image": img,
                        "observation/wrist_image": wrist_img,
                        "observation/state": np.concatenate(
                            (
                                obs["robot0_eef_pos"],
                                _quat2axisangle(obs["robot0_eef_quat"]),
                                obs["robot0_gripper_qpos"],
                            )
                        ),
                        "prompt": args.prompt, 
                    }

                    action_chunk = client.infer(element)["actions"]
                    action_plan.extend(action_chunk[: args.replan_steps])

                action = action_plan.popleft()

                obs, reward, done, info = env.step(action.tolist())
                if done:
                    success_count += 1
                    done = True
                    break
                t += 1

            except Exception as e:
                logging.error(f"Error during episode: {e}")
                break

        status = "✅ Success" if done else "❌ Fail"
        print(f"  Ep {ep} (Seed {current_seed}): {status}")

        if len(replay_images) > 0:
            task_name = pathlib.Path(args.task_dir).name
            suffix = "success" if done else "failure"
            # 文件名加了 ep 编号，防止同名覆盖
            video_name = f"{task_name}_seed{current_seed}_run{ep}_{suffix}.mp4"
            out_path = os.path.join(args.video_out_path, video_name)
            imageio.mimwrite(out_path, [np.asarray(x) for x in replay_images], fps=20)
    
    print("="*30)
    print(f"📊 最终结果: {success_count}/{args.num_trials_per_task}")
    env.close()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_custom)