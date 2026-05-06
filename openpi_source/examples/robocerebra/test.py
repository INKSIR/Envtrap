"""
Final Integrated Evaluation Version:
1. Sys path inserted to use specific LIBERO version.
2. Fixes NameError (pathlib).
3. Fixes Directory Structure logic.
4. Saves BOTH Main and Wrist camera videos.
5. 🔥 FULL Sanity Check (Main + Wrist, Resolution Verified).
"""
import sys
import os
import logging

# =========================================================
# 🚑 核弹级修复区 (必须在文件最最最开头)
# =========================================================

# 🔥 修正 1：指定正确的 Libero 路径
TARGET_LIBERO_PATH = "/data/LFT-W01_data/lhs_data/MEM/openpi/RoboCerebra/LIBERO"

if sys.path[0] != TARGET_LIBERO_PATH:
    sys.path.insert(0, TARGET_LIBERO_PATH)

# 暴力清洗旧包
modules_to_kill = [m for m in list(sys.modules.keys()) if m.startswith("libero")]
for m in modules_to_kill:
    del sys.modules[m]

# 解决 OpenGL 报错
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["MUJOCO_GL"] = "egl"

# 屏蔽 Robosuite 警告
logging.getLogger("robosuite").setLevel(logging.ERROR)

# =========================================================
# ✅ 路径验证区
# =========================================================
try:
    import libero
    libero_path = libero.__file__ if libero.__file__ else str(libero.__path__[0]) if hasattr(libero, '__path__') else "Unknown"
    print(f"\n{'='*60}")
    print(f"🚀 正在使用的 Libero: {libero_path}")
    print(f"{'='*60}\n")
    
    if "/RoboCerebra/" not in libero_path:
        raise RuntimeError(f"❌ 失败！Python 依然加载了 .venv 里的包！\n实际: {libero_path}")
        
except ImportError:
    print("⚠️ 第一层路径未找到，尝试退回上一层目录...")
    sys.path.pop(0)
    ALT_PATH = "/data/LFT-W01_data/lhs_data/MEM/openpi/RoboCerebra/LIBERO"
    sys.path.insert(0, ALT_PATH)
    import libero
    libero_path = libero.__file__ if libero.__file__ else str(libero.__path__[0]) if hasattr(libero, '__path__') else "Unknown"
    print(f"🚀 (重试) 正在使用的 Libero: {libero_path}")

# =========================================================
# 📦 正常的 Imports
# =========================================================
import dataclasses
from collections import deque
import pathlib
from pathlib import Path
import h5py          
import cv2           
import matplotlib.pyplot as plt 

import imageio
import numpy as np
import tqdm
import tyro

# ---- Libero Imports ----
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import websocket_client_policy as _websocket_client_policy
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
    max_steps: int = 1000
    video_out_path: str = "data/pi0/videos/eval_final_check_full13"
    seed: int = 100
    task_dir: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/RoboCerebra_Bench/Ideal/case10"
    prompt: str = "pick up the tomato sauce bottle from the basket"
    # 🔥 HDF5 验证文件路径 (Seed 0)
    sanity_check_hdf5: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/data/collected_data_tomato_bbq_memer_v2/subtask_data/pick_up_the_tomato_sauce_bottle_from_the_basket_seed0.hdf5"

def _seed_everywhere(seed: int) -> None:
    np.random.seed(seed)

def remove_objects(env, object_names):
    """
    将干扰物体移出视野。
    """
    for name in object_names:
        try:
            bid = env.sim.model.body_name2id(name)
            jnt_adr = env.sim.model.jnt_qposadr[env.sim.model.body_jntadr[bid]]
            if jnt_adr != -1:
                env.sim.data.qpos[jnt_adr:jnt_adr+3] = [10.0, 10.0, -5.0]
        except Exception:
            pass
    env.sim.forward()

def process_env_image_for_check(img):
    """
    仅用于 Sanity Check 的图像处理
    训练数据使用 [::-1, ::-1] 即上下翻转 + 左右翻转 (等价于 180度旋转)
    """
    img = img[::-1, ::-1]  # 双翻转，与训练数据一致
    # 强制检查分辨率是否为 256
    if img.shape[0] != 256 or img.shape[1] != 256:
        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    return img

def perform_sanity_check(env, hdf5_path):
    """
    对比 Env 图像 和 HDF5 Ground Truth 图像
    使用 adapter 的处理函数，确保与推理时一致
    """
    from robocerebra_adapter import _process_image_match_training
    
    if not hdf5_path or not os.path.exists(hdf5_path):
        print(f"\n🔍 [Sanity Check] 跳过 - HDF5 路径无效: {hdf5_path}")
        return

    print(f"\n🔍 [Sanity Check] 开始对比训练数据与推理环境...")
    print(f"   HDF5 路径: {hdf5_path}")
    
    # 1. 读取 HDF5 中的 Ground Truth 图像
    with h5py.File(hdf5_path, 'r') as f:
        obs_grp = f["data/demo_0/obs"]
        
        # 主相机
        if "agentview_rgb" in obs_grp:
            gt_main = obs_grp["agentview_rgb"][0]
        elif "agentview_image" in obs_grp:
            gt_main = obs_grp["agentview_image"][0]
        else:
            print("   ❌ HDF5 中找不到主相机图像!")
            return
        
        # 手腕相机
        if "eye_in_hand_rgb" in obs_grp:
            gt_wrist = obs_grp["eye_in_hand_rgb"][0]
        elif "robot0_eye_in_hand_image" in obs_grp:
            gt_wrist = obs_grp["robot0_eye_in_hand_image"][0]
        else:
            gt_wrist = None
    
    print(f"   训练数据 Main: {gt_main.shape}, Wrist: {gt_wrist.shape if gt_wrist is not None else 'N/A'}")

    # 2. 从环境获取当前图像，使用 adapter 的处理函数（与推理时一致）
    obs, _, _, _ = env.step([0.] * 7)
    
    # 使用 adapter 的 _process_image_match_training，与送入 VLA 的处理一致
    # 使用 256 作为 size，因为训练数据是 256x256
    env_main = _process_image_match_training(np.asarray(obs["agentview_image"]), 256)
    env_wrist = _process_image_match_training(np.asarray(obs["robot0_eye_in_hand_image"]), 256)
    
    print(f"   推理环境 Main: {env_main.shape}, Wrist: {env_wrist.shape}")

    # 3. 计算像素差异
    diff_main = cv2.absdiff(gt_main, env_main)
    score_main = np.mean(diff_main)
    
    if gt_wrist is not None:
        diff_wrist = cv2.absdiff(gt_wrist, env_wrist)
        score_wrist = np.mean(diff_wrist)
    else:
        diff_wrist = None
        score_wrist = 0.0
    
    print(f"   📊 Main 差异: {score_main:.2f}, Wrist 差异: {score_wrist:.2f}")

    # 4. 保存对比图（如果差异过大则警告）
    if score_main >= 2.0 or score_wrist >= 2.0:
        print("   ⚠️ 差异超过阈值 2.0，保存对比图...")
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        # 主相机对比
        axes[0, 0].imshow(gt_main)
        axes[0, 0].set_title("HDF5 Main")
        axes[0, 1].imshow(env_main)
        axes[0, 1].set_title("Env Main")
        axes[0, 2].imshow(diff_main)
        axes[0, 2].set_title(f"Diff: {score_main:.2f}")
        
        # 手腕相机对比
        if gt_wrist is not None:
            axes[1, 0].imshow(gt_wrist)
            axes[1, 0].set_title("HDF5 Wrist")
            axes[1, 1].imshow(env_wrist)
            axes[1, 1].set_title("Env Wrist")
            axes[1, 2].imshow(diff_wrist)
            axes[1, 2].set_title(f"Diff: {score_wrist:.2f}")
        
        for ax in axes.flatten():
            ax.axis('off')
        
        plt.tight_layout()
        plt.savefig("sanity_check_fail_full.png")
        plt.close()
        
        print("   ✅ 对比图已保存: sanity_check_fail_full.png")
    else:
        print("   ✅ 图像相似度良好，差异在阈值内")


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

    # 🔧 环境一致性：移除干扰物 (包含锅!)
    distractors_to_remove = [
        "wooden_tray_1_main",       # 移除
        "white_yellow_mug_1_main",  # 移除
        "wine_bottle_1_main",       # 移除
        "bbq_sauce_1_main",         # 移除
        "frying_pan_1_main"         # 【移除】(Sanity Check 证明必须移除)
    ]
    remove_objects(env, distractors_to_remove)

    replay: list[np.ndarray] = []
    replay_wrist: list[np.ndarray] = []
    action_plan: deque[np.ndarray] = deque()
    
    t = 0
    try:
        while t < max_steps + num_steps_wait:
            if t < num_steps_wait:
                obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue

            element = obs_to_pi_element(obs, resize_size=resize_size, prompt=prompt)
            rgb = element["observation/image"]
            replay.append(rgb)
            if "observation/wrist_image" in element:
                replay_wrist.append(element["observation/wrist_image"])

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

    bddl_files = list(args.task_dir.glob("*.bddl"))
    if not bddl_files:
        raise RuntimeError(f"No BDDL file found in {args.task_dir}")

    import libero
    print(f"🌍 Using Libero from: {libero.__file__}")
    print(f"🌍 Initializing Env: 640x480, Default Camera, Removing Pot...")

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_files[0]),
        camera_heights=480,
        camera_widths=640,
        camera_depths=True,
        ignore_done=True
    )

    # 🔥 执行全方位 Sanity Check
    perform_sanity_check(env, args.sanity_check_hdf5)

    succ_cnt = 0
    for ep in tqdm.tqdm(range(args.num_trials_per_task), desc="pi0_eval"):
        current_seed = args.seed + ep
        _seed_everywhere(current_seed)
        try:
            env.seed(current_seed)
        except AttributeError:
            pass

        success, replay, replay_wrist = run_episode(
            env, client, args.prompt, args.resize_size, 
            args.replan_steps, args.num_steps_wait, args.max_steps
        )

        suffix = "success" if success else "failure"
        
        # 1. 保存主视角
        out_name = f"pi0_final_{args.task_dir.name}_seed{current_seed}_ep{ep}_{suffix}.mp4"
        imageio.mimwrite(pathlib.Path(args.video_out_path) / out_name, replay, fps=10)

        # 2. 保存腕部视角
        if replay_wrist:
            out_name_wrist = f"pi0_final_{args.task_dir.name}_seed{current_seed}_ep{ep}_{suffix}_wrist.mp4"
            imageio.mimwrite(pathlib.Path(args.video_out_path) / out_name_wrist, replay_wrist, fps=10)

        succ_cnt += int(success)
        print(f"Episode {ep} (Seed {current_seed}): {suffix}")

    logging.info(f"Final Success Rate: {succ_cnt}/{args.num_trials_per_task} ({succ_cnt/args.num_trials_per_task:.2%})")
    env.close()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_pi0)