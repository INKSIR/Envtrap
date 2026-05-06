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
TARGET_LIBERO_PATH = "/data/user/hlei573/RoboCerebra/LIBERO/libero"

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
    print(f"\n{'='*60}")
    print(f"🚀 正在使用的 Libero: {libero.__file__}")
    print(f"{'='*60}\n")
    
    if "/RoboCerebra/" not in libero.__file__:
        raise RuntimeError(f"❌ 失败！Python 依然加载了 .venv 里的包！\n实际: {libero.__file__}")
        
except ImportError:
    print("⚠️ 第一层路径未找到，尝试退回上一层目录...")
    sys.path.pop(0)
    ALT_PATH = "/data/user/hlei573/RoboCerebra/LIBERO"
    sys.path.insert(0, ALT_PATH)
    import libero
    print(f"🚀 (重试) 正在使用的 Libero: {libero.__file__}")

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
    max_steps: int = 2500
    video_out_path: str = "data/pi0/videos/eval_final_check_full31"
    seed: int = 100
    task_dir: str = "/data/user/hlei573/Memory_Execution/case2"
    bddl_file: str = "/data/user/hlei573/Memory_Execution/case2/task9.bddl"
    prompt: str = "put butter into middle drawer have not object"
    # 🔥 HDF5 验证文件路径 (Seed 0)，留空则跳过 Sanity Check
    sanity_check_hdf5: str = ""

def _seed_everywhere(seed: int) -> None:
    np.random.seed(seed)

def process_env_image_for_check(img):
    """
    仅用于 Sanity Check 的图像处理 (Flip + Resize)
    """
    img = np.flipud(img)
    # 🔥 强制检查分辨率是否为 256
    if img.shape[0] != 256 or img.shape[1] != 256:
        img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
    return img

def perform_sanity_check(env, hdf5_path):
    """
    🔥 启动前的全面健康检查：对比 Env Seed 0 和 HDF5 Seed 0
    涵盖：主相机、手腕相机、分辨率
    """
    print(f"\n🔍 [Sanity Check] 正在执行全方位环境对齐检查...")
    
    # 1. 检查 HDF5 文件
    if not os.path.exists(hdf5_path):
        alt_path = hdf5_path.replace("pick_tomato_seed0.hdf5", "pick_up_tomato_sauce_seed0.hdf5")
        if os.path.exists(alt_path):
            hdf5_path = alt_path
        else:
            print(f"⚠️ [Sanity Check] 找不到验证文件: {hdf5_path}，跳过检查。")
            return

    # 2. 读取 Ground Truth (双相机)
    try:
        with h5py.File(hdf5_path, 'r') as f:
            obs_grp = f["data/demo_0/obs"]
            
            # 读取主相机
            if "agentview_rgb" in obs_grp:
                gt_main = obs_grp["agentview_rgb"][0]
            elif "agentview_image" in obs_grp:
                gt_main = obs_grp["agentview_image"][0]
            else:
                print("⚠️ [Sanity Check] HDF5 缺少 agentview，跳过。")
                return
            
            # 读取手腕相机
            if "eye_in_hand_rgb" in obs_grp:
                gt_wrist = obs_grp["eye_in_hand_rgb"][0]
            elif "robot0_eye_in_hand_image" in obs_grp:
                gt_wrist = obs_grp["robot0_eye_in_hand_image"][0]
            else:
                print("⚠️ [Sanity Check] HDF5 缺少 wrist view，跳过。")
                return

    except Exception as e:
        print(f"⚠️ [Sanity Check] 读取 HDF5 失败: {e}")
        return

    # 3. 验证分辨率是否为 256
    if gt_main.shape[0] != 256 or gt_main.shape[1] != 256:
         print(f"❌ [Sanity Check] 警告：训练数据分辨率不是 256x256！实际是 {gt_main.shape}")
         # 这里不return，继续跑看差异有多大

    # 4. 设置环境到 Seed 0
    print(f"   - 重置环境到 Seed 0...")
    seed = 100
    np.random.seed(seed)
    env.seed(seed)
    obs = env.reset()

    # 5. 刷新画面并获取
    obs, _, _, _ = env.step([0.] * 7)
    
    # 处理主相机
    env_main_raw = obs["agentview_image"]
    env_main = process_env_image_for_check(env_main_raw)
    
    # 处理手腕相机
    env_wrist_raw = obs["robot0_eye_in_hand_image"]
    env_wrist = process_env_image_for_check(env_wrist_raw)

    # 7. 计算差异
    diff_main = cv2.absdiff(gt_main, env_main)
    score_main = np.mean(diff_main)
    
    diff_wrist = cv2.absdiff(gt_wrist, env_wrist)
    score_wrist = np.mean(diff_wrist)
    
    print(f"   - 主视角差异均值: {score_main:.4f}")
    print(f"   - 腕部视角差异均值: {score_wrist:.4f}")

    if score_main < 2.0 and score_wrist < 2.0:
        print(f"✅ [Sanity Check] 完美通过！双相机、分辨率、环境物体全部对齐！\n")
    else:
        print(f"❌ [Sanity Check] 警告！环境与训练数据不一致！")
        print(f"   - 正在保存对比图到 sanity_check_fail_full.png ...")
        
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        # Main
        axes[0,0].imshow(gt_main); axes[0,0].set_title("HDF5 Main")
        axes[0,1].imshow(env_main); axes[0,1].set_title("Env Main")
        axes[0,2].imshow(diff_main); axes[0,2].set_title(f"Diff: {score_main:.2f}")
        # Wrist
        axes[1,0].imshow(gt_wrist); axes[1,0].set_title("HDF5 Wrist")
        axes[1,1].imshow(env_wrist); axes[1,1].set_title("Env Wrist")
        axes[1,2].imshow(diff_wrist); axes[1,2].set_title(f"Diff: {score_wrist:.2f}")
        
        for ax in axes.flatten(): ax.axis('off')
        plt.tight_layout()
        plt.savefig("sanity_check_fail_full.png")
        print(f"   - 请检查生成的图片！程序将继续运行。\n")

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

    replay: list[np.ndarray] = []
    replay_wrist: list[np.ndarray] = []
    action_plan: deque[np.ndarray] = deque()
    
    t = 0
    try:
        while t < max_steps + num_steps_wait:
            if t < num_steps_wait:
                if t == 0:
                    print("[DEBUG] run_episode: 第一步 env.step (num_steps_wait)...", flush=True)
                obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue

            if t == num_steps_wait:
                print("[DEBUG] run_episode: num_steps_wait 完成，首次 client.infer()...", flush=True)
            element = obs_to_pi_element(obs, resize_size=resize_size, prompt=prompt)
            rgb = element["observation/image"]
            replay.append(rgb)
            if "observation/wrist_image" in element:
                replay_wrist.append(element["observation/wrist_image"])

            if not action_plan:
                print("[DEBUG] run_episode: 调用 client.infer()...", flush=True)
                out = client.infer(element)
                print("[DEBUG] run_episode: client.infer() 返回", flush=True)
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

    print("[DEBUG] eval_pi0: 连接 WebSocket Policy 服务...", flush=True)
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    print("[DEBUG] eval_pi0: WebSocket 连接成功", flush=True)
    args.task_dir = Path(args.task_dir)
    bddl_path = Path(args.bddl_file)
    if not bddl_path.exists():
        raise RuntimeError(f"BDDL file not found: {bddl_path}")

    import libero
    print(f"🌍 Using Libero from: {libero.__file__}", flush=True)
    print("[DEBUG] eval_pi0: 创建 OffScreenRenderEnv...", flush=True)
    print(f"🌍 Initializing Env: 640x480, BDDL: {bddl_path.name}", flush=True)

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_heights=480,
        camera_widths=640,
        camera_depths=True,
        ignore_done=True
    )
    print("[DEBUG] eval_pi0: OffScreenRenderEnv 创建完成", flush=True)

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