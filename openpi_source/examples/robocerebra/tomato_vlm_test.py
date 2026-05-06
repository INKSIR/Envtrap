"""
Tomato/BBQ Task Evaluation with Local VLM + Pi0.5

Features:
1. Uses trained local VLM (Qwen2.5-VL LoRA) for high-level planning
2. Uses trained Pi0.5 VLA for low-level action execution
3. Selective keyframe marking (kinematic-important frames)
4. High-frequency HL updates with buffer logic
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
from typing import Optional
import json

import imageio
import numpy as np
import tqdm
import tyro

# Add high_qwen to path
THIS_DIR = os.path.dirname(__file__)
HIGH_QWEN_DIR = os.path.join(THIS_DIR, "high_qwen")
if HIGH_QWEN_DIR not in sys.path:
    sys.path.insert(0, HIGH_QWEN_DIR)

# ---- Libero Imports ----
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import websocket_client_policy as _websocket_client_policy
from robocerebra_adapter import obs_to_pi_element

# ---- High-level planner (Tomato VLM version with LoRA) ----
from high_qwen.tomato_planner import MemPlanner

# LIBERO dummy action
LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]

@dataclasses.dataclass
class Args:
    # Model server (VLA)
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 8
    
    # Evaluation
    num_steps_wait: int = 8
    num_trials_per_task: int = 5
    max_steps: int = 2000
    
    # --- high-level (Local VLM) params ---
    vlm_base_model: str = "/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen2.5-VL-7B-Instruct"
    vlm_lora_path: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/output/memer_qwen2.5_vl_lora/v6-20260115-032009/checkpoint-360"
    vlm_device: str = "cuda:1"    # Use different GPU from VLA
    hl_interval: int = 4          # high-level update period (fast updates)
    n_recent: int = 8             # window size for recent frames
    k_max: int = 8                # max memory keyframes (selective)
    
    # Task configuration - Tomato/BBQ Task
    video_out_path: str = "data/tomato_task/videos/eval_vlm_vla"
    seed: int = 100
    task_dir: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/RoboCerebra_Bench/Ideal/case10"
    prompt: str = "Pick up the tomato sauce, pour it twice and put it into the basket, then pick up the BBQ sauce, pour it twice and put it into the same container."
    
    # HDF5 验证文件路径 (Seed 0) - 已禁用验证
    sanity_check_hdf5: str = ""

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

def perform_sanity_check(env, hdf5_path):
    """
    🔥 启动前的全面健康检查：对比 Env Seed 0 和 HDF5 Seed 0
    涵盖：主相机、手腕相机、分辨率
    """
    print(f"\n🔍 [Sanity Check] 跳过 HDF5 验证检查。")
    return

def run_episode(
    env,
    client: _websocket_client_policy.WebsocketClientPolicy,
    prompt: str,
    resize_size: int,
    replan_steps: int,
    num_steps_wait: int,
    max_steps: int,
    hl_interval: int,  # Not used anymore, kept for compatibility
    planner,
    logger: Optional[logging.Logger] = None,
) -> tuple[bool, list[np.ndarray], list[np.ndarray]]:
    """
    Single closed-loop rollout with Qwen high-level planning and Pi0.5 low-level control.
    Qwen runs asynchronously in background thread, updating a single-task buffer.
    Returns (success, replay_main, replay_wrist).
    """
    import threading
    import queue
    
    obs = env.reset()
    
    # 🔧 For drawer task, we don't need to remove objects
    # (Comment out or modify based on your specific environment)
    # distractors_to_remove = []
    # remove_objects(env, distractors_to_remove)

    # Single-task buffer: only stores the latest subtask
    subtask_buffer = {"task": None, "lock": threading.Lock(), "first_ready": threading.Event()}
    
    # Queue for sending RGB frames to GPT thread
    frame_queue = queue.Queue(maxsize=10)  # Limit queue size to avoid memory issues
    
    # Flag to stop GPT thread
    stop_gpt = threading.Event()
    
    def gpt_inference_thread():
        """Background thread that continuously runs GPT inference."""
        while not stop_gpt.is_set():
            try:
                # Get frame from queue (with timeout to check stop flag)
                try:
                    frame_data = frame_queue.get(timeout=0.5)
                except queue.Empty:
                    continue
                
                rgb_main, rgb_wrist, step_num = frame_data
                
                # Push frames to planner
                planner.push_rgb(rgb_main, rgb_wrist)
                
                # Run inference
                new_prompt = planner.infer()
                
                # Update buffer (thread-safe)
                if new_prompt:
                    with subtask_buffer["lock"]:
                        old_task = subtask_buffer["task"]
                        if new_prompt != old_task:
                            subtask_buffer["task"] = new_prompt
                            # Signal that first inference is done
                            if not subtask_buffer["first_ready"].is_set():
                                subtask_buffer["first_ready"].set()
                            if logger:
                                logger.info(f"[t={step_num}] GPT updated task: {old_task} -> {new_prompt}")
                
            except Exception as e:
                if logger:
                    logger.error(f"GPT thread error: {e}")
                logging.exception(f"GPT inference thread error: {e}")
    
    # Start GPT background thread
    gpt_thread = threading.Thread(target=gpt_inference_thread, daemon=True)
    gpt_thread.start()
    
    replay_main: list[np.ndarray] = []
    replay_wrist: list[np.ndarray] = []
    action_plan: deque[np.ndarray] = deque()
    
    t = 0
    first_subtask_sent = False
    
    try:
        while t < max_steps + num_steps_wait:
            # Initial waiting period: do nothing to let objects settle
            if t < num_steps_wait:
                obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue

            # Get high-res raw images for GPT
            rgb_main_raw = obs.get("agentview_image", None)
            if rgb_main_raw is None:
                rgb_main_raw = obs.get("agentview_rgb", None)
            rgb_main_raw = np.flipud(rgb_main_raw) # Correct robosuite orientation
            
            rgb_wrist_raw = obs.get("robot0_eye_in_hand_image", None)
            if rgb_wrist_raw is None:
                rgb_wrist_raw = obs.get("wrist_image", None)
            rgb_wrist_raw = np.flipud(rgb_wrist_raw)

            # Save images for replay (using raw for better quality in video)
            replay_main.append(rgb_main_raw)
            if rgb_wrist_raw is not None:
                replay_wrist.append(rgb_wrist_raw)

            # Send raw high-res frames to GPT thread
            try:
                frame_queue.put_nowait((rgb_main_raw, rgb_wrist_raw, t))
            except queue.Full:
                pass

            # 🔥 Wait for first GPT inference to complete before robot starts acting
            if not first_subtask_sent:
                if logger:
                    logger.info(f"[t={t}] Waiting for GPT first inference...")
                # Wait up to 30 seconds for first GPT response
                if subtask_buffer["first_ready"].wait(timeout=30.0):
                    first_subtask_sent = True
                    if logger:
                        logger.info(f"[t={t}] GPT ready! First subtask received.")
                else:
                    # Timeout, use dummy action
                    obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                    t += 1
                    continue

            # Read current subtask from buffer (thread-safe)
            with subtask_buffer["lock"]:
                current_subtask = subtask_buffer["task"]
            
            if current_subtask is None:
                # Still waiting for GPT
                obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue
            
            # Prepare element with the actual subtask for Pi0.5
            element = obs_to_pi_element(obs, resize_size=resize_size, prompt=current_subtask)

            # Step 5: Replan a new chunk using Pi0.5 if needed
            if not action_plan:
                out = client.infer(element)
                actions = out["actions"]
                assert len(actions) >= replan_steps, (
                    f"Policy returned {len(actions)} actions but replan_steps={replan_steps}"
                )
                action_plan.extend(actions[:replan_steps])

            action = action_plan.popleft()
            obs, _, done, info = env.step(action.tolist())
            
            if done:
                if logger:
                    logger.info(f"[DONE] t={t}")
                stop_gpt.set()
                gpt_thread.join(timeout=2.0)
                return True, replay_main, replay_wrist

            t += 1

    except KeyError as e:
        logging.error(f"KeyError during episode: {e}")
        stop_gpt.set()
        gpt_thread.join(timeout=2.0)
        return False, replay_main, replay_wrist
    except Exception as e:
        logging.exception(f"Episode failed: {e}")
        stop_gpt.set()
        gpt_thread.join(timeout=2.0)
        return False, replay_main, replay_wrist

    # timeout
    stop_gpt.set()
    gpt_thread.join(timeout=2.0)
    return False, replay_main, replay_wrist


def make_episode_logger(run_dir: pathlib.Path, name: str = "qwen_memer") -> logging.Logger:
    """Create a logger that writes to a file in run_dir."""
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"{name}-{run_dir.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(run_dir / f"{name}.log", mode='w')  # Overwrite mode
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)
    logger.propagate = False    # do not print to console
    return logger


def eval_vlm_pi05(args: Args) -> None:
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)
    
    logging.basicConfig(level=logging.INFO)
    _seed_everywhere(args.seed)
    
    # Connect to Pi0.5 server
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    
    args.task_dir = Path(args.task_dir)
    bddl_files = list(args.task_dir.glob("*.bddl"))
    if not bddl_files:
        raise RuntimeError(f"No BDDL file found in {args.task_dir}")

    print(f"🌍 Using Libero from: {libero_path}")
    print(f"🌍 Initializing Env: 640x480, Default Camera, Removing Pot...")

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_files[0]),
        camera_heights=480,
        camera_widths=640,
        camera_depths=True,
        ignore_done=True
    )

    # 🔥 执行全方位 Sanity Check (已禁用)
    perform_sanity_check(env, args.sanity_check_hdf5)

    # Initialize high-level planner with LoRA
    planner = MemPlanner(
        model_dir=args.vlm_base_model,
        instruction=args.prompt,
        lora_path=args.vlm_lora_path,
        n_recent=args.n_recent,
        k_max=args.k_max,
        device_map=args.vlm_device,
    )

    succ_cnt = 0
    for ep in tqdm.tqdm(range(args.num_trials_per_task), desc=f"vlm_pi05_eval"):
        current_seed = args.seed + ep
        _seed_everywhere(current_seed)
        try:
            env.seed(current_seed)
        except AttributeError:
            pass

        # Create episode logger
        run_dir = pathlib.Path(args.video_out_path).parent / "logs" / f"{args.task_dir.name}_ep{ep}"
        episode_logger = make_episode_logger(run_dir, name="gpt_planner")

        # Reset planner for new episode
        planner.reset_episode(instruction=args.prompt, run_dir=run_dir, logger=episode_logger)

        try:
            success, replay_main, replay_wrist = run_episode(
                env, client, args.prompt, args.resize_size,
                args.replan_steps, args.num_steps_wait, args.max_steps,
                args.hl_interval, planner, episode_logger
            )
        except Exception as e:
            logging.exception(f"Episode crashed: {e}")
            success, replay_main, replay_wrist = False, [], []

        suffix = "success" if success else "failure"
        
        # 1. 保存主视角
        out_name = f"vlm_pi05_{args.task_dir.name}_seed{current_seed}_ep{ep}_{suffix}.mp4"
        imageio.mimwrite(pathlib.Path(args.video_out_path) / out_name, replay_main, fps=10)

        # 2. 保存腕部视角
        if replay_wrist:
            out_name_wrist = f"vlm_pi05_{args.task_dir.name}_seed{current_seed}_ep{ep}_{suffix}_wrist.mp4"
            imageio.mimwrite(pathlib.Path(args.video_out_path) / out_name_wrist, replay_wrist, fps=10)

        succ_cnt += int(success)
        print(f"Episode {ep} (Seed {current_seed}): {suffix}")

    logging.info(f"Final Success Rate: {succ_cnt}/{args.num_trials_per_task} ({succ_cnt/args.num_trials_per_task:.2%})")
    env.close()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_vlm_pi05)
