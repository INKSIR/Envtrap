"""
Tomato/BBQ Task Evaluation with Local VLM + Pi0.5 VLA

Key features:
1. Uses trained local VLM (Qwen2.5-VL LoRA) for high-level planning
2. Uses trained Pi0.5 VLA for low-level action execution
3. Selective keyframe marking (kinematic-important frames)
4. High-frequency HL updates with buffer logic
"""
import sys
import os
import logging

# =========================================================
# 🚑 LIBERO Path Fix (Must be at the very beginning)
# =========================================================
TARGET_LIBERO_PATH = "/data/LFT-W01_data/lhs_data/MEM/openpi/RoboCerebra/LIBERO"

if sys.path[0] != TARGET_LIBERO_PATH:
    sys.path.insert(0, TARGET_LIBERO_PATH)

# Clean old modules
modules_to_kill = [m for m in list(sys.modules.keys()) if m.startswith("libero")]
for m in modules_to_kill:
    del sys.modules[m]

# OpenGL/MuJoCo EGL setup
os.environ["PYOPENGL_PLATFORM"] = "egl"
os.environ["MUJOCO_GL"] = "egl"

# Suppress Robosuite warnings
logging.getLogger("robosuite").setLevel(logging.ERROR)

# =========================================================
# Path Verification
# =========================================================
try:
    import libero
    libero_path = libero.__file__ if libero.__file__ else str(libero.__path__[0]) if hasattr(libero, '__path__') else "Unknown"
    print(f"\n{'='*60}")
    print(f"🚀 Using Libero from: {libero_path}")
    print(f"{'='*60}\n")
    
    if "/RoboCerebra/" not in libero_path:
        raise RuntimeError(f"❌ Wrong Libero loaded!\nActual: {libero_path}")
        
except ImportError:
    print("⚠️ Libero import failed, trying alternative path...")
    sys.path.pop(0)
    ALT_PATH = "/data/LFT-W01_data/lhs_data/MEM/openpi/RoboCerebra/LIBERO"
    sys.path.insert(0, ALT_PATH)
    import libero

# =========================================================
# Normal Imports
# =========================================================
import dataclasses
from collections import deque
import pathlib
from pathlib import Path
from typing import Optional
import threading
import queue

import imageio
import numpy as np
import tqdm
import tyro

# Libero Imports
from libero.libero.envs import OffScreenRenderEnv
from openpi_client import websocket_client_policy as _websocket_client_policy
from robocerebra_adapter import obs_to_pi_element

# Add high_qwen to path
THIS_DIR = os.path.dirname(__file__)
HIGH_QWEN_DIR = os.path.join(THIS_DIR, "high_qwen")
if HIGH_QWEN_DIR not in sys.path:
    sys.path.insert(0, HIGH_QWEN_DIR)

# Local VLM Planner
from high_qwen.local_vlm_planner import LocalVLMPlanner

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
    
    # High-level VLM params
    vlm_base_model: str = "/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen2.5-VL-7B-Instruct"
    vlm_lora_path: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/output/memer_qwen2.5_vl_lora/v6-20260115-032009"
    vlm_device: str = "cuda:1"  # Use different GPU from VLA
    hl_interval: int = 4        # High-level update period (fast updates)
    n_recent: int = 8           # Window size for recent frames
    k_max: int = 8              # Max memory keyframes (selective)
    
    # Task configuration
    video_out_path: str = "data/tomato_task/videos/eval_vlm_vla"
    seed: int = 100
    task_dir: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/RoboCerebra_Bench/Ideal/case10"
    prompt: str = "Pick up the tomato sauce, pour it twice and put it into the basket, then pick up the BBQ sauce, pour it twice and put it into the same container."


def _seed_everywhere(seed: int) -> None:
    np.random.seed(seed)


def remove_objects(env, object_names):
    """Move distractor objects out of view."""
    for name in object_names:
        try:
            bid = env.sim.model.body_name2id(name)
            jnt_adr = env.sim.model.jnt_qposadr[env.sim.model.body_jntadr[bid]]
            if jnt_adr != -1:
                env.sim.data.qpos[jnt_adr:jnt_adr+3] = [10.0, 10.0, -5.0]
        except Exception:
            pass
    env.sim.forward()


class AsyncVLMInference:
    """
    Async VLM inference with buffer logic.
    One thread stores frames, another fetches results.
    """
    def __init__(self, planner: LocalVLMPlanner):
        self.planner = planner
        self.result_queue = queue.Queue(maxsize=1)
        self.frame_queue = queue.Queue(maxsize=2)
        self.running = False
        self.thread = None
        self.current_subtask = ""
        
    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._worker_loop, daemon=True)
        self.thread.start()
        
    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2.0)
            
    def _worker_loop(self):
        """Background worker that processes frames and runs VLM inference."""
        while self.running:
            try:
                # Get frame from queue (with timeout to allow checking running flag)
                main_rgb, wrist_rgb = self.frame_queue.get(timeout=0.5)
                
                # Push to planner
                self.planner.push_rgb(main_rgb, wrist_rgb)
                
                # Run inference
                subtask = self.planner.infer()
                
                # Store result (non-blocking)
                try:
                    self.result_queue.put_nowait(subtask)
                except queue.Full:
                    # Discard old result, put new one
                    try:
                        self.result_queue.get_nowait()
                    except queue.Empty:
                        pass
                    self.result_queue.put_nowait(subtask)
                    
            except queue.Empty:
                continue
            except Exception as e:
                logging.warning(f"VLM worker error: {e}")
                
    def push_frame(self, main_rgb: np.ndarray, wrist_rgb: np.ndarray = None) -> bool:
        """Push a frame for async processing. Returns True if frame was accepted."""
        try:
            self.frame_queue.put_nowait((main_rgb, wrist_rgb))
            return True
        except queue.Full:
            return False
            
    def get_subtask(self) -> str:
        """Get the latest subtask (non-blocking). Returns cached value if no new result."""
        try:
            self.current_subtask = self.result_queue.get_nowait()
        except queue.Empty:
            pass
        return self.current_subtask


def run_episode(
    env,
    client: _websocket_client_policy.WebsocketClientPolicy,
    vlm_async: AsyncVLMInference,
    initial_prompt: str,
    resize_size: int,
    replan_steps: int,
    num_steps_wait: int,
    max_steps: int,
    hl_interval: int,
    logger: logging.Logger,
) -> tuple[bool, list[np.ndarray], list[np.ndarray]]:

    obs = env.reset()

    replay: list[np.ndarray] = []
    replay_wrist: list[np.ndarray] = []
    action_plan: deque[np.ndarray] = deque()
    
    current_prompt = initial_prompt
    vlm_async.current_subtask = initial_prompt
    
    t = 0
    try:
        while t < max_steps + num_steps_wait:
            if t < num_steps_wait:
                obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue

            element = obs_to_pi_element(obs, resize_size=resize_size, prompt=current_prompt)
            rgb = element["observation/image"]
            replay.append(rgb)
            
            wrist_rgb = element.get("observation/wrist_image")
            if wrist_rgb is not None:
                replay_wrist.append(wrist_rgb)

            # High-level update at specified interval
            if t % hl_interval == 0:
                # Push frame for async VLM processing
                vlm_async.push_frame(rgb, wrist_rgb)
                
            # Always try to get latest subtask (non-blocking)
            new_subtask = vlm_async.get_subtask()
            if new_subtask and new_subtask != current_prompt:
                logger.info(f"[t={t}] Subtask changed: '{current_prompt}' -> '{new_subtask}'")
                current_prompt = new_subtask
                # Update element with new prompt
                element = obs_to_pi_element(obs, resize_size=resize_size, prompt=current_prompt)

            # Get actions from VLA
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


def eval_tomato(args: Args) -> None:
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    logger = logging.getLogger("tomato_eval")
    
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)
    
    # Initialize VLA client
    logger.info(f"Connecting to VLA server at {args.host}:{args.port}")
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    
    # Initialize VLM planner
    logger.info(f"Loading VLM (base: {args.vlm_base_model})")
    logger.info(f"Loading LoRA from: {args.vlm_lora_path}")
    
    vlm_planner = LocalVLMPlanner(
        instruction=args.prompt,
        base_model_path=args.vlm_base_model,
        lora_path=args.vlm_lora_path,
        n_recent=args.n_recent,
        k_max=args.k_max,
        device=args.vlm_device,
        logger=logger,
    )
    
    # Create async VLM wrapper
    vlm_async = AsyncVLMInference(vlm_planner)
    vlm_async.start()
    
    args.task_dir = Path(args.task_dir)

    bddl_files = list(args.task_dir.glob("*.bddl"))
    if not bddl_files:
        raise RuntimeError(f"No BDDL file found in {args.task_dir}")

    logger.info(f"🌍 Initializing Env with BDDL: {bddl_files[0]}")

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_files[0]),
        camera_heights=480,
        camera_widths=640,
        camera_depths=True,
        ignore_done=True
    )

    succ_cnt = 0
    for ep in tqdm.tqdm(range(args.num_trials_per_task), desc="tomato_eval"):
        current_seed = args.seed + ep
        _seed_everywhere(current_seed)
        try:
            env.seed(current_seed)
        except AttributeError:
            pass

        # Reset VLM planner for new episode
        run_dir = Path(args.video_out_path) / f"ep{ep}_seed{current_seed}"
        vlm_planner.reset_episode(
            instruction=args.prompt,
            run_dir=run_dir,
            logger=logger,
        )

        success, replay, replay_wrist = run_episode(
            env, client, vlm_async, args.prompt, args.resize_size, 
            args.replan_steps, args.num_steps_wait, args.max_steps,
            args.hl_interval, logger
        )

        suffix = "success" if success else "failure"
        
        # Save main view video
        out_name = f"tomato_{args.task_dir.name}_seed{current_seed}_ep{ep}_{suffix}.mp4"
        imageio.mimwrite(pathlib.Path(args.video_out_path) / out_name, replay, fps=10)

        # Save wrist view video
        if replay_wrist:
            out_name_wrist = f"tomato_{args.task_dir.name}_seed{current_seed}_ep{ep}_{suffix}_wrist.mp4"
            imageio.mimwrite(pathlib.Path(args.video_out_path) / out_name_wrist, replay_wrist, fps=10)

        succ_cnt += int(success)
        logger.info(f"Episode {ep} (Seed {current_seed}): {suffix}")

    vlm_async.stop()
    logger.info(f"Final Success Rate: {succ_cnt}/{args.num_trials_per_task} ({succ_cnt/args.num_trials_per_task:.2%})")
    env.close()


if __name__ == "__main__":
    tyro.cli(eval_tomato)
