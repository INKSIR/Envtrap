"""
Evaluation script for drawer task using trained LoRA VLM.
"""
from __future__ import annotations
import dataclasses
import logging
import pathlib
from collections import deque
from typing import Optional

import imageio
import numpy as np
import tqdm
import tyro
import os
import sys
import time

THIS_DIR = os.path.dirname(__file__)
HIGH_QWEN_DIR = os.path.join(THIS_DIR, "high_qwen")
if HIGH_QWEN_DIR not in sys.path:
    sys.path.insert(0, HIGH_QWEN_DIR)
sys.path.append("../..")

from utils import get_task_directories
from task_runner import setup_task_environment, load_task_data, setup_task_descriptions
from high_qwen.lora_planner import MemPlannerLoRA

# OpenPI client
from openpi_client import websocket_client_policy as _websocket_client_policy
from robocerebra_adapter import obs_to_pi_element
from run_utils import make_run_root

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]


def remove_unwanted_objects(env, objects_to_remove=("red_coffee_mug_1",)):
    """Remove unwanted objects from the environment after reset."""
    try:
        sim = env.sim
        for obj_name in objects_to_remove:
            # Find the body id for this object
            body_id = sim.model.body_name2id(obj_name + "_main")
            # Move it far away (effectively removing it from view)
            sim.model.body_pos[body_id] = [10, 10, -10]
        sim.forward()
        print(f"Removed objects: {objects_to_remove}")
    except Exception as e:
        print(f"Warning: Could not remove objects: {e}")


@dataclasses.dataclass
class Args:
    # Model server
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 8

    # Evaluation
    num_steps_wait: int = 8
    num_trials_per_task: int = 5
    max_steps: int = 500
    step_delay: float = 0.5  # 每步延迟秒数，让 VLM 有时间推理

    # VLM LoRA model paths
    base_model_dir: str = "/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen2.5-VL-7B-Instruct"
    lora_path: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/output/drawer_butter_vlm_lora/v1-20260120-140315/checkpoint-3000"
    
    # High-level params
    hl_interval: int = 8
    n_recent: int = 8
    d_merge: int = 6
    k_max: int = 8
    vlm_device: str = "cuda:1"  # VLM on different GPU

    # Data roots
    robocerebra_root: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/RoboCerebra_Bench"
    task_types: tuple[str, ...] = ("Memory_Execution",)
    case_names: tuple[str, ...] = ("case2",)

    log_base: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/data/robocerebra/logs_lora_vlm"
    run_tag: str = ""
    video_out_path: str = ""

    seed: int = 42
    task_description_suffix: str = ""
    complete_description: bool = False
    resume: bool = True
    dynamic: bool = False
    use_init_files: bool = True
    initial_states_path: str = "DEFAULT"
    switch_steps: int = 150
    env_img_res: int = 256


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
    planner,
    step_delay: float = 0.0,
    logger: Optional[logging.Logger] = None,
) -> tuple[bool, list[np.ndarray]]:
    """Single closed-loop rollout with async VLM subtask updates."""
    obs = env.reset()
    
    # Remove unwanted objects after each reset
    remove_unwanted_objects(env, objects_to_remove=("red_coffee_mug_1",))
    
    current_subtask_prompt = ""
    replay = []
    
    try:
        t = 0
        action_plan: deque[np.ndarray] = deque()

        while t < max_steps + num_steps_wait:
            # Initial waiting period
            if t < num_steps_wait:
                obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue

            # Prepare element
            element = obs_to_pi_element(obs, resize_size=resize_size, prompt=current_subtask_prompt or prompt)
            rgb_main = element["observation/image"]
            rgb_wrist = element["observation/wrist_image"]

            # Save for replay
            replay.append(rgb_main)

            # Push to async VLM planner (non-blocking)
            planner.push_rgb(rgb_main, rgb_wrist)

            # Read latest subtask from buffer (non-blocking)
            new_prompt = planner.get_current_subtask()
            if new_prompt and (new_prompt != current_subtask_prompt):
                current_subtask_prompt = new_prompt
                action_plan.clear()  # Clear action plan on subtask change
                element = obs_to_pi_element(obs, resize_size=resize_size, prompt=current_subtask_prompt)
                if logger:
                    logger.info(f"[t={t}] Subtask changed to: {current_subtask_prompt}")

            # Replan if needed
            if not action_plan:
                out = client.infer(element)
                actions = out["actions"]
                assert len(actions) >= replan_steps
                action_plan.extend(actions[:replan_steps])

            action = action_plan.popleft()
            obs, _, done, info = env.step(action.tolist())
            
            # Slow down to let VLM keep up
            if step_delay > 0:
                time.sleep(step_delay)
            
            if done:
                if logger:
                    logger.info(f"[DONE] t={t}")
                return True, replay

            t += 1
            
    except KeyError as e:
        logging.error(f"KeyError during episode: {e}")
        return False, replay
    except Exception as e:
        logging.error(f"Episode failed: {e}")
        return False, replay

    return False, replay


def make_episode_logger(run_dir: pathlib.Path, name: str = "lora_vlm") -> logging.Logger:
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"{name}-{run_dir.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(run_dir / f"{name}.log")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)
    logger.propagate = False
    return logger


def eval_lora_vlm(args: Args) -> None:
    run_root = make_run_root(args.log_base, tag=args.run_tag)
    if not args.video_out_path:
        args.video_out_path = str(run_root / "videos")
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO)
    _seed_everywhere(args.seed)

    # Connect to pi-0.5 server
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    # Initialize LoRA VLM planner
    planner = MemPlannerLoRA(
        base_model_dir=args.base_model_dir,
        lora_path=args.lora_path,
        n_recent=args.n_recent,
        d_merge=args.d_merge,
        k_max=args.k_max,
        device=args.vlm_device,
    )

    # List task directories
    task_dirs = get_task_directories(args)

    total_eps, total_success = 0, 0

    for task_type in args.task_types:
        typed = [(tt, td) for tt, td in task_dirs if tt == task_type]
        if args.case_names:
            typed = [(tt, td) for tt, td in typed if td.name in set(args.case_names)]
        if not typed:
            logging.info(f"[{task_type}] No tasks found.")
            continue

        logging.info(f"[{task_type}] #tasks = {len(typed)}")

        for _, task_dir in typed:
            # Setup environment
            env, bddl_file_path, error = setup_task_environment(task_dir, log_file=None)
            if error:
                logging.warning(f"setup_task_environment error: {error}")
                continue
            
            # Remove red_coffee_mug from environment
            remove_unwanted_objects(env, objects_to_remove=("red_coffee_mug_1",))

            # Load task meta
            orig_states, goal, goal_steps, error = load_task_data(task_dir, log_file=None)
            if error:
                logging.warning(f"load_task_data error: {error}")

            # Get prompt
            naming_step_desc, model_step_desc, start_indices, task_line, error = setup_task_descriptions(
                args, task_dir, log_file=None
            )
            if error:
                logging.warning(f"setup_task_descriptions error: {error}")
                prompt = task_dir.name
            else:
                prompt = task_line

            # Episodes
            succ_cnt = 0
            for ep in tqdm.tqdm(range(args.num_trials_per_task), desc=f"{task_type}/{task_dir.name}"):
                run_prefix = f"{task_type}_{task_dir.name}_ep{ep}"
                run_dir = pathlib.Path(run_root) / task_type / task_dir.name / run_prefix
                episode_logger = make_episode_logger(run_dir, name="lora_vlm")

                # Reset planner
                planner.reset_episode(instruction=prompt, run_dir=run_dir, logger=episode_logger)
                
                try:
                    success, replay = run_episode(
                        env, client, prompt,
                        resize_size=args.resize_size,
                        replan_steps=args.replan_steps,
                        num_steps_wait=args.num_steps_wait,
                        max_steps=args.max_steps,
                        planner=planner,
                        step_delay=args.step_delay,
                        logger=episode_logger,
                    )
                except Exception as e:
                    logging.exception(f"Episode crashed: {e}")
                    success, replay = False, []

                # Save replay
                suffix = "success" if success else "failure"
                out_name = f"rollout_{task_type}_{task_dir.name}_{suffix}_ep{ep}.mp4"
                imageio.mimwrite(
                    pathlib.Path(args.video_out_path) / out_name,
                    [np.asarray(x) for x in replay],
                    fps=10,
                )

                succ_cnt += int(success)
                total_success += int(success)
                total_eps += 1

            logging.info(
                f"[{task_type}/{task_dir.name}] success_rate={succ_cnt}/{args.num_trials_per_task} "
                f"({(succ_cnt/args.num_trials_per_task):.2%})"
            )

            try:
                env.close()
            except Exception:
                pass

    logging.getLogger().warning(
        f"[OVERALL] success_rate={total_success}/{total_eps} "
        f"({(total_success/max(1,total_eps)):.2%})  episodes={total_eps}"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_lora_vlm)
