"""
Minimal pi-0.5 evaluation loop on RoboCerebra benchmark.

It reuses the task/environment utilities from the benchmark repo to:
  1) list task directories;
  2) create env for a task;
  3) (optionally) load initial states / goals;
  4) step the env in a single loop (no high-level segmentation).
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
import os,json
import sys
THIS_DIR = os.path.dirname(__file__)                         
HIGH_QWEN_DIR = os.path.join(THIS_DIR, "high_qwen")            
if HIGH_QWEN_DIR not in sys.path:
    sys.path.insert(0, HIGH_QWEN_DIR)
sys.path.append("../..")
from utils import get_task_directories  # returns list[(task_type, Path)]
from task_runner import setup_task_environment, load_task_data, setup_task_descriptions

from high_qwen.planner import MemPlanner  

# ---- OpenPI (client) ----
from openpi_client import websocket_client_policy as _websocket_client_policy

# ---- adapter (obs -> pi-0.5 element) ----
from robocerebra_adapter import obs_to_pi_element

from run_utils import make_run_root

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]   # no-op used during initial wait


@dataclasses.dataclass
class Args:
    # Model server
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 8

    # Evaluation
    num_steps_wait: int = 8              # wait some steps for sim to settle
    num_trials_per_task: int = 5
    max_steps: int = 3000                   # per episode

    # --- high-level (Qwen) params ---
    qwen_dir: str = "/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen2.5-VL-7B-Instruct"
    hl_interval: int = 8          # high-level update period (in env steps)
    n_recent: int = 8             # window size for recent frames R_t
    d_merge: int = 6              # single-linkage merge distance in time
    k_max: int = 16               # max memory keyframes

    # Data roots
    robocerebra_root: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/RoboCerebra_Bench"    
    task_types: tuple[str, ...] = ("Ideal","Memory_Execution","Memory_Exploration","Mix","Observation_Mismatching","Random_Disturbance",)       
    case_names: tuple[str, ...] = () 

    log_base: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/data/robocerebra/logs"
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
    hl_interval: int,     
    planner,
    logger: Optional[logging.Logger] = None, 
) -> tuple[bool, list[np.ndarray]]:
    """
    Single closed-loop rollout with chunk replanning.
    Returns (success, replay_frames).
    """
    obs = env.reset()

    current_subtask_prompt = ""
    replay = []
    try:
        t = 0
        action_plan: deque[np.ndarray] = deque()

        while t < max_steps + num_steps_wait:
            # Initial waiting period: do nothing to let objects settle
            if t < num_steps_wait:
                obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue

    #step2: prepare element
            element = obs_to_pi_element(obs, resize_size=resize_size, prompt=current_subtask_prompt or prompt)
            rgb_main=element["observation/image"]
            rgb_wrist=element["observation/wrist_image"]

            # Save main image for replay
            replay.append(rgb_main) 

    #step3: push main and wrist images to high-level planner memory
            planner.push_rgb(rgb_main, rgb_wrist)

    #step4: periodic high-level replanning using qwen 
            if (t % hl_interval) == 0:
                new_prompt = planner.infer() 
                # infer may return "", so keep previous subtask in that case
                if new_prompt and (new_prompt != current_subtask_prompt):
                    current_subtask_prompt = new_prompt
                    action_plan.clear()    
                    element = obs_to_pi_element(obs, resize_size=resize_size, prompt=current_subtask_prompt)

    #step5: Replan a new chunk using pi0.5 if needed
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
                return True, replay

            t += 1
    except KeyError as e:
        logging.error(f"KeyError during episode: {e}")
        return False, replay
    except Exception as e:
        logging.error(f"Episode failed: {e}")
        return False, replay

    # timeout
    return False, replay


def eval_pi05(args: Args) -> None:
    run_root= make_run_root(args.log_base, tag=args.run_tag)
    if not args.video_out_path:
        args.video_out_path = str(run_root / "videos")
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.WARNING)
    _seed_everywhere(args.seed)
    
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)


    # Connect to pi-0.5 server
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    # List task directories by type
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
    # run task
        for _, task_dir in typed:
            # 1) Create env
            env, bddl_file_path, error = setup_task_environment(task_dir, log_file=None)
            if error:
                logging.warning(f"setup_task_environment error: {error}")
                continue

            # 2) Load task meta 
            orig_states, goal, goal_steps, error = load_task_data(task_dir, log_file=None)
            if error:
                logging.warning(f"load_task_data error: {error}")
                # continue  # You can decide to skip; here we still try to run

            # 3) Choose the textual description to send as 'prompt' to qwen
            naming_step_desc, model_step_desc, start_indices, task_line, error = setup_task_descriptions(
                args, task_dir, log_file=None
            )
            if error:
                logging.warning(f"setup_task_descriptions error: {error}")
                prompt = task_dir.name
            else:
                # Prefer a compact human-readable line if provided
                prompt = task_line 

            # call high-level planner qwenvl
            planner = MemPlanner(
                model_dir=args.qwen_dir,
                instruction=prompt,
                n_recent=args.n_recent,
                d_merge=args.d_merge,
                k_max=args.k_max
            )

            # 4) Episodes
            succ_cnt = 0
            for ep in tqdm.tqdm(range(args.num_trials_per_task), desc=f"{task_type}/{task_dir.name}"):
                run_prefix = f"{task_type}_{task_dir.name}_ep{ep}"
                run_dir = pathlib.Path(run_root) / task_type / task_dir.name / run_prefix
                episode_logger = make_episode_logger(run_dir, name="memer")

                # reset online memory & bind logger/dir
                planner.reset_episode(instruction=prompt, run_dir=run_dir, logger=episode_logger)
                try:
                    success, replay = run_episode(
                        env, client, prompt,
                        resize_size=args.resize_size,
                        replan_steps=args.replan_steps,
                        num_steps_wait=args.num_steps_wait,
                        max_steps=args.max_steps,
                        hl_interval=args.hl_interval,
                        planner=planner,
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

            # Clean env
            try:
                env.close()
            except Exception:
                pass

    logging.getLogger().warning(
        f"[OVERALL] success_rate={total_success}/{total_eps} "
        f"({(total_success/max(1,total_eps)):.2%})  episodes={total_eps}"
    )

def make_episode_logger(run_dir: pathlib.Path, name: str = "memer") -> logging.Logger:
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"{name}-{run_dir.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(run_dir / f"{name}.log")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)
    logger.propagate = False    # do not print to console
    return logger


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_pi05)
