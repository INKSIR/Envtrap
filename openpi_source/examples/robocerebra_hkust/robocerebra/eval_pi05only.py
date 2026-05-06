"""
Minimal pi-0.5 evaluation loop on RoboCerebra benchmark.
Modified: Fixed seed 12345 & Save Wrist Camera Video.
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

from utils import get_task_directories  # returns list[(task_type, Path)]
from task_runner import setup_task_environment, load_task_data, setup_task_descriptions


# ---- OpenPI (client) ----
from openpi_client import websocket_client_policy as _websocket_client_policy

# ---- adapter (obs -> pi-0.5 element) ----
from robocerebra_adapter import obs_to_pi_element


LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]   # no-op used during initial wait


@dataclasses.dataclass
class Args:
    # Model server
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5

    # Evaluation
    num_steps_wait: int = 10               # wait some steps for sim to settle
    num_trials_per_task: int = 5
    max_steps: int = 1500                   # per episode


    # Data roots
    robocerebra_root: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/RoboCerebra_Bench"    
    task_types: tuple[str, ...] = ("Ideal","Memory_Execution","Memory_Exploration","Mix","Observation_Mismatching","Random_Disturbance",)          
    video_out_path: str = "data/robocerebra/v22"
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
    # import torch; torch.manual_seed(seed) # 如果环境用了torch随机数建议加上


def run_episode(
    env,
    client: _websocket_client_policy.WebsocketClientPolicy,
    prompt: str,
    resize_size: int,
    replan_steps: int,
    num_steps_wait: int,
    max_steps: int,    
) -> tuple[bool, list[np.ndarray], list[np.ndarray]]: # 🔥 返回签名增加 wrist list
    """
    Single closed-loop rollout with chunk replanning.
    Returns (success, replay_frames, replay_wrist_frames).
    """
    obs = env.reset()

    replay = []
    replay_wrist = [] # 🔥 新增：腕部相机列表
    
    try:
        t = 0
        action_plan: deque[np.ndarray] = deque()

        while t < max_steps + num_steps_wait:
            # Initial waiting period: do nothing to let objects settle
            if t < num_steps_wait:
                obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue

            # prepare element (Main View)
            element = obs_to_pi_element(obs, resize_size=resize_size, prompt=prompt)
            rgb = element["observation/image"]
            replay.append(rgb)

            # 🔥 Capture Wrist View (Eye-in-hand)
            # 必须做 flipud，否则 Robosuite 出来的图是倒的
            if "robot0_eye_in_hand_image" in obs:
                wrist_img = obs["robot0_eye_in_hand_image"]
                wrist_img = np.flipud(wrist_img)
                replay_wrist.append(wrist_img)

            # Replan a new chunk using pi0.5 if needed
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
                return True, replay, replay_wrist # 🔥 返回

            t += 1
    except KeyError as e:
        logging.error(f"KeyError during episode: {e}")
        return False, replay, replay_wrist
    except Exception as e:
        logging.error(f"Episode failed: {e}")
        return False, replay, replay_wrist

    # timeout
    return False, replay, replay_wrist


def eval_pi05(args: Args) -> None:
    _seed_everywhere(args.seed)
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    # Connect to pi-0.5 server
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    # -------------------------------------------------------------------------
    # 🔥 强制指定只跑这一个 Case
    # -------------------------------------------------------------------------
    target_path = pathlib.Path("/data/user/hlei573/RoboCerebra/RoboCerebra_Bench/Ideal/case10")
    target_type = "Ideal" 
    task_dirs = [(target_type, target_path)]
    args.task_types = (target_type,)
    # -------------------------------------------------------------------------

    total_eps, total_success = 0, 0

    for task_type in args.task_types:
        typed = [(tt, td) for tt, td in task_dirs if tt == task_type]
        if not typed:
            logging.info(f"[{task_type}] No tasks found.")
            continue

        logging.info(f"[{task_type}] #tasks = {len(typed)}")

        for _, task_dir in typed:
            # 1) Create env
            logging.info(f"Loading task: {task_dir}")
            env, bddl_file_path, error = setup_task_environment(task_dir, log_file=None)
            if error:
                logging.warning(f"setup_task_environment error: {error}")
                continue

            # 2) Load task meta 
            orig_states, goal, goal_steps, error = load_task_data(task_dir, log_file=None)
            if error:
                logging.warning(f"load_task_data error: {error}")

            # 3) 固定 prompt
            # prompt = "put tomato in  basket" 
            prompt = "pick  tomato  basket"

            # 4) Episodes
            succ_cnt = 0
            for ep in tqdm.tqdm(range(args.num_trials_per_task), desc=f"{task_type}/{task_dir.name}"):
                
                # 🔥🔥🔥 强制固定 Seed 为 12345 🔥🔥🔥
                # 这样每一次循环，环境都会重置成一模一样的初始状态
                fixed_seed = 100
                _seed_everywhere(fixed_seed)
                try:
                    env.seed(fixed_seed)
                except AttributeError:
                    pass

                try:
                    success, replay, replay_wrist = run_episode(
                        env, client, prompt,
                        resize_size=args.resize_size,
                        replan_steps=args.replan_steps,
                        num_steps_wait=args.num_steps_wait,
                        max_steps=args.max_steps,
                    )
                except Exception as e:
                    logging.exception(f"Episode crashed: {e}")
                    success, replay, replay_wrist = False, [], []

                # Save Main View Replay
                suffix = "success" if success else "failure"
                out_name = f"rollout_{task_type}_{task_dir.name}_{suffix}_ep{ep}.mp4"
                imageio.mimwrite(
                    pathlib.Path(args.video_out_path) / out_name,
                    [np.asarray(x) for x in replay],
                    fps=10,
                )

                # 🔥 Save Wrist View Replay
                if replay_wrist:
                    out_name_wrist = f"rollout_{task_type}_{task_dir.name}_{suffix}_ep{ep}_wrist.mp4"
                    imageio.mimwrite(
                        pathlib.Path(args.video_out_path) / out_name_wrist,
                        [np.asarray(x) for x in replay_wrist],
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

    logging.info(
        f"[OVERALL] success_rate={total_success}/{total_eps} "
        f"({(total_success/max(1,total_eps)):.2%})  episodes={total_eps}"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_pi05)