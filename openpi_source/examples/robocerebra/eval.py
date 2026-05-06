"""
Minimal pi-FAST evaluation loop on RoboCerebra (or any image-state-action env).
Simplified from pi0.5 version.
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


# ---- OpenPI (client) ----
from openpi_client import websocket_client_policy as _websocket_client_policy

# ---- adapter (obs -> piFAST element) ----
# 你可以直接复用 robocerebra_adapter 或写个简化版
from robocerebra_adapter import obs_to_pi_element


LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]


@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5
    num_steps_wait: int = 10
    num_trials_per_task: int = 3
    max_steps: int = 300
    video_out_path: str = "data/pifast/videos"
    seed: int = 42
    task_dir: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/RoboCerebra_Bench/Ideal/case10"
    prompt: str = "Pick up the cookies from the coffee table"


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
) -> tuple[bool, list[np.ndarray]]:
    obs = env.reset()
    replay = []
    try:
        t = 0
        action_plan: deque[np.ndarray] = deque()

        while t < max_steps + num_steps_wait:
            # 等待环境稳定
            if t < num_steps_wait:
                obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue

            # 构造输入
            element = obs_to_pi_element(obs, resize_size=resize_size, prompt=prompt)
            rgb = element["observation/image"]
            replay.append(rgb)

            # 如果action序列为空 -> 调模型重规划
            if not action_plan:
                out = client.infer(element)
                actions = np.asarray(out["actions"])
                assert actions.ndim == 2, f"Unexpected actions shape: {actions.shape}"
                action_plan.extend(actions[:replan_steps])

            action = action_plan.popleft()
            obs, _, done, info = env.step(action.tolist())
            if done:
                return True, replay

            t += 1

    except Exception as e:
        logging.exception(f"Episode failed: {e}")
        return False, replay

    return False, replay


def eval_pifast(args: Args) -> None:
    _seed_everywhere(args.seed)
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    # 连接服务器
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    from pathlib import Path

    args.task_dir = Path(args.task_dir)

    # 载入单个任务
    from task_runner import setup_task_environment
    env, bddl_file_path, error = setup_task_environment(args.task_dir, log_file=None)
    if error:
        raise RuntimeError(f"setup_task_environment error: {error}")

    succ_cnt = 0
    for ep in tqdm.tqdm(range(args.num_trials_per_task), desc="pifast_eval"):
        success, replay = run_episode(
            env,
            client,
            args.prompt,
            resize_size=args.resize_size,
            replan_steps=args.replan_steps,
            num_steps_wait=args.num_steps_wait,
            max_steps=args.max_steps,
        )
        suffix = "success" if success else "failure"
        out_name = f"pifast_{pathlib.Path(args.task_dir).name}_{suffix}_ep{ep}.mp4"
        imageio.mimwrite(
            pathlib.Path(args.video_out_path) / out_name,
            [np.asarray(x) for x in replay],
            fps=10,
        )
        succ_cnt += int(success)

    logging.info(
        f"[{args.task_dir}] success_rate={succ_cnt}/{args.num_trials_per_task} ({succ_cnt/args.num_trials_per_task:.2%})"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_pifast)
