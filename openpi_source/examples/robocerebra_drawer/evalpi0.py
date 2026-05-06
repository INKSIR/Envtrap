"""
Minimal pi0 evaluation loop on RoboCerebra (or any image-state-action env).

和原来的 pi-FAST 版本不同点：
- 用的是标准 pi0（一次返回一段 action chunk）
- 保留 replan_steps：每次从 chunk 里取前 replan_steps 步执行，然后再重算
"""
from __future__ import annotations
import collections
from PIL import Image

from qwenvl import load_qwen_vl_model, check_completion_with_qwen_vl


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

# ---- adapter (obs -> pi0 element) ----
# 直接复用你已有的 robocerebra_adapter
from robocerebra_adapter import obs_to_pi_element


# 按你环境来的 LIBERO dummy action（占位动作，用来等环境稳定）
LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]


@dataclasses.dataclass
class Args:
    host: str = "0.0.0.0"
    port: int = 8000

    resize_size: int = 224             # pi0 默认 224
    replan_steps: int = 5              # 每次调用 pi0，拿前 replan_steps 步
    num_steps_wait: int = 10           # 开始前先走几步 dummy action 让场景稳定
    num_trials_per_task: int = 3
    max_steps: int = 800

    video_out_path: str = "data/pi0/videos"
    seed: int = 42

    # 单个任务目录（RoboCerebra case）
    task_dir: str = "/data/LFT-W01_data/lhs_data/MEM/RoboCerebra/RoboCerebra_trainset/kitchen_table/case1"
    prompt: str = "Open the microwave at top side"
    use_vlm: bool = True
    verify_frequency: int = 5 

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
    use_vlm: bool = False,
    verify_frequency: int = 5,
    vlm_model=None,
    vlm_processor=None,
) -> tuple[bool, list[np.ndarray]]:

    """单次 episode：跑一条轨迹并返回 (是否成功, 录像帧列表)."""

    obs = env.reset()
    replay: list[np.ndarray] = []
    action_plan: deque[np.ndarray] = deque()
    # ⭐ 用于 VLM 的图像队列：这里没有手眼视角，就用 (rgb, rgb) 占位
    image_pair_queue = collections.deque(maxlen=1)
    # 这里存 pi0 返回的一整段 action chunk
    action_plan: deque[np.ndarray] = deque()

    t = 0
    try:
        while t < max_steps + num_steps_wait:
            # 1) 前 num_steps_wait 步用 dummy action 等环境稳定
            if t < num_steps_wait:
                obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue

            # 2) 构造发给 pi0 的输入（图像/状态/文字 prompt）
            element = obs_to_pi_element(
                obs,
                resize_size=resize_size,
                prompt=prompt,
            )
            # 这里假定 adapter 里已经把多视角图像堆好了，
            # 我们为了录像取一个可视化用的主视角
            rgb = element["observation/image"]
            replay.append(rgb)
                        # ⭐ 更新给 VLM 用的图像队列
            if use_vlm:
                rgb_np = np.asarray(rgb)
                # ensure uint8 HxWx3
                if rgb_np.dtype != np.uint8:
                    rgb_np = np.clip(rgb_np, 0, 255).astype(np.uint8)
                pil_img = Image.fromarray(rgb_np)
                # 你的 qwenvl 预期的是 (main_img, eih_img)，这里没有手眼，就用 (rgb, rgb) 占位
                image_pair_queue.append((pil_img, pil_img))

                # ⭐ 每 verify_frequency 步用 Qwen-VL 判定一次是否完成
                if (t % verify_frequency == 0) and len(image_pair_queue) > 0:
                    is_done_by_vlm = check_completion_with_qwen_vl(
                        vlm_model=vlm_model,
                        vlm_processor=vlm_processor,
                        image_pair_queue=image_pair_queue,
                        current_subtask_instruction=prompt,
                    )
                    if is_done_by_vlm:
                        logging.info(f"[t={t}] VLM judged subtask COMPLETE.")
                        # 这里你有两个选择：
                        # 1) 直接用 VLM 判定为成功，提前结束 episode：
                        return True, replay
                        # 2) 或者只打 log，不提前结束，让环境自己给 done；
                        #    那就把上面这行 return 注释掉。

            # 3) 如果当前 action chunk 用完了，就向 pi0 重规划
            if not action_plan:
                out = client.infer(element)
                actions = np.asarray(out["actions"])
                # pi0 返回 (action_horizon, action_dim)
                assert actions.ndim == 2, f"Unexpected actions shape: {actions.shape}"
                # 只缓存前 replan_steps 步，剩下的丢弃
                action_plan.extend(actions[:replan_steps])

            # 4) 取出一个 action 执行
            action = action_plan.popleft()
            obs, _, done, info = env.step(action.tolist())

            if done:
                # env 自己判定成功/失败；如果你有 info["success"] 之类，可以用更细逻辑
                return True, replay

            t += 1

    except Exception as e:
        logging.exception(f"Episode failed: {e}")
        return False, replay

    # 超时没 done，当成失败
    return False, replay


def eval_pi0(args: Args) -> None:
    _seed_everywhere(args.seed)
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    # 连接 pi0 policy 服务器
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    # （可选）加载 Qwen-VL
    vlm_model, vlm_processor = None, None
    if args.use_vlm:
        vlm_model, vlm_processor = load_qwen_vl_model()
        if vlm_model is None:
            logging.warning("Failed to load Qwen-VL, disable VLM checks.")
            args.use_vlm = False

    from pathlib import Path
    args.task_dir = Path(args.task_dir)

    # 加载 RoboCerebra 单任务环境
    from task_runner import setup_task_environment
    env, bddl_file_path, error = setup_task_environment(args.task_dir, log_file=None)
    if error:
        raise RuntimeError(f"setup_task_environment error: {error}")

    succ_cnt = 0
    for ep in tqdm.tqdm(range(args.num_trials_per_task), desc="pi0_eval"):
        success, replay = run_episode(
            env,
            client,
            args.prompt,
            resize_size=args.resize_size,
            replan_steps=args.replan_steps,
            num_steps_wait=args.num_steps_wait,
            max_steps=args.max_steps,
            use_vlm=args.use_vlm,
            verify_frequency=args.verify_frequency,
            vlm_model=vlm_model,
            vlm_processor=vlm_processor,
        )

        suffix = "success" if success else "failure"
        out_name = f"pi0_{pathlib.Path(args.task_dir).name}_{suffix}_ep{ep}.mp4"

        imageio.mimwrite(
            pathlib.Path(args.video_out_path) / out_name,
            [np.asarray(x) for x in replay],
            fps=10,
        )

        succ_cnt += int(success)

    logging.info(
        f"[{args.task_dir}] success_rate={succ_cnt}/{args.num_trials_per_task} "
        f"({succ_cnt/args.num_trials_per_task:.2%})"
    )

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_pi0)
