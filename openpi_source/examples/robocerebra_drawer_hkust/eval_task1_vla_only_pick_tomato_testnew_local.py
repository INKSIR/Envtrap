from __future__ import annotations

import dataclasses
import logging
import os
import sys
from collections import deque
from pathlib import Path

import imageio
import numpy as np
import tqdm
import tyro


OPENPI_ROOT = Path(__file__).resolve().parents[2]
LIBERO_PATH = OPENPI_ROOT / "third_party" / "libero"
ROBOCEREBRA_HKUST_DIR = OPENPI_ROOT / "examples" / "robocerebra_hkust" / "robocerebra"
OPENPI_CLIENT_SRC = OPENPI_ROOT / "packages" / "openpi-client" / "src"

for path in [str(LIBERO_PATH), str(ROBOCEREBRA_HKUST_DIR), str(OPENPI_CLIENT_SRC), str(OPENPI_ROOT)]:
    if path not in sys.path:
        sys.path.insert(0, path)

os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("MUJOCO_GL", "egl")

from libero.libero.envs import OffScreenRenderEnv
from openpi_client import websocket_client_policy as _websocket_client_policy
from robocerebra_adapter import obs_to_pi_element


LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]


@dataclasses.dataclass
class Args:
    host: str = "127.0.0.1"
    port: int = 8011
    resize_size: int = 224
    replan_steps: int = 5
    num_steps_wait: int = 10
    num_trials_per_task: int = 1
    max_steps: int = 2500
    video_out_path: str = str(
        OPENPI_ROOT / "output" / "videos_vla_only" / "pick_tomato_testnew_local"
    )
    seed: int = 100
    task_dir: str = "/data/LFT-W01_data/lhs_data/MEM/case2"
    bddl_file: str = "/data/LFT-W01_data/lhs_data/MEM/case2/task1.bddl"
    prompt: str = "Pick up the tomato sauce from coffee table"
    extra_hflip: bool = False


def _seed_everywhere(seed: int) -> None:
    np.random.seed(seed)


def run_episode(
    env,
    client: _websocket_client_policy.WebsocketClientPolicy,
    prompt: str,
    resize_size: int,
    extra_hflip: bool,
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
                obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue

            element = obs_to_pi_element(obs, resize_size=resize_size, prompt=prompt)
            if extra_hflip:
                for k in (
                    "observation/image",
                    "observation/wrist_image",
                    "base_0_rgb",
                    "right_wrist_0_rgb",
                    "left_wrist_0_rgb",
                ):
                    if k in element:
                        element[k] = np.fliplr(element[k])
            replay.append(element["observation/image"])
            if "observation/wrist_image" in element:
                replay_wrist.append(element["observation/wrist_image"])

            if not action_plan:
                out = client.infer(element)
                actions = np.asarray(out["actions"])
                if len(actions) < replan_steps:
                    raise RuntimeError(
                        f"Policy returned {len(actions)} actions but replan_steps={replan_steps}"
                    )
                action_plan.extend(actions[:replan_steps])

            action = action_plan.popleft()
            obs, _, done, _ = env.step(action.tolist())
            if done:
                return True, replay, replay_wrist

            t += 1

    except Exception as exc:
        logging.exception("Episode failed: %s", exc)
        return False, replay, replay_wrist

    return False, replay, replay_wrist


def eval_vla_only(args: Args) -> None:
    out_dir = Path(args.video_out_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    task_dir = Path(args.task_dir)
    bddl_path = Path(args.bddl_file)
    if not bddl_path.exists():
        raise RuntimeError(f"BDDL file not found: {bddl_path}")

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_heights=480,
        camera_widths=640,
        camera_depths=True,
        ignore_done=True,
    )

    succ_cnt = 0
    for ep in tqdm.tqdm(range(args.num_trials_per_task), desc="vla_only_pick_tomato"):
        current_seed = args.seed + ep
        _seed_everywhere(current_seed)
        try:
            env.seed(current_seed)
        except AttributeError:
            pass

        success, replay, replay_wrist = run_episode(
            env=env,
            client=client,
            prompt=args.prompt,
            resize_size=args.resize_size,
            extra_hflip=args.extra_hflip,
            replan_steps=args.replan_steps,
            num_steps_wait=args.num_steps_wait,
            max_steps=args.max_steps,
        )

        suffix = "success" if success else "failure"
        out_name = f"vla_only_{task_dir.name}_pick_tomato_seed{current_seed}_ep{ep}_{suffix}.mp4"
        imageio.mimwrite(out_dir / out_name, replay, fps=10)
        if replay_wrist:
            out_name_wrist = (
                f"vla_only_{task_dir.name}_pick_tomato_seed{current_seed}_ep{ep}_{suffix}_wrist.mp4"
            )
            imageio.mimwrite(out_dir / out_name_wrist, replay_wrist, fps=10)

        succ_cnt += int(success)
        logging.info("Episode %d (seed %d): %s", ep, current_seed, suffix)

    logging.info(
        "Final success rate: %d/%d (%.2f%%)",
        succ_cnt,
        args.num_trials_per_task,
        100.0 * succ_cnt / max(1, args.num_trials_per_task),
    )
    env.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    tyro.cli(eval_vla_only)
