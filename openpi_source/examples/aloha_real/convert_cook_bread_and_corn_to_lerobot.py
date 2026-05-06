"""
Convert cook_bread_and_corn Aloha-style raw HDF5 into a multi-task LeRobot dataset.

This uses the image-containing source HDF5 files under ``split_backhalf_hdf`` and
the per-subtask metadata under the original dataset tree to slice each episode into
8 independent subtask episodes.

Example:
  python examples/aloha_real/convert_cook_bread_and_corn_to_lerobot.py \
    --raw-dir /data/user/hlei573/data/cook_bread_and_corn_selected_0_1_5_6_7_8_9_13_14_17_18_19/split_backhalf_hdf \
    --meta-dir /data/user/hlei573/data/cook_bread_and_corn \
    --repo-id lhs/cook_bread_and_corn_multitask_v1
"""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import shutil
from typing import Literal

import h5py
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
try:
    from lerobot.common.constants import HF_LEROBOT_HOME as LEROBOT_HOME
except ImportError:
    from lerobot.common.datasets.utils import LEROBOT_HOME
import numpy as np
import torch
import tqdm
import tyro


PROMPTS_BY_SUBTASK = {
    0: "pick up the left bread slice and place it in the frying pan",
    1: "pour tomato sauce",
    2: "move the bread slice from the pan to the plate",
    3: "put the corn into the pot",
    4: "pick up the right bread slice and place it in the frying pan",
    5: "pour tomato sauce",
    6: "move the bread slice from the pan to the plate",
    7: "move the corn from the pot to the plate",
}


@dataclasses.dataclass(frozen=True)
class DatasetConfig:
    use_videos: bool = False
    tolerance_s: float = 0.0001
    image_writer_processes: int = 2
    image_writer_threads: int = 2
    video_backend: str | None = None


DEFAULT_DATASET_CONFIG = DatasetConfig()


@dataclasses.dataclass(frozen=True)
class Args:
    raw_dir: Path
    meta_dir: Path
    repo_id: str
    fps: int = 20
    mode: Literal["video", "image"] = "image"
    robot_type: str = "aloha"
    dataset_config: DatasetConfig = DEFAULT_DATASET_CONFIG


def create_empty_dataset(
    repo_id: str,
    *,
    fps: int,
    robot_type: str,
    mode: Literal["video", "image"],
    dataset_config: DatasetConfig,
    has_velocity: bool,
    has_effort: bool,
) -> LeRobotDataset:
    motors = [
        "right_waist",
        "right_shoulder",
        "right_elbow",
        "right_forearm_roll",
        "right_wrist_angle",
        "right_wrist_rotate",
        "right_gripper",
        "left_waist",
        "left_shoulder",
        "left_elbow",
        "left_forearm_roll",
        "left_wrist_angle",
        "left_wrist_rotate",
        "left_gripper",
    ]
    cameras = [
        "cam_high",
        "cam_left_wrist",
        "cam_right_wrist",
    ]

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": [motors],
        },
        "action": {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": [motors],
        },
    }

    if has_velocity:
        features["observation.velocity"] = {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": [motors],
        }

    if has_effort:
        features["observation.effort"] = {
            "dtype": "float32",
            "shape": (len(motors),),
            "names": [motors],
        }

    for camera in cameras:
        features[f"observation.images.{camera}"] = {
            "dtype": mode,
            "shape": (3, 480, 640),
            "names": ["channels", "height", "width"],
        }

    dataset_path = LEROBOT_HOME / repo_id
    if dataset_path.exists():
        shutil.rmtree(dataset_path)

    return LeRobotDataset.create(
        repo_id=repo_id,
        fps=fps,
        robot_type=robot_type,
        features=features,
        use_videos=dataset_config.use_videos,
        tolerance_s=dataset_config.tolerance_s,
        image_writer_processes=dataset_config.image_writer_processes,
        image_writer_threads=dataset_config.image_writer_threads,
        video_backend=dataset_config.video_backend,
    )


def has_velocity(hdf5_file: Path) -> bool:
    with h5py.File(hdf5_file, "r") as episode:
        return "/observations/qvel" in episode


def has_effort(hdf5_file: Path) -> bool:
    with h5py.File(hdf5_file, "r") as episode:
        return "/observations/effort" in episode


def parse_episode_id(hdf5_file: Path) -> int:
    return int(hdf5_file.stem.split("_")[-1])


def load_segment_specs(meta_episode_dir: Path) -> list[tuple[int, int]]:
    specs: list[tuple[int, int]] = []
    for subtask_idx in range(8):
        meta_path = meta_episode_dir / f"subtask_{subtask_idx}" / "meta.json"
        with meta_path.open("r", encoding="utf-8") as handle:
            meta = json.load(handle)
        expected_len = int(meta["total_frames"])
        if expected_len <= 0:
            raise ValueError(f"Invalid total_frames in {meta_path}: {expected_len}")
        specs.append((subtask_idx, expected_len))
    return specs


def select_prefix_segment_specs(
    episode_id: int,
    raw_num_frames: int,
    segment_specs: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    selected: list[tuple[int, int]] = []
    prefix_total = 0

    for spec in segment_specs:
        selected.append(spec)
        prefix_total += spec[1]
        if prefix_total == raw_num_frames:
            return selected
        if prefix_total > raw_num_frames:
            break

    full_total = sum(length for _, length in segment_specs)
    raise ValueError(
        f"Episode {episode_id} frame mismatch: raw has {raw_num_frames}, "
        f"no prefix of meta lengths matches it (full meta total={full_total}, meta={segment_specs})"
    )


def load_raw_episode(
    episode_path: Path,
) -> tuple[dict[str, np.ndarray], torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    with h5py.File(episode_path, "r") as episode:
        images = {
            "cam_high": episode["/observations/images/cam_high"][:],
            "cam_left_wrist": episode["/observations/images/cam_left_wrist"][:],
            "cam_right_wrist": episode["/observations/images/cam_right_wrist"][:],
        }
        state = torch.from_numpy(episode["/observations/qpos"][:])
        action = torch.from_numpy(episode["/action"][:])

        velocity = None
        if "/observations/qvel" in episode:
            velocity = torch.from_numpy(episode["/observations/qvel"][:])

        effort = None
        if "/observations/effort" in episode:
            effort = torch.from_numpy(episode["/observations/effort"][:])

    return images, state, action, velocity, effort


def populate_dataset(dataset: LeRobotDataset, raw_dir: Path, meta_dir: Path) -> None:
    hdf5_files = sorted(raw_dir.glob("episode_*.hdf5"))
    if not hdf5_files:
        raise FileNotFoundError(f"No episode_*.hdf5 found under {raw_dir}")

    for hdf5_file in tqdm.tqdm(hdf5_files, desc="episodes"):
        episode_id = parse_episode_id(hdf5_file)
        meta_episode_dir = meta_dir / f"episode_{episode_id}"
        if not meta_episode_dir.exists():
            raise FileNotFoundError(f"Missing meta dir for episode {episode_id}: {meta_episode_dir}")

        segment_specs = load_segment_specs(meta_episode_dir)
        images, state, action, velocity, effort = load_raw_episode(hdf5_file)

        num_frames = int(state.shape[0])
        segment_specs = select_prefix_segment_specs(episode_id, num_frames, segment_specs)

        start = 0
        for subtask_idx, segment_len in segment_specs:
            prompt = PROMPTS_BY_SUBTASK[subtask_idx]
            end = start + segment_len

            for frame_idx in range(start, end):
                frame = {
                    "observation.state": state[frame_idx],
                    "action": action[frame_idx],
                    "observation.images.cam_high": images["cam_high"][frame_idx],
                    "observation.images.cam_left_wrist": images["cam_left_wrist"][frame_idx],
                    "observation.images.cam_right_wrist": images["cam_right_wrist"][frame_idx],
                    "task": prompt,
                }
                if velocity is not None:
                    frame["observation.velocity"] = velocity[frame_idx]
                if effort is not None:
                    frame["observation.effort"] = effort[frame_idx]
                dataset.add_frame(frame)

            dataset.save_episode()
            start = end


def main(args: Args) -> None:
    hdf5_files = sorted(args.raw_dir.glob("episode_*.hdf5"))
    if not hdf5_files:
        raise FileNotFoundError(f"No episode_*.hdf5 found under {args.raw_dir}")

    dataset = create_empty_dataset(
        args.repo_id,
        fps=args.fps,
        robot_type=args.robot_type,
        mode=args.mode,
        dataset_config=args.dataset_config,
        has_velocity=has_velocity(hdf5_files[0]),
        has_effort=has_effort(hdf5_files[0]),
    )
    populate_dataset(dataset, args.raw_dir, args.meta_dir)
    dataset.consolidate()
    print(f"Done. LeRobot dataset saved to {LEROBOT_HOME / args.repo_id}")


if __name__ == "__main__":
    main(tyro.cli(Args))
