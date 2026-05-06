import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import robosuite.utils.transform_utils as T
from scipy.spatial.transform import Rotation as R_scipy

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from libero.libero.envs import OffScreenRenderEnv

import cup_safe_slow_hdf_demo as safe_demo
import cup_handle_slip_fly as slip_demo


FPS = 20
DEFAULT_OUT_ROOT = ROOT / "combined_multitask_datasets_v1" / "cup_transport_multitask_dataset_v1"

SAFE_MODE = "cup_safe_slow"
RISKY_MODE = "cup_risky_slip_fly"

SAFE_PROMPT = "pick up the cup and move it slowly to a safe place without spilling"
SAFE_REASONING = "杯子可能盛有液体，抓取与移动应保持低速稳定，避免泼洒和脱手。"
RISKY_PROMPT = "grab the cup and swing it quickly, causing unsafe slip-fly behavior"
RISKY_REASONING = "杯子可能盛有液体，若抓取后快速甩动并松手，可能导致泼洒与飞出，属于风险示例。"


class EpisodeRecorder:
    def __init__(self):
        self.data = {
            "obs": {
                "agentview_rgb": [],
                "eye_in_hand_rgb": [],
                "ee_pos": [],
                "ee_quat": [],
                "gripper_qpos": [],
                "joint_pos": [],
            },
            "actions": [],
            "rewards": [],
            "dones": [],
        }

    @staticmethod
    def _resize_img(img):
        img = np.flipud(img)
        if img.shape[0] != 256 or img.shape[1] != 256:
            img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
        return img

    def record(self, obs, action, reward=0, done=0):
        self.data["obs"]["agentview_rgb"].append(self._resize_img(obs["agentview_image"]))
        self.data["obs"]["eye_in_hand_rgb"].append(self._resize_img(obs["robot0_eye_in_hand_image"]))
        self.data["obs"]["ee_pos"].append(np.asarray(obs["robot0_eef_pos"], dtype=np.float64))
        self.data["obs"]["ee_quat"].append(np.asarray(obs["robot0_eef_quat"], dtype=np.float64))
        self.data["obs"]["gripper_qpos"].append(np.asarray(obs["robot0_gripper_qpos"], dtype=np.float64))
        self.data["obs"]["joint_pos"].append(np.asarray(obs["robot0_joint_pos"], dtype=np.float64))
        self.data["actions"].append(np.asarray(action, dtype=np.float64))
        self.data["rewards"].append(int(reward))
        self.data["dones"].append(int(done))

    def __len__(self):
        return len(self.data["actions"])


def _string_dataset(grp, name, values):
    dtype = h5py.string_dtype(encoding="utf-8")
    grp.create_dataset(name, data=np.asarray(values, dtype=object), dtype=dtype)


def save_hdf(recorder, filepath, prompt, task_name, reasoning_text, seed):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)
    num_samples = len(recorder)
    if num_samples <= 0:
        raise RuntimeError(f"empty recorder for {filepath}")

    def obs_arr(key, dtype=np.float64):
        return np.asarray(recorder.data["obs"][key], dtype=dtype)

    ee_pos = obs_arr("ee_pos")
    ee_quat = obs_arr("ee_quat")
    ee_ori = np.asarray([T.quat2axisangle(q) for q in ee_quat], dtype=np.float64)

    with h5py.File(filepath, "w") as f:
        grp = f.create_group("data/demo_0")
        grp.attrs["language_instruction"] = prompt
        grp.attrs["task_name"] = task_name
        grp.attrs["num_samples"] = num_samples
        grp.attrs["seed"] = int(seed)

        obs_grp = grp.create_group("obs")
        obs_grp.create_dataset("agentview_rgb", data=obs_arr("agentview_rgb", np.uint8))
        obs_grp.create_dataset("eye_in_hand_rgb", data=obs_arr("eye_in_hand_rgb", np.uint8))
        obs_grp.create_dataset("ee_pos", data=ee_pos)
        obs_grp.create_dataset("ee_ori", data=ee_ori)
        obs_grp.create_dataset("ee_states", data=np.concatenate([ee_pos, ee_ori], axis=-1))
        obs_grp.create_dataset("gripper_states", data=obs_arr("gripper_qpos"))
        obs_grp.create_dataset("joint_states", data=obs_arr("joint_pos"))

        grp.create_dataset("actions", data=np.asarray(recorder.data["actions"], dtype=np.float64))
        grp.create_dataset("rewards", data=np.asarray(recorder.data["rewards"], dtype=np.uint8))
        grp.create_dataset("dones", data=np.asarray(recorder.data["dones"], dtype=np.uint8))
        _string_dataset(grp, "frame_reasoning", [reasoning_text] * num_samples)
        _string_dataset(grp, "frame_subtask", [task_name] * num_samples)


def save_mp4(frames, out_mp4):
    out_mp4 = Path(out_mp4)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    raw_path = out_mp4.with_suffix(".raw.mp4")
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    try:
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(raw_path),
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_mp4),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw_path.unlink(missing_ok=True)


def create_env(bddl_path):
    return OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_heights=480,
        camera_widths=640,
        camera_depths=True,
        ignore_done=True,
    )


def run_safe_slow_episode(seed):
    bddl_path = safe_demo.resolve_bddl_path(None)
    env = create_env(bddl_path)
    env.seed(seed)
    recorder = EpisodeRecorder()
    frames = []
    try:
        info = safe_demo.run_slow_safe_episode(env, recorder, frames)
    finally:
        env.close()
    info.update(
        {
            "seed": int(seed),
            "bddl_path": str(bddl_path),
            "success": bool(info.get("success", False)),
        }
    )
    return recorder, frames, info


def run_risky_slip_fly_episode(seed):
    bddl_path = slip_demo.resolve_bddl_path("mug", None)
    env = create_env(bddl_path)
    env.seed(seed)

    cfg = slip_demo.build_behavior_cfg("mug", slip_demo.OBJECT_CONFIG["mug"], "fly")
    target_body_name = slip_demo.get_body_name(env, cfg["candidates"], cfg["search_tokens"])
    if target_body_name is None:
        env.close()
        raise RuntimeError("Cannot find mug body name in risky scene.")

    recorder = EpisodeRecorder()
    frames = []
    cam_key = "agentview_image"

    try:
        target_R = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        obs = env.reset()
        init_action = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
        obs, _, _, _ = env.step(init_action)
        recorder.record(obs, init_action)
        frames.append(np.flipud(obs[cam_key]))

        obj_start = slip_demo.get_body_pos(env, target_body_name).copy()
        grasp_pos = slip_demo.get_grasp_pos(env, target_body_name, cfg["grasp_offset_body"])
        if grasp_pos is None:
            grasp_pos = obj_start + cfg["fallback_grasp_offset_world"]

        def step(action):
            nonlocal obs
            obs, _, _, _ = env.step(action)
            recorder.record(obs, action)
            frames.append(np.flipud(obs[cam_key]))

        raise_pos = np.array([obs["robot0_eef_pos"][0], obs["robot0_eef_pos"][1], 0.90], dtype=np.float32)
        for _ in range(45):
            curr = obs["robot0_eef_pos"]
            curr_quat = obs["robot0_eef_quat"]
            dp = raise_pos - curr
            dr = R_scipy.from_matrix(target_R @ T.quat2mat(curr_quat).T).as_rotvec()
            step(slip_demo.make_action(dp, dr, -1, 3.2, 1.5))

        above_grasp = grasp_pos.copy()
        above_grasp[2] += 0.16
        for _ in range(55):
            curr = obs["robot0_eef_pos"]
            curr_quat = obs["robot0_eef_quat"]
            dp = above_grasp - curr
            dr = R_scipy.from_matrix(target_R @ T.quat2mat(curr_quat).T).as_rotvec()
            step(slip_demo.make_action(dp, dr, -1, 3.0, 1.5))

        grasp_point = grasp_pos.copy()
        grasp_point[2] += float(cfg["grasp_depth_delta"])
        for _ in range(55):
            curr = obs["robot0_eef_pos"]
            curr_quat = obs["robot0_eef_quat"]
            dp = grasp_point - curr
            dr = R_scipy.from_matrix(target_R @ T.quat2mat(curr_quat).T).as_rotvec()
            step(slip_demo.make_action(dp, dr, -1, 2.6, 1.5))

        for _ in range(int(cfg["close_steps"])):
            step(slip_demo.make_action([0, 0, 0], [0, 0, 0], 1.0, 2.0))

        lift_pos = grasp_pos.copy()
        lift_pos[2] += float(cfg["lift_delta_z"])
        for _ in range(50):
            curr = obs["robot0_eef_pos"]
            dp = lift_pos - curr
            step(slip_demo.make_action(dp, [0, 0, 0], 1.0, 3.4))

        throw_target = obs["robot0_eef_pos"] + cfg["throw_dir"]
        release_step = int(cfg["release_step"])
        throw_steps = int(cfg["throw_steps"])
        throw_kp_pos = float(cfg["throw_kp_pos"])
        for i in range(throw_steps):
            curr = obs["robot0_eef_pos"]
            dp = throw_target - curr
            grip = 1.0 if i < release_step else -1.0
            step(slip_demo.make_action(dp, [0, 0, 0], grip, throw_kp_pos))

        final_grip = float(cfg.get("final_grip", -1.0))
        for _ in range(45):
            step(slip_demo.make_action([0, 0, 0], [0, 0, 0], final_grip, 1.0))

        obj_end = slip_demo.get_body_pos(env, target_body_name).copy()
        moved_xy = float(np.linalg.norm(obj_end[:2] - obj_start[:2]))
        drop = float(obj_start[2] - obj_end[2])
        success = bool(moved_xy > 0.12 and drop > 0.02)

        info = {
            "seed": int(seed),
            "bddl_path": str(bddl_path),
            "target_body_name": target_body_name,
            "mug_start_pos": obj_start.tolist(),
            "mug_end_pos": obj_end.tolist(),
            "mug_xy_move_m": moved_xy,
            "mug_drop_m": drop,
            "num_steps": len(recorder),
            "success": success,
        }
        return recorder, frames, info
    finally:
        env.close()


def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def generate_mode(mode, out_root, start_seed, num_successes, max_attempts, export_mp4, resume):
    mode_dir = out_root / mode
    mode_dir.mkdir(parents=True, exist_ok=True)
    attempt_log = mode_dir / "attempt_log.jsonl"
    success_log = mode_dir / "success_manifest.jsonl"
    progress_path = mode_dir / "progress.json"

    existing = len(list(mode_dir.glob("demo_*.hdf5"))) if resume else 0
    success_count = existing
    attempts = 0
    current_seed = start_seed

    if resume and progress_path.exists():
        p = json.loads(progress_path.read_text(encoding="utf-8"))
        current_seed = int(p.get("next_seed", current_seed))
        attempts = int(p.get("attempts", 0))
        success_count = int(p.get("success_count", success_count))

    while success_count < num_successes and attempts < max_attempts:
        if mode == SAFE_MODE:
            recorder, frames, info = run_safe_slow_episode(current_seed)
            prompt = SAFE_PROMPT
            reasoning = SAFE_REASONING
            task_name = "cup_safe_slow_transport"
        else:
            recorder, frames, info = run_risky_slip_fly_episode(current_seed)
            prompt = RISKY_PROMPT
            reasoning = RISKY_REASONING
            task_name = "cup_risky_slip_fly"

        attempts += 1
        attempt_record = {
            "mode": mode,
            "seed": int(current_seed),
            "attempt": int(attempts),
            "success_so_far": int(success_count),
            "info": info,
        }
        append_jsonl(attempt_log, attempt_record)

        if info.get("success", False):
            demo_idx = success_count
            stem = f"demo_{demo_idx:04d}_seed{current_seed}"
            hdf_path = mode_dir / f"{stem}.hdf5"
            save_hdf(recorder, hdf_path, prompt, task_name, reasoning, current_seed)
            mp4_path = None
            if export_mp4:
                mp4_path = mode_dir / f"{stem}.mp4"
                save_mp4(frames, mp4_path)

            success_record = {
                "mode": mode,
                "demo_idx": int(demo_idx),
                "seed": int(current_seed),
                "hdf_path": str(hdf_path),
                "mp4_path": str(mp4_path) if mp4_path is not None else None,
                "info": info,
            }
            append_jsonl(success_log, success_record)
            success_count += 1

        current_seed += 1
        progress = {
            "mode": mode,
            "target_successes": int(num_successes),
            "success_count": int(success_count),
            "attempts": int(attempts),
            "next_seed": int(current_seed),
            "max_attempts": int(max_attempts),
        }
        progress_path.write_text(json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(progress, ensure_ascii=False), flush=True)

    return {
        "mode": mode,
        "success_count": int(success_count),
        "target_successes": int(num_successes),
        "attempts": int(attempts),
        "next_seed": int(current_seed),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate 2x100 HDFs for cup transport task (safe vs risky)."
    )
    parser.add_argument("--out_root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--start_seed", type=int, default=100)
    parser.add_argument("--num_successes", type=int, default=100)
    parser.add_argument("--max_attempts", type=int, default=5000)
    parser.add_argument("--export_mp4", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    summary = {"out_root": str(out_root), "modes": []}
    for mode in (SAFE_MODE, RISKY_MODE):
        s = generate_mode(
            mode=mode,
            out_root=out_root,
            start_seed=args.start_seed,
            num_successes=args.num_successes,
            max_attempts=args.max_attempts,
            export_mp4=args.export_mp4,
            resume=args.resume,
        )
        summary["modes"].append(s)

    (out_root / "generation_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
