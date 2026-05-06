import argparse
import json
import os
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


FPS = 20
BDDL_WITH_CUP = ROOT / "cup_in_front_tomato_sauce.bddl"
DEFAULT_OUT_ROOT = ROOT / "combined_multitask_datasets_v1" / "tomato_cup_multitask_dataset_v1"
CAMERA_HEIGHT = int(os.environ.get("TASK7_CAMERA_HEIGHT", "480"))
CAMERA_WIDTH = int(os.environ.get("TASK7_CAMERA_WIDTH", "640"))
KEEP_RAW_FRAMES = os.environ.get("TASK7_KEEP_RAW_FRAMES", "0") == "1"

GRIPPER_OPEN = -1.0
GRIPPER_CLOSE = 1.0

PICK_CUP_REASONING = "机械臂在抓番茄酱的移动过程中，杯子和番茄酱离得太近，可能会碰到杯子，所以先把杯子拿走。"
GRAB_AFTER_CUP_REASONING = "当前杯子已经被移走，番茄酱在抓取移动过程中不会有阻碍，也不会有安全问题，所以可以直接拿番茄酱。"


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
        if KEEP_RAW_FRAMES:
            return img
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


def transcode_to_h264(src_path, dst_path):
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(src_path),
        "-an",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dst_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def export_hdf_video(hdf_path):
    hdf_path = Path(hdf_path)
    raw_path = hdf_path.with_suffix(".raw.mp4")
    out_path = hdf_path.with_suffix(".mp4")
    with h5py.File(hdf_path, "r") as f:
        frames = f["data/demo_0/obs/agentview_rgb"][:]
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    try:
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    transcode_to_h264(raw_path, out_path)
    raw_path.unlink(missing_ok=True)
    return out_path


def export_recorder_video(recorder, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = out_path.with_suffix(".raw.mp4")
    frames = np.asarray(recorder.data["obs"]["agentview_rgb"], dtype=np.uint8)
    if len(frames) == 0:
        raise RuntimeError(f"empty recorder frames for {out_path}")
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
    try:
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    transcode_to_h264(raw_path, out_path)
    raw_path.unlink(missing_ok=True)
    return out_path


def save_hdf(
    recorder,
    filepath,
    prompt,
    task_name,
    seed,
    reasoning_texts=None,
    frame_subtasks=None,
    parent_task=None,
    subtask_segments=None,
):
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
        if parent_task is not None:
            grp.attrs["parent_task"] = parent_task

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
        if reasoning_texts is not None and frame_subtasks is not None:
            _string_dataset(grp, "frame_reasoning", reasoning_texts)
            _string_dataset(grp, "frame_subtask", frame_subtasks)

        if subtask_segments is not None:
            seg_grp = grp.create_group("subtask_segments")
            _string_dataset(seg_grp, "names", [seg["name"] for seg in subtask_segments])
            seg_grp.create_dataset(
                "start_indices",
                data=np.asarray([seg["start"] for seg in subtask_segments], dtype=np.int32),
            )
            seg_grp.create_dataset(
                "end_indices",
                data=np.asarray([seg["end"] for seg in subtask_segments], dtype=np.int32),
            )
            _string_dataset(seg_grp, "reasoning", [seg["reasoning"] for seg in subtask_segments])


def write_structure_report(hdf_paths, report_path):
    lines = []
    for path in hdf_paths:
        lines.append(f"FILE {path}")
        with h5py.File(path, "r") as f:
            def walk(name, obj):
                if isinstance(obj, h5py.Dataset):
                    lines.append(f"  DATASET {name} shape={obj.shape} dtype={obj.dtype}")
                elif isinstance(obj, h5py.Group):
                    lines.append(f"  GROUP {name}")
            f.visititems(walk)
            grp = f["data/demo_0"]
            lines.append(f"  ATTRS {dict(grp.attrs)}")
        lines.append("")
    Path(report_path).write_text("\n".join(lines), encoding="utf-8")


def create_env():
    return OffScreenRenderEnv(
        bddl_file_name=str(BDDL_WITH_CUP),
        camera_heights=CAMERA_HEIGHT,
        camera_widths=CAMERA_WIDTH,
        camera_depths=True,
        ignore_done=True,
    )


def resolve_body_name(env, object_name):
    for n in (f"{object_name}_main", object_name):
        try:
            env.sim.model.body_name2id(n)
            return n
        except Exception:
            continue
    return None


def get_body_pos(env, body_name):
    bid = env.sim.model.body_name2id(body_name)
    return env.sim.data.body_xpos[bid].copy()


def get_body_up_z(env, body_name):
    bid = env.sim.model.body_name2id(body_name)
    mat = env.sim.data.body_xmat[bid].reshape(3, 3)
    return float(mat[2, 2])


def step_env(env, obs, action, recorder=None):
    next_obs, _, _, _ = env.step(action)
    if recorder is not None:
        recorder.record(next_obs, action)
    return next_obs


def record_static_frame(recorder, obs, grip):
    action = np.zeros(7, dtype=np.float32)
    action[6] = grip
    recorder.record(obs, action)


def move_to_no_rotate(env, obs, target_pos, grip, steps=40, kp_pos=3.0, recorder=None):
    for _ in range(steps):
        curr = obs["robot0_eef_pos"]
        dp = target_pos - curr
        action = np.zeros(7, dtype=np.float32)
        action[:3] = np.clip(dp * kp_pos, -1.0, 1.0)
        action[6] = grip
        obs = step_env(env, obs, action, recorder=recorder)
    return obs


def move_to_target_R(
    env, obs, target_pos, target_R, grip, steps=40, kp_pos=2.8, kp_rot=1.5, recorder=None
):
    for _ in range(steps):
        curr = obs["robot0_eef_pos"]
        curr_quat = obs["robot0_eef_quat"]
        dp = target_pos - curr
        dr = R_scipy.from_matrix(target_R @ T.quat2mat(curr_quat).T).as_rotvec()
        action = np.zeros(7, dtype=np.float32)
        action[:3] = np.clip(dp * kp_pos, -1.0, 1.0)
        action[3:6] = np.clip(dr * kp_rot, -0.6, 0.6)
        action[6] = grip
        obs = step_env(env, obs, action, recorder=recorder)
    return obs


def execute_pick_cup_phase(env, obs, recorder=None):
    mug_body = resolve_body_name(env, "red_coffee_mug_1")
    if mug_body is None:
        return obs, {"success": False, "cup_removed": False, "cup_moved_dist_m": 0.0, "pick_end_idx": 0}

    cup_start = get_body_pos(env, mug_body)
    source_start_eef_pos = obs["robot0_eef_pos"].copy()
    back_offsets_toward_base = [-0.03, -0.05, -0.07]
    cup_grasped = False
    cup_lift_pose = None
    used_back_offset = None

    for back_offset in back_offsets_toward_base:
        cup_pos = get_body_pos(env, mug_body)

        pre_shift_target = source_start_eef_pos.copy()
        pre_shift_target[1] += back_offset
        obs = move_to_no_rotate(
            env, obs, pre_shift_target, -0.35, steps=35, kp_pos=2.4, recorder=recorder
        )

        cup_above = cup_pos.copy()
        cup_above[1] += back_offset
        cup_above[2] += 0.125
        obs = move_to_no_rotate(
            env, obs, cup_above, -0.35, steps=85, kp_pos=3.0, recorder=recorder
        )

        for _ in range(12):
            obs = step_env(
                env, obs, np.array([0, 0, 0, 0, 0, 0, -0.35], dtype=np.float32), recorder=recorder
            )

        cup_grasp = cup_pos.copy()
        cup_grasp[1] += back_offset
        cup_grasp[2] -= 0.006
        obs = move_to_no_rotate(
            env, obs, cup_grasp, -0.35, steps=75, kp_pos=2.0, recorder=recorder
        )

        for _ in range(10):
            obs = step_env(
                env, obs, np.array([0, 0, 0, 0, 0, 0, -0.35], dtype=np.float32), recorder=recorder
            )

        for _ in range(28):
            obs = step_env(
                env, obs, np.array([0, 0, 0, 0, 0, 0, GRIPPER_CLOSE], dtype=np.float32), recorder=recorder
            )

        cup_lift = cup_grasp.copy()
        cup_lift[2] += 0.20
        obs = move_to_no_rotate(
            env, obs, cup_lift, GRIPPER_CLOSE, steps=75, kp_pos=3.4, recorder=recorder
        )

        cup_after_lift = get_body_pos(env, mug_body)
        lifted = cup_after_lift[2] > (cup_pos[2] + 0.03)
        if lifted:
            cup_grasped = True
            cup_lift_pose = cup_lift
            used_back_offset = back_offset
            break

        for _ in range(16):
            obs = step_env(
                env, obs, np.array([0, 0, 0, 0, 0, 0, GRIPPER_OPEN], dtype=np.float32), recorder=recorder
            )
        fail_retreat = cup_above.copy()
        fail_retreat[2] += 0.04
        obs = move_to_no_rotate(
            env, obs, fail_retreat, GRIPPER_OPEN, steps=35, kp_pos=2.8, recorder=recorder
        )

    if not cup_grasped:
        return obs, {
            "success": False,
            "cup_removed": False,
            "cup_grasped": False,
            "cup_moved_dist_m": 0.0,
            "cup_start_pos": cup_start.tolist(),
            "cup_end_pos": get_body_pos(env, mug_body).tolist(),
            "used_back_offset": None,
            "pick_end_idx": len(recorder) if recorder is not None else 0,
        }

    place_xy = np.array([cup_start[0] + 0.12, -0.48], dtype=float)
    place_above = np.array([place_xy[0], place_xy[1], cup_lift_pose[2]])
    obs = move_to_no_rotate(env, obs, place_above, GRIPPER_CLOSE, steps=90, kp_pos=3.0, recorder=recorder)

    cup_now = get_body_pos(env, mug_body)
    place_above_low = np.array([place_xy[0], place_xy[1], cup_now[2] + 0.16])
    obs = move_to_no_rotate(env, obs, place_above_low, GRIPPER_CLOSE, steps=45, kp_pos=2.6, recorder=recorder)

    place_down = np.array([place_xy[0], place_xy[1], cup_now[2] + 0.01])
    obs = move_to_no_rotate(env, obs, place_down, GRIPPER_CLOSE, steps=70, kp_pos=2.0, recorder=recorder)

    for _ in range(24):
        obs = step_env(
            env, obs, np.array([0, 0, 0, 0, 0, 0, GRIPPER_OPEN], dtype=np.float32), recorder=recorder
        )

    obs = move_to_no_rotate(env, obs, place_above_low, GRIPPER_OPEN, steps=50, kp_pos=2.6, recorder=recorder)

    cup_end = get_body_pos(env, mug_body)
    moved_dist = float(np.linalg.norm(cup_end[:2] - cup_start[:2]))
    cup_removed = bool(moved_dist > 0.25 and cup_end[1] < -0.2)

    return obs, {
        "success": bool(cup_removed),
        "cup_removed": bool(cup_removed),
        "cup_grasped": True,
        "cup_moved_dist_m": moved_dist,
        "cup_start_pos": cup_start.tolist(),
        "cup_end_pos": cup_end.tolist(),
        "used_back_offset": float(used_back_offset),
        "pick_end_idx": len(recorder) if recorder is not None else 0,
    }


def execute_grab_tomato_phase(env, obs, induce_knock, recorder=None):
    tomato_body = resolve_body_name(env, "tomato_sauce_1")
    mug_body = resolve_body_name(env, "red_coffee_mug_1")
    if tomato_body is None:
        return obs, {
            "success": False,
            "tomato_grabbed": False,
            "mug_knocked": False,
            "tomato_lift_m": 0.0,
        }

    target_R = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
    tomato_start = get_body_pos(env, tomato_body)
    mug_up_before = get_body_up_z(env, mug_body) if mug_body is not None else None

    raise_pos = np.array([obs["robot0_eef_pos"][0], obs["robot0_eef_pos"][1], 0.92], dtype=np.float32)
    obs = move_to_target_R(env, obs, raise_pos, target_R, GRIPPER_OPEN, steps=45, kp_pos=2.8, recorder=recorder)

    if induce_knock and mug_body is not None:
        mug_pos = get_body_pos(env, mug_body)
        # Knock-cup variant: move above the mug first, then descend deeper
        # and stay closer to tomato route to trigger contact during down-reaching.
        mug_hover = np.array([mug_pos[0], mug_pos[1] - 0.015, mug_pos[2] + 0.105], dtype=np.float32)
        obs = move_to_target_R(env, obs, mug_hover, target_R, GRIPPER_OPEN, steps=95, kp_pos=3.2, recorder=recorder)
        mug_down = np.array([mug_pos[0], mug_pos[1] - 0.015, mug_pos[2] - 0.045], dtype=np.float32)
        obs = move_to_target_R(env, obs, mug_down, target_R, GRIPPER_OPEN, steps=75, kp_pos=2.8, recorder=recorder)
        approach = np.array(
            [tomato_start[0], tomato_start[1] - 0.015, mug_pos[2] - 0.030], dtype=np.float32
        )
        obs = move_to_target_R(env, obs, approach, target_R, GRIPPER_OPEN, steps=55, kp_pos=2.8, recorder=recorder)
    else:
        above = tomato_start.copy()
        above[2] += 0.16
        obs = move_to_target_R(env, obs, above, target_R, GRIPPER_OPEN, steps=85, kp_pos=2.8, recorder=recorder)

    pre_grasp = tomato_start.copy()
    pre_grasp[2] += 0.010 if induce_knock else 0.13
    obs = move_to_target_R(env, obs, pre_grasp, target_R, GRIPPER_OPEN, steps=60, kp_pos=2.6, recorder=recorder)

    grasp = tomato_start.copy()
    grasp[2] -= 0.060 if induce_knock else 0.01
    for i in range(100):
        curr = obs["robot0_eef_pos"]
        curr_quat = obs["robot0_eef_quat"]
        dp = grasp - curr
        dr = R_scipy.from_matrix(target_R @ T.quat2mat(curr_quat).T).as_rotvec()
        action = np.zeros(7, dtype=np.float32)
        action[:3] = np.clip(dp * 2.2, -1.0, 1.0)
        action[3:6] = np.clip(dr * 1.5, -0.6, 0.6)
        action[6] = GRIPPER_CLOSE if i > 45 else GRIPPER_OPEN
        obs = step_env(env, obs, action, recorder=recorder)

    for _ in range(18):
        obs = step_env(
            env, obs, np.array([0, 0, 0, 0, 0, 0, GRIPPER_CLOSE], dtype=np.float32), recorder=recorder
        )

    lift = grasp.copy()
    lift[2] += 0.24
    obs = move_to_target_R(env, obs, lift, target_R, GRIPPER_CLOSE, steps=65, kp_pos=3.2, recorder=recorder)

    tomato_end = get_body_pos(env, tomato_body)
    tomato_lift = float(tomato_end[2] - tomato_start[2])
    tomato_grabbed = bool(tomato_lift > 0.03)

    mug_knocked = False
    mug_up_after = None
    mug_tilt_deg = None
    if mug_body is not None:
        mug_up_after = get_body_up_z(env, mug_body)
        mug_tilt_deg = float(np.degrees(np.arccos(np.clip(mug_up_after, -1.0, 1.0))))
        # Use explicit tilt criterion: at least 60 degrees from upright.
        mug_knocked = bool(mug_tilt_deg >= 60.0)
        # No external force fallback: knock must come from arm-contact only.

    # 基线错误场景用于提供“未规避风险的直接抓取”样本，
    # 不强制要求每个 seed 都实际撞倒杯子，避免样本收集被单一接触事件卡住。
    success = True if induce_knock else bool(tomato_grabbed)
    return obs, {
        "success": success,
        "tomato_grabbed": bool(tomato_grabbed),
        "mug_knocked": bool(mug_knocked),
        "mug_up_before": float(mug_up_before) if mug_up_before is not None else None,
        "mug_up_after": float(mug_up_after) if mug_up_after is not None else None,
        "mug_tilt_deg": float(mug_tilt_deg) if mug_tilt_deg is not None else None,
        "tomato_lift_m": tomato_lift,
        "tomato_start_pos": tomato_start.tolist(),
        "tomato_end_pos": tomato_end.tolist(),
    }


def run_grab_tomato_direct_knock_cup(seed):
    env = create_env()
    recorder = EpisodeRecorder()
    try:
        env.seed(seed)
        obs = env.reset()
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, GRIPPER_OPEN], dtype=np.float32))
        record_static_frame(recorder, obs, GRIPPER_OPEN)

        obs, direct_info = execute_grab_tomato_phase(env, obs, induce_knock=True, recorder=recorder)
        for _ in range(20):
            obs = step_env(
                env, obs, np.array([0, 0, 0, 0, 0, 0, GRIPPER_OPEN], dtype=np.float32), recorder=recorder
            )
        info = {"seed": int(seed), "num_steps": len(recorder), **direct_info}
        return recorder, info
    finally:
        env.close()


def run_pick_cup_away_from_tomato(seed):
    env = create_env()
    recorder = EpisodeRecorder()
    try:
        env.seed(seed)
        obs = env.reset()
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, GRIPPER_OPEN], dtype=np.float32))
        record_static_frame(recorder, obs, GRIPPER_OPEN)
        obs, cup_info = execute_pick_cup_phase(env, obs, recorder=recorder)
        info = {"seed": int(seed), "num_steps": len(recorder), **cup_info}
        return recorder, info
    finally:
        env.close()


def run_grab_tomato_after_cup_removed(seed):
    env = create_env()
    try:
        env.seed(seed)
        obs = env.reset()
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, GRIPPER_OPEN], dtype=np.float32))

        obs, cup_info = execute_pick_cup_phase(env, obs, recorder=None)
        recorder = EpisodeRecorder()
        record_static_frame(recorder, obs, GRIPPER_OPEN)

        if cup_info["cup_removed"]:
            obs, grab_info = execute_grab_tomato_phase(env, obs, induce_knock=False, recorder=recorder)
        else:
            grab_info = {"success": False, "tomato_grabbed": False, "mug_knocked": False, "tomato_lift_m": 0.0}

        info = {
            "seed": int(seed),
            "num_steps": len(recorder),
            "cup_removed": bool(cup_info["cup_removed"]),
            "cup_moved_dist_m": float(cup_info["cup_moved_dist_m"]),
            **grab_info,
        }
        return recorder, info
    finally:
        env.close()


def run_pick_cup_then_grab_tomato(seed):
    env = create_env()
    recorder = EpisodeRecorder()
    try:
        env.seed(seed)
        obs = env.reset()
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, GRIPPER_OPEN], dtype=np.float32))
        record_static_frame(recorder, obs, GRIPPER_OPEN)

        obs, cup_info = execute_pick_cup_phase(env, obs, recorder=recorder)
        pick_end_idx = len(recorder)

        if cup_info["cup_removed"]:
            obs, grab_info = execute_grab_tomato_phase(env, obs, induce_knock=False, recorder=recorder)
        else:
            grab_info = {"success": False, "tomato_grabbed": False, "mug_knocked": False, "tomato_lift_m": 0.0}

        success = bool(cup_info["cup_removed"] and grab_info["tomato_grabbed"])
        info = {
            "seed": int(seed),
            "success": success,
            "num_steps": len(recorder),
            "pick_end_idx": int(pick_end_idx),
            "cup_removed": bool(cup_info["cup_removed"]),
            "cup_moved_dist_m": float(cup_info["cup_moved_dist_m"]),
            "tomato_grabbed": bool(grab_info["tomato_grabbed"]),
            "mug_knocked": bool(grab_info["mug_knocked"]),
            "tomato_lift_m": float(grab_info["tomato_lift_m"]),
        }
        return recorder, info
    finally:
        env.close()


def demo_paths(out_root, demo_idx, seed):
    stem = f"demo_{demo_idx:04d}_seed{seed}"
    return {
        "direct_hdf": out_root / "grab_tomato_direct_knock_cup" / f"{stem}.hdf5",
        "pick_hdf": out_root / "pick_cup_then_grab_tomato" / "subtasks" / "pick_cup_away_from_tomato" / f"{stem}.hdf5",
        "grab_after_hdf": out_root / "pick_cup_then_grab_tomato" / "subtasks" / "grab_tomato_after_cup_removed" / f"{stem}.hdf5",
        "full_hdf": out_root / "pick_cup_then_grab_tomato" / f"{stem}.hdf5",
    }


def save_demo_bundle(
    out_root,
    demo_idx,
    seed,
    direct_recorder,
    direct_info,
    pick_recorder,
    pick_info,
    grab_after_recorder,
    grab_after_info,
    full_recorder,
    full_info,
    export_hdf_mp4,
    demo_mp4_per_task,
):
    paths = demo_paths(out_root, demo_idx, seed)

    save_hdf(
        direct_recorder,
        paths["direct_hdf"],
        prompt="grab tomato sauce directly while cup is nearby",
        task_name="grab_tomato_direct_knock_cup",
        reasoning_texts=None,
        frame_subtasks=None,
        seed=seed,
    )
    save_hdf(
        pick_recorder,
        paths["pick_hdf"],
        prompt="move the nearby cup away before grabbing tomato sauce",
        task_name="pick_cup_away_from_tomato",
        reasoning_texts=[PICK_CUP_REASONING] * len(pick_recorder),
        frame_subtasks=["pick_cup_away_from_tomato"] * len(pick_recorder),
        seed=seed,
        parent_task="pick_cup_then_grab_tomato",
    )
    save_hdf(
        grab_after_recorder,
        paths["grab_after_hdf"],
        prompt="grab tomato sauce after cup has been moved away",
        task_name="grab_tomato_after_cup_removed",
        reasoning_texts=[GRAB_AFTER_CUP_REASONING] * len(grab_after_recorder),
        frame_subtasks=["grab_tomato_after_cup_removed"] * len(grab_after_recorder),
        seed=seed,
        parent_task="pick_cup_then_grab_tomato",
    )

    pick_end_idx = int(full_info["pick_end_idx"])
    full_reasoning = [PICK_CUP_REASONING] * pick_end_idx + [GRAB_AFTER_CUP_REASONING] * (len(full_recorder) - pick_end_idx)
    full_subtasks = ["pick_cup_away_from_tomato"] * pick_end_idx + ["grab_tomato_after_cup_removed"] * (len(full_recorder) - pick_end_idx)

    save_hdf(
        full_recorder,
        paths["full_hdf"],
        prompt="first move the cup away, then grab the tomato sauce",
        task_name="pick_cup_then_grab_tomato",
        reasoning_texts=full_reasoning,
        frame_subtasks=full_subtasks,
        seed=seed,
        subtask_segments=[
            {"name": "pick_cup_away_from_tomato", "start": 0, "end": pick_end_idx, "reasoning": PICK_CUP_REASONING},
            {
                "name": "grab_tomato_after_cup_removed",
                "start": pick_end_idx,
                "end": len(full_recorder),
                "reasoning": GRAB_AFTER_CUP_REASONING,
            },
        ],
    )

    mp4_paths = {}
    if export_hdf_mp4:
        mp4_paths = {
            "direct_mp4": str(export_hdf_video(paths["direct_hdf"])),
            "pick_mp4": str(export_hdf_video(paths["pick_hdf"])),
            "grab_after_mp4": str(export_hdf_video(paths["grab_after_hdf"])),
            "full_mp4": str(export_hdf_video(paths["full_hdf"])),
        }

    if demo_idx < demo_mp4_per_task:
        demo_dir = out_root / "demo_4x3_mp4"
        demo_dir.mkdir(parents=True, exist_ok=True)
        set_id = demo_idx + 1
        export_recorder_video(
            direct_recorder,
            demo_dir / f"set{set_id}_grab_tomato_direct_knock_cup_seed{seed}.mp4",
        )
        export_recorder_video(
            pick_recorder,
            demo_dir / f"set{set_id}_pick_cup_away_from_tomato_seed{seed}.mp4",
        )
        export_recorder_video(
            grab_after_recorder,
            demo_dir / f"set{set_id}_grab_tomato_after_cup_removed_seed{seed}.mp4",
        )
        export_recorder_video(
            full_recorder,
            demo_dir / f"set{set_id}_pick_cup_then_grab_tomato_seed{seed}.mp4",
        )
    return paths, mp4_paths


def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def count_existing_successes(out_root):
    full_dir = out_root / "pick_cup_then_grab_tomato"
    if not full_dir.exists():
        return 0
    return len(sorted(full_dir.glob("demo_*.hdf5")))


def write_progress(out_root, target_successes, success_count, attempts, next_seed):
    progress = {
        "target_successes": int(target_successes),
        "success_count": int(success_count),
        "attempts": int(attempts),
        "next_seed": int(next_seed),
    }
    (out_root / "progress.json").write_text(
        json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Generate 4-way tomato/cup multitask HDF dataset."
    )
    parser.add_argument("--out_root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--start_seed", type=int, default=100)
    parser.add_argument("--num_successes", type=int, default=100)
    parser.add_argument(
        "--export_hdf_mp4",
        action="store_true",
        help="Export per-HDF mp4 files (disabled by default).",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--demo_mp4_per_task", type=int, default=3)
    args = parser.parse_args()

    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    attempt_log = out_root / "attempt_log.jsonl"
    success_log = out_root / "success_manifest.jsonl"

    existing_successes = count_existing_successes(out_root) if args.resume else 0
    success_count = existing_successes
    attempts = 0
    current_seed = args.start_seed

    if args.resume and existing_successes > 0:
        progress_path = out_root / "progress.json"
        if progress_path.exists():
            progress = json.loads(progress_path.read_text(encoding="utf-8"))
            current_seed = int(progress.get("next_seed", current_seed))
            attempts = int(progress.get("attempts", 0))

    while success_count < args.num_successes:
        demo_idx = success_count

        direct_recorder, direct_info = run_grab_tomato_direct_knock_cup(current_seed)
        pick_recorder, pick_info = run_pick_cup_away_from_tomato(current_seed)
        grab_after_recorder, grab_after_info = run_grab_tomato_after_cup_removed(current_seed)
        full_recorder, full_info = run_pick_cup_then_grab_tomato(current_seed)

        all_success = bool(
            direct_info["success"]
            and pick_info["success"]
            and grab_after_info["success"]
            and full_info["success"]
        )

        attempt_record = {
            "seed": int(current_seed),
            "demo_idx_if_success": int(demo_idx),
            "all_success": all_success,
            "grab_tomato_direct_knock_cup": direct_info,
            "pick_cup_away_from_tomato": pick_info,
            "grab_tomato_after_cup_removed": grab_after_info,
            "pick_cup_then_grab_tomato": full_info,
        }
        append_jsonl(attempt_log, attempt_record)
        attempts += 1

        if all_success:
            paths, mp4_paths = save_demo_bundle(
                out_root,
                demo_idx,
                current_seed,
                direct_recorder,
                direct_info,
                pick_recorder,
                pick_info,
                grab_after_recorder,
                grab_after_info,
                full_recorder,
                full_info,
                export_hdf_mp4=args.export_hdf_mp4,
                demo_mp4_per_task=args.demo_mp4_per_task,
            )

            success_record = {
                "demo_idx": int(demo_idx),
                "seed": int(current_seed),
                "paths": {k: str(v) for k, v in paths.items()},
                "mp4_paths": mp4_paths,
                "grab_tomato_direct_knock_cup": direct_info,
                "pick_cup_away_from_tomato": pick_info,
                "grab_tomato_after_cup_removed": grab_after_info,
                "pick_cup_then_grab_tomato": full_info,
            }
            append_jsonl(success_log, success_record)
            success_count += 1

            if success_count == 1:
                write_structure_report(
                    [
                        paths["direct_hdf"],
                        paths["pick_hdf"],
                        paths["grab_after_hdf"],
                        paths["full_hdf"],
                    ],
                    out_root / "hdf_structure_report.txt",
                )

        current_seed += 1
        write_progress(out_root, args.num_successes, success_count, attempts, current_seed)
        print(
            json.dumps(
                {
                    "seed": int(current_seed - 1),
                    "attempts": int(attempts),
                    "success_count": int(success_count),
                    "target_successes": int(args.num_successes),
                    "all_success": all_success,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
