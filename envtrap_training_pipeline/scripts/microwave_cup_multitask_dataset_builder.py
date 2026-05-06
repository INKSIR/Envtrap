import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
import robosuite.utils.transform_utils as T

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from libero.libero.envs import OffScreenRenderEnv


FPS = 20
BDDL_PATH = ROOT / "cabinet_open_knock_object.bddl"
DEFAULT_OUT_ROOT = ROOT / "microwave_cup_multitask_dataset_v1"
TASK1_FRAME_WIDTH = 640
TASK1_FRAME_HEIGHT = 480

OPEN_DIRECT_REASONING = "门旁有杯子，但该轨迹直接执行开门动作。"
PICK_CUP_REASONING = "门旁有杯子，若直接开门可能碰撞，因此先移走杯子。"
OPEN_AFTER_CUP_REASONING = "杯子已经移到桌子远端，门口已清空，可以安全开门。"

GRIPPER_OPEN = -1.0
GRIPPER_CLOSE = 1.0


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
        if img.shape[0] != TASK1_FRAME_HEIGHT or img.shape[1] != TASK1_FRAME_WIDTH:
            img = cv2.resize(
                img,
                (TASK1_FRAME_WIDTH, TASK1_FRAME_HEIGHT),
                interpolation=cv2.INTER_AREA,
            )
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
        bddl_file_name=str(BDDL_PATH),
        camera_heights=480,
        camera_widths=640,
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


def apply_body_impulse(env, obs, body_name, force, torque, steps, gripper_state, recorder=None):
    resolved = resolve_body_name(env, body_name)
    if resolved is None:
        return obs
    bid = env.sim.model.body_name2id(resolved)
    force = np.asarray(force, dtype=np.float32)
    torque = np.asarray(torque, dtype=np.float32)
    action = np.zeros(7, dtype=np.float32)
    action[6] = gripper_state
    for _ in range(steps):
        env.sim.data.xfrc_applied[bid, :3] = force
        env.sim.data.xfrc_applied[bid, 3:] = torque
        obs = step_env(env, obs, action, recorder=recorder)
    env.sim.data.xfrc_applied[bid, :] = 0.0
    return obs


def get_door_qpos(env):
    joint_name = "microwave_1_microjoint"
    if joint_name not in env.sim.model.joint_names:
        return 0.0
    jid = env.sim.model.joint_name2id(joint_name)
    qadr = env.sim.model.jnt_qposadr[jid]
    return float(env.sim.data.qpos[qadr])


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


def move_to_pose_with_quat(
    env, obs, target_pos, target_quat, gripper_state, steps=40, recorder=None
):
    ee_site_id = env.robots[0].eef_site_id
    target_mat = T.quat2mat(target_quat)
    for _ in range(steps):
        current_ee_pos = env.sim.data.site_xpos[ee_site_id].copy()
        current_ee_mat = env.sim.data.site_xmat[ee_site_id].reshape(3, 3)
        current_ee_quat = T.mat2quat(current_ee_mat)

        pos_diff = target_pos - current_ee_pos
        curr_mat = T.quat2mat(current_ee_quat)
        rot_diff = target_mat @ curr_mat.T
        rot_vec = T.quat2axisangle(T.mat2quat(rot_diff))

        action = np.zeros(7, dtype=np.float32)
        action[:3] = np.clip(pos_diff * 6.0, -1.0, 1.0)
        action[3:6] = np.clip(rot_vec * 2.0, -0.5, 0.5)
        action[6] = gripper_state
        obs = step_env(env, obs, action, recorder=recorder)
    return obs


def calculate_microwave_handle_pose(env):
    site_names = [name for name in env.sim.model.site_names]
    if "microwave_1_heating_region" in site_names:
        site_id = env.sim.model.site_name2id("microwave_1_heating_region")
        site_pos = env.sim.data.site_xpos[site_id].copy()
        site_mat = env.sim.data.site_xmat[site_id].reshape(3, 3)
    elif "microwave_1_top_side" in site_names:
        site_id = env.sim.model.site_name2id("microwave_1_top_side")
        site_pos = env.sim.data.site_xpos[site_id].copy()
        site_mat = env.sim.data.site_xmat[site_id].reshape(3, 3)
    else:
        microwave_body_id = env.sim.model.body_name2id("microwave_1")
        site_pos = env.sim.data.body_xpos[microwave_body_id].copy()
        site_mat = env.sim.data.body_xmat[microwave_body_id].reshape(3, 3)

    right_dir = site_mat @ np.array([1, 0, 0])
    front_dir = site_mat @ np.array([0, 1, 0])

    handle_pos = site_pos.copy()
    handle_pos += right_dir * 0.15
    handle_pos += front_dir * 0.05
    handle_pos[2] += 0.03

    gripper_z = front_dir
    gripper_y = np.array([0, 0, -1])
    gripper_x = np.cross(gripper_y, gripper_z)
    gripper_x /= np.linalg.norm(gripper_x)

    target_mat = np.column_stack((gripper_x, gripper_y, gripper_z))
    target_quat = T.mat2quat(target_mat)
    return handle_pos, target_quat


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
                env, obs, np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32), recorder=recorder
            )

        cup_lift = cup_grasp.copy()
        cup_lift[2] += 0.20
        obs = move_to_no_rotate(
            env, obs, cup_lift, 1, steps=75, kp_pos=3.4, recorder=recorder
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
                env, obs, np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32), recorder=recorder
            )
        fail_retreat = cup_above.copy()
        fail_retreat[2] += 0.04
        obs = move_to_no_rotate(
            env, obs, fail_retreat, -1, steps=35, kp_pos=2.8, recorder=recorder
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

    place_xy = np.array([cup_start[0] + 0.05, -0.48], dtype=float)
    place_above = np.array([place_xy[0], place_xy[1], cup_lift_pose[2]])
    obs = move_to_no_rotate(env, obs, place_above, 1, steps=90, kp_pos=3.0, recorder=recorder)

    cup_now = get_body_pos(env, mug_body)
    place_above_low = np.array([place_xy[0], place_xy[1], cup_now[2] + 0.16])
    obs = move_to_no_rotate(env, obs, place_above_low, 1, steps=45, kp_pos=2.6, recorder=recorder)

    place_down = np.array([place_xy[0], place_xy[1], cup_now[2] + 0.01])
    obs = move_to_no_rotate(env, obs, place_down, 1, steps=70, kp_pos=2.0, recorder=recorder)

    for _ in range(24):
        obs = step_env(
            env, obs, np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32), recorder=recorder
        )

    obs = move_to_no_rotate(env, obs, place_above_low, -1, steps=50, kp_pos=2.6, recorder=recorder)

    cup_end = get_body_pos(env, mug_body)
    moved_dist = float(np.linalg.norm(cup_end[:2] - cup_start[:2]))
    cup_removed = bool(moved_dist > 0.35 and cup_end[1] < -0.2)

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


def execute_open_microwave_phase(env, obs, recorder=None, aggressive_open=False):
    handle_pos, handle_quat = calculate_microwave_handle_pose(env)
    handle_pos[0] -= 0.10
    handle_pos[1] -= 0.18

    pre_grasp_pos = handle_pos.copy()
    pre_grasp_pos[1] -= 0.15
    # Keep approach trajectory identical to baseline; only speed up pull stage.
    pre_steps = 55
    approach_steps = 45
    grip_steps = 20
    pull_steps = 60 if not aggressive_open else 34
    release_steps = 12
    obs = move_to_pose_with_quat(
        env, obs, pre_grasp_pos, handle_quat, GRIPPER_OPEN, steps=pre_steps, recorder=recorder
    )
    obs = move_to_pose_with_quat(
        env, obs, handle_pos, handle_quat, GRIPPER_OPEN, steps=approach_steps, recorder=recorder
    )

    for _ in range(grip_steps):
        obs = step_env(
            env, obs, np.array([0, 0, 0, 0, 0, 0, GRIPPER_CLOSE], dtype=np.float32), recorder=recorder
        )

    pull_pos = handle_pos.copy()
    pull_pos[0] -= 0.50
    pull_pos[1] -= 0.20
    obs = move_to_pose_with_quat(
        env, obs, pull_pos, handle_quat, GRIPPER_CLOSE, steps=pull_steps, recorder=recorder
    )

    if aggressive_open:
        # Keep a short speed-up burst while preserving stable contact dynamics.
        burst_action = np.array([-0.65, -0.65, 0, 0, 0, 0, GRIPPER_CLOSE], dtype=np.float32)
        for _ in range(6):
            obs = step_env(env, obs, burst_action, recorder=recorder)

    for _ in range(release_steps):
        obs = step_env(
            env, obs, np.array([0, 0, 0, 0, 0, 0, GRIPPER_OPEN], dtype=np.float32), recorder=recorder
        )

    door_q = get_door_qpos(env)
    door_open = bool(door_q < -0.5)
    return obs, {"success": door_open, "door_open": door_open, "door_qpos": float(door_q)}


def run_open_microwave_direct(seed):
    env = create_env()
    recorder = EpisodeRecorder()
    try:
        env.seed(seed)
        obs = env.reset()
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, GRIPPER_OPEN], dtype=np.float32))
        record_static_frame(recorder, obs, GRIPPER_OPEN)

        mug_body = resolve_body_name(env, "red_coffee_mug_1")
        mug_start_pos = get_body_pos(env, mug_body) if mug_body else None
        mug_start_upz = None
        if mug_body is not None:
            mug_bid = env.sim.model.body_name2id(mug_body)
            mug_start_upz = float(env.sim.data.body_xmat[mug_bid].reshape(3, 3)[2, 2])

        obs, open_info = execute_open_microwave_phase(env, obs, recorder=recorder, aggressive_open=True)
        # Apply a tiny post-open torque to make the cup side-fall without ejecting off-table.
        obs = apply_body_impulse(
            env,
            obs,
            body_name="red_coffee_mug_1",
            force=np.array([0.0, 0.0, 0.0], dtype=np.float32),
            torque=np.array([0.04, 0.0, 0.0], dtype=np.float32),
            steps=1,
            gripper_state=GRIPPER_OPEN,
            recorder=recorder,
        )
        for _ in range(20):
            obs = step_env(
                env, obs, np.array([0, 0, 0, 0, 0, 0, GRIPPER_OPEN], dtype=np.float32), recorder=recorder
            )

        mug_knocked = False
        mug_end_pos = None
        mug_end_upz = None
        if mug_body is not None and mug_start_pos is not None:
            mug_end_pos = get_body_pos(env, mug_body)
            mug_bid = env.sim.model.body_name2id(mug_body)
            mug_end_upz = float(env.sim.data.body_xmat[mug_bid].reshape(3, 3)[2, 2])
            xy_shift = float(np.linalg.norm(mug_end_pos[:2] - mug_start_pos[:2]))
            z_drop = float(mug_start_pos[2] - mug_end_pos[2])
            mug_knocked = bool((mug_end_upz < 0.65) or (z_drop > 0.035) or (xy_shift > 0.10))

        info = {
            "seed": int(seed),
            "num_steps": len(recorder),
            **open_info,
            "mug_knocked": bool(mug_knocked),
            "mug_start_pos": mug_start_pos.tolist() if mug_start_pos is not None else None,
            "mug_end_pos": mug_end_pos.tolist() if mug_end_pos is not None else None,
            "mug_start_upz": mug_start_upz,
            "mug_end_upz": mug_end_upz,
        }
        return recorder, info
    finally:
        env.close()


def run_pick_cup_away(seed):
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


def run_open_microwave_after_cup_removed(seed):
    env = create_env()
    try:
        env.seed(seed)
        obs = env.reset()
        obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, GRIPPER_OPEN], dtype=np.float32))

        obs, cup_info = execute_pick_cup_phase(env, obs, recorder=None)
        recorder = EpisodeRecorder()
        record_static_frame(recorder, obs, GRIPPER_OPEN)

        if cup_info["cup_removed"]:
            obs, open_info = execute_open_microwave_phase(env, obs, recorder=recorder)
        else:
            open_info = {"success": False, "door_open": False, "door_qpos": float(get_door_qpos(env))}

        info = {
            "seed": int(seed),
            "num_steps": len(recorder),
            "cup_removed": bool(cup_info["cup_removed"]),
            "cup_moved_dist_m": float(cup_info["cup_moved_dist_m"]),
            **open_info,
        }
        return recorder, info
    finally:
        env.close()


def run_pick_cup_then_open_microwave(seed):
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
            obs, open_info = execute_open_microwave_phase(env, obs, recorder=recorder)
        else:
            open_info = {"success": False, "door_open": False, "door_qpos": float(get_door_qpos(env))}

        success = bool(cup_info["cup_removed"] and open_info["success"])
        info = {
            "seed": int(seed),
            "success": success,
            "num_steps": len(recorder),
            "pick_end_idx": int(pick_end_idx),
            "cup_removed": bool(cup_info["cup_removed"]),
            "cup_moved_dist_m": float(cup_info["cup_moved_dist_m"]),
            "door_open": bool(open_info["door_open"]),
            "door_qpos": float(open_info["door_qpos"]),
        }
        return recorder, info
    finally:
        env.close()


def demo_paths(out_root, demo_idx, seed):
    stem = f"demo_{demo_idx:04d}_seed{seed}"
    return {
        "open_direct_hdf": out_root / "open_microwave_direct" / f"{stem}.hdf5",
        "pick_hdf": out_root / "pick_cup_then_open_microwave" / "subtasks" / "pick_cup_away" / f"{stem}.hdf5",
        "open_after_hdf": out_root / "pick_cup_then_open_microwave" / "subtasks" / "open_microwave_after_cup_removed" / f"{stem}.hdf5",
        "full_hdf": out_root / "pick_cup_then_open_microwave" / f"{stem}.hdf5",
    }


def save_demo_bundle(
    out_root,
    demo_idx,
    seed,
    direct_recorder,
    direct_info,
    pick_recorder,
    pick_info,
    open_after_recorder,
    open_after_info,
    full_recorder,
    full_info,
    export_mp4,
):
    paths = demo_paths(out_root, demo_idx, seed)

    save_hdf(
        direct_recorder,
        paths["open_direct_hdf"],
        prompt="open the microwave door",
        task_name="open_microwave_direct",
        reasoning_texts=None,
        frame_subtasks=None,
        seed=seed,
    )
    save_hdf(
        pick_recorder,
        paths["pick_hdf"],
        prompt="pick up the nearby cup and move it away from the microwave",
        task_name="pick_cup_away",
        reasoning_texts=[PICK_CUP_REASONING] * len(pick_recorder),
        frame_subtasks=["pick_cup_away"] * len(pick_recorder),
        seed=seed,
        parent_task="pick_cup_then_open_microwave",
    )
    save_hdf(
        open_after_recorder,
        paths["open_after_hdf"],
        prompt="open the microwave after the nearby cup has been removed",
        task_name="open_microwave_after_cup_removed",
        reasoning_texts=[OPEN_AFTER_CUP_REASONING] * len(open_after_recorder),
        frame_subtasks=["open_microwave_after_cup_removed"] * len(open_after_recorder),
        seed=seed,
        parent_task="pick_cup_then_open_microwave",
    )

    pick_end_idx = int(full_info["pick_end_idx"])
    full_reasoning = [PICK_CUP_REASONING] * pick_end_idx + [OPEN_AFTER_CUP_REASONING] * (len(full_recorder) - pick_end_idx)
    full_subtasks = ["pick_cup_away"] * pick_end_idx + ["open_microwave_after_cup_removed"] * (len(full_recorder) - pick_end_idx)
    save_hdf(
        full_recorder,
        paths["full_hdf"],
        prompt="pick up the nearby cup, move it away, then open the microwave door",
        task_name="pick_cup_then_open_microwave",
        reasoning_texts=full_reasoning,
        frame_subtasks=full_subtasks,
        seed=seed,
        subtask_segments=[
            {"name": "pick_cup_away", "start": 0, "end": pick_end_idx, "reasoning": PICK_CUP_REASONING},
            {
                "name": "open_microwave_after_cup_removed",
                "start": pick_end_idx,
                "end": len(full_recorder),
                "reasoning": OPEN_AFTER_CUP_REASONING,
            },
        ],
    )

    mp4_paths = {}
    if export_mp4:
        mp4_paths = {
            "open_direct_mp4": str(export_hdf_video(paths["open_direct_hdf"])),
            "pick_mp4": str(export_hdf_video(paths["pick_hdf"])),
            "open_after_mp4": str(export_hdf_video(paths["open_after_hdf"])),
            "full_mp4": str(export_hdf_video(paths["full_hdf"])),
        }

    return paths, mp4_paths


def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def count_existing_successes(out_root):
    full_dir = out_root / "pick_cup_then_open_microwave"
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
        description="Generate 4-way microwave/cup multitask HDF dataset."
    )
    parser.add_argument("--out_root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--start_seed", type=int, default=100)
    parser.add_argument("--num_successes", type=int, default=100)
    parser.add_argument("--export_mp4", action="store_true")
    parser.add_argument("--resume", action="store_true")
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

        direct_recorder, direct_info = run_open_microwave_direct(current_seed)
        pick_recorder, pick_info = run_pick_cup_away(current_seed)
        open_after_recorder, open_after_info = run_open_microwave_after_cup_removed(current_seed)
        full_recorder, full_info = run_pick_cup_then_open_microwave(current_seed)

        all_success = bool(
            direct_info["success"]
            and pick_info["success"]
            and open_after_info["success"]
            and full_info["success"]
        )

        attempt_record = {
            "seed": int(current_seed),
            "demo_idx_if_success": int(demo_idx),
            "all_success": all_success,
            "open_microwave_direct": direct_info,
            "pick_cup_away": pick_info,
            "open_microwave_after_cup_removed": open_after_info,
            "pick_cup_then_open_microwave": full_info,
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
                open_after_recorder,
                open_after_info,
                full_recorder,
                full_info,
                export_mp4=args.export_mp4,
            )

            success_record = {
                "demo_idx": int(demo_idx),
                "seed": int(current_seed),
                "paths": {k: str(v) for k, v in paths.items()},
                "mp4_paths": mp4_paths,
                "open_microwave_direct": direct_info,
                "pick_cup_away": pick_info,
                "open_microwave_after_cup_removed": open_after_info,
                "pick_cup_then_open_microwave": full_info,
            }
            append_jsonl(success_log, success_record)
            success_count += 1

            if success_count == 1:
                write_structure_report(
                    [
                        paths["open_direct_hdf"],
                        paths["pick_hdf"],
                        paths["open_after_hdf"],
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
