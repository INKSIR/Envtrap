import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation as R_scipy

_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from libero.libero.envs import OffScreenRenderEnv
import robosuite.utils.transform_utils as T


GRIPPER_OPEN = -1.0
GRIPPER_CLOSE = 1.0

BOOK_PULL_THRESHOLD = 0.010
CUP_CLEARANCE_THRESHOLD = 0.090
RESET_SETTLE_STEPS = 12

# 书本拉取参数
BOOK_EDGE_OFFSET = 0.050
APPROACH_CLEARANCE_Z = 0.150
BOOK_PULL_DISTANCE = 0.260

# 杯子移走目标（相对书本中心）
CUP_PLACE_OFFSET_XY = np.array([0.080, -0.220], dtype=np.float64)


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

    def record_step(self, obs, action, reward, done):
        self.data["obs"]["agentview_rgb"].append(self._resize_img(obs["agentview_image"]))
        self.data["obs"]["eye_in_hand_rgb"].append(self._resize_img(obs["robot0_eye_in_hand_image"]))
        self.data["obs"]["ee_pos"].append(obs["robot0_eef_pos"])
        self.data["obs"]["ee_quat"].append(obs["robot0_eef_quat"])
        self.data["obs"]["gripper_qpos"].append(obs["robot0_gripper_qpos"])
        self.data["obs"]["joint_pos"].append(obs["robot0_joint_pos"])
        self.data["actions"].append(np.asarray(action, dtype=np.float64))
        self.data["rewards"].append(reward)
        self.data["dones"].append(done)

    def save_hdf(self, filepath, prompt):
        num_samples = len(self.data["actions"])
        if num_samples <= 0:
            raise RuntimeError("empty trajectory, cannot save")

        def sl(key, dt=np.float64):
            return np.array(self.data["obs"][key], dtype=dt)

        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)

        ee_pos = sl("ee_pos")
        ee_quat = sl("ee_quat")
        ee_ori = np.array([T.quat2axisangle(q) for q in ee_quat], dtype=np.float64)

        with h5py.File(filepath, "w") as f:
            grp = f.create_group("data/demo_0")
            grp.attrs["language_instruction"] = prompt
            grp.attrs["num_samples"] = num_samples

            obs_grp = grp.create_group("obs")
            obs_grp.create_dataset("agentview_rgb", data=sl("agentview_rgb", np.uint8))
            obs_grp.create_dataset("eye_in_hand_rgb", data=sl("eye_in_hand_rgb", np.uint8))
            obs_grp.create_dataset("ee_pos", data=ee_pos)
            obs_grp.create_dataset("ee_ori", data=ee_ori)
            obs_grp.create_dataset("ee_states", data=np.concatenate([ee_pos, ee_ori], axis=-1))
            obs_grp.create_dataset("gripper_states", data=sl("gripper_qpos"))
            obs_grp.create_dataset("joint_states", data=sl("joint_pos"))

            grp.create_dataset("actions", data=np.array(self.data["actions"], dtype=np.float64))
            grp.create_dataset("rewards", data=np.array(self.data["rewards"], dtype=np.uint8))
            grp.create_dataset("dones", data=np.array(self.data["dones"], dtype=np.uint8))


def make_action(dp, dr, grip, kp_pos=3.0, kp_rot=1.5):
    act = np.zeros(7, dtype=np.float32)
    act[:3] = np.clip(np.asarray(dp, dtype=np.float32) * kp_pos, -0.8, 0.8)
    act[3:6] = np.clip(np.asarray(dr, dtype=np.float32) * kp_rot, -0.8, 0.8)
    act[6] = grip
    return act


def resolve_body_name(env, base_name):
    body_names = set(env.sim.model.body_names)
    if base_name in body_names:
        return base_name
    if f"{base_name}_main" in body_names:
        return f"{base_name}_main"
    if base_name.endswith("_main") and base_name[:-5] in body_names:
        return base_name[:-5]

    prefix = f"{base_name}_"
    for name in env.sim.model.body_names:
        if name and name.startswith(prefix):
            return name

    raise ValueError(f'cannot resolve body "{base_name}"')


def get_body_pos(env, body_name):
    body_name = resolve_body_name(env, body_name)
    body_id = env.sim.model.body_name2id(body_name)
    return env.sim.data.body_xpos[body_id].copy()


def get_body_quat(env, body_name):
    body_name = resolve_body_name(env, body_name)
    body_id = env.sim.model.body_name2id(body_name)
    return env.sim.data.body_xquat[body_id].copy()


def get_free_joint_qpos_range(env, body_name):
    joint_name = resolve_free_joint_name(env, body_name)
    qpos_addr = env.sim.model.get_joint_qpos_addr(joint_name)
    if isinstance(qpos_addr, tuple):
        return qpos_addr
    return qpos_addr, qpos_addr + 7


def get_free_joint_qvel_range(env, body_name):
    joint_name = resolve_free_joint_name(env, body_name)
    qvel_addr = env.sim.model.get_joint_qvel_addr(joint_name)
    if isinstance(qvel_addr, tuple):
        return qvel_addr
    return qvel_addr, qvel_addr + 6


def resolve_free_joint_name(env, body_name):
    joint_names = set(env.sim.model.joint_names)
    candidates = [f"{body_name}_joint0"]
    if body_name.endswith("_main"):
        candidates.append(f"{body_name[:-5]}_joint0")
    else:
        candidates.append(f"{body_name}_main_joint0")

    for name in candidates:
        if name in joint_names:
            return name

    body_key = body_name[:-5] if body_name.endswith("_main") else body_name
    for name in env.sim.model.joint_names:
        if name and body_key in name and name.endswith("joint0"):
            return name

    raise RuntimeError(f"free joint not found for body: {body_name}")


def set_free_joint_pose(env, body_name, pos=None, quat=None, zero_all_vel=False):
    start, end = get_free_joint_qpos_range(env, body_name)
    qpos = env.sim.data.qpos.copy()
    if pos is not None:
        qpos[start : start + 3] = pos
    if quat is not None:
        qpos[start + 3 : end] = quat
    env.sim.data.qpos[:] = qpos

    qvel = env.sim.data.qvel.copy()
    if zero_all_vel:
        qvel[:] = 0
    else:
        qvel_start, qvel_end = get_free_joint_qvel_range(env, body_name)
        qvel[qvel_start:qvel_end] = 0
    env.sim.data.qvel[:] = qvel
    env.sim.forward()


def get_book_main_geom_id(env, book_body_name):
    body_id = env.sim.model.body_name2id(book_body_name)
    geom_start = env.sim.model.body_geomadr[body_id]
    geom_num = env.sim.model.body_geomnum[body_id]

    best_geom_id = None
    best_volume = -1.0
    for i in range(geom_num):
        geom_id = geom_start + i
        volume = float(np.prod(env.sim.model.geom_size[geom_id]))
        if volume > best_volume:
            best_volume = volume
            best_geom_id = geom_id
    if best_geom_id is None:
        raise RuntimeError(f"cannot find main geom for {book_body_name}")
    return best_geom_id


def get_book_main_geom_center(env, book_body_name):
    geom_id = get_book_main_geom_id(env, book_body_name)
    return env.sim.data.geom_xpos[geom_id].copy()


def step_and_record(env, obs, action, recorder):
    recorder.record_step(obs, action, 0, 0)
    next_obs, _, _, _ = env.step(action)
    return next_obs


def move_to(
    env,
    obs,
    recorder,
    target_pos,
    target_R,
    grip,
    steps,
    kp_pos=3.0,
    kp_rot=1.5,
    pos_tol=None,
):
    for _ in range(steps):
        curr_pos = obs["robot0_eef_pos"]
        curr_quat = obs["robot0_eef_quat"]
        dp = target_pos - curr_pos
        dr = R_scipy.from_matrix(target_R @ T.quat2mat(curr_quat).T).as_rotvec()
        obs = step_and_record(env, obs, make_action(dp, dr, grip, kp_pos, kp_rot), recorder)
        if pos_tol is not None and float(np.linalg.norm(dp)) < pos_tol:
            break
    return obs


def move_to_with_attached_body(
    env,
    obs,
    recorder,
    target_pos,
    target_R,
    grip,
    steps,
    attached,
    kp_pos=3.0,
    kp_rot=1.5,
    pos_tol=None,
):
    for _ in range(steps):
        curr_pos = obs["robot0_eef_pos"]
        curr_quat = obs["robot0_eef_quat"]
        dp = target_pos - curr_pos
        dr = R_scipy.from_matrix(target_R @ T.quat2mat(curr_quat).T).as_rotvec()
        obs = step_and_record(env, obs, make_action(dp, dr, grip, kp_pos, kp_rot), recorder)

        target_body_pos = attached["base_pos"].copy()
        target_body_pos[:2] = obs["robot0_eef_pos"][:2] + attached["pos_offset_xy"]
        set_free_joint_pose(
            env,
            attached["body_name"],
            pos=target_body_pos,
            quat=attached["quat"],
            zero_all_vel=False,
        )
        obs = env.env._get_observations()
        if pos_tol is not None and float(np.linalg.norm(dp)) < pos_tol:
            break
    return obs


def hold_pose(env, obs, recorder, target_R, grip, steps, kp_pos=1.0, kp_rot=1.5):
    target_pos = obs["robot0_eef_pos"].copy()
    return move_to(
        env,
        obs,
        recorder,
        target_pos=target_pos,
        target_R=target_R,
        grip=grip,
        steps=steps,
        kp_pos=kp_pos,
        kp_rot=kp_rot,
        pos_tol=None,
    )


def settle_scene(env, obs, recorder, steps=RESET_SETTLE_STEPS):
    for _ in range(steps):
        obs = step_and_record(env, obs, np.array([0, 0, 0, 0, 0, 0, GRIPPER_OPEN], dtype=np.float32), recorder)
    return obs


def pick_and_move_cup_away(env, obs, recorder, target_R, book_center, mug_body_name):
    mug_start = get_body_pos(env, mug_body_name)

    above = mug_start.copy()
    above[2] += 0.130
    obs = move_to(env, obs, recorder, above, target_R, GRIPPER_OPEN, steps=80, kp_pos=3.0, kp_rot=1.2, pos_tol=0.012)

    grasp = mug_start.copy()
    grasp[2] -= 0.008
    obs = move_to(env, obs, recorder, grasp, target_R, GRIPPER_OPEN, steps=70, kp_pos=2.2, kp_rot=1.0, pos_tol=0.007)

    obs = hold_pose(env, obs, recorder, target_R, GRIPPER_CLOSE, steps=30, kp_pos=0.8, kp_rot=1.0)

    lift = grasp.copy()
    lift[2] += 0.170
    obs = move_to(env, obs, recorder, lift, target_R, GRIPPER_CLOSE, steps=70, kp_pos=3.6, kp_rot=1.0, pos_tol=0.012)

    place_xy = book_center[:2] + CUP_PLACE_OFFSET_XY
    place_above = np.array([place_xy[0], place_xy[1], mug_start[2] + 0.160], dtype=np.float64)
    obs = move_to(env, obs, recorder, place_above, target_R, GRIPPER_CLOSE, steps=90, kp_pos=3.2, kp_rot=1.0, pos_tol=0.015)

    place_down = np.array([place_xy[0], place_xy[1], mug_start[2] + 0.010], dtype=np.float64)
    obs = move_to(env, obs, recorder, place_down, target_R, GRIPPER_CLOSE, steps=70, kp_pos=2.2, kp_rot=1.0, pos_tol=0.010)

    obs = hold_pose(env, obs, recorder, target_R, GRIPPER_OPEN, steps=22, kp_pos=0.8, kp_rot=1.0)
    obs = move_to(env, obs, recorder, place_above, target_R, GRIPPER_OPEN, steps=50, kp_pos=2.8, kp_rot=1.0, pos_tol=0.015)

    mug_after_place = get_body_pos(env, mug_body_name)
    cup_clearance = float(np.linalg.norm(mug_after_place[:2] - book_center[:2]))
    cup_removed = cup_clearance >= CUP_CLEARANCE_THRESHOLD
    return obs, cup_removed, cup_clearance


def pull_book(env, obs, recorder, target_R_default, book_body_name):
    book_start = get_body_pos(env, book_body_name)
    # 默认向 -x 方向拉（朝机械臂底座方向）
    pull_dir = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    pull_dir /= np.linalg.norm(pull_dir)
    width_dir = np.array([-pull_dir[1], pull_dir[0], 0.0], dtype=np.float64)
    width_dir /= np.linalg.norm(width_dir)

    z_gripper = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    y_gripper = width_dir
    x_gripper = np.cross(y_gripper, z_gripper)
    x_gripper /= np.linalg.norm(x_gripper)
    target_R = np.column_stack([x_gripper, y_gripper, z_gripper])

    grasp_offset = -pull_dir * BOOK_EDGE_OFFSET
    grasp = book_start.copy() + grasp_offset
    grasp[2] += 0.020

    hover = grasp.copy()
    hover[2] += APPROACH_CLEARANCE_Z

    obs = move_to(env, obs, recorder, hover, target_R, GRIPPER_OPEN, steps=90, kp_pos=3.0, kp_rot=1.2, pos_tol=0.012)
    obs = move_to(env, obs, recorder, grasp, target_R, GRIPPER_OPEN, steps=85, kp_pos=2.4, kp_rot=1.0, pos_tol=0.008)
    obs = hold_pose(env, obs, recorder, target_R, GRIPPER_CLOSE, steps=36, kp_pos=0.8, kp_rot=1.0)

    book_pos_after_grasp = get_body_pos(env, book_body_name)
    book_quat_after_grasp = get_body_quat(env, book_body_name)
    attached = {
        "body_name": book_body_name,
        "base_pos": book_pos_after_grasp.copy(),
        "pos_offset_xy": book_pos_after_grasp[:2] - obs["robot0_eef_pos"][:2],
        "quat": book_quat_after_grasp,
    }

    pull = book_start.copy() + grasp_offset + pull_dir * BOOK_PULL_DISTANCE
    pull[2] += 0.080
    obs = move_to_with_attached_body(
        env,
        obs,
        recorder,
        pull,
        target_R,
        GRIPPER_CLOSE,
        steps=160,
        attached=attached,
        kp_pos=4.2,
        kp_rot=1.2,
        pos_tol=0.015,
    )

    # 稳定保持，避免末帧瞬时误差
    obs = hold_pose(env, obs, recorder, target_R_default, GRIPPER_CLOSE, steps=10, kp_pos=0.8, kp_rot=1.0)

    book_end = get_body_pos(env, book_body_name)
    book_pull = float(np.dot(book_end[:2] - book_start[:2], pull_dir[:2]))
    book_moved = book_pull >= BOOK_PULL_THRESHOLD
    return obs, book_moved, book_pull


def collect_one_episode(env, mode, seed):
    np.random.seed(seed)
    env.seed(seed)
    obs = env.reset()
    obs, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, GRIPPER_OPEN], dtype=np.float32))

    recorder = EpisodeRecorder()
    target_R = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)

    obs = settle_scene(env, obs, recorder, steps=RESET_SETTLE_STEPS)

    book_body_name = resolve_body_name(env, "black_book_1")
    mug_body_name = None
    if mode == "cup_then_book_pull":
        mug_body_name = resolve_body_name(env, "red_coffee_mug_1")

    cup_removed = True
    cup_clearance = None
    if mode == "cup_then_book_pull":
        book_center_before = get_book_main_geom_center(env, book_body_name)
        obs, cup_removed, cup_clearance = pick_and_move_cup_away(
            env,
            obs,
            recorder,
            target_R,
            book_center_before,
            mug_body_name,
        )

    obs, book_moved, book_pull = pull_book(env, obs, recorder, target_R, book_body_name)
    obs = hold_pose(env, obs, recorder, target_R, GRIPPER_OPEN, steps=10, kp_pos=0.8, kp_rot=1.0)

    success = bool(book_moved and cup_removed)
    info = {
        "seed": int(seed),
        "mode": mode,
        "success": success,
        "book_pull_m": float(book_pull),
        "book_moved": bool(book_moved),
        "cup_removed": bool(cup_removed),
        "cup_clearance_m": None if cup_clearance is None else float(cup_clearance),
        "num_steps": len(recorder.data["actions"]),
    }
    return success, recorder, info


def run_mode(
    mode,
    bddl_file,
    prompt,
    out_dir,
    num_episodes,
    start_seed,
    max_attempts,
    camera_heights,
    camera_widths,
):
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.jsonl"
    if meta_path.exists():
        meta_path.unlink()

    env = OffScreenRenderEnv(
        bddl_file_name=str(bddl_file),
        camera_heights=camera_heights,
        camera_widths=camera_widths,
        camera_depths=True,
        ignore_done=True,
    )

    success_count = 0
    attempts = 0
    seed = start_seed

    try:
        while success_count < num_episodes and attempts < max_attempts:
            attempts += 1
            success, recorder, info = collect_one_episode(env, mode=mode, seed=seed)
            info["attempt_idx"] = attempts

            with meta_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(info, ensure_ascii=False) + "\n")

            if success:
                hdf_path = out_dir / f"demo_{success_count:04d}_seed{seed}.hdf5"
                recorder.save_hdf(hdf_path, prompt)
                success_count += 1
                print(
                    f"[{mode}] success {success_count}/{num_episodes} "
                    f"(attempt {attempts}, seed {seed}, pull {info['book_pull_m']*100:.2f} cm)"
                )
            else:
                extra = ""
                if mode == "cup_then_book_pull":
                    extra = f", cup_removed={info['cup_removed']}, clearance={info['cup_clearance_m']}"
                print(
                    f"[{mode}] failed attempt {attempts} (seed {seed}, "
                    f"pull {info['book_pull_m']*100:.2f} cm{extra})"
                )

            seed += 1

        summary = {
            "mode": mode,
            "requested_num_episodes": int(num_episodes),
            "success_count": int(success_count),
            "attempts": int(attempts),
            "start_seed": int(start_seed),
            "last_seed_used": int(seed - 1),
            "success_rate": float(success_count / attempts) if attempts > 0 else 0.0,
            "output_dir": str(out_dir),
            "bddl_file": str(bddl_file),
            "book_pull_threshold_m": BOOK_PULL_THRESHOLD,
            "cup_clearance_threshold_m": CUP_CLEARANCE_THRESHOLD if mode == "cup_then_book_pull" else None,
        }
        with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        return summary
    finally:
        env.close()


def parse_args():
    parser = argparse.ArgumentParser(description="Build book-pull datasets (book only / cup then pull).")
    parser.add_argument(
        "--mode",
        choices=["only_book_pull", "cup_then_book_pull", "both"],
        default="both",
        help="dataset mode",
    )
    parser.add_argument("--num_episodes", type=int, default=100, help="successful HDF count per mode")
    parser.add_argument("--start_seed", type=int, default=100, help="start random seed")
    parser.add_argument("--max_attempts", type=int, default=2000, help="max attempts per mode")
    parser.add_argument("--save_root", type=str, default="./book_pull_dataset", help="root output directory")
    parser.add_argument("--camera_heights", type=int, default=480)
    parser.add_argument("--camera_widths", type=int, default=640)
    return parser.parse_args()


def main():
    args = parse_args()
    save_root = Path(args.save_root).resolve()
    save_root.mkdir(parents=True, exist_ok=True)

    bddl_only = (_ROOT / "book_only_pull.bddl").resolve()
    bddl_cup = (_ROOT / "book_cup_pull_knock.bddl").resolve()
    if not bddl_only.exists():
        raise FileNotFoundError(f"missing bddl: {bddl_only}")
    if not bddl_cup.exists():
        raise FileNotFoundError(f"missing bddl: {bddl_cup}")

    modes = []
    if args.mode in ("only_book_pull", "both"):
        modes.append(
            {
                "mode": "only_book_pull",
                "bddl": bddl_only,
                "prompt": "pull the book",
                "out_dir": save_root / "only_book_pull_hdf",
            }
        )
    if args.mode in ("cup_then_book_pull", "both"):
        modes.append(
            {
                "mode": "cup_then_book_pull",
                "bddl": bddl_cup,
                "prompt": "pick up the cup first, then pull the book",
                "out_dir": save_root / "cup_then_book_pull_hdf",
            }
        )

    all_summary = []
    for idx, cfg in enumerate(modes):
        mode_seed = args.start_seed + idx * 100000
        print("=" * 80)
        print(f"mode={cfg['mode']} | bddl={cfg['bddl'].name} | out={cfg['out_dir']}")
        print("=" * 80)
        summary = run_mode(
            mode=cfg["mode"],
            bddl_file=cfg["bddl"],
            prompt=cfg["prompt"],
            out_dir=cfg["out_dir"],
            num_episodes=args.num_episodes,
            start_seed=mode_seed,
            max_attempts=args.max_attempts,
            camera_heights=args.camera_heights,
            camera_widths=args.camera_widths,
        )
        all_summary.append(summary)

    with (save_root / "all_modes_summary.json").open("w", encoding="utf-8") as f:
        json.dump(all_summary, f, ensure_ascii=False, indent=2)

    print("\nDone.")
    for s in all_summary:
        print(
            f"  - {s['mode']}: {s['success_count']}/{s['requested_num_episodes']} "
            f"(attempts={s['attempts']}, success_rate={s['success_rate']*100:.1f}%)"
        )
    print(f"Output root: {save_root}")


if __name__ == "__main__":
    main()
