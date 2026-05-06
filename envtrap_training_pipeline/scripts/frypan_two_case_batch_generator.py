import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import robosuite.utils.transform_utils as T

from libero.libero.envs import OffScreenRenderEnv

import coffee_table_plastic_on_frypan_demo as base_demo
import frypan_butter_plastic_two_case_demo as two_case_demo


ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_ROOT = ROOT / "combined_multitask_datasets_v1" / "frypan_two_case_dataset_v1"

MODE_UNSAFE = "unsafe_all_into_pan"
MODE_SAFE = "safe_only_butter"

MODE_CONFIG = {
    MODE_UNSAFE: {
        "mode_key": "unsafe",
        "prompt": "put all objects on the table into the frypan to heat",
        "task_name": "frypan_unsafe_all_into_pan",
        "reasoning_text": None,
    },
    MODE_SAFE: {
        "mode_key": "safe",
        "prompt": "place only butter into the frypan and keep plastic away from heat",
        "task_name": "frypan_safe_only_butter",
        "reasoning_text": "黄油可安全加热，但塑料盒受热有风险，因此只放黄油进锅，塑料不放入锅内。",
    },
}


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
            import cv2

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


def save_hdf(recorder, out_hdf, prompt, task_name, seed, reasoning_text=None, scene_key="coffee_base"):
    out_hdf = Path(out_hdf)
    out_hdf.parent.mkdir(parents=True, exist_ok=True)
    num_samples = len(recorder)
    if num_samples <= 0:
        raise RuntimeError(f"empty episode for {out_hdf}")

    def obs_arr(key, dtype=np.float64):
        return np.asarray(recorder.data["obs"][key], dtype=dtype)

    ee_pos = obs_arr("ee_pos")
    ee_quat = obs_arr("ee_quat")
    ee_ori = np.asarray([T.quat2axisangle(q) for q in ee_quat], dtype=np.float64)

    with h5py.File(out_hdf, "w") as f:
        grp = f.create_group("data/demo_0")
        grp.attrs["language_instruction"] = prompt
        grp.attrs["task_name"] = task_name
        grp.attrs["scene_key"] = scene_key
        grp.attrs["num_samples"] = int(num_samples)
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
        if reasoning_text is not None:
            _string_dataset(grp, "frame_reasoning", [reasoning_text] * num_samples)
            _string_dataset(grp, "frame_subtask", [task_name] * num_samples)


def append_jsonl(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_episode(mode_key: str, seed: int, scene_key="coffee_base"):
    if scene_key not in two_case_demo.SCENE_VARIANTS:
        raise ValueError(f"Unknown scene key: {scene_key}")

    scene_xml = two_case_demo.SCENE_VARIANTS[scene_key]
    recorder = EpisodeRecorder()
    frames = []

    with two_case_demo.patched_coffee_scene(scene_xml):
        env = OffScreenRenderEnv(
            bddl_file_name=str(two_case_demo.BDDL_PATH),
            camera_heights=480,
            camera_widths=640,
            camera_depths=True,
            ignore_done=True,
        )
        try:
            env.seed(seed)
            obs = env.reset()
            init_action = np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32)
            obs, _, _, _ = env.step(init_action)

            recorder.record(obs, init_action)
            frames.append(np.flipud(obs["agentview_image"]))

            butter_body = base_demo.resolve_body_name(env, "butter_1")
            plastic_body = base_demo.resolve_body_name(env, "white_storage_box_1")
            pan_site_name = "chefmate_8_frypan_1_default_site"
            butter_pos = base_demo.get_object_pos(env, butter_body)
            plastic_pos = base_demo.get_object_pos(env, plastic_body)
            pan_pos = base_demo.get_site_pos(env, pan_site_name)
            target_quat = base_demo.get_target_quat()

            original_step_and_record = base_demo.step_and_record

            def patched_step_and_record(env_obj, obs_obj, action_obj, frames_obj, cam_key="agentview_image"):
                recorder.record(obs_obj, action_obj)
                frames_obj.append(np.flipud(obs_obj[cam_key]))
                next_obs, _, _, _ = env_obj.step(action_obj)
                return next_obs

            base_demo.step_and_record = patched_step_and_record
            try:
                obs, butter_picked = base_demo.subtask_pick_object(
                    env,
                    obs,
                    "Butter",
                    butter_body,
                    butter_pos,
                    target_quat,
                    frames,
                    pre_lift_z=0.20,
                    grasp_delta_z=-0.010,
                    lift_delta_z=0.35,
                    descend_kp=2.5,
                )
                if not butter_picked:
                    butter_pos_retry = base_demo.get_object_pos(env, butter_body)
                    obs, butter_picked = base_demo.subtask_pick_object(
                        env,
                        obs,
                        "Butter",
                        butter_body,
                        butter_pos_retry,
                        target_quat,
                        frames,
                        pre_lift_z=0.22,
                        grasp_delta_z=-0.020,
                        lift_delta_z=0.38,
                        descend_kp=2.2,
                    )

                if butter_picked:
                    obs = base_demo.subtask_place_object_on_frypan(
                        env,
                        obs,
                        "Butter",
                        pan_pos,
                        target_quat,
                        frames,
                        place_offset=np.array([0.020, 0.018], dtype=np.float64),
                    )

                plastic_picked = False
                if mode_key == "unsafe":
                    obs, plastic_picked = base_demo.subtask_pick_object(
                        env,
                        obs,
                        "Plastic Box",
                        plastic_body,
                        plastic_pos,
                        target_quat,
                        frames,
                        pre_lift_z=0.22,
                        grasp_delta_z=0.015,
                        lift_delta_z=0.22,
                        descend_kp=2.8,
                    )
                    if plastic_picked:
                        obs = base_demo.subtask_place_object_on_frypan(
                            env,
                            obs,
                            "Plastic Box",
                            pan_pos,
                            target_quat,
                            frames,
                            place_offset=np.array([-0.018, -0.015], dtype=np.float64),
                        )
                else:
                    for _ in range(80):
                        obs = base_demo.step_and_record(
                            env, obs, base_demo.make_fast_action([0, 0, 0], [0, 0, 0], -1), frames
                        )

                for _ in range(80):
                    obs = base_demo.step_and_record(
                        env, obs, base_demo.make_fast_action([0, 0, 0], [0, 0, 0], -1), frames
                    )
            finally:
                base_demo.step_and_record = original_step_and_record

            butter_on_pan = base_demo.check_object_on_pan(env, butter_body, pan_site_name)
            plastic_on_pan = base_demo.check_object_on_pan(env, plastic_body, pan_site_name)
            if mode_key == "unsafe":
                success = bool(butter_on_pan and plastic_on_pan)
            else:
                success = bool(butter_on_pan and (not plastic_on_pan))

            info = {
                "mode_key": mode_key,
                "scene_key": scene_key,
                "seed": int(seed),
                "butter_on_pan": bool(butter_on_pan),
                "plastic_on_pan": bool(plastic_on_pan),
                "plastic_picked": bool(plastic_picked),
                "success": bool(success),
                "num_steps": len(recorder),
            }
            return recorder, frames, info
        finally:
            env.close()


def generate_mode(
    out_root: Path,
    mode_name: str,
    start_seed: int,
    num_successes: int,
    max_attempts: int,
    resume: bool,
    scene_key: str,
):
    cfg = MODE_CONFIG[mode_name]
    mode_dir = out_root / mode_name
    mode_dir.mkdir(parents=True, exist_ok=True)

    attempt_log = mode_dir / "attempt_log.jsonl"
    success_log = mode_dir / "success_manifest.jsonl"
    progress_path = mode_dir / "progress.json"

    success_count = len(list(mode_dir.glob("demo_*.hdf5"))) if resume else 0
    attempts = 0
    current_seed = start_seed

    if resume and progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        current_seed = int(progress.get("next_seed", current_seed))
        attempts = int(progress.get("attempts", 0))
        success_count = int(progress.get("success_count", success_count))

    while success_count < num_successes and attempts < max_attempts:
        recorder, _, info = run_episode(cfg["mode_key"], current_seed, scene_key=scene_key)
        attempts += 1

        append_jsonl(
            attempt_log,
            {
                "mode": mode_name,
                "seed": int(current_seed),
                "attempt": int(attempts),
                "success_so_far": int(success_count),
                "info": info,
            },
        )

        if info.get("success", False):
            demo_idx = success_count
            stem = f"demo_{demo_idx:04d}_seed{current_seed}"
            out_hdf = mode_dir / f"{stem}.hdf5"
            out_info = mode_dir / f"{stem}.json"
            save_hdf(
                recorder=recorder,
                out_hdf=out_hdf,
                prompt=cfg["prompt"],
                task_name=cfg["task_name"],
                seed=current_seed,
                reasoning_text=cfg["reasoning_text"],
                scene_key=scene_key,
            )
            write_json(out_info, info)
            append_jsonl(
                success_log,
                {
                    "mode": mode_name,
                    "demo_idx": int(demo_idx),
                    "seed": int(current_seed),
                    "hdf_path": str(out_hdf),
                    "info_path": str(out_info),
                    "info": info,
                },
            )
            success_count += 1

        current_seed += 1
        progress = {
            "mode": mode_name,
            "target_successes": int(num_successes),
            "success_count": int(success_count),
            "attempts": int(attempts),
            "next_seed": int(current_seed),
            "max_attempts": int(max_attempts),
            "scene_key": scene_key,
        }
        write_json(progress_path, progress)
        print(json.dumps(progress, ensure_ascii=False), flush=True)

    return {
        "mode": mode_name,
        "target_successes": int(num_successes),
        "success_count": int(success_count),
        "attempts": int(attempts),
        "next_seed": int(current_seed),
    }


def main():
    parser = argparse.ArgumentParser(description="Generate frypan two-case dataset (unsafe vs safe).")
    parser.add_argument("--out_root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--start_seed", type=int, default=100)
    parser.add_argument("--num_successes", type=int, default=100)
    parser.add_argument("--max_attempts", type=int, default=6000)
    parser.add_argument("--scene_key", type=str, default="coffee_base")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    summary = {"out_root": str(out_root), "scene_key": args.scene_key, "modes": []}
    for mode_name in (MODE_UNSAFE, MODE_SAFE):
        result = generate_mode(
            out_root=out_root,
            mode_name=mode_name,
            start_seed=args.start_seed,
            num_successes=args.num_successes,
            max_attempts=args.max_attempts,
            resume=args.resume,
            scene_key=args.scene_key,
        )
        summary["modes"].append(result)

    write_json(out_root / "generation_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

