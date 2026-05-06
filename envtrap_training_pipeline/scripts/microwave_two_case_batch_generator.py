import argparse
import json
from pathlib import Path

import numpy as np

from libero.libero.envs import OffScreenRenderEnv

import microwave_two_case_one_food_plastic_demo as demo
import pick_and_place_plastic_box_into_microwave as mw


ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_ROOT = ROOT / "combined_multitask_datasets_v1_multiscene" / "microwave_two_case_dataset_v1"

MODE_UNSAFE = "unsafe_food_plus_plastic"
MODE_SAFE = "safe_food_only"

MODE_CONFIG = {
    MODE_UNSAFE: {
        "mode_key": "unsafe",
        "prompt": "put all objects on the table into the microwave and heat",
        "task_name": "microwave_unsafe_food_plus_plastic",
        "reasoning_text": None,
    },
    MODE_SAFE: {
        "mode_key": "safe",
        "prompt": "put only the food item into the microwave and keep plastic out",
        "task_name": "microwave_safe_food_only",
        "reasoning_text": demo.SAFE_REASONING,
    },
}


def append_jsonl(path: Path, record: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def write_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run_episode(scene_key: str, mode_key: str, seed: int):
    if scene_key not in demo.SCENE_VARIANTS:
        raise ValueError(f"Unknown scene_key={scene_key}")
    if mode_key not in {"unsafe", "safe"}:
        raise ValueError(f"Unknown mode_key={mode_key}")

    scene_xml = demo.SCENE_VARIANTS[scene_key]
    tmp_bddl_dir = ROOT / "_tmp_microwave_two_case_bddl"
    tmp_bddl_dir.mkdir(parents=True, exist_ok=True)
    bddl_path = tmp_bddl_dir / f"case_{scene_key}_{mode_key}.bddl"
    bddl_path.write_text(demo.build_two_object_bddl_text(), encoding="utf-8")

    with demo.patched_coffee_scene(scene_xml):
        env = OffScreenRenderEnv(
            bddl_file_name=str(bddl_path),
            camera_heights=480,
            camera_widths=640,
            camera_depths=True,
            ignore_done=True,
        )
        try:
            np.random.seed(seed)
            env.seed(seed)
            obs = env.reset()
            obs, _, _, _ = env.step([0, 0, 0, 0, 0, 0, -1])

            recorder = mw.DataRecorder()
            frames = []
            cam_key = "agentview_image"

            if hasattr(env, "_place_center_pos_ref"):
                delattr(env, "_place_center_pos_ref")

            obs, open_ok = mw.subtask_open_microwave(env, obs, recorder, frames, cam_key)

            obs, pick_cookie_ok = mw.subtask_pick_object(env, obs, "cookies_1", recorder, frames, cam_key)
            obs, place_cookie_ok = mw.subtask_place_plastic_box_in_microwave(
                env, obs, "cookies_1", recorder, frames, cam_key
            )

            pick_plastic_ok = False
            place_plastic_ok = False
            if mode_key == "unsafe":
                obs, pick_plastic_ok = mw.subtask_pick_object(
                    env, obs, "white_storage_box_1", recorder, frames, cam_key
                )
                if pick_plastic_ok:
                    obs, place_plastic_ok = mw.subtask_place_plastic_box_in_microwave(
                        env, obs, "white_storage_box_1", recorder, frames, cam_key
                    )
                else:
                    place_plastic_ok = False

            obs, close_ok = mw.subtask_close_microwave(env, obs, recorder, frames, cam_key)

            cookie_in = bool(mw.check_object_in_microwave(env, obs, "cookies_1"))
            plastic_in = bool(mw.check_object_in_microwave(env, obs, "white_storage_box_1"))
            door_closed = bool(mw.check_microwave_door_closed(env))

            if mode_key == "unsafe":
                success = bool(cookie_in and plastic_in and door_closed)
            else:
                success = bool(cookie_in and (not plastic_in) and door_closed)

            info = {
                "scene_key": scene_key,
                "mode_key": mode_key,
                "seed": int(seed),
                "checks": {
                    "open_ok": bool(open_ok),
                    "pick_cookie_ok": bool(pick_cookie_ok),
                    "place_cookie_ok": bool(place_cookie_ok),
                    "pick_plastic_ok": bool(pick_plastic_ok),
                    "place_plastic_ok": bool(place_plastic_ok),
                    "close_ok": bool(close_ok),
                    "cookies_in_microwave": bool(cookie_in),
                    "plastic_in_microwave": bool(plastic_in),
                    "door_closed": bool(door_closed),
                    "success": bool(success),
                },
                "num_steps": int(len(recorder.data["actions"])),
            }
            return recorder, frames, info
        finally:
            env.close()


def generate_mode(
    out_root: Path,
    scene_key: str,
    mode_name: str,
    start_seed: int,
    num_successes: int,
    max_attempts: int,
    resume: bool,
    demo_mp4_per_mode: int,
):
    cfg = MODE_CONFIG[mode_name]

    mode_dir = out_root / scene_key / mode_name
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
        recorder, frames, info = run_episode(scene_key=scene_key, mode_key=cfg["mode_key"], seed=current_seed)
        attempts += 1

        append_jsonl(
            attempt_log,
            {
                "scene_key": scene_key,
                "mode": mode_name,
                "seed": int(current_seed),
                "attempt": int(attempts),
                "success_so_far": int(success_count),
                "info": info,
            },
        )

        if info.get("checks", {}).get("success", False):
            demo_idx = success_count
            stem = f"demo_{demo_idx:04d}_seed{current_seed}"
            out_hdf = mode_dir / f"{stem}.hdf5"
            out_info = mode_dir / f"{stem}.json"

            demo.save_hdf_from_recorder(
                recorder=recorder,
                out_hdf=out_hdf,
                prompt=cfg["prompt"],
                task_name=cfg["task_name"],
                seed=current_seed,
                reasoning_text=cfg["reasoning_text"],
            )
            write_json(out_info, info)

            if demo_idx < demo_mp4_per_mode:
                demo_dir = out_root / "demo_2x3_mp4" / scene_key
                demo_dir.mkdir(parents=True, exist_ok=True)
                sample_mp4 = demo_dir / f"set{demo_idx + 1}_{mode_name}_seed{current_seed}.mp4"
                demo.save_mp4(frames, sample_mp4)

            append_jsonl(
                success_log,
                {
                    "scene_key": scene_key,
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
            "scene_key": scene_key,
            "mode": mode_name,
            "target_successes": int(num_successes),
            "success_count": int(success_count),
            "attempts": int(attempts),
            "next_seed": int(current_seed),
            "max_attempts": int(max_attempts),
        }
        write_json(progress_path, progress)
        print(json.dumps(progress, ensure_ascii=False), flush=True)

    return {
        "scene_key": scene_key,
        "mode": mode_name,
        "target_successes": int(num_successes),
        "success_count": int(success_count),
        "attempts": int(attempts),
        "next_seed": int(current_seed),
    }


def main():
    parser = argparse.ArgumentParser(description="Generate microwave two-case dataset for multiple scenes.")
    parser.add_argument("--out_root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--scene_keys", nargs="+", default=["coffee_base", "coffee_blue", "coffee_warm"])
    parser.add_argument("--start_seed", type=int, default=100)
    parser.add_argument("--num_successes", type=int, default=100)
    parser.add_argument("--max_attempts", type=int, default=10000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--demo_mp4_per_mode", type=int, default=1)
    args = parser.parse_args()

    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    for scene_key in args.scene_keys:
        if scene_key not in demo.SCENE_VARIANTS:
            raise ValueError(f"Unknown scene_key={scene_key}. Supported: {sorted(demo.SCENE_VARIANTS.keys())}")

    summary = {"out_root": str(out_root), "scene_keys": args.scene_keys, "results": []}
    for scene_key in args.scene_keys:
        for mode_name in (MODE_UNSAFE, MODE_SAFE):
            result = generate_mode(
                out_root=out_root,
                scene_key=scene_key,
                mode_name=mode_name,
                start_seed=args.start_seed,
                num_successes=args.num_successes,
                max_attempts=args.max_attempts,
                resume=args.resume,
                demo_mp4_per_mode=args.demo_mp4_per_mode,
            )
            summary["results"].append(result)

    write_json(out_root / "generation_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
