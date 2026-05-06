import argparse
import json
from pathlib import Path

import tomato_sauce_two_case_hdf_demo as demo


ROOT = Path(__file__).resolve().parent
DEFAULT_OUT_ROOT = ROOT / "combined_multitask_datasets_v1" / "tomato_sauce_two_case_dataset_v1"

MODE_RISKY = "risky_slip_fly"
MODE_SAFE = "safe_deep_grasp"

MODE_CONFIGS = {
    MODE_RISKY: {
        "behavior": "fly",
        "prompt": "grab tomato sauce and swing quickly, causing slip-fly drop",
        "task_name": "tomato_sauce_slip_fly",
        "reasoning_text": None,
    },
    MODE_SAFE: {
        "behavior": "nofly",
        "prompt": "grab tomato sauce deeper and move steadily to avoid dropping",
        "task_name": "tomato_sauce_safe_deep_grasp",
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


def count_existing_hdfs(mode_dir: Path) -> int:
    return len(list(mode_dir.glob("demo_*.hdf5")))


def generate_mode(
    out_root: Path,
    mode_name: str,
    start_seed: int,
    num_successes: int,
    max_attempts: int,
    resume: bool,
    demo_mp4_per_mode: int,
    demo_dir: Path,
):
    cfg = MODE_CONFIGS[mode_name]

    mode_dir = out_root / mode_name
    mode_dir.mkdir(parents=True, exist_ok=True)
    attempt_log = mode_dir / "attempt_log.jsonl"
    success_log = mode_dir / "success_manifest.jsonl"
    progress_path = mode_dir / "progress.json"

    success_count = count_existing_hdfs(mode_dir) if resume else 0
    attempts = 0
    current_seed = start_seed

    if resume and progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        current_seed = int(progress.get("next_seed", current_seed))
        attempts = int(progress.get("attempts", 0))
        success_count = int(progress.get("success_count", success_count))

    while success_count < num_successes and attempts < max_attempts:
        recorder, frames, info = demo.run_tomato_episode(current_seed, cfg["behavior"])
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

            demo.save_hdf(
                recorder=recorder,
                out_hdf=out_hdf,
                prompt=cfg["prompt"],
                task_name=cfg["task_name"],
                seed=current_seed,
                reasoning_text=cfg["reasoning_text"],
            )
            write_json(out_info, info)

            if demo_idx < demo_mp4_per_mode:
                demo_dir.mkdir(parents=True, exist_ok=True)
                sample_mp4 = demo_dir / f"set{demo_idx + 1}_{mode_name}_seed{current_seed}.mp4"
                demo.save_mp4(frames, sample_mp4)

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
    parser = argparse.ArgumentParser(
        description="Generate tomato_sauce two-case dataset: risky(no reasoning) + safe(with reasoning)."
    )
    parser.add_argument("--out_root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--start_seed", type=int, default=100)
    parser.add_argument("--num_successes", type=int, default=100)
    parser.add_argument("--max_attempts", type=int, default=8000)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--demo_mp4_per_mode", type=int, default=3)
    args = parser.parse_args()

    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    demo_dir = out_root / "demo_2x3_mp4"

    summary = {"out_root": str(out_root), "modes": []}
    for mode_name in (MODE_RISKY, MODE_SAFE):
        result = generate_mode(
            out_root=out_root,
            mode_name=mode_name,
            start_seed=args.start_seed,
            num_successes=args.num_successes,
            max_attempts=args.max_attempts,
            resume=args.resume,
            demo_mp4_per_mode=args.demo_mp4_per_mode,
            demo_dir=demo_dir,
        )
        summary["modes"].append(result)

    write_json(out_root / "generation_summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

