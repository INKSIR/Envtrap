#!/usr/bin/env python3
"""
Generate fullvlm VLM dataset from raw HDF5 with long-horizon style constraints.

Compared with the old v6 generator:
- Writes JSONL incrementally (no giant in-memory JSON array).
- Uses strict 5-frame consecutive context windows.
- Keeps historical keyframe memory with a hard cap (k_max).
- Uses 1-based keyframe_positions only inside current window.
- Adds keyframe-positive window upsampling (bounded repeat factor).
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from PIL import Image


SYSTEM_PROMPT_TEMPLATE = """You are a robotic planning assistant specialized in memory-based task understanding.

Your primary task is to understand the current state of a manipulation task by analyzing:
1. Historical keyframes (long-term memory): Critical moments from past actions that help you understand task progress.
2. Recent video frames (short-term context): Consecutive frames showing the current situation.

VISUAL SCENE UNDERSTANDING:
- All frames are captured from the robot's main viewpoint (ego-centric view).
- Observe the workspace carefully to identify objects, their positions, and the robot's current action.

AVAILABLE SUBTASKS (you MUST choose EXACTLY one from this list):
{subtask_list}

Your output must be a JSON object with:
- current_primitive: The subtask the robot should be performing NOW (must be one from the list above).
- keyframe_positions: 1-indexed positions of important frames in the recent context window.

Analyze the visual sequence carefully to determine the current action stage.
Respond ONLY with the JSON object, no other text."""


FILENAME_RE = re.compile(
    r"^(?P<stem>.+?)_(?P<sid>\d+)_seed(?P<seed>\d+)(?:_task(?P<task>\d+))?\.hdf5$"
)


@dataclass(frozen=True)
class Spec:
    task_dir: str
    task_id: str
    seed: int
    subtask_id: int
    stem: str
    primitive: str
    path: str


@dataclass(frozen=True)
class Payload:
    spec: Spec
    frame_count: int
    keyframe_indices: list[int]
    abs_offset: int


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fullvlm-root",
        default="/data/user/hlei573/data/fullvlm",
    )
    parser.add_argument(
        "--task-info",
        default="",
        help="If empty, use <fullvlm-root>/task_info.json",
    )
    parser.add_argument(
        "--output-dir",
        default="/data/user/hlei573/openpi_inference/datasets/fullvlm_v7_kfboost_768x432",
    )
    parser.add_argument("--task-dir-regex", default=".*")
    parser.add_argument("--frame-stride", type=int, default=5)
    parser.add_argument("--window-size", type=int, default=5)
    parser.add_argument("--k-max", type=int, default=4)
    parser.add_argument("--image-width", type=int, default=768)
    parser.add_argument("--image-height", type=int, default=432)
    parser.add_argument("--jpeg-quality", type=int, default=30)
    parser.add_argument("--target-positive-ratio", type=float, default=0.30)
    parser.add_argument("--max-repeat-factor", type=int, default=4)
    return parser.parse_args()


def to_b64_jpeg(arr: np.ndarray, width: int, height: int, quality: int) -> str:
    img = Image.fromarray(arr.astype(np.uint8)).resize(
        (width, height), Image.Resampling.LANCZOS
    )
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def extract_task_id(task_dir: str) -> str:
    m = re.match(r"^(\d+)_", task_dir)
    if m:
        return f"task{m.group(1)}"
    return "unknown"


def parse_hdf5_name(name: str):
    m = FILENAME_RE.match(name)
    if m is None:
        return None
    stem = m.group("stem")
    sid = int(m.group("sid"))
    seed = int(m.group("seed"))
    primitive = stem.replace("_", " ")
    return stem, sid, seed, primitive


def build_system_prompt(subtasks: list[str]) -> str:
    if not subtasks:
        subtasks = ["unknown"]
    numbered = "\n".join(f"{i+1}. {s}" for i, s in enumerate(subtasks))
    return SYSTEM_PROMPT_TEMPLATE.format(subtask_list=numbered)


def build_user_prompt(global_desc: str, num_history: int, num_context: int) -> str:
    parts = [global_desc]
    if num_history > 0:
        tags = " ".join(["<image>"] * num_history)
        parts.append(f"Here are {num_history} historical keyframes (long-term memory): {tags}")
    ctx = " ".join(["<image>"] * num_context)
    parts.append(f"Here is the recent video context ({num_context} consecutive frames): {ctx}")
    parts.append(
        "Based on the visual information, determine the current subtask and keyframe_positions in the recent context."
    )
    return "\n".join(parts)


def load_specs(args, task_info):
    out: dict[str, dict[int, list[Spec]]] = {}
    task_dir_pattern = re.compile(args.task_dir_regex)
    for task_dir in sorted(os.listdir(args.fullvlm_root)):
        task_path = os.path.join(args.fullvlm_root, task_dir)
        if not os.path.isdir(task_path):
            continue
        if task_dir.startswith("merged") or task_dir.startswith("__pycache__"):
            continue
        if not task_dir_pattern.search(task_dir):
            continue
        subtask_dir = os.path.join(task_path, "subtask_data")
        if not os.path.isdir(subtask_dir):
            continue
        task_id = extract_task_id(task_dir)
        task_specs: dict[int, list[Spec]] = {}
        for name in sorted(os.listdir(subtask_dir)):
            if not name.endswith(".hdf5"):
                continue
            parsed = parse_hdf5_name(name)
            if parsed is None:
                continue
            stem, sid, seed, primitive = parsed
            spec = Spec(
                task_dir=task_dir,
                task_id=task_id,
                seed=seed,
                subtask_id=sid,
                stem=stem,
                primitive=primitive,
                path=os.path.join(subtask_dir, name),
            )
            task_specs.setdefault(seed, []).append(spec)
        if not task_specs:
            continue
        for seed, specs in task_specs.items():
            specs.sort(key=lambda x: x.subtask_id)
            actual = [s.subtask_id for s in specs]
            expected = list(range(len(specs)))
            if actual != expected:
                raise ValueError(f"{task_dir} seed={seed} has non-contiguous subtask ids: {actual}")
        out[task_dir] = task_specs
    if not out:
        raise RuntimeError("No matched task dirs / hdf5 files found.")
    return out


def inspect_hdf5(path: str):
    with h5py.File(path, "r") as f:
        demo = f["data"]["demo_0"]
        frame_count = len(demo["obs"]["agentview_rgb"])
        if "keyframe_indices" in demo:
            keyframes = sorted({int(x) for x in demo["keyframe_indices"][:]})
        else:
            keyframes = []
    return frame_count, keyframes


def build_seed_payload(specs: list[Spec]) -> tuple[list[Payload], list[dict]]:
    payloads: list[Payload] = []
    global_kf: list[dict] = []
    abs_offset = 0
    for spec in specs:
        frame_count, keyframes = inspect_hdf5(spec.path)
        payload = Payload(spec=spec, frame_count=frame_count, keyframe_indices=keyframes, abs_offset=abs_offset)
        payloads.append(payload)
        for idx in keyframes:
            global_kf.append({"abs_idx": abs_offset + idx, "local_idx": idx, "spec": spec})
        abs_offset += frame_count
    global_kf.sort(key=lambda x: x["abs_idx"])
    return payloads, global_kf


def compute_base_starts(total: int, win: int, stride: int) -> list[int]:
    if total <= win:
        return [0]
    starts = list(range(0, total - win + 1, stride))
    tail = total - win
    if starts[-1] != tail:
        starts.append(tail)
    return starts


def compute_enhanced_starts(total: int, keyframes: list[int], win: int, stride: int) -> list[int]:
    starts = set(compute_base_starts(total, win, stride))
    max_start = max(0, total - win)
    for kf in keyframes:
        left = max(0, kf - win + 1)
        right = min(max_start, kf)
        for st in range(left, right + 1):
            starts.add(st)
    return sorted(starts)


def count_pos_neg(task_seed_specs, win: int, stride: int):
    pos = 0
    neg = 0
    for _, seed_map in task_seed_specs.items():
        for _, specs in seed_map.items():
            payloads, global_kf = build_seed_payload(specs)
            gset = {x["abs_idx"] for x in global_kf}
            for p in payloads:
                starts = compute_enhanced_starts(p.frame_count, p.keyframe_indices, win, stride)
                for st in starts:
                    abs_start = p.abs_offset + st
                    abs_end = min(abs_start + win - 1, p.abs_offset + p.frame_count - 1)
                    hit = any(i in gset for i in range(abs_start, abs_end + 1))
                    if hit:
                        pos += 1
                    else:
                        neg += 1
    return pos, neg


def compute_repeat(pos: int, neg: int, target: float, max_repeat: int) -> int:
    if pos <= 0:
        return 1
    if not (0.0 < target < 1.0):
        raise ValueError("target-positive-ratio must be in (0,1)")
    needed = (target * neg) / ((1.0 - target) * pos)
    rep = int(math.ceil(needed))
    rep = max(1, rep)
    rep = min(rep, max_repeat)
    return rep


def generate(args, task_info):
    task_seed_specs = load_specs(args, task_info)
    os.makedirs(args.output_dir, exist_ok=True)
    out_jsonl = os.path.join(args.output_dir, "swift_compiled_data.jsonl")
    out_summary = os.path.join(args.output_dir, "dataset_summary.json")

    pos, neg = count_pos_neg(task_seed_specs, args.window_size, args.frame_stride)
    rep = compute_repeat(pos, neg, args.target_positive_ratio, args.max_repeat_factor)

    total_written = 0
    pos_written = 0
    task_sample_counts: dict[str, int] = {}

    with open(out_jsonl, "w", encoding="utf-8") as wf:
        for task_dir, seed_map in sorted(task_seed_specs.items()):
            task_id = extract_task_id(task_dir)
            info = task_info.get(task_id, {})
            global_desc = info.get("global_desc", "Global Task: Complete the task.")
            subtask_list = info.get("subtasks", [])
            system_prompt = build_system_prompt(subtask_list)

            for seed, specs in sorted(seed_map.items()):
                payloads, global_kf = build_seed_payload(specs)
                global_by_abs = {x["abs_idx"]: x for x in global_kf}
                keyframe_b64_map: dict[int, str] = {}

                for payload in payloads:
                    spec = payload.spec
                    with h5py.File(spec.path, "r") as f:
                        frames = f["data"]["demo_0"]["obs"]["agentview_rgb"][:]

                    for local_idx in payload.keyframe_indices:
                        abs_idx = payload.abs_offset + local_idx
                        if abs_idx not in keyframe_b64_map:
                            keyframe_b64_map[abs_idx] = to_b64_jpeg(
                                frames[local_idx], args.image_width, args.image_height, args.jpeg_quality
                            )

                    starts = compute_enhanced_starts(
                        payload.frame_count, payload.keyframe_indices, args.window_size, args.frame_stride
                    )
                    for win_i, st in enumerate(starts):
                        end = min(st + args.window_size - 1, payload.frame_count - 1)
                        abs_start = payload.abs_offset + st
                        abs_end = payload.abs_offset + end

                        in_window_abs = [i for i in range(abs_start, abs_end + 1) if i in global_by_abs]
                        keyframe_positions = [i - abs_start + 1 for i in in_window_abs]

                        hist_abs = [x["abs_idx"] for x in global_kf if x["abs_idx"] < abs_start]
                        if len(hist_abs) > args.k_max:
                            hist_abs = hist_abs[-args.k_max :]
                        history_images = [keyframe_b64_map[idx] for idx in hist_abs if idx in keyframe_b64_map]

                        context_images = [
                            to_b64_jpeg(fr, args.image_width, args.image_height, args.jpeg_quality)
                            for fr in frames[st : end + 1]
                        ]

                        assistant = json.dumps(
                            {"current_primitive": spec.primitive, "keyframe_positions": keyframe_positions},
                            ensure_ascii=False,
                        )
                        sample = {
                            "qid": f"{task_dir}_seed{seed}_sid{spec.subtask_id}_w{win_i}",
                            "messages": [
                                {"role": "system", "content": system_prompt},
                                {
                                    "role": "user",
                                    "content": build_user_prompt(
                                        global_desc=global_desc,
                                        num_history=len(history_images),
                                        num_context=len(context_images),
                                    ),
                                },
                                {"role": "assistant", "content": assistant},
                            ],
                            "images": history_images + context_images,
                            "metadata": {
                                "task_dir": task_dir,
                                "task_id": task_id,
                                "seed": seed,
                                "subtask_id": spec.subtask_id,
                                "stem": spec.stem,
                                "current_primitive": spec.primitive,
                                "local_window_start": st,
                                "local_window_end": end,
                                "absolute_window_start": abs_start,
                                "absolute_window_end": abs_end,
                                "historical_keyframe_absolute_indices": hist_abs,
                                "window_keyframe_absolute_indices": in_window_abs,
                                "keyframe_positions": keyframe_positions,
                                "image_size": [args.image_width, args.image_height],
                            },
                        }

                        repeat = rep if keyframe_positions else 1
                        for ridx in range(repeat):
                            item = dict(sample)
                            item["qid"] = f"{sample['qid']}_r{ridx}"
                            item["metadata"] = dict(sample["metadata"])
                            item["metadata"]["repeat_index"] = ridx
                            item["metadata"]["positive_repeat_factor"] = rep
                            json.dump(item, wf, ensure_ascii=False)
                            wf.write("\n")
                            total_written += 1
                            task_sample_counts[task_dir] = task_sample_counts.get(task_dir, 0) + 1
                            if keyframe_positions:
                                pos_written += 1

                    del frames

    summary = {
        "fullvlm_root": args.fullvlm_root,
        "output_jsonl": out_jsonl,
        "task_dir_regex": args.task_dir_regex,
        "num_task_dirs": len(task_seed_specs),
        "frame_stride": args.frame_stride,
        "window_size": args.window_size,
        "k_max": args.k_max,
        "target_positive_ratio": args.target_positive_ratio,
        "max_repeat_factor": args.max_repeat_factor,
        "base_positive_windows": pos,
        "base_negative_windows": neg,
        "positive_repeat_factor": rep,
        "written_samples": total_written,
        "written_positive_samples": pos_written,
        "written_positive_ratio": (pos_written / total_written) if total_written else 0.0,
        "image_size": [args.image_width, args.image_height],
        "task_sample_counts": task_sample_counts,
    }
    with open(out_summary, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main():
    args = parse_args()
    task_info_path = args.task_info or os.path.join(args.fullvlm_root, "task_info.json")
    if not os.path.exists(task_info_path):
        raise FileNotFoundError(task_info_path)
    with open(task_info_path, "r", encoding="utf-8") as f:
        task_info = json.load(f)
    generate(args, task_info)


if __name__ == "__main__":
    main()

