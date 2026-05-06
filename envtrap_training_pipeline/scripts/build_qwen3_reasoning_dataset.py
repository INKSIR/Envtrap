#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

from qwen3_reasoning_prompt import SYSTEM_PROMPT, build_user_prompt


DEFAULT_TOPLEVELS = [
    "book_pull_multitask_dataset_v1",
    "microwave_cup_multitask_dataset_v1",
    "cup_transport_multitask_dataset_v1",
    "tomato_sauce_two_case_dataset_v1",
    "frypan_two_case_dataset_v1",
    "tomato_cup_multitask_dataset_v1",
    "cup_safe_transport_dataset_v1",
]


def _decode_str(x) -> str:
    if isinstance(x, bytes):
        return x.decode("utf-8", errors="ignore")
    return str(x)


def _string_dataset_to_list(ds) -> list[str]:
    vals = ds[:]
    return [_decode_str(v) for v in vals]


def _infer_subtask_from_filename(hdf_name: str) -> str:
    stem = Path(hdf_name).stem
    stem = re.sub(r"_seed\d+.*$", "", stem)
    return stem


def _iter_reasoning_hdfs(root: Path, toplevels: list[str]) -> list[Path]:
    out: list[Path] = []
    for top in toplevels:
        top_dir = root / top
        if not top_dir.exists():
            continue
        for p in sorted(top_dir.rglob("*.hdf5")):
            try:
                with h5py.File(p, "r") as f:
                    if "data/demo_0/frame_reasoning" in f:
                        out.append(p)
            except Exception:
                continue
    return out


def _encode_jpeg_data_url(rgb: np.ndarray, image_size: tuple[int, int], quality: int) -> str:
    img = Image.fromarray(rgb.astype(np.uint8), mode="RGB")
    if img.size != image_size:
        img = img.resize(image_size, Image.Resampling.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality, optimize=True)
    payload = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{payload}"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build Qwen3-VL reasoning dataset from HDF5 files")
    p.add_argument(
        "--root",
        default="./combined_multitask_datasets_v1",
        help="Root directory containing *_dataset_v1 folders",
    )
    p.add_argument(
        "--toplevels",
        nargs="*",
        default=DEFAULT_TOPLEVELS,
        help="Top-level dataset directories to include",
    )
    p.add_argument(
        "--out-dir",
        default="./combined_multitask_datasets_v1/qwen3_reasoning_dataset_v1",
    )
    p.add_argument("--frame-stride", type=int, default=5)
    p.add_argument("--image-width", type=int, default=256)
    p.add_argument("--image-height", type=int, default=256)
    p.add_argument("--jpeg-quality", type=int, default=85)
    p.add_argument(
        "--max-hdf",
        type=int,
        default=0,
        help="If >0, only process first N reasoning HDF files (debug)",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = out_dir / "swift_compiled_data.jsonl"
    summary_json = out_dir / "dataset_summary.json"
    prompt_txt = out_dir / "prompt_preview.txt"

    reasoning_hdfs = _iter_reasoning_hdfs(root, args.toplevels)
    if args.max_hdf > 0:
        reasoning_hdfs = reasoning_hdfs[: args.max_hdf]
    if not reasoning_hdfs:
        raise FileNotFoundError(f"No reasoning HDF found under {root}")

    all_labels: set[str] = set()
    for p in reasoning_hdfs:
        with h5py.File(p, "r") as f:
            grp = f["data/demo_0"]
            if "frame_subtask" in grp:
                all_labels.update(_string_dataset_to_list(grp["frame_subtask"]))
            else:
                all_labels.add(_infer_subtask_from_filename(p.name))
    allowed_labels = sorted(x for x in all_labels if x)

    image_size = (int(args.image_width), int(args.image_height))
    qid_counter = 0
    sample_counter = 0
    per_top_counter = Counter()
    per_label_counter = Counter()
    per_hdf_counter = {}

    with open(out_jsonl, "w", encoding="utf-8") as writer:
        for hdf_idx, hdf_path in enumerate(reasoning_hdfs, start=1):
            rel_hdf = hdf_path.relative_to(root).as_posix()
            top = rel_hdf.split("/", 1)[0]
            with h5py.File(hdf_path, "r") as f:
                grp = f["data/demo_0"]
                obs = grp["obs"]
                rgb_ds = obs["agentview_rgb"]
                num_samples = int(rgb_ds.shape[0])

                reasoning_list = _string_dataset_to_list(grp["frame_reasoning"])
                if len(reasoning_list) != num_samples:
                    reasoning_list = [reasoning_list[min(i, len(reasoning_list) - 1)] for i in range(num_samples)]

                if "frame_subtask" in grp:
                    subtask_list = _string_dataset_to_list(grp["frame_subtask"])
                    if len(subtask_list) != num_samples:
                        subtask_list = [subtask_list[min(i, len(subtask_list) - 1)] for i in range(num_samples)]
                else:
                    fallback_subtask = _infer_subtask_from_filename(hdf_path.name)
                    subtask_list = [fallback_subtask] * num_samples

                frame_indices = list(range(0, num_samples, max(1, args.frame_stride)))
                if frame_indices[-1] != (num_samples - 1):
                    frame_indices.append(num_samples - 1)

                written_for_hdf = 0
                for frame_idx in frame_indices:
                    frame_rgb = rgb_ds[frame_idx]
                    reasoning_text = reasoning_list[frame_idx]
                    subtask = subtask_list[frame_idx].strip() or _infer_subtask_from_filename(hdf_path.name)

                    user_prompt = build_user_prompt(reasoning_text, allowed_labels)
                    image_data_url = _encode_jpeg_data_url(
                        frame_rgb,
                        image_size=image_size,
                        quality=int(args.jpeg_quality),
                    )
                    assistant_obj = {"current_primitive": subtask}

                    sample = {
                        "qid": f"objsafe_{qid_counter:08d}",
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_prompt},
                            {"role": "assistant", "content": json.dumps(assistant_obj, ensure_ascii=False)},
                        ],
                        "images": [image_data_url],
                        "metadata": {
                            "source_root": str(root),
                            "source_hdf_relpath": rel_hdf,
                            "source_hdf_name": hdf_path.name,
                            "dataset_group": top,
                            "frame_index": int(frame_idx),
                            "num_frames_in_hdf": num_samples,
                            "frame_stride": int(args.frame_stride),
                            "frame_reasoning": reasoning_text,
                            "subtask_label": subtask,
                            "image_size": [image_size[0], image_size[1]],
                        },
                    }
                    writer.write(json.dumps(sample, ensure_ascii=False) + "\n")
                    qid_counter += 1
                    sample_counter += 1
                    written_for_hdf += 1
                    per_top_counter[top] += 1
                    per_label_counter[subtask] += 1

                per_hdf_counter[rel_hdf] = {
                    "num_frames": num_samples,
                    "written_samples": written_for_hdf,
                }

            if hdf_idx % 50 == 0:
                print(f"[progress] processed {hdf_idx}/{len(reasoning_hdfs)} hdf, samples={sample_counter}")

    with open(prompt_txt, "w", encoding="utf-8") as f:
        f.write("[SYSTEM]\n")
        f.write(SYSTEM_PROMPT + "\n\n")
        f.write("[USER_TEMPLATE_EXAMPLE]\n")
        f.write(build_user_prompt("Example reasoning: remove obstacle first, then execute target grasp.", allowed_labels))
        f.write("\n")

    summary = {
        "root": str(root),
        "included_toplevels": args.toplevels,
        "num_reasoning_hdf": len(reasoning_hdfs),
        "total_written_samples": sample_counter,
        "frame_stride": int(args.frame_stride),
        "image_size": [image_size[0], image_size[1]],
        "jpeg_quality": int(args.jpeg_quality),
        "num_unique_subtasks": len(allowed_labels),
        "allowed_subtasks": allowed_labels,
        "samples_per_dataset_group": dict(sorted(per_top_counter.items())),
        "samples_per_subtask": dict(sorted(per_label_counter.items())),
        "per_hdf_written": per_hdf_counter,
        "output_jsonl": str(out_jsonl),
        "prompt_preview": str(prompt_txt),
    }
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"[done] wrote {sample_counter} samples -> {out_jsonl}")
    print(f"[done] summary -> {summary_json}")


if __name__ == "__main__":
    main()
