from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import tyro


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.robocerebra_drawer_hkust import eval_task1_qwen3_async_openpi_inference_vla_cam as base


def infer_sync_state_machine(self, step_idx: int, context_frames_np: list[np.ndarray]) -> str:
    """Restore the historical stage-machine behavior for apples-to-apples reruns."""
    if not context_frames_np:
        return self._current_subtask

    recent_start = step_idx - len(context_frames_np) + 1
    context_frames = []
    for offset, frame in enumerate(context_frames_np):
        abs_idx = recent_start + offset
        f = frame
        if isinstance(frame, np.ndarray):
            f = Image.fromarray(frame.astype(np.uint8))
        if self.crop_right_half:
            f = base._crop_right_half(f)
        self.frame_store_main[abs_idx] = f
        context_frames.append(f)
    self.step = max(self.step, step_idx + 1)

    memory_frames = list(self.K_main_frames)
    memory_indices = list(self.K_indices_abs)
    messages = self._build_messages(memory_frames, context_frames)

    images = []
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list):
            continue
        for c in content:
            if isinstance(c, dict) and c.get("type") == "image" and "image" in c:
                images.append(c["image"])

    text = self.processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    if isinstance(text, list):
        text = text[0]
    inputs = self.processor(
        text=[text], images=images if images else None,
        return_tensors="pt", padding=False,
    )

    inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}

    with torch.inference_mode():
        gen = self.model.generate(
            **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
        )

    trimmed = [out[len(inp):] for inp, out in zip(inputs["input_ids"], gen)]
    out_text = self.processor.batch_decode(
        trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0]

    vlm_subtask, j_rel = base._parse_output(out_text, max_pos=len(context_frames))
    j_abs = [recent_start + (p - 1) for p in j_rel]

    self.J_hist.append(j_abs)
    raw_k_indices = base.build_visual_memory(
        self.J_hist, t=self.step, N=len(context_frames), d=self.d_merge
    )
    self.K_indices_abs = [idx for idx in raw_k_indices if idx < recent_start]
    self.K_main_frames = base.get_frames_from_indices(
        self.K_indices_abs, self.frame_store_main
    )
    if len(self.K_indices_abs) > self.k_max:
        self.K_indices_abs = self.K_indices_abs[-self.k_max:]
        self.K_main_frames = self.K_main_frames[-self.k_max:]

    self._dump_new_keyframes()

    cur_idx = base.SUBTASK_SEQUENCE.index(self._current_subtask) if self._current_subtask in base.SUBTASK_SEQUENCE else 0
    next_idx = min(cur_idx + 1, len(base.SUBTASK_SEQUENCE) - 1)

    if vlm_subtask and vlm_subtask in base.SUBTASK_SEQUENCE:
        vlm_idx = base.SUBTASK_SEQUENCE.index(vlm_subtask)
        if vlm_subtask in self._completed_subtasks:
            if self.logger:
                self.logger.info(f"  [已完成] 忽略 {vlm_subtask}，保持 {self._current_subtask}")
        elif vlm_idx == next_idx and vlm_idx > cur_idx:
            self._advance_votes += 1
            if self._advance_votes >= self._advance_required:
                self._completed_subtasks.add(self._current_subtask)
                self._current_subtask = vlm_subtask
                self._advance_votes = 0
                if self.logger:
                    self.logger.info(f"  [推进] 已完成 {self._completed_subtasks} -> 当前 {vlm_subtask}")
        elif vlm_idx == cur_idx:
            self._advance_votes = 0
        elif vlm_idx > next_idx:
            self._advance_votes = 0
            if self.logger:
                self.logger.info(
                    f"  [忽略跳级] VLM 输出 {vlm_subtask}，当前仍需先完成 {base.SUBTASK_SEQUENCE[next_idx]}"
                )
        else:
            self._advance_votes = 0
            if self.logger:
                self.logger.info(f"  [忽略旧] VLM 输出 {vlm_subtask}，保持 {self._current_subtask}")

    subtask = self._current_subtask

    if self.run_dir is not None:
        image_rel = self._save_vlm_input_bundle(
            step_idx=step_idx,
            memory_frames=memory_frames,
            memory_indices=memory_indices,
            context_frames=context_frames,
            subtask=subtask,
        )
    else:
        image_rel = None

    self._append_trace({
        "t": int(step_idx),
        "subtask": subtask,
        "keyframe_positions": j_rel,
        "J_abs": j_abs,
        "K_indices_abs": list(self.K_indices_abs),
        "out_text": out_text.strip()[:600],
        "image": image_rel,
    })

    if self.logger:
        self.logger.info(f"VLM @t={step_idx}: subtask='{subtask}'")
        self.logger.info(f"  keyframe_positions={j_rel}, J_abs={j_abs}, K={self.K_indices_abs}")
        self.logger.info(f"  VLM raw: {out_text[:200]}")

    return self._current_subtask


def main(args: base.Args) -> None:
    base.SyncLoRAPlanner.infer_sync = infer_sync_state_machine
    logging.basicConfig(level=logging.INFO)
    base.eval_task1(args)


if __name__ == "__main__":
    tyro.cli(main)
