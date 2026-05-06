"""
History-based VLM Planner with Task Completion Verification.
VLM must verify a subtask is COMPLETED before adding it to history.
"""
from __future__ import annotations
from typing import List, Dict, Tuple, Optional
from PIL import Image
import numpy as np
import json
import re
import torch
import logging
from pathlib import Path
from dataclasses import dataclass

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info


def crop_for_vlm(img: Image.Image) -> Image.Image:
    """
    Crop image - only if it is a concatenated image (height > width).
    If height > width, we assume top half is Global/AgentView and bottom is WristView.
    If it's square, we assume it's already a single view.
    """
    w, h = img.size
    if h > w:
        # Concatenated image: keep only upper half (AgentView)
        return img.crop((0, 0, w, h // 2))
    else:
        # Single view (likely square): return as is
        return img


@dataclass
class TaskHistoryEntry:
    """A single COMPLETED task in history."""
    step: int
    subtask: str  # The completed subtask


SYSTEM_PROMPT = """You are a visual inspection expert for a robotic arm task.

VISUAL ANCHORS:
- The cabinet is the brownish-black cube on the RIGHT.
- It has THREE drawer levels: UPPER (top), MIDDLE (center), BOTTOM.

HOW TO IDENTIFY LEVEL:
- NO drawer structure above = UPPER drawer
- ONE closed drawer above = MIDDLE drawer  
- TWO closed drawers above = BOTTOM drawer

VISUAL CUES FOR OPEN DRAWERS:
- An OPEN drawer is extended outward. Look for SIDE depth or vertical gaps.
- The interior may contain objects (e.g., a blue butter container).
- ⚠️ ROBOT ARM MAY OBSCURE DRAWERS. LOOK PAST THE ARM!

OUTPUT FORMAT:
Return ONLY a JSON object:
{
  "observation": "<visual description of all drawers, mentioning any arm occlusion>",
  "current_subtask_completed": true or false,
  "reasoning": "<explain based on visual depth/gaps while looking past the arm>",
  "next_subtask": "<the next logical action: open, close, or butter to...>"
}"""


def _build_messages_with_history_and_current_task(
    completed_history: List[TaskHistoryEntry],
    current_subtask: str,
    current_frame: Image.Image,
    max_history: int = 10,
) -> list:
    """Build messages with completed history + current subtask + current frame."""
    
    user_content = []
    
    # Add completed history
    if completed_history:
        recent_history = completed_history[-max_history:]
        history_text = "=== COMPLETED TASKS ===\n"
        for i, entry in enumerate(recent_history, 1):
            history_text += f"{i}. {entry.subtask} (completed at step {entry.step})\n"
        history_text += "=== END COMPLETED TASKS ===\n\n"
        user_content.append({"type": "text", "text": history_text})
    else:
        user_content.append({"type": "text", "text": "No tasks completed yet.\n\n"})
    
    # Add current subtask being executed
    user_content.append({"type": "text", "text": f"CURRENT SUBTASK YOU ARE TRYING TO COMPLETE: {current_subtask}\n\n"})
    
    # Add current frame
    user_content.append({"type": "text", "text": "CURRENT VIEW:"})
    user_content.append({"type": "image", "image": current_frame})
    
    # Direct Questioning - mimicking standalone success
    user_content.append({"type": "text", "text": f"\n\nAnalyze the image. Look at the cabinet. IS THE {current_subtask.upper()}? Respond with JSON."})
    
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": user_content},
    ]


def _parse_json(output_text: str) -> Tuple[bool, Optional[str], Optional[str], Optional[str]]:
    """
    Parse JSON response from VLM.
    Returns (is_completed, next_subtask, observation, reasoning).
    """
    try:
        match = re.search(r'\{[^{}]*\}', output_text, re.DOTALL)
        if match:
            data = json.loads(match.group(0))
            is_completed = data.get("current_subtask_completed", False)
            if isinstance(is_completed, str):
                is_completed = is_completed.lower() == "true"
            return (
                is_completed,
                data.get("next_subtask"),
                data.get("observation"),
                data.get("reasoning"),
            )
    except Exception:
        pass
    return False, None, None, None


class HistoryPlannerWithVerification:
    """
    VLM Planner that verifies task completion before adding to history.
    Only COMPLETED tasks are added to history.
    """
    
    def __init__(
        self,
        model_dir: str,
        max_history: int = 10,
        max_new_tokens: int = 256,
        device: str = "cuda:0",
        logger: Optional[logging.Logger] = None,
    ):
        self.max_history = max_history
        self.max_new_tokens = max_new_tokens
        self.device = device
        self.logger = logger
        
        # Task history - only COMPLETED tasks
        self.completed_history: List[TaskHistoryEntry] = []
        self._current_subtask = "open upper drawer"
        
        # Load model
        print(f"Loading VLM from {model_dir}...")
        self.processor = AutoProcessor.from_pretrained(model_dir)
        
        # For 32B model: Use 3 GPUs
        max_memory = {
            0: "22GiB",
            1: "22GiB",
            2: "22GiB",
        }
        
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_dir, 
            torch_dtype=torch.bfloat16, 
            device_map="auto",
            max_memory=max_memory,
            trust_remote_code=True,
            local_files_only=True
        )
        self.model.eval()
        print("VLM loaded successfully!")
        
        # Logging
        self._trace_fh = None
        self.run_dir = None
        self._step_counter = 0
    
    def reset_episode(
        self, 
        instruction: Optional[str] = None, 
        run_dir: Optional[str | Path] = None,
        logger: Optional[logging.Logger] = None
    ):
        """Reset for new episode."""
        self.completed_history = []
        self._current_subtask = "open upper drawer"
        self._step_counter = 0
        
        if logger:
            self.logger = logger
        
        if run_dir:
            self.run_dir = Path(run_dir)
            self.run_dir.mkdir(parents=True, exist_ok=True)
            
            if self._trace_fh is not None:
                try:
                    self._trace_fh.close()
                except Exception:
                    pass
            
            self._trace_fh = open(self.run_dir / "vlm_trace.jsonl", "w")
        
        if self.logger:
            self.logger.info("HistoryPlannerWithVerification reset.")
            self.logger.info(f"Initial subtask: {self._current_subtask}")
    
    def infer_sync(self, main_rgb: np.ndarray, step_idx: int) -> str:
        """
        Synchronous VLM inference with task completion verification.
        
        Returns:
            The current subtask string (may change if completed).
        """
        # Convert numpy to PIL and crop
        current_frame_pil = Image.fromarray(main_rgb.astype(np.uint8))
        current_frame_cropped = crop_for_vlm(current_frame_pil)
        
        # Save cropped image for inspection
        if self.run_dir:
            img_save_dir = self.run_dir / "vlm_images"
            img_save_dir.mkdir(parents=True, exist_ok=True)
            img_save_path = img_save_dir / f"vlm_step_{step_idx:03d}.png"
            current_frame_cropped.save(img_save_path)
            if self.logger:
                self.logger.info(f"Saved VLM input image to: {img_save_path}")
        
        # Build messages
        messages = _build_messages_with_history_and_current_task(
            self.completed_history,
            self._current_subtask,
            current_frame_cropped,
            max_history=self.max_history
        )
        
        # DEBUG: Log full messages to troubleshoot discrepancy
        if self.logger:
            import json
            # Create a serializable version of messages (strip images for logging)
            printable_messages = []
            for m in messages:
                content = []
                for c in m["content"]:
                    if c["type"] == "text":
                        content.append(c)
                    else:
                        content.append({"type": "image", "content": "<IMAGE_DATA>"})
                printable_messages.append({"role": m["role"], "content": content})
            self.logger.info(f"VLM @t={step_idx} FULL MESSAGES:\n{json.dumps(printable_messages, indent=2)}")
        
        # Prepare inputs
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text], images=image_inputs, videos=video_inputs,
            padding=True, return_tensors="pt"
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate
        with torch.inference_mode():
            gen = self.model.generate(
                **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
            )
        
        trimmed = gen[0][len(inputs["input_ids"][0]):]
        out_text = self.processor.decode(trimmed, skip_special_tokens=True)
        
        # Parse response
        is_completed, next_subtask, observation, reasoning = _parse_json(out_text)
        
        # If current subtask is completed, add to history and move to next
        old_subtask = self._current_subtask
        if is_completed:
            # Add to completed history
            entry = TaskHistoryEntry(
                step=self._step_counter,
                subtask=self._current_subtask,
            )
            self.completed_history.append(entry)
            
            # Move to next subtask
            if next_subtask:
                self._current_subtask = next_subtask
            
            if self.logger:
                self.logger.info(f"✓ COMPLETED: {old_subtask}")
                self.logger.info(f"→ NEXT: {self._current_subtask}")
        
        self._step_counter += 1
        
        # Log
        self._append_trace({
            "step": step_idx,
            "current_subtask": old_subtask,
            "is_completed": is_completed,
            "next_subtask": self._current_subtask,
            "observation": observation,
            "reasoning": reasoning,
            "completed_count": len(self.completed_history),
            "out_text": out_text,
        })
        
        if self.logger:
            self.logger.info(f"VLM @t={step_idx}:")
            self.logger.info(f"  [TASK] {old_subtask}")
            self.logger.info(f"  [OBS] {observation}")
            self.logger.info(f"  [COMPLETED?] {is_completed}")
            self.logger.info(f"  [REASON] {reasoning}")
            self.logger.info(f"  [HISTORY] {self.get_history_summary()}")
        
        return self._current_subtask
    
    def get_current_subtask(self) -> str:
        """Get current subtask."""
        return self._current_subtask
    
    def get_history_summary(self) -> str:
        """Get a text summary of completed tasks."""
        if not self.completed_history:
            return "No completed tasks"
        
        return " → ".join([e.subtask for e in self.completed_history])
    
    def _append_trace(self, record: Dict):
        if self._trace_fh is not None:
            self._trace_fh.write(json.dumps(record) + "\n")
            self._trace_fh.flush()
    
    def close(self):
        if self._trace_fh is not None:
            try:
                self._trace_fh.close()
            except Exception:
                pass
