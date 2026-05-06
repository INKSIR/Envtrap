"""
MemPlanner using trained LoRA VLM for drawer task.
Uses prompts that match the training data format.
Async mode: VLM runs in background thread, updates subtask buffer.
"""
from __future__ import annotations
from typing import List, Dict, Tuple, Optional
from PIL import Image
import numpy as np
import torch
import json
import logging
import threading
import queue
from pathlib import Path

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel
from qwen_vl_utils import process_vision_info
from keyframe_selection import build_visual_memory, get_frames_from_indices


# System prompt matching training data
SYSTEM_PROMPT = """You are a robotic planning assistant specialized in memory-based task understanding.

Your primary task is to understand the current state of a manipulation task by analyzing:
1. Historical keyframes (long-term memory): Critical moments from past actions that help you understand task progress.
2. Recent video frames (short-term context): Consecutive frames showing the current situation.

VISUAL SCENE UNDERSTANDING:
- All frames are captured from the robot's main viewpoint (ego-centric view).
- On the RIGHT side of the view, there is a CABINET with THREE DRAWER levels.
- Pay close attention to the drawer handles - there are THREE handles from top to bottom.
- Observe carefully whether each drawer contains objects and remember the drawer levels.
- The BUTTER is a yellow rectangular object.

AVAILABLE SUBTASKS (you MUST choose EXACTLY one from this list):
1. open the upper drawer
2. close the upper drawer
3. open the middle drawer
4. close the middle drawer
5. open the bottom drawer
6. close the bottom drawer
7. open the upper drawer again
8. place the butter into the drawer
9. close the upper drawer finally

Your output must be a JSON object with:
- current_primitive: The subtask the robot should be performing NOW (must be one from the list above).
- keyframe_positions: 1-indexed positions of important frames in the recent context window.

Analyze the visual sequence carefully to determine the current action stage."""

# Global task prompt matching training data
GLOBAL_PROMPT = """Starting from the upper drawer, open and close all three drawers one by one.
Then find a non-empty drawer and place the object into that non-empty drawer."""


def _build_messages_lora(
    global_prompt: str,
    memory_frames: List[Image.Image],
    context_frames: List[Image.Image],
) -> list:
    """Build messages matching training data format exactly."""
    
    user_content = []
    user_text = f"Global Task: {global_prompt}\n"
    
    if memory_frames:
        user_text += f"Here are {len(memory_frames)} historical keyframes (long-term memory): "
        user_text += " ".join(["<image>"] * len(memory_frames))
        user_text += "\n"
    
    user_text += f"Here is the recent video context ({len(context_frames)} consecutive frames): "
    user_text += " ".join(["<image>"] * len(context_frames))
    user_text += "\nBased on the visual information, determine the current subtask."
    
    user_content.append({"type": "text", "text": user_text})
    
    # Add images in order: memory first, then context
    all_images = memory_frames + context_frames
    for img in all_images:
        user_content.append({"type": "image", "image": img})
    
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": user_content},
    ]


def _parse_json(output_text: str, max_pos: int) -> Tuple[str, List[int]]:
    """Parse JSON response from VLM."""
    s = output_text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    try:
        j = json.loads(s)
        sub = str(j.get("current_primitive", j.get("current_subtask", ""))).strip()
        pos = [int(p) for p in j.get("keyframe_positions", []) if isinstance(p, (int, float))]
        pos = [p for p in pos if 1 <= p <= max_pos]
        return sub, pos
    except Exception:
        return "", []


class MemPlannerLoRA:
    """
    Async high-level planner using trained LoRA VLM for drawer task.
    VLM runs in background thread, updates subtask buffer as fast as possible.
    VLA reads from buffer without blocking.
    """
    def __init__(
        self,
        base_model_dir: str,
        lora_path: str,
        instruction: str = GLOBAL_PROMPT,
        n_recent: int = 8,
        d_merge: int = 6,
        k_max: int = 8,
        max_new_tokens: int = 128,
        device: str = "cuda:0",
        logger: Optional[logging.Logger] = None,
    ):
        self.device = device
        self.instruction = instruction
        self.n_recent = n_recent
        self.d_merge = d_merge
        self.k_max = k_max
        self.max_new_tokens = max_new_tokens
        self.logger = logger
        
        # Load model with LoRA
        print(f"Loading base model from {base_model_dir}...")
        self.processor = AutoProcessor.from_pretrained(base_model_dir)
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base_model_dir, 
            torch_dtype=torch.bfloat16, 
            device_map=device,
            trust_remote_code=True,
            local_files_only=True
        )
        
        print(f"Loading LoRA weights from {lora_path}...")
        self.model = PeftModel.from_pretrained(base_model, lora_path)
        self.model.eval()
        print("Model loaded successfully!")
        
        # === ASYNC COMPONENTS ===
        self._subtask_buffer = "open the upper drawer"  # Current subtask (single item buffer)
        self._buffer_lock = threading.Lock()
        self._frame_queue = queue.Queue(maxsize=1)  # Latest frame for VLM to process
        self._running = False
        self._vlm_thread = None
        
        # Logging
        self._trace_fh = None
        self.run_dir: Optional[Path] = None
        self.kf_dir: Optional[Path] = None
        
        # Streaming states
        self.R_main: List[Image.Image] = []
        self.K_main_frames: List[Image.Image] = []
        self.K_indices_abs: List[int] = []
        self.J_hist: List[List[int]] = []
        
        self.step: int = 0
        self.frame_store_main: Dict[int, Image.Image] = {}
        self._saved_k_indices = set()
    
    def _vlm_worker(self):
        """Background thread: continuously process frames and update buffer."""
        while self._running:
            try:
                # Wait for new frame (timeout to check if still running)
                try:
                    frame_data = self._frame_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                
                step_idx, context_frames, memory_frames = frame_data
                
                # Build messages
                messages = _build_messages_lora(GLOBAL_PROMPT, memory_frames, context_frames)
                
                text = self.processor.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = self.processor(
                    text=[text], images=image_inputs, videos=video_inputs,
                    padding=True, return_tensors="pt"
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                with torch.inference_mode():
                    gen = self.model.generate(
                        **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
                    )
                
                trimmed = gen[0][len(inputs["input_ids"][0]):]
                out_text = self.processor.decode(trimmed, skip_special_tokens=True)
                
                # Parse response
                subtask, J_rel = _parse_json(out_text, max_pos=len(context_frames))
                
                # Update buffer if valid subtask
                if subtask:
                    with self._buffer_lock:
                        self._subtask_buffer = subtask
                
                # Update keyframe candidates
                N = len(context_frames)
                recent_start = step_idx - N
                J_abs = [recent_start + (p - 1) for p in J_rel if 1 <= p <= N]
                self.J_hist.append(J_abs)
                
                # Build memory
                self.K_indices_abs = build_visual_memory(self.J_hist, t=step_idx, N=N, d=self.d_merge)
                self.K_main_frames = get_frames_from_indices(self.K_indices_abs, self.frame_store_main)
                
                if len(self.K_indices_abs) > self.k_max:
                    self.K_indices_abs = self.K_indices_abs[-self.k_max:]
                    self.K_main_frames = self.K_main_frames[-self.k_max:]
                
                self._dump_new_keyframes()
                self._append_trace({
                    "t": int(step_idx),
                    "out_text": out_text,
                    "subtask": subtask,
                    "J_rel": J_rel,
                    "J_abs": J_abs,
                    "K_indices_abs": list(self.K_indices_abs),
                })
                
                if self.logger:
                    self.logger.info(f"VLM @t={step_idx}: subtask='{subtask}'")
                    
            except Exception as e:
                if self.logger:
                    self.logger.error(f"VLM worker error: {e}")
    
    def push_rgb(self, main_rgb: np.ndarray, wrist_rgb: np.ndarray = None, sample_interval: int = 5):
        """Push a new frame. VLM will process asynchronously.
        
        Args:
            sample_interval: Only push to VLM queue every N steps (default 5 to match training data)
        """
        m_img = Image.fromarray(main_rgb)
        self.frame_store_main[self.step] = m_img
        self.R_main = (self.R_main + [m_img])[-self.n_recent:]
        
        # Only send to VLM every sample_interval steps (to match training data sampling rate)
        if self.step % sample_interval == 0:
            try:
                # Clear old frame if any
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    pass
                # Put new frame
                self._frame_queue.put_nowait((
                    self.step,
                    list(self.R_main),  # Copy of context frames
                    list(self.K_main_frames[:self.k_max])  # Copy of memory frames
                ))
            except queue.Full:
                pass
        
        self.step += 1
    
    def get_current_subtask(self) -> str:
        """Get current subtask from buffer (non-blocking)."""
        with self._buffer_lock:
            return self._subtask_buffer
    
    def reset_episode(
        self, 
        instruction: Optional[str] = None, 
        run_dir: Optional[str | Path] = None,
        logger: Optional[logging.Logger] = None
    ):
        """Reset online memory for a new episode."""
        # Stop previous thread if running
        self._stop_vlm_thread()
        
        if self._trace_fh is not None:
            try:
                self._trace_fh.close()
            except Exception:
                pass
            self._trace_fh = None
        
        if instruction is not None:
            self.instruction = instruction
        if logger is not None:
            self.logger = logger
        
        self.R_main = []
        self.frame_store_main = {}
        self.K_indices_abs = []
        self.K_main_frames = []
        self.J_hist = []
        self.step = 0
        self._saved_k_indices = set()
        
        # Reset buffer
        with self._buffer_lock:
            self._subtask_buffer = "open the upper drawer"
        
        # Clear queue
        try:
            while True:
                self._frame_queue.get_nowait()
        except queue.Empty:
            pass
        
        if run_dir is not None:
            self.run_dir = Path(run_dir)
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.kf_dir = self.run_dir / "keyframes"
            self.kf_dir.mkdir(parents=True, exist_ok=True)
            self._trace_fh = open(self.run_dir / "lora_vlm_trace.jsonl", "w", encoding="utf-8")
        else:
            self.run_dir = None
            self.kf_dir = None
            self._trace_fh = None
        
        # Start VLM thread
        self._start_vlm_thread()
        
        if self.logger:
            self.logger.info("MemPlannerLoRA reset: async mode started.")
    
    def _start_vlm_thread(self):
        """Start the background VLM worker thread."""
        self._running = True
        self._vlm_thread = threading.Thread(target=self._vlm_worker, daemon=True)
        self._vlm_thread.start()
    
    def _stop_vlm_thread(self):
        """Stop the background VLM worker thread."""
        self._running = False
        if self._vlm_thread is not None:
            self._vlm_thread.join(timeout=2.0)
            self._vlm_thread = None
    
    def _dump_new_keyframes(self):
        """Save newly added keyframes to disk."""
        if self.kf_dir is None:
            return
        new_indices = [idx for idx in self.K_indices_abs if idx not in self._saved_k_indices]
        for idx in new_indices:
            gm = self.frame_store_main.get(idx)
            if gm is not None:
                gm.save(self.kf_dir / f"kf_abs{idx:06d}_main.jpg")
        self._saved_k_indices.update(new_indices)
    
    def _append_trace(self, record: Dict):
        """Append a JSON line to trace file."""
        if self._trace_fh is not None:
            self._trace_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._trace_fh.flush()
    
    def infer(self) -> str:
        """Compatibility method - just returns current buffer value."""
        return self.get_current_subtask()
    
    def close(self):
        """Clean up resources."""
        self._stop_vlm_thread()
        if self._trace_fh is not None:
            try:
                self._trace_fh.close()
            except Exception:
                pass
