"""
Base VLM Planner (no LoRA) for drawer task.
Uses only current frame + keyframes (no recent frame window).
Uses the successful prompt from DRAWER_RECOGNITION_TEST.md.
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
from qwen_vl_utils import process_vision_info
from keyframe_selection import build_visual_memory, get_frames_from_indices


def crop_for_vlm(img: Image.Image) -> Image.Image:
    """
    Crop image to focus on cabinet region for better VLM recognition.
    Keep right half (cabinet is on the right) and upper 2/3 (avoid wrist camera view).
    """
    w, h = img.size
    # Right half, upper 2/3
    left = w // 2
    right = w
    top = 0
    bottom = int(h * 0.7)
    return img.crop((left, top, right, bottom))


# System prompt - simple and effective
SYSTEM_PROMPT = """You are an AI assistant guiding a robot to complete a drawer manipulation task.

VISUAL UNDERSTANDING - Before deciding, you MUST analyze:
- Is the UPPER drawer OPEN or CLOSED? (OPEN = you can see inside, gap visible; CLOSED = flat surface)
- Is the MIDDLE drawer OPEN or CLOSED?
- Is the BOTTOM drawer OPEN or CLOSED?
- If a drawer is OPEN, what's inside? (EMPTY or HAS ITEMS like butter)
- Where is the robot arm in the image?

HOW TO DETERMINE WHICH DRAWER IS OPEN:
- The cabinet has THREE drawer levels: UPPER (top), MIDDLE (center), BOTTOM.
- To identify which drawer is open, look at what is ABOVE the open drawer:
  * If there is NO drawer structure above the open drawer (just wall/ceiling) = UPPER drawer
  * If there is ONE closed drawer above = MIDDLE drawer
  * If there are TWO closed drawers above = BOTTOM drawer

ACTION TEMPLATES (output EXACTLY one of these):
- open upper drawer
- close upper drawer
- open middle drawer
- close middle drawer
- open bottom drawer
- close bottom drawer
- butter to drawer

LOGIC:
- If all drawers are CLOSED, start with upper drawer -> 'open upper drawer'
- If upper drawer is OPEN and EMPTY -> 'close upper drawer', then check middle
- If upper drawer is OPEN and HAS BUTTER -> remember this! This is where to put butter later
- Same logic for middle and bottom drawers
- After checking all drawers, if you found butter in a drawer, go to 'butter to drawer'

OUTPUT FORMAT - Return a JSON:
{
  "observation": "<describe what you see: each drawer status, any items visible>",
  "reasoning": "<based on observation, what should happen next>",
  "current_subtask": "<one action template from above>",
  "keyframe_positions": [1] or []
}"""


def _build_messages_base(
    keyframes: List[Image.Image],
    current_frame: Image.Image,
) -> list:
    """Build messages with keyframes + current frame only."""
    
    user_content = []
    
    # Add keyframes if available
    if keyframes:
        user_content.append({"type": "text", "text": f"Historical keyframes ({len(keyframes)} saved critical moments):"})
        for i, kf in enumerate(keyframes):
            user_content.append({"type": "text", "text": f"Keyframe {i+1}:"})
            user_content.append({"type": "image", "image": kf})
    
    # Add current frame
    user_content.append({"type": "text", "text": "Current frame (what the robot sees NOW):"})
    user_content.append({"type": "image", "image": current_frame})
    
    user_content.append({"type": "text", "text": "Based on the current frame, determine the next action."})
    
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": user_content},
    ]


def _parse_json(output_text: str) -> Tuple[str, List[int], str, str]:
    """Parse JSON response from VLM. Returns (subtask, keyframe_positions, observation, reasoning)."""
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
        sub = str(j.get("current_subtask", "")).strip()
        pos = [int(p) for p in j.get("keyframe_positions", []) if isinstance(p, (int, float))]
        obs = str(j.get("observation", "")).strip()
        reason = str(j.get("reasoning", "")).strip()
        return sub, pos, obs, reason
    except Exception:
        return "", [], "", ""


class BasePlannerAsync:
    """
    Async high-level planner using base Qwen2.5-VL (no LoRA).
    Uses only current frame + keyframes (no recent frame window).
    """
    def __init__(
        self,
        model_dir: str,
        k_max: int = 8,
        max_new_tokens: int = 256,
        device: str = "cuda:0",
        logger: Optional[logging.Logger] = None,
    ):
        self.device = device
        self.k_max = k_max
        self.max_new_tokens = max_new_tokens
        self.logger = logger
        
        # Load base model (no LoRA)
        print(f"Loading base VLM from {model_dir}...")
        self.processor = AutoProcessor.from_pretrained(model_dir)
        
        # For 32B model: Use 3 GPUs (CUDA_VISIBLE_DEVICES=1,2,3 → PyTorch [0,1,2])
        # Each 4090 has ~24GB, allocate ~22GB per GPU to be safe
        # Total: 66GB available, 32B model needs ~65GB
        max_memory = {
            0: "22GiB",     # Physical GPU 1
            1: "22GiB",     # Physical GPU 2
            2: "22GiB",     # Physical GPU 3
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
        print("Base VLM loaded successfully!")
        
        # === ASYNC COMPONENTS ===
        self._subtask_buffer = "open upper drawer"
        self._buffer_lock = threading.Lock()
        self._frame_queue = queue.Queue(maxsize=1)
        self._running = False
        self._vlm_thread = None
        
        # Logging
        self._trace_fh = None
        self.run_dir: Optional[Path] = None
        self.kf_dir: Optional[Path] = None
        
        # Memory
        self.K_main_frames: List[Image.Image] = []
        self.K_indices_abs: List[int] = []
        self.J_hist: List[List[int]] = []
        
        self.step: int = 0
        self.frame_store_main: Dict[int, Image.Image] = {}
        self._saved_k_indices = set()
        self.d_merge = 6
    
    def _vlm_worker(self):
        """Background thread: process frames and update buffer."""
        while self._running:
            try:
                try:
                    frame_data = self._frame_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                
                step_idx, current_frame, keyframes = frame_data
                
                # Build messages
                messages = _build_messages_base(keyframes, current_frame)
                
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
                subtask, J_rel, observation, reasoning = _parse_json(out_text)
                
                # Update buffer if valid subtask
                if subtask:
                    with self._buffer_lock:
                        self._subtask_buffer = subtask
                
                # Update keyframe candidates
                if J_rel:
                    self.J_hist.append([step_idx])  # Current frame as keyframe candidate
                
                # Build memory
                if self.J_hist:
                    self.K_indices_abs = build_visual_memory(self.J_hist, t=step_idx, N=1, d=self.d_merge)
                    self.K_main_frames = get_frames_from_indices(self.K_indices_abs, self.frame_store_main)
                    
                    if len(self.K_indices_abs) > self.k_max:
                        self.K_indices_abs = self.K_indices_abs[-self.k_max:]
                        self.K_main_frames = self.K_main_frames[-self.k_max:]
                
                self._dump_new_keyframes()
                self._append_trace({
                    "t": int(step_idx),
                    "subtask": subtask,
                    "observation": observation,
                    "reasoning": reasoning,
                    "J_rel": J_rel,
                    "K_indices_abs": list(self.K_indices_abs),
                    "out_text": out_text,
                })
                
                if self.logger:
                    self.logger.info(f"VLM @t={step_idx}:")
                    self.logger.info(f"  [OBS] {observation}")
                    self.logger.info(f"  [REASON] {reasoning}")
                    self.logger.info(f"  [ACTION] {subtask}")
                    
            except Exception as e:
                if self.logger:
                    self.logger.error(f"VLM worker error: {e}")
    
    def push_rgb(self, main_rgb: np.ndarray, wrist_rgb: np.ndarray = None, sample_interval: int = 5):
        """Push a new frame. Original stored for keyframes, cropped sent to VLM every N steps."""
        m_img = Image.fromarray(main_rgb)
        self.frame_store_main[self.step] = m_img
        
        # Crop for VLM - focus on cabinet region
        cropped_current = crop_for_vlm(m_img)
        cropped_keyframes = [crop_for_vlm(kf) for kf in self.K_main_frames[:self.k_max]]
        
        # Only send to VLM every sample_interval steps (to match training data sampling rate)
        if self.step % sample_interval == 0:
            try:
                try:
                    self._frame_queue.get_nowait()
                except queue.Empty:
                    pass
                self._frame_queue.put_nowait((
                    self.step,
                    cropped_current,  # Cropped current frame for VLM
                    cropped_keyframes  # Cropped keyframes for VLM
                ))
            except queue.Full:
                pass
        
        self.step += 1
    
    def get_current_subtask(self) -> str:
        """Get current subtask from buffer."""
        with self._buffer_lock:
            return self._subtask_buffer
    
    def reset_episode(
        self, 
        instruction: Optional[str] = None, 
        run_dir: Optional[str | Path] = None,
        logger: Optional[logging.Logger] = None
    ):
        """Reset for new episode."""
        self._stop_vlm_thread()
        
        if self._trace_fh is not None:
            try:
                self._trace_fh.close()
            except Exception:
                pass
            self._trace_fh = None
        
        if logger is not None:
            self.logger = logger
        
        self.frame_store_main = {}
        self.K_indices_abs = []
        self.K_main_frames = []
        self.J_hist = []
        self.step = 0
        self._saved_k_indices = set()
        
        with self._buffer_lock:
            self._subtask_buffer = "open upper drawer"
        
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
            self._trace_fh = open(self.run_dir / "base_vlm_trace.jsonl", "w", encoding="utf-8")
        else:
            self.run_dir = None
            self.kf_dir = None
            self._trace_fh = None
        
        self._start_vlm_thread()
        
        if self.logger:
            self.logger.info("BasePlannerAsync reset.")
    
    def _start_vlm_thread(self):
        self._running = True
        self._vlm_thread = threading.Thread(target=self._vlm_worker, daemon=True)
        self._vlm_thread.start()
    
    def _stop_vlm_thread(self):
        self._running = False
        if self._vlm_thread is not None:
            self._vlm_thread.join(timeout=2.0)
            self._vlm_thread = None
    
    def _dump_new_keyframes(self):
        if self.kf_dir is None:
            return
        new_indices = [idx for idx in self.K_indices_abs if idx not in self._saved_k_indices]
        for idx in new_indices:
            gm = self.frame_store_main.get(idx)
            if gm is not None:
                gm.save(self.kf_dir / f"kf_abs{idx:06d}_main.jpg")
        self._saved_k_indices.update(new_indices)
    
    def _append_trace(self, record: Dict):
        if self._trace_fh is not None:
            self._trace_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._trace_fh.flush()
    
    def infer(self) -> str:
        return self.get_current_subtask()
    
    def infer_sync(self, main_rgb: np.ndarray, step_idx: int) -> str:
        """
        Synchronous VLM inference - blocks until VLM completes.
        Returns the subtask string.
        
        Args:
            main_rgb: Current frame as numpy array (H, W, C)
            step_idx: Current step index for logging
        """
        # Convert numpy to PIL
        current_frame_pil = Image.fromarray(main_rgb.astype(np.uint8))
        
        # Crop for VLM
        current_frame_cropped = crop_for_vlm(current_frame_pil)
        
        # Get keyframes (cropped versions) - K_main_frames are already PIL Images
        keyframes = [crop_for_vlm(f) for f in self.K_main_frames] if self.K_main_frames else []
        
        # Build messages
        messages = _build_messages_base(keyframes, current_frame_cropped)
        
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
        subtask, J_rel, observation, reasoning = _parse_json(out_text)
        
        # Update buffer if valid subtask
        if subtask:
            with self._buffer_lock:
                self._subtask_buffer = subtask
        
        # Store original frame as PIL Image for keyframes
        self.frame_store_main[step_idx] = Image.fromarray(main_rgb.astype(np.uint8))
        
        # Update keyframe candidates
        if J_rel:
            self.J_hist.append([step_idx])
        
        # Build memory
        if self.J_hist:
            self.K_indices_abs = build_visual_memory(self.J_hist, t=step_idx, N=1, d=self.d_merge)
            self.K_main_frames = get_frames_from_indices(self.K_indices_abs, self.frame_store_main)
            
            if len(self.K_indices_abs) > self.k_max:
                self.K_indices_abs = self.K_indices_abs[-self.k_max:]
                self.K_main_frames = self.K_main_frames[-self.k_max:]
        
        self._dump_new_keyframes()
        self._append_trace({
            "t": int(step_idx),
            "subtask": subtask,
            "observation": observation,
            "reasoning": reasoning,
            "J_rel": J_rel,
            "K_indices_abs": list(self.K_indices_abs),
            "out_text": out_text,
        })
        
        if self.logger:
            self.logger.info(f"VLM @t={step_idx}:")
            self.logger.info(f"  [OBS] {observation}")
            self.logger.info(f"  [REASON] {reasoning}")
            self.logger.info(f"  [ACTION] {subtask}")
        
        return subtask or self._subtask_buffer
    
    def close(self):
        self._stop_vlm_thread()
        if self._trace_fh is not None:
            try:
                self._trace_fh.close()
            except Exception:
                pass
