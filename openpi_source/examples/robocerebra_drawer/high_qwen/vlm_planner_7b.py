"""
Unified VLM Planner for 7B LoRA model.
Aligned with SFT training format:
1. Vertically concatenated AgentView + WristView (512, 256)
2. Historical keyframes only (no video context)
3. Matching robotic scenario prompts
"""
import os
import json
import torch
import logging
import threading
import queue
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from PIL import Image
import numpy as np

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from peft import PeftModel
from qwen_vl_utils import process_vision_info


class VLMPlanner7B:
    """
    High-level planner for Qwen2.5-VL-7B (LoRA)
    """
    def __init__(
        self,
        model_dir: str,
        lora_dir: Optional[str] = None,
        global_prompt: str = "",
        system_prompt: str = "",
        max_history: int = 16,
        max_new_tokens: int = 128,
        device: str = "cuda:2",  # Using GPU 2 which has more free memory
        logger: Optional[logging.Logger] = None,
    ):
        self.device = device
        self.logger = logger
        self.global_prompt = global_prompt
        self.system_prompt = system_prompt
        self.max_history = max_history
        self.max_new_tokens = max_new_tokens
        
        # Load Model
        print(f"Loading processor from {model_dir}...")
        self.processor = AutoProcessor.from_pretrained(model_dir)
        
        print(f"Loading model on {device}...")
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_dir, 
            torch_dtype=torch.bfloat16, 
            device_map=device,
            trust_remote_code=True
        )
        
        if lora_dir:
            print(f"Loading LoRA adapters from {lora_dir}...")
            self.model = PeftModel.from_pretrained(base_model, lora_dir)
        else:
            self.model = base_model
        
        self.model.eval()
        print("Model loaded successfully!")

        # Async buffer
        self._current_subtask = "open the top drawer"
        self._buffer_lock = threading.Lock()
        self._frame_queue = queue.Queue(maxsize=1)
        self._running = False
        self._vlm_thread = None
        
        # Memory
        self.history_keyframes: List[Image.Image] = []
        self.step = 0
        self.run_dir = None

    def _vlm_worker(self):
        """Worker thread for async inference."""
        while self._running:
            try:
                try:
                    current_frame = self._frame_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                
                # Construct messages
                user_text = f"Global Task: {self.global_prompt}\n"
                if self.history_keyframes:
                    user_text += f"Historical keyframes ({len(self.history_keyframes)} images): "
                    user_text += " ".join(["<image>"] * len(self.history_keyframes))
                    user_text += "\n"
                user_text += "Current observation: <image>\n"
                user_text += "Based on the visual information, determine the current subtask."

                user_content = [{"type": "text", "text": user_text}]
                all_images = self.history_keyframes + [current_frame]
                for img in all_images:
                    user_content.append({"type": "image", "image": img})

                messages = [
                    {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
                    {"role": "user", "content": user_content}
                ]

                # Prepare inputs
                text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                image_inputs, video_inputs = process_vision_info(messages)
                inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}

                # Generate
                with torch.inference_mode():
                    gen = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
                
                trimmed = gen[0][len(inputs["input_ids"][0]):]
                out_text = self.processor.decode(trimmed, skip_special_tokens=True)
                
                # Parse JSON
                try:
                    res = json.loads(out_text.strip().strip('```json').strip('```'))
                    subtask = res.get("current_primitive", "")
                    if subtask:
                        with self._buffer_lock:
                            self._current_subtask = subtask
                except:
                    if self.logger:
                        self.logger.warning(f"VLM failed to output valid JSON: {out_text}")

            except Exception as e:
                if self.logger:
                    self.logger.error(f"VLM Worker error: {e}")

    def push_rgb(self, main_rgb: np.ndarray, wrist_rgb: np.ndarray):
        """
        Concatenate and push frame to queue.
        Matches SFT format: vertical concat (512, 256)
        """
        # Vertical concat
        combined = np.concatenate([main_rgb, wrist_rgb], axis=0) # (512, 256, 3)
        img = Image.fromarray(combined.astype(np.uint8))
        
        # Push to queue (non-blocking)
        try:
            # Clear old
            try: self._frame_queue.get_nowait()
            except queue.Empty: pass
            
            self._frame_queue.put_nowait(img)
        except queue.Full:
            pass
        
        self.step += 1

    def infer(self) -> str:
        """Returns the subtask currently in the buffer."""
        with self._buffer_lock:
            return self._current_subtask

    def add_keyframe(self, main_rgb: np.ndarray, wrist_rgb: np.ndarray):
        """Manually add a keyframe to long-term memory."""
        combined = np.concatenate([main_rgb, wrist_rgb], axis=0)
        img = Image.fromarray(combined.astype(np.uint8))
        self.history_keyframes.append(img)
        if len(self.history_keyframes) > self.max_history:
            self.history_keyframes.pop(0)

    def reset_episode(self, global_prompt: str = "", subtasks: List[str] = None, run_dir: str = None):
        """Reset for new episode."""
        self._stop_vlm_thread()
        self.history_keyframes = []
        self._current_subtask = subtasks[0] if subtasks else "open the top drawer"
        self.step = 0
        
        if global_prompt:
            self.global_prompt = global_prompt
            
        if subtasks:
            subtask_list_str = "\n".join([f"- {st}" for st in subtasks])
            self.system_prompt = f'''You are a visual reasoning assistant for robotic manipulation tasks.
Given the current visual observation, determine the current subtask.

AVAILABLE SUBTASKS (you MUST choose EXACTLY one from this list):
{subtask_list_str}

Respond in JSON: {{"current_primitive": "<subtask>"}}'''
        
        if run_dir:
            self.run_dir = Path(run_dir)
            self.run_dir.mkdir(parents=True, exist_ok=True)
            
        self._start_vlm_thread()

    def _start_vlm_thread(self):
        self._running = True
        self._vlm_thread = threading.Thread(target=self._vlm_worker, daemon=True)
        self._vlm_thread.start()

    def _stop_vlm_thread(self):
        self._running = False
        if self._vlm_thread:
            self._vlm_thread.join(timeout=1.0)
            self._vlm_thread = None
