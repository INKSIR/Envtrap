"""
Local VLM-based Planner for Tomato/BBQ Task
Uses trained Qwen2.5-VL LoRA model instead of GPT API
"""
from __future__ import annotations
from typing import List, Dict, Tuple, Optional
from PIL import Image
import numpy as np
import json
import logging
from pathlib import Path
import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from peft import PeftModel

# Default paths
DEFAULT_BASE_MODEL = "/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen2.5-VL-7B-Instruct"
DEFAULT_LORA_PATH = "/data/LFT-W01_data/lhs_data/MEM/openpi/output/memer_qwen2.5_vl_lora/v6-20260115-032009/checkpoint-360"

SYSTEM_PROMPT = """You are a robotic planning assistant.
Given historical keyframes (long-term memory) and recent video frames (short-term context), you must:
1. Identify the current subtask (current_primitive).
2. Mark 1-indexed positions of any keyframes within the recent video context (keyframe_positions).
Output your answer as a JSON object."""

GLOBAL_PROMPT = "Pick up the tomato sauce, pour it twice and put it into the basket, then pick up the BBQ sauce, pour it twice and put it into the same container."


def _parse_json(output_text: str, max_pos: int = 8) -> Tuple[str, List[int]]:
    """Parse JSON response from VLM."""
    s = output_text.strip()
    
    # Remove thinking tags if present
    if '<think>' in s:
        think_end = s.find('</think>')
        if think_end != -1:
            s = s[think_end + 8:].strip()
    
    # Remove code fences
    if s.startswith("```"):
        lines = s.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    
    # Try to find JSON object
    start = s.find('{')
    end = s.rfind('}')
    if start != -1 and end != -1:
        s = s[start:end+1]
    
    try:
        j = json.loads(s)
        sub = str(j.get("current_primitive", j.get("current_subtask", ""))).strip()
        pos = [int(p) for p in j.get("keyframe_positions", []) if isinstance(p, (int, float))]
        pos = [p for p in pos if 1 <= p <= max_pos]
        return sub, pos
    except Exception as e:
        logging.warning(f"Failed to parse JSON: {e}, raw: {s[:200]}")
        return "", []


class LocalVLMPlanner:
    """
    Online high-level planner using local Qwen2.5-VL LoRA model.
    Push RGB frames -> every `infer()` returns current_subtask (string).
    
    Key features:
    1. Selective keyframe marking (focus on kinematic-important frames)
    2. High-frequency HL updates
    3. Buffer logic (one store, one fetch)
    """
    def __init__(
        self,
        instruction: str,
        base_model_path: str = DEFAULT_BASE_MODEL,
        lora_path: str = DEFAULT_LORA_PATH,
        n_recent: int = 8,
        k_max: int = 8,  # 限制关键帧数量
        device: str = "cuda:0",
        logger: Optional[logging.Logger] = None,
    ):
        self.instruction = instruction
        self.n_recent = n_recent
        self.k_max = k_max
        self.device = device
        self.logger = logger
        
        # Load model
        self._load_model(base_model_path, lora_path)
        
        # Logging
        self._trace_fh = None
        self.run_dir: Optional[Path] = None
        self.kf_dir: Optional[Path] = None

        # Streaming states
        self.R_main: List[Image.Image] = []                  
        self.R_wrist: List[Image.Image] = []
        
        self.K_main_frames: List[Image.Image] = []
        self.K_wrist_frames: List[Image.Image] = []
        self.K_indices_abs: List[int] = []

        self.step: int = 0
        self.last_prompt: str = ""
        self.frame_store_main: Dict[int, Image.Image] = {}
        self.frame_store_wrist: Dict[int, Image.Image] = {}
        self._saved_k_indices = set()
        
        # Buffer for async processing
        self.pending_result: Optional[str] = None
        
    def _load_model(self, base_model_path: str, lora_path: str):
        """Load the VLM model with LoRA weights."""
        if self.logger:
            self.logger.info(f"Loading base model from {base_model_path}")
        
        self.processor = AutoProcessor.from_pretrained(base_model_path, trust_remote_code=True)
        
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            base_model_path,
            torch_dtype=torch.bfloat16,
            device_map=self.device,
            trust_remote_code=True,
        )
        
        if lora_path and Path(lora_path).exists():
            if self.logger:
                self.logger.info(f"Loading LoRA weights from {lora_path}")
            self.model = PeftModel.from_pretrained(base_model, lora_path)
        else:
            if self.logger:
                self.logger.warning(f"LoRA path not found, using base model only")
            self.model = base_model
            
        self.model.eval()
        
    def push_rgb(self, main_rgb: np.ndarray, wrist_rgb: np.ndarray = None):
        """Push new RGB frames to the buffer."""
        m_img = Image.fromarray(main_rgb)
        self.frame_store_main[self.step] = m_img
        self.R_main = (self.R_main + [m_img])[-self.n_recent:]

        if wrist_rgb is not None:
            w_img = Image.fromarray(wrist_rgb)
            self.frame_store_wrist[self.step] = w_img
            self.R_wrist = (self.R_wrist + [w_img])[-self.n_recent:]

        self.step += 1

    def reset_episode(self, instruction: Optional[str] = None, run_dir: Optional[str | Path] = None,
                      logger: Optional[logging.Logger] = None):
        """Reset online memory for a new episode."""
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

        self.R_main, self.R_wrist = [], []
        self.frame_store_main, self.frame_store_wrist = {}, {}
        self.K_indices_abs, self.K_main_frames, self.K_wrist_frames = [], [], []
        self.step = 0
        self.last_prompt = ""
        self._saved_k_indices = set()
        self.pending_result = None

        if run_dir is not None:
            self.run_dir = Path(run_dir)
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.kf_dir = self.run_dir / "keyframes"
            self.kf_dir.mkdir(parents=True, exist_ok=True)
            self._trace_fh = open(self.run_dir / "vlm_trace.jsonl", "w", encoding="utf-8")
        else:
            self.run_dir = None
            self.kf_dir = None
            self._trace_fh = None

        if self.logger:
            self.logger.info("LocalVLMPlanner reset: instruction set, memory cleared.")

    def _build_prompt_text(self) -> Tuple[str, List[Image.Image]]:
        """Build the prompt text and image list for VLM."""
        all_images = []
        
        # Long-term memory (keyframes)
        memory_paths = self.K_main_frames[-self.k_max:]
        
        # Short-term context (recent frames)
        context_frames = self.R_main[-self.n_recent:]
        
        user_text = f"Global Task: {GLOBAL_PROMPT}\n"
        
        if memory_paths:
            user_text += f"Here are {len(memory_paths)} historical keyframes (long-term memory): "
            user_text += " ".join(["<image>"] * len(memory_paths))
            user_text += "\n"
            all_images.extend(memory_paths)
            
        user_text += f"Current Instruction: {self.instruction}\n"
        user_text += f"Here is the recent video context ({len(context_frames)} frames): "
        user_text += " ".join(["<image>"] * len(context_frames))
        
        all_images.extend(context_frames)
        
        return user_text, all_images
    
    def _dump_new_keyframes(self):
        """Save newly added keyframes to disk."""
        if self.kf_dir is None:
            return
        new_indices = [idx for idx in self.K_indices_abs if idx not in self._saved_k_indices]
        for idx in new_indices:
            gm = self.frame_store_main.get(idx)
            if gm is not None:
                gm.save(self.kf_dir / f"kf_abs{idx:06d}_main.jpg")
            gw = self.frame_store_wrist.get(idx, None)
            if gw is not None:
                gw.save(self.kf_dir / f"kf_abs{idx:06d}_wrist.jpg")    
        self._saved_k_indices.update(new_indices)

    def _append_trace(self, record: Dict):
        """Append a JSON line to trace file."""
        if self._trace_fh is not None:
            self._trace_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._trace_fh.flush()

    def add_keyframe(self, frame_idx: Optional[int] = None):
        """
        Add a keyframe based on kinematic importance.
        If frame_idx is None, adds the current frame.
        """
        idx = frame_idx if frame_idx is not None else (self.step - 1)
        
        if idx in self.K_indices_abs:
            return  # Already a keyframe
            
        if idx in self.frame_store_main:
            self.K_indices_abs.append(idx)
            self.K_main_frames.append(self.frame_store_main[idx])
            
            if idx in self.frame_store_wrist:
                self.K_wrist_frames.append(self.frame_store_wrist[idx])
            
            # Keep only k_max keyframes
            if len(self.K_indices_abs) > self.k_max:
                self.K_indices_abs = self.K_indices_abs[-self.k_max:]
                self.K_main_frames = self.K_main_frames[-self.k_max:]
                self.K_wrist_frames = self.K_wrist_frames[-self.k_max:]
            
            if self.logger:
                self.logger.info(f"Added keyframe at step {idx}, total keyframes: {len(self.K_indices_abs)}")
            
            self._dump_new_keyframes()

    def infer(self) -> str:
        """Run inference via local VLM -> return subtask string."""
        if not self.R_main:
            return self.last_prompt or self.instruction

        user_text, all_images = self._build_prompt_text()
        
        # Build conversation format
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_text},
        ]
        
        # Prepare inputs for Qwen2.5-VL
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        # Process images
        inputs = self.processor(
            text=[text],
            images=all_images if all_images else None,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Generate
        with torch.no_grad():
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=256,
                do_sample=False,
            )
        
        # Decode
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
        ]
        out_text = self.processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        
        # Parse response
        subtask, J_rel = _parse_json(out_text, max_pos=self.n_recent)

        self._append_trace({
            "t": int(self.step),
            "out_text": out_text,
            "subtask": subtask,
            "J_rel": J_rel,
        })
        
        if self.logger:
            self.logger.info(f"HL infer @t={self.step}: subtask='{subtask}', response='{out_text[:200]}...'")

        # Mark keyframes based on VLM output
        if J_rel:
            for pos in J_rel:
                # Convert relative position to absolute index
                abs_idx = self.step - self.n_recent + pos - 1
                if abs_idx >= 0:
                    self.add_keyframe(abs_idx)

        if subtask:
            self.last_prompt = subtask
            
        return self.last_prompt or self.instruction
