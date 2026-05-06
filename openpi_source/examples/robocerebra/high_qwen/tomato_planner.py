from __future__ import annotations
from typing import List, Dict, Tuple, Optional
from PIL import Image
import numpy as np
import torch, json, logging

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
from peft import PeftModel
from keyframe_selection import build_visual_memory, get_frames_from_indices
from pathlib import Path

# Default paths
DEFAULT_MODEL_DIR = "/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen2.5-VL-7B-Instruct"
DEFAULT_LORA_PATH = "/data/LFT-W01_data/lhs_data/MEM/openpi/output/memer_qwen2.5_vl_lora/v6-20260115-032009/checkpoint-360"

def _build_messages(
    instruction: str,
    k_main: List[Image.Image], k_wrist: List[Image.Image],
    current_main: Image.Image, current_wrist: Image.Image,
) -> list:
    sys_text = (
    "You are an AI assistant guiding a robot to complete a pouring task.\n"
    "\n"
    "VISUAL UNDERSTANDING - Before deciding, you MUST analyze:\n"
    "- What object is the robot currently holding? (tomato sauce, BBQ sauce, or nothing)\n"
    "- What is the current state of the task? (picking, pouring, placing)\n"
    "- Has the tomato sauce been poured twice? Has the BBQ sauce been poured twice?\n"
    "\n"
    "ACTION TEMPLATES (output EXACTLY one of these):\n"
    "pick tomato sauce\n"
    "pour tomato sauce\n"
    "place tomato sauce\n"
    "pick BBQ sauce\n"
    "pour BBQ sauce\n"
    "place BBQ sauce\n"
    "\n"
    "LOGIC:\n"
    "- First pick up tomato sauce, pour it twice, then place it in the basket\n"
    "- Then pick up BBQ sauce, pour it twice, then place it in the same container\n"
    "\n"
    "OUTPUT FORMAT - Return a JSON with your reasoning:\n"
    "{\n"
    '  "observation": "<describe what you see: current object, robot state>",\n'
    '  "reasoning": "<based on observation, what should happen next>",\n'
    '  "current_subtask": "<one template from above>",\n'
    '  "keyframe_positions": [1] or []\n'
    "}\n"
)


    user = [{"type": "text", "text": f"Task: {instruction}"}]
    
    # Add keyframes if available
    if k_main:
        user.append({"type": "text", "text": f"\n--- KEYFRAMES ({len(k_main)} saved critical moments) ---"})
        for i, (gm, gw) in enumerate(zip(k_main, k_wrist)):
            user.append({"type": "text", "text": f"\nKeyframe {i+1}:"})
            user.append({"type": "image", "image": gm})
            if gw is not None:
                user.append({"type": "image", "image": gw})
    
    # Add current frame
    user.append({"type": "text", "text": "\n--- CURRENT FRAME (index 1) ---"})
    user.append({"type": "image", "image": current_main})
    if current_wrist is not None:
        user.append({"type": "image", "image": current_wrist})
    
    return [
        {"role": "system", "content": [{"type": "text", "text": sys_text}]},
        {"role": "user", "content": user},
    ]

def _parse_json(output_text: str, max_pos: int) -> Tuple[str, List[int]]:
    s = output_text.strip()
    if s.startswith("```"):
        lines = s.splitlines()
        if lines:
            lines = lines[1:]
        # drop trailing fence if present
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    try:
        j = json.loads(s)
        sub = str(j.get("current_subtask", "")).strip()
        pos = [int(p) for p in j.get("keyframe_positions", []) if isinstance(p, (int, float))]
        pos = [p for p in pos if 1 <= p <= max_pos]
        return sub, pos
    except Exception:
        return "", []


class MemPlanner:
    """
    Online high-level planner (Qwen2.5-VL) with MemER-style memory.
    Push RGB frames -> every `infer()` returns current_subtask (string).
    Supports LoRA weights loading.
    """
    def __init__(
        self,
        model_dir: str = DEFAULT_MODEL_DIR,
        instruction: str = "",
        lora_path: str = DEFAULT_LORA_PATH,
        n_recent: int = 8,
        d_merge: int = 6,
        k_max: int = 16,
        max_new_tokens: int = 128,
        device_map: str = "auto",
        torch_dtype = torch.bfloat16,
        logger: Optional[logging.Logger] = None,
    ):
        self.processor = AutoProcessor.from_pretrained(model_dir)
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_dir, torch_dtype=torch_dtype, device_map=device_map, trust_remote_code=True
        )
        
        # Load LoRA weights if provided
        if lora_path and Path(lora_path).exists():
            if logger:
                logger.info(f"Loading LoRA weights from {lora_path}")
            self.model = PeftModel.from_pretrained(base_model, lora_path)
        else:
            if logger:
                logger.warning(f"LoRA path not found, using base model only")
            self.model = base_model
            
        self.model.eval()
        self.instruction = instruction
        self.n_recent = n_recent
        self.d_merge = d_merge
        self.k_max = k_max
        self.max_new_tokens = max_new_tokens


        # Logging
        self.logger = logger  # set in eval loop
        self._trace_fh = None  # jsonl handle; opened per-episode
        self.run_dir: Optional[Path] = None
        self.kf_dir: Optional[Path] = None

        # streaming states
        self.R_main: List[Image.Image] = []                  
        self.R_wrist: List[Image.Image] = []
        
        self.K_main_frames: List[Image.Image] = []           # selected keyframes (images)
        self.K_wrist_frames: List[Image.Image] = []          # selected keyframes (images)
        self.K_indices_abs: List[int] = []                   # selected keyframes (abs indices)

        self.J_hist: List[List[int]] = []                    # candidate abs indices over time

        self.step: int = 0
        self.last_prompt: str = ""                      # last valid subtask
        self.frame_store_main: Dict[int, Image.Image] = {}   # abs idx -> main image
        self.frame_store_wrist: Dict[int, Image.Image] = {}  # abs idx -> wrist image



    def push_rgb(self, main_rgb: np.ndarray, wrist_rgb: np.ndarray = None):
        m_img = Image.fromarray(main_rgb)
        self.frame_store_main[self.step] = m_img
        self.R_main = (self.R_main + [m_img])[-self.n_recent:]

        w_img = Image.fromarray(wrist_rgb)
        self.frame_store_wrist[self.step] = w_img
        self.R_wrist = (self.R_wrist + [w_img])[-self.n_recent:]

        self.step += 1

    def reset_episode(self, instruction: Optional[str] = None, run_dir: Optional[str | Path] = None,
                      logger: Optional[logging.Logger] = None):
        """
        Reset online memory for a new episode, and optionally set a run directory + logger.
        - instruction: optional new task instruction
        - run_dir: directory to save keyframes and a jsonl trace file
        - logger: per-episode logger; if None, keep existing logger
        """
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

        if run_dir is not None:
            self.run_dir = Path(run_dir)
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.kf_dir = self.run_dir / "keyframes"
            self.kf_dir.mkdir(parents=True, exist_ok=True)
            self._trace_fh = open(self.run_dir / "memer_trace.jsonl", "w", encoding="utf-8")
        else:
            self.run_dir = None
            self.kf_dir = None
            self._trace_fh = None

        if self.logger:
            self.logger.info("MemPlanner reset: instruction set, memory cleared.")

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
        """Append a JSON line to memer_trace.jsonl."""
        if self._trace_fh is not None:
            self._trace_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._trace_fh.flush()

    def infer(self) -> str:
        """Run Qwen on (K_frames, current_frame) -> (subtask, J_rel), update memory, return subtask string."""
        if not self.R_main:  # nothing to do
            return self.last_prompt or self.instruction

        # Get current frame (the most recent one)
        current_main = self.R_main[-1]
        current_wrist = self.R_wrist[-1] if self.R_wrist else None
        
        messages = _build_messages(
            self.instruction, 
            self.K_main_frames, 
            self.K_wrist_frames, 
            current_main, 
            current_wrist
        )
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(text=[text], images=image_inputs, videos=video_inputs,
                               padding=True, return_tensors="pt")
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}

        with torch.inference_mode():
            gen = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        trimmed = [out[len(inp):] for inp, out in zip(inputs["input_ids"], gen)]
        out_text = self.processor.batch_decode(trimmed, skip_special_tokens=True,
                                               clean_up_tokenization_spaces=False)[0]
        
        # max_pos=1 since we only have current frame now
        subtask, J_rel = _parse_json(out_text, max_pos=1)

        # convert recent-relative to absolute & update candidates
        N = len(self.R_main)
        recent_start = self.step - N
        J_abs = [recent_start + (p - 1) for p in J_rel if 1 <= p <= len(self.R_main)]
        self.J_hist.append(J_abs)

        # build memory by single-linkage in 1D time (median per cluster)
        self.K_indices_abs = build_visual_memory(self.J_hist, t=self.step, N=N, d=self.d_merge)
        self.K_main_frames = get_frames_from_indices(self.K_indices_abs, self.frame_store_main)
        self.K_wrist_frames = get_frames_from_indices(self.K_indices_abs, self.frame_store_wrist)
        if len(self.K_indices_abs) > self.k_max:
            # keep most recent k_max in time
            self.K_indices_abs = self.K_indices_abs[-self.k_max:]
            self.K_main_frames = self.K_main_frames[-self.k_max:]
            self.K_wrist_frames = self.K_wrist_frames[-self.k_max:]

        self._dump_new_keyframes()
        self._append_trace({
            "t": int(self.step),
            "out_text": out_text,
            "subtask": subtask,
            "J_rel": J_rel,
            "J_abs": J_abs,
            "K_indices_abs": list(self.K_indices_abs),
        })
        if self.logger:
            self.logger.info(f"HL infer @t={self.step}: subtask='{subtask}', J_rel={J_rel}, K={self.K_indices_abs}")

        if subtask:
            self.last_prompt = subtask
        return self.last_prompt or self.instruction
