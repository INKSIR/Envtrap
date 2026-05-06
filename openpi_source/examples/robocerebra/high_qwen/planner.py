from __future__ import annotations
from typing import List, Dict, Tuple, Optional
from PIL import Image
import numpy as np
import torch, json,logging

from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
from keyframe_selection import build_visual_memory, get_frames_from_indices
from pathlib import Path
def _build_messages(
    instruction: str,
    k_main: List[Image.Image], k_wrist: List[Image.Image],
    r_main: List[Image.Image],  r_wrist: List[Image.Image],
) -> list:
    sys_text = (
    "You are an AI assistant guiding a single-arm robot to complete a household manipulation task.\n"
    "Setting: IDEAL — the scene is static and fully observable.\n"
    "At each call, you must maintain an ordered plan internally and OUTPUT ONLY THE NEXT subtask to execute now.\n"
    "\n"
    "Perception:\n"
    "You receive images from TWO cameras: a GLOBAL view and a WRIST view.\n"
    "Including selected keyframe GLOBAL/WRIST images that summarize important past states.\n"
    "Including the most recent GLOBAL/WRIST frames.\n"
    "\n"
    "You will select your action from the following list of TEMPLATES and fill the placeholders:\n"
    "pick up the <OBJECT> from the <SUPPORT>\n"
    "place the <OBJECT> into the <RECEPTACLE>\n"
    "place the <OBJECT> onto the <SUPPORT>\n"
    "pour <OBJECT> over <TARGET>\n"
    "\n"
    "<OBJECT> is one of cookies,tomato sauce,BBQ sauce,wine,white-yellow mug.\n"
    "<SUPPORT>/<RECEPTACLE> is one of basket,coffee table,frying pan,red coffee mug,wooden tray\n"
    "<TARGET> is one of cookies,basket,coffee table,frying pan,red coffee mug,wooden tray\n"
    "\n"
    "RULES:\n"
    "0) At the beginning of an episode the gripper holds NOTHING. Therefore, before any successful grasp is observed in the WRIST frames, the next subtask MUST be a PICK action.\n"
    "1) If the target object is NOT in the gripper in the recent frames, choose a PICK action.\n"
    "2) If the target object IS already in the gripper, you can choose either a PLACE action or a POUR action.\n"
    "3) POUR actions are used when you need to pour liquid/sauce from a container (like tomato sauce) onto a target.\n"
    "4) Use an imperative phrase (≤15 words) that exactly matches one of the templates after filling placeholders.\n"
    "\n"
    "Notes:\n"
    "- cookies: small items in a box",
    "- tomato sauce: metal can with red/green label and silver top.",
    "- BBQ sauce: short squeeze bottle, brown/orange body, yellow cap.",
    "- wine: tall dark bottle.",
    "- red coffee mug: red mug with white pattern.",
    "- white-yellow mug: white mug with yellow handle.",


    "You will also return a list of values from 1..N to index frames from the GLOBAL recent images that are particularly important to remember (e.g., action boundary or completion).\n"
    "Return at most 2 indices in strictly increasing order.\n"
    "\n"

    "Return ONLY a single JSON object (no prose, NO code fences):\n"
    "{\n"
    '  \"current_subtask\": \"<one filled action template>\",\n'
    '  \"keyframe_positions\": [<list of frame positions from 1-8, if any, from the recent frames to keep track of where the objects were originally placed and then moved.>]\n'
    "}\n"
)

    user = [{"type": "text", "text": f"Task: {instruction}\nKeyframes (GLOBAL/WRIST pairs):"}]
    # interleave global+wrist keyframes (if wrist missing, skip it)
    for gm, gw in zip(k_main, k_wrist):
        user.append({"type": "image", "image": gm})
        user.append({"type": "image", "image": gw})
    user.append({"type": "text", "text": "\nRecent GLOBAL frames (indices 1..N):"})
    for im in r_main:
        user.append({"type": "image", "image": im})
    if any(iw is not None for iw in r_wrist):
        user.append({"type": "text", "text": "\nRecent WRIST frames (for detail):"})
        for iw in r_wrist:
            if iw is not None:
                user.append({"type": "image", "image": iw})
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
    """
    def __init__(
        self,
        model_dir: str,
        instruction: str,
        n_recent: int = 8,
        d_merge: int = 6,
        k_max: int = 16,
        max_new_tokens: int = 128,
        device_map: str = "auto",
        torch_dtype = torch.bfloat16,
        logger: Optional[logging.Logger] = None,
    ):
        self.processor = AutoProcessor.from_pretrained(model_dir)
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_dir, torch_dtype=torch_dtype, device_map=device_map, trust_remote_code=True, local_files_only=True
        )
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
        """Run Qwen on (K_frames, R) -> (subtask, J_rel), update memory, return subtask string."""
        if not self.R_main:  # nothing to do
            return self.last_prompt or self.instruction

        messages = _build_messages(self.instruction, self.K_main_frames, self.K_wrist_frames, self.R_main, self.R_wrist)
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
        
        subtask, J_rel = _parse_json(out_text, max_pos=len(self.R_main))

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
