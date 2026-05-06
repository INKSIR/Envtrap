"""
GPT API-based Planner for Drawer Task
Uses HKUST-GZ GPT API instead of local Qwen model
"""
from __future__ import annotations
from typing import List, Dict, Tuple, Optional
from PIL import Image
import numpy as np
import requests
import json
import base64
import io
import logging
from pathlib import Path

# API Configuration
API_URL = "https://gpt-api.hkust-gz.edu.cn/v1/chat/completions"
API_KEY = "07a1f689fe014403a8ccfc9da2f27621fcb88e20bf894e4598f960a66f668194"
MODEL_NAME = "gpt-4"  # gpt-4 -> gpt-4o-2024-08-06 (supports Vision)


def image_to_base64(image: Image.Image, max_size: int = 512) -> str:
    """Convert PIL Image to base64 string. Limited to 512px for API stability."""
    # Resize to reduce token usage but keep enough detail
    if max(image.size) > max_size:
        ratio = max_size / max(image.size)
        new_size = (int(image.size[0] * ratio), int(image.size[1] * ratio))
        image = image.resize(new_size, Image.LANCZOS)
    
    # Convert to base64
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG", quality=85)
    return base64.b64encode(buffered.getvalue()).decode('utf-8')


def build_prompt(
    instruction: str,
    k_main: List[Image.Image],
    k_wrist: List[Image.Image],
    current_main: Image.Image,
    current_wrist: Image.Image,
) -> List[Dict]:
    """Build messages for API call with images encoded as base64 for GPT-4 Vision."""
    
    system_prompt = """You are an AI assistant guiding a robot to complete a drawer manipulation task.

VISUAL SOURCES:
1. MAIN VIEW: Wide angle, good for seeing the whole table and robot position.
2. WRIST VIEW: Close-up from the robot hand. USE THIS to look INSIDE the drawer and see items or check if it's perfectly CLOSED.

STRICT TASK SEQUENCE (Follow this exactly):
1. If UP is CLOSED -> 'open upper drawer'
2. If UP is OPEN -> Check inside:
   a. If UP has ITEMS -> 'butter to drawer' (End of search)
   b. If UP is EMPTY -> 'close upper drawer' (MUST close it before moving to middle!)
3. If UP is CLOSED again (after checking) -> Repeat steps for MIDDLE drawer.

VISUAL DEFINITIONS:
- OPEN: Visible gap, interior shadow, or drawer extended.
- CLOSED: No gap, handle is flush with the frame.
- ITEMS: Any object (e.g., bowl, box) inside the drawer.

OUTPUT FORMAT (JSON):
{
  "observation": "<describe MAIN and WRIST view: is arm blocking? is drawer X open? what is inside?>",
  "reasoning": "<why this subtask? did you just see the previous action finish?>",
  "current_subtask": "<one of: open upper drawer, close upper drawer, open middle drawer, close middle drawer, butter to drawer>"
}"""

    # Build user message with images (GPT-4 Vision format)
    user_content = []
    user_content.append({"type": "text", "text": f"Task: {instruction}\nAnalyzed current images:"})
    
    # Add Current Main Frame
    user_content.append({"type": "text", "text": "\n[1. CURRENT MAIN VIEW]"})
    b64_main = image_to_base64(current_main)
    user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_main}"}})
    
    # Add Current Wrist Frame (Crucial for looking inside)
    if current_wrist:
        user_content.append({"type": "text", "text": "\n[2. CURRENT WRIST VIEW (Look inside or check closed state)]"})
        b64_wrist = image_to_base64(current_wrist)
        user_content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_wrist}"}})
    
    user_content.append({"type": "text", "text": "\nProvide next action in JSON format."})
    
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_content}
    ]


def _parse_json(output_text: str, max_pos: int = 1) -> Tuple[str, List[int]]:
    """Parse JSON response from API."""
    s = output_text.strip()
    
    # Remove thinking tags if present
    if '<think>' in s:
        # Find content after </think>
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
        sub = str(j.get("current_subtask", "")).strip()
        pos = [int(p) for p in j.get("keyframe_positions", []) if isinstance(p, (int, float))]
        pos = [p for p in pos if 1 <= p <= max_pos]
        return sub, pos
    except Exception as e:
        logging.warning(f"Failed to parse JSON: {e}, raw: {s[:200]}")
        return "", []


class GPTPlanner:
    """
    Online high-level planner using GPT API.
    Push RGB frames -> every `infer()` returns current_subtask (string).
    """
    def __init__(
        self,
        instruction: str,
        api_url: str = API_URL,
        api_key: str = API_KEY,
        model: str = MODEL_NAME,
        n_recent: int = 8,
        d_merge: int = 6,
        k_max: int = 16,
        logger: Optional[logging.Logger] = None,
    ):
        self.api_url = api_url
        self.api_key = api_key
        self.model = model
        self.instruction = instruction
        self.n_recent = n_recent
        self.d_merge = d_merge
        self.k_max = k_max

        # Logging
        self.logger = logger
        self._trace_fh = None
        self.run_dir: Optional[Path] = None
        self.kf_dir: Optional[Path] = None

        # streaming states
        self.R_main: List[Image.Image] = []                  
        self.R_wrist: List[Image.Image] = []
        
        self.K_main_frames: List[Image.Image] = []
        self.K_wrist_frames: List[Image.Image] = []
        self.K_indices_abs: List[int] = []

        self.J_hist: List[List[int]] = []

        self.step: int = 0
        self.last_prompt: str = ""
        self.frame_store_main: Dict[int, Image.Image] = {}
        self.frame_store_wrist: Dict[int, Image.Image] = {}
        self._saved_k_indices = set()
        
        # Task lock mechanism
        self.task_lock_until: int = 0  # step until which we lock the current task
        self.lock_duration: int = 30   # how many steps to lock after task change

    def push_rgb(self, main_rgb: np.ndarray, wrist_rgb: np.ndarray = None):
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
        self.J_hist = []
        self.task_lock_until = 0  # reset task lock

        if run_dir is not None:
            self.run_dir = Path(run_dir)
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.kf_dir = self.run_dir / "keyframes"
            self.kf_dir.mkdir(parents=True, exist_ok=True)
            self._trace_fh = open(self.run_dir / "gpt_trace.jsonl", "w", encoding="utf-8")
        else:
            self.run_dir = None
            self.kf_dir = None
            self._trace_fh = None

        if self.logger:
            self.logger.info("GPTPlanner reset: instruction set, memory cleared.")

    def _call_api(self, messages: List[Dict]) -> str:
        """Call the API with better compatibility and error tracing."""
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}"
        }
        
        is_kimi = "moonshot" in self.api_url or "kimi" in self.model
        
        data = {
            "model": self.model,
            "messages": messages,
        }
        
        if is_kimi:
            data["stream"] = True
            data["temperature"] = 1.0
            data["max_tokens"] = 16000
        else:
            data["stream"] = False # School API might prefer non-streaming

        try:
            if not data.get("stream", False):
                # Normal POST for School API
                response = requests.post(self.api_url, headers=headers, json=data, timeout=60)
                if response.status_code != 200:
                    if self.logger:
                        self.logger.error(f"API Error {response.status_code}: {response.text}")
                    return ""
                res_json = response.json()
                content = res_json.get("choices", [{}])[0].get("message", {}).get("content", "")
                if not content and self.logger:
                    self.logger.warning(f"Empty content from API. Full JSON: {json.dumps(res_json)}")
                return content
            
            # Streaming path for Kimi
            full_content = ""
            full_reasoning = ""
            response = requests.post(self.api_url, headers=headers, json=data, timeout=60, stream=True)
            if response.status_code != 200:
                if self.logger:
                    self.logger.error(f"API Error {response.status_code}: {response.text}")
                return ""

            for line in response.iter_lines():
                if not line: continue
                line_str = line.decode('utf-8')
                if not line_str.startswith('data: '): continue
                
                payload = line_str[6:]
                if payload.strip() == '[DONE]': break
                
                try:
                    chunk = json.loads(payload)
                    choices = chunk.get('choices', [])
                    if not choices: continue
                    delta = choices[0].get('delta', {})
                    
                    reason = delta.get('reasoning_content', '')
                    if reason: full_reasoning += reason
                        
                    content = delta.get('content', '')
                    if content: full_content += content
                except Exception:
                    continue
            
            if full_reasoning and self.logger:
                self.logger.info(f"--- REASONING ---\n{full_reasoning}\n----------------")
                
            return full_content.strip()
            
        except Exception as e:
            if self.logger:
                self.logger.error(f"Request Exception: {e}")
            return ""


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

    def infer(self) -> str:
        """Run inference via API -> (subtask, J_rel), update memory, return subtask string."""
        if not self.R_main:
            return self.last_prompt or self.instruction

        # Skip logic based on locking is REMOVED as per user request.
        # We now call the API every time infer() is triggered.

        # Get current frame
        current_main = self.R_main[-1]
        current_wrist = self.R_wrist[-1] if self.R_wrist else None
        
        # Build messages
        messages = build_prompt(
            self.instruction, 
            self.K_main_frames, 
            self.K_wrist_frames, 
            current_main, 
            current_wrist
        )

        # 📸 Debug: Save the exact image being sent to VLM
        if self.run_dir:
            try:
                debug_img_path = self.run_dir / "debug_vlm_frame.jpg"
                current_main.save(debug_img_path, quality=95)
            except Exception as e:
                logging.warning(f"Failed to save debug image: {e}")
        
        # Add history context to help GPT stay consistent
        if self.last_prompt:
            # Inject previous task info into the last user message
            for msg in messages:
                if msg["role"] == "user" and isinstance(msg["content"], list):
                    msg["content"].insert(0, {
                        "type": "text",
                        "text": f"[HISTORY] Previous task issued: '{self.last_prompt}'. Analyze if this is still the correct course of action based on current state.\n\n"
                    })
                    break
        
        # Call API
        out_text = self._call_api(messages)
        
        # Parse response
        subtask, J_rel = _parse_json(out_text, max_pos=1)

        self._append_trace({
            "t": int(self.step),
            "out_text": out_text,
            "subtask": subtask,
            "J_rel": J_rel,
        })
        
        if self.logger:
            self.logger.info(f"HL infer @t={self.step}: subtask='{subtask}', response='{out_text[:500]}...'")

        if subtask:
            self.last_prompt = subtask
            
        return self.last_prompt or self.instruction

