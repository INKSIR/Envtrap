"""
Task1 评估脚本 — HKUST 版（含 Cambrian-S 支持）
用于 HKUST 机器，路径为 HKUST 默认值
"""
from __future__ import annotations
import dataclasses
import logging
import pathlib
from collections import deque
from datetime import datetime
from typing import Optional

import cv2
import imageio
import numpy as np
import tqdm
import tyro
import os
import sys
import json
import torch
from PIL import Image

# This entrypoint lives under openpi_inference on HKUST.
# Keep openpi read-only and reference its code via explicit paths.
OPENPI_ROOT = os.environ.get("OPENPI_ROOT", "/data/user/hlei573/openpi")
DRAWER_DIR = os.path.join(OPENPI_ROOT, "examples", "robocerebra_drawer")
HIGH_QWEN_DIR = os.path.join(DRAWER_DIR, "high_qwen")
OPENPI_CLIENT_SRC = os.path.join(OPENPI_ROOT, "packages", "openpi-client", "src")
OPENPI_SRC = os.path.join(OPENPI_ROOT, "packages", "openpi", "src")

for path in [DRAWER_DIR, HIGH_QWEN_DIR, OPENPI_CLIENT_SRC, OPENPI_SRC]:
    if path not in sys.path:
        sys.path.insert(0, path)

# VLM 相关
from transformers import AutoProcessor
from peft import PeftModel
from keyframe_selection import build_visual_memory, get_frames_from_indices

# VLA client
from openpi_client import websocket_client_policy as _websocket_client_policy
from robocerebra_adapter import obs_to_pi_element, _process_image_match_training

# Libero 环境（优先 TARGET_LIBERO_PATH，默认 RoboMemArena 路径）
_libero_path = os.environ.get("TARGET_LIBERO_PATH", "/data/user/hlei573/RoboMemArena_github/LIBERO/libero")
if _libero_path not in sys.path:
    sys.path.append(_libero_path)
from libero.libero.envs import OffScreenRenderEnv

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]

# ========================
# Task1: cookies + tomato sauce into basket，先放饼干
# ========================
SYSTEM_PROMPT = """You are controlling a robot arm. Look at the image and decide what the robot should do next.

RULE: Your reply must be EXACTLY one of these 4 phrases, nothing else, no punctuation, no explanation:
pick the cookies
place the cookies into basket
pick the tomato sauce
place the tomato sauce into basket

Do NOT write any other words. Do NOT explain. Just output one of the 4 phrases above."""

GLOBAL_PROMPT = """SCENE DESCRIPTION:
- The image shows the main/agent view. The whole scene is a table. The table is in the center of the image. Behind the table is a single-arm robot.
- Objects on the table (usually near the center):
  - Cookies: a square, block-shaped, yellowish object.
  - Tomato sauce: a red, cylindrical/tube-shaped bottle.
  - Basket: a container into which you must place cookies and tomato sauce.

TASK DESCRIPTION:
You must put cookies and tomato sauce into the basket, in this exact order:
  Step 1: Pick the cookies (grasp the cookies object)
  Step 2: Place the cookies into the basket (put cookies inside the basket)
  Step 3: Pick the tomato sauce (grasp the tomato sauce bottle)
  Step 4: Place the tomato sauce into the basket (put tomato sauce inside the basket)

HOW TO JUDGE "PICKED UP" (CRITICAL):
- If the gripper/claw holds an object (夹爪里有东西, object visible in the robot hand) → the robot has ALREADY picked it up.
- As soon as something is picked up (grasped/lifted), you MUST output "place X into basket" immediately. Do NOT wait for any other condition. 只要拿起来了/抓住了，就可以立刻执行放到篮子里的命令.
- In that case, you MUST output "place X into basket", NOT "pick X". Picking is done; now place it in the basket.
- "pick X" is only for when the gripper is empty and the object is still on the table.

TRANSITION RULES:
- "pick the cookies" → only when gripper is empty and cookies are on the table. Once gripper holds cookies, output "place the cookies into basket".
- "place the cookies into basket" → advance when cookies are visibly inside the basket.
- "pick the tomato sauce" → only when gripper is empty and tomato sauce is on the table. Once gripper holds tomato sauce, output "place the tomato sauce into basket".
- "place the tomato sauce into basket" → advance when tomato sauce is visibly inside the basket.
- When in doubt, output the CURRENT step. Do not rush forward.

You must output EXACTLY one of these 4 phrases that matches the current situation:
pick the cookies
place the cookies into basket
pick the tomato sauce
place the tomato sauce into basket"""


@dataclasses.dataclass
class Args:
    bddl_file: str = "/data/user/hlei573/RoboMemArena_github/bddl/1_cookies_tomato_basket.bddl"
    env_img_height: int = 480
    env_img_width: int = 640
    # VLM 输入对齐训练数据分辨率（默认 768x432）
    vlm_resize_for_training: bool = True
    vlm_train_width: int = 768
    vlm_train_height: int = 432
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5
    base_model_dir: str = "/data/user/hlei573/models/Cambrian-S-7B"
    lora_path: str = "none"
    vlm_device: str = "cuda:0"
    max_new_tokens: int = 512
    vlm_model_type: str = "cambrian_s"
    enable_thinking: bool = False
    crop_right_half: bool = False
    use_wrist: bool = False
    vlm_interval: int = 5
    n_recent: int = 5
    k_max: int = 8
    d_merge: int = 6
    num_steps_wait: int = 5
    num_trials_per_task: int = 3
    max_steps: int = 2000
    seed: int = 42
    log_base: str = "/data/user/hlei573/openpi_inference/logs_task1_sync"
    run_id: str = ""
    video_out_path: str = ""
    task_prompt: str = GLOBAL_PROMPT


def _seed_everywhere(seed: int) -> None:
    np.random.seed(seed)


KNOWN_SUBTASKS = [
    "place the cookies into basket",
    "place the tomato sauce into basket",
    "pick the cookies",
    "pick the tomato sauce",
]

SUBTASK_SEQUENCE = [
    "pick the cookies",
    "place the cookies into basket",
    "pick the tomato sauce",
    "place the tomato sauce into basket",
]


def _parse_output(output_text: str):
    s = output_text.strip()
    if "</think>" in s:
        idx = s.rfind("</think>")
        s = s[idx + len("</think>"):].strip()
    s_lower = s.lower()
    for known in KNOWN_SUBTASKS:
        if s_lower == known:
            return known
    for known in KNOWN_SUBTASKS:
        if known in s_lower:
            return known
    try:
        if s.startswith("```"):
            lines = s.splitlines()[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            s = "\n".join(lines).strip()
        j = json.loads(s)
        sub = str(j.get("current_primitive", j.get("current_subtask", ""))).strip().lower()
        for known in KNOWN_SUBTASKS:
            if known in sub:
                return known
    except Exception:
        pass
    return ""


def _crop_right_half(img) -> Image.Image:
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img.astype(np.uint8))
    w, h = img.size
    return img.crop((w // 2, 0, w, h))


def _resize_for_training(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """将 VLM 输入压缩到训练分辨率（W,H），不改 LIBERO 相机参数。"""
    if img.shape[:2] == (height, width):
        return img
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


class SyncLoRAPlanner:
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
        vlm_model_type: str = "cambrian_s",
        enable_thinking: bool = False,
        crop_right_half: bool = False,
        use_wrist: bool = True,
    ):
        self.device = device
        self.instruction = instruction
        self.n_recent = n_recent
        self.d_merge = d_merge
        self.k_max = k_max
        self.max_new_tokens = max_new_tokens
        self.logger = logger
        self.vlm_model_type = vlm_model_type
        self.enable_thinking = enable_thinking
        self.crop_right_half = crop_right_half
        self.use_wrist = use_wrist

        if vlm_model_type == "cambrian_s":
            from cambrian.model.builder import load_pretrained_model
            logging.info(f"加载 Cambrian-S: {base_model_dir}")
            self._cambrian_tokenizer, self.model, self._cambrian_image_processor, _ = load_pretrained_model(
                base_model_dir, None, "cambrian-s-7b", device_map=device
            )
            self.processor = None
        else:
            self.processor = AutoProcessor.from_pretrained(base_model_dir, trust_remote_code=True)
            if vlm_model_type == "qwen3_vl":
                from transformers import Qwen3VLForConditionalGeneration
                self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                    base_model_dir, torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True
                )
            elif vlm_model_type == "qwen2_5_vl":
                from transformers import Qwen2_5_VLForConditionalGeneration
                self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    base_model_dir, torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True
                )
            else:
                from transformers import Qwen3_5ForConditionalGeneration
                self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
                    base_model_dir, torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True
                )
            if lora_path and lora_path.lower() != "none":
                self.model = PeftModel.from_pretrained(self.model, lora_path)
        self.model.eval()

        self._current_subtask = SUBTASK_SEQUENCE[0]
        self._advance_votes = 0
        self._advance_required = 2
        self._completed_subtasks: set[str] = set()
        self.R_main: list = []
        self.R_wrist: list = []
        self.step: int = 0
        self._trace_fh = None
        self.run_dir = None
        self.frame_store_main: dict = {}

    def reset_episode(self, instruction=None, run_dir=None, logger=None):
        if self._trace_fh:
            self._trace_fh.close()
            self._trace_fh = None
        if instruction:
            self.instruction = instruction
        if logger:
            self.logger = logger
        self.R_main = []
        self.R_wrist = []
        self.step = 0
        self._current_subtask = SUBTASK_SEQUENCE[0]
        self._advance_votes = 0
        self._completed_subtasks = set()
        if run_dir:
            self.run_dir = pathlib.Path(run_dir)
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self._trace_fh = open(self.run_dir / "sync_vlm_trace.jsonl", "w")
        else:
            self.run_dir = None

    def push_frame(self, main_rgb: np.ndarray, wrist_rgb: np.ndarray | None = None):
        m_img = Image.fromarray(main_rgb.astype(np.uint8))
        self.R_main.append(m_img)
        w_img = Image.fromarray(wrist_rgb.astype(np.uint8)) if wrist_rgb is not None and self.use_wrist else None
        self.R_wrist.append(w_img)
        self.step += 1

    def infer_sync(self, step_idx: int) -> str:
        if not self.R_main:
            return self._current_subtask
        current_main = self.R_main[-1]
        if isinstance(current_main, np.ndarray):
            current_main = Image.fromarray(current_main.astype(np.uint8))
        if self.crop_right_half:
            current_main = _crop_right_half(current_main)
        context_frames = [current_main]
        if self.use_wrist and self.R_wrist and self.R_wrist[-1]:
            w = self.R_wrist[-1]
            context_frames.append(Image.fromarray(w.astype(np.uint8)) if isinstance(w, np.ndarray) else w)

        full_instruction = (SYSTEM_PROMPT + "\n\n" + self.instruction).strip()
        images = [context_frames[0]] if context_frames else []

        if self.vlm_model_type == "cambrian_s":
            from cambrian.conversation import conv_templates
            from cambrian.mm_utils import process_images, tokenizer_image_token
            DEFAULT_IMAGE_TOKEN = "<image>"
            IMAGE_TOKEN_INDEX = -200
            conv = conv_templates["qwen_2"].copy()
            conv.append_message(conv.roles[0], DEFAULT_IMAGE_TOKEN + "\n" + full_instruction)
            conv.append_message(conv.roles[1], None)
            prompt = conv.get_prompt()
            image_tensor, image_sizes = process_images(images, self._cambrian_image_processor, self.model.config)
            input_ids = tokenizer_image_token(prompt, self._cambrian_tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt").unsqueeze(0).to(self.device)
            image_tensor = image_tensor.to(self.device)
            with torch.inference_mode():
                gen = self.model.generate(input_ids, images=image_tensor, image_sizes=image_sizes, max_new_tokens=self.max_new_tokens, do_sample=False)
            input_len = input_ids.shape[1]
            out_text = self._cambrian_tokenizer.decode(gen[0][input_len:], skip_special_tokens=True, clean_up_tokenization_spaces=False)
        else:
            messages = [
                {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
                {"role": "user", "content": [{"type": "text", "text": full_instruction}] + [{"type": "image", "image": img} for img in images]},
            ]
            if self.vlm_model_type == "qwen3_vl":
                text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                text = text[0] if isinstance(text, list) else text
            else:
                text = self.processor.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                text = text[0] if isinstance(text, list) else text
            inputs = self.processor(text=[text], images=images or None, return_tensors="pt", padding=False)
            inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}
            with torch.inference_mode():
                gen = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
            trimmed = [out[len(inp):] for inp, out in zip(inputs["input_ids"], gen)]
            out_text = self.processor.batch_decode(trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]

        vlm_subtask = _parse_output(out_text)
        cur_idx = SUBTASK_SEQUENCE.index(self._current_subtask) if self._current_subtask in SUBTASK_SEQUENCE else 0
        if vlm_subtask and vlm_subtask in SUBTASK_SEQUENCE:
            vlm_idx = SUBTASK_SEQUENCE.index(vlm_subtask)
            if vlm_subtask in self._completed_subtasks:
                pass
            elif vlm_idx > cur_idx:
                self._advance_votes += 1
                if self._advance_votes >= self._advance_required:
                    self._completed_subtasks.add(self._current_subtask)
                    self._current_subtask = vlm_subtask
                    self._advance_votes = 0
            elif vlm_idx == cur_idx:
                self._advance_votes = 0
            else:
                self._advance_votes = 0

        subtask = self._current_subtask
        if self.run_dir:
            vlm_frames_dir = self.run_dir / "vlm_frames"
            vlm_frames_dir.mkdir(parents=True, exist_ok=True)
            safe_subtask = subtask.replace(" ", "_") if subtask else "unknown"
            (context_frames[0] if context_frames else current_main).save(vlm_frames_dir / f"frame_t{step_idx:04d}_{safe_subtask}.png")
        if self._trace_fh:
            self._trace_fh.write(json.dumps({"t": step_idx, "subtask": subtask, "out_text": out_text[:600]}, ensure_ascii=False) + "\n")
            self._trace_fh.flush()
        if self.logger:
            self.logger.info(f"VLM @t={step_idx}: subtask='{subtask}'")
        return self._current_subtask

    def get_current_subtask(self) -> str:
        return self._current_subtask

    def close(self):
        if self._trace_fh:
            self._trace_fh.close()


def make_episode_logger(run_dir: pathlib.Path) -> logging.Logger:
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"task1_{run_dir.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(run_dir / "sync_vlm.log", mode="w")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
    logger.addHandler(fh)
    logger.propagate = False
    return logger


def run_episode_sync(env, client, prompt: str, planner: SyncLoRAPlanner, args: Args, logger=None) -> tuple[bool, list]:
    obs = env.reset()
    current_subtask_prompt = ""
    replay = []
    try:
        t = 0
        action_plan: deque = deque()
        while t < args.max_steps + args.num_steps_wait:
            if t < args.num_steps_wait:
                obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue
            effective_t = t - args.num_steps_wait
            element = obs_to_pi_element(obs, resize_size=args.resize_size, prompt=current_subtask_prompt or prompt)
            rgb_main_vla = element["observation/image"]
            replay.append(rgb_main_vla)
            raw_img = obs.get("agentview_image", obs.get("agentview_rgb"))
            raw_arr = np.asarray(raw_img)
            if raw_arr.ndim == 3 and raw_arr.shape[0] in (1, 3) and raw_arr.shape[-1] != 3:
                raw_arr = np.transpose(raw_arr, (1, 2, 0))
            if raw_arr.dtype != np.uint8:
                raw_arr = (np.clip(raw_arr, 0, 255) if raw_arr.max() > 1.0 else np.clip(raw_arr, 0.0, 1.0) * 255).astype(np.uint8)
            rgb_main_vlm = np.flipud(raw_arr)
            if args.vlm_resize_for_training:
                rgb_main_vlm = _resize_for_training(
                    rgb_main_vlm, args.vlm_train_width, args.vlm_train_height
                )
            rgb_wrist_vlm = None
            raw_wrist = obs.get("robot0_eye_in_hand_image", obs.get("wrist_image", None))
            if raw_wrist is not None:
                w_arr = np.asarray(raw_wrist)
                if w_arr.ndim == 3 and w_arr.shape[0] in (1, 3) and w_arr.shape[-1] != 3:
                    w_arr = np.transpose(w_arr, (1, 2, 0))
                rgb_wrist_vlm = np.flipud((np.clip(w_arr, 0, 255) if w_arr.max() > 1.0 else np.clip(w_arr, 0.0, 1.0) * 255).astype(np.uint8))
                if args.vlm_resize_for_training:
                    rgb_wrist_vlm = _resize_for_training(
                        rgb_wrist_vlm, args.vlm_train_width, args.vlm_train_height
                    )
            planner.push_frame(rgb_main_vlm, rgb_wrist_vlm)
            if effective_t % args.vlm_interval == 0:
                new_prompt = planner.infer_sync(step_idx=effective_t)
                if new_prompt and new_prompt != current_subtask_prompt:
                    current_subtask_prompt = new_prompt
                    action_plan.clear()
                    element = obs_to_pi_element(obs, resize_size=args.resize_size, prompt=current_subtask_prompt)
                    if logger:
                        logger.info(f"[t={t}] 子任务: {current_subtask_prompt}")
            if not action_plan:
                out = client.infer(element)
                actions = out["actions"]
                assert len(actions) >= args.replan_steps
                action_plan.extend(actions[:args.replan_steps])
            action = action_plan.popleft()
            obs, _, done, info = env.step(action.tolist())
            if done:
                if logger:
                    logger.info(f"[DONE] t={t}")
                return True, replay
            t += 1
    except Exception as e:
        logging.error(f"Episode 失败: {e}", exc_info=True)
        return False, replay
    return False, replay


def eval_task1(args: Args):
    rid = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = pathlib.Path(args.log_base) / "task1_sync" / rid
    run_root.mkdir(parents=True, exist_ok=True)
    logging.info(f"run_id: {rid}，输出: {run_root}")
    args.video_out_path = args.video_out_path or str(run_root / "videos")
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)
    _seed_everywhere(args.seed)
    logging.info("连接 VLA ws://%s:%d", args.host, args.port)
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    planner = SyncLoRAPlanner(
        base_model_dir=args.base_model_dir,
        lora_path=args.lora_path,
        instruction=args.task_prompt,
        n_recent=args.n_recent,
        d_merge=args.d_merge,
        k_max=args.k_max,
        max_new_tokens=args.max_new_tokens,
        device=args.vlm_device,
        vlm_model_type=args.vlm_model_type,
        enable_thinking=args.enable_thinking,
        crop_right_half=args.crop_right_half,
        use_wrist=args.use_wrist,
    )
    logging.info(f"BDDL: {args.bddl_file}")
    try:
        env = OffScreenRenderEnv(
            bddl_file_name=args.bddl_file,
            camera_heights=args.env_img_height,
            camera_widths=args.env_img_width,
            ignore_done=True,
            reward_shaping=True,
            control_freq=20,
            initialization_noise=None,
        )
        _ = env.reset()
    except Exception as e:
        logging.error(f"环境失败: {e}")
        return
    total_success = 0
    for ep in tqdm.tqdm(range(args.num_trials_per_task), desc="task1"):
        run_dir = run_root / f"ep{ep}"
        episode_logger = make_episode_logger(run_dir)
        planner.reset_episode(instruction=args.task_prompt, run_dir=run_dir, logger=episode_logger)
        try:
            success, replay = run_episode_sync(env, client, args.task_prompt, planner, args, logger=episode_logger)
        except Exception as e:
            logging.exception(f"Episode {ep} 崩溃: {e}")
            success, replay = False, []
        suffix = "success" if success else "failure"
        if replay:
            imageio.mimwrite(pathlib.Path(args.video_out_path) / f"task1_{suffix}_ep{ep}.mp4", [np.asarray(x) for x in replay], fps=10)
        total_success += int(success)
        episode_logger.info(f"Episode {ep}: {'SUCCESS' if success else 'FAILURE'}")
    try:
        env.close()
    except Exception:
        pass
    planner.close()
    logging.warning(f"[Task1] 成功率={total_success}/{args.num_trials_per_task}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = tyro.cli(Args)
    eval_task1(args)
