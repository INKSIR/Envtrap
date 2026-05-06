"""
Task1 评估脚本 — VLM+VLA 同频模式
任务: 把 cookies 和 tomato sauce 放进 basket，先放饼干
每步: VLM 推理(同步阻塞) -> VLA 执行一个 action chunk -> 重复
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

THIS_DIR = os.path.dirname(__file__)
HIGH_QWEN_DIR = os.path.join(THIS_DIR, "high_qwen")
if HIGH_QWEN_DIR not in sys.path:
    sys.path.insert(0, HIGH_QWEN_DIR)
sys.path.append("../..")

# VLM 相关
from transformers import AutoProcessor
from peft import PeftModel
from keyframe_selection import build_visual_memory, get_frames_from_indices

# VLA client
from openpi_client import websocket_client_policy as _websocket_client_policy
from robocerebra_adapter import obs_to_pi_element, _process_image_match_training

# Libero 环境
_libero_path = os.environ.get(
    "TARGET_LIBERO_PATH",
    "/data/LFT-W01_data/lhs_data/MEM/openpi/third_party/libero"
)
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
- As soon as something is picked up ( grasped/lifted ), you MUST output "place X into basket" immediately. Do NOT wait for any other condition. 只要拿起来了/抓住了，就可以立刻执行放到篮子里的命令.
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
    # ===== 环境 =====
    bddl_file: str = "/data/LFT-W01_data/lhs_data/MEM/case2/task1.bddl"
    env_img_height: int = 480
    env_img_width: int = 640

    # ===== VLA 服务 =====
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5

    # ===== VLM 模型（统一使用 Qwen3-VL） =====
    base_model_dir: str = "/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen3-VL-8B-Instruct"
    lora_path: str = "none"
    vlm_device: str = "cuda:1"
    max_new_tokens: int = 512
    vlm_model_type: str = "qwen3_vl"
    enable_thinking: bool = False
    crop_right_half: bool = False
    use_wrist: bool = False  # 是否将腕部相机也传给 VLM（False=仅主视角，用于对比效果）

    # ===== 同步参数 =====
    vlm_interval: int = 5
    n_recent: int = 5
    k_max: int = 8
    d_merge: int = 6

    # ===== 评估 =====
    num_steps_wait: int = 5
    num_trials_per_task: int = 3
    max_steps: int = 2000
    seed: int = 42

    # ===== 日志（Task1 独立目录） =====
    log_base: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/data/robocerebra/logs_task1_sync"
    run_id: str = ""
    video_out_path: str = ""
    task_prompt: str = GLOBAL_PROMPT


def _seed_everywhere(seed: int) -> None:
    np.random.seed(seed)


# 已知子任务列表（长字符串在前避免误匹配）
KNOWN_SUBTASKS = [
    "place the cookies into basket",
    "place the tomato sauce into basket",
    "pick the cookies",
    "pick the tomato sauce",
]

# 严格执行顺序
SUBTASK_SEQUENCE = [
    "pick the cookies",
    "place the cookies into basket",
    "pick the tomato sauce",
    "place the tomato sauce into basket",
]


def _parse_output(output_text: str):
    """解析 VLM 输出，支持 thinking 模式"""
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


class SyncLoRAPlanner:
    """同步模式的 LoRA VLM Planner"""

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
        vlm_model_type: str = "qwen3.5",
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

        self.processor = AutoProcessor.from_pretrained(
            base_model_dir, trust_remote_code=True
        )
        if vlm_model_type == "qwen3_vl":
            from transformers import Qwen3VLForConditionalGeneration
            logging.info(f"加载 Qwen3-VL: {base_model_dir}")
            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                base_model_dir,
                torch_dtype=torch.bfloat16,
                device_map=device,
                trust_remote_code=True,
                local_files_only=True,
            )
        elif vlm_model_type == "qwen2_5_vl":
            from transformers import Qwen2_5_VLForConditionalGeneration
            logging.info(f"加载 Qwen2.5-VL: {base_model_dir}")
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                base_model_dir,
                torch_dtype=torch.bfloat16,
                device_map=device,
                trust_remote_code=True,
                local_files_only=True,
            )
        else:
            from transformers import Qwen3_5ForConditionalGeneration
            logging.info(f"加载 Qwen3.5: {base_model_dir}")
            self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
                base_model_dir,
                torch_dtype=torch.bfloat16,
                device_map=device,
                trust_remote_code=True,
                local_files_only=True,
            )
        if lora_path and lora_path.lower() != "none":
            logging.info(f"加载 LoRA: {lora_path}")
            self.model = PeftModel.from_pretrained(self.model, lora_path)
        self.model.eval()
        logging.info(f"模型加载完毕！(thinking={enable_thinking}, crop_right_half={crop_right_half})")

        self._subtask_idx: int = 0
        self._current_subtask = SUBTASK_SEQUENCE[0]
        self._advance_votes: int = 0
        self._advance_required: int = 2
        self._completed_subtasks: set[str] = set()
        self.R_main: list[Image.Image] = []
        self.K_main_frames: list[Image.Image] = []
        self.K_indices_abs: list[int] = []
        self.J_hist: list[list[int]] = []
        self.step: int = 0
        self.frame_store_main: dict[int, Image.Image] = {}
        self._saved_k_indices: set = set()
        self.R_wrist: list[Image.Image] = []
        self._trace_fh = None
        self.run_dir: Optional[pathlib.Path] = None
        self.kf_dir: Optional[pathlib.Path] = None

    def reset_episode(
        self,
        instruction: Optional[str] = None,
        run_dir=None,
        logger=None,
    ):
        if self._trace_fh is not None:
            self._trace_fh.close()
            self._trace_fh = None

        if instruction is not None:
            self.instruction = instruction
        if logger is not None:
            self.logger = logger

        self.R_main = []
        self.R_wrist = []
        self.frame_store_main = {}
        self.K_indices_abs = []
        self.K_main_frames = []
        self.J_hist = []
        self.step = 0
        self._saved_k_indices = set()
        self._subtask_idx = 0
        self._current_subtask = SUBTASK_SEQUENCE[0]
        self._advance_votes = 0
        self._completed_subtasks = set()

        if run_dir is not None:
            self.run_dir = pathlib.Path(run_dir)
            self.run_dir.mkdir(parents=True, exist_ok=True)
            self.kf_dir = self.run_dir / "keyframes"
            self.kf_dir.mkdir(parents=True, exist_ok=True)
            self._trace_fh = open(self.run_dir / "sync_vlm_trace.jsonl", "w")
        else:
            self.run_dir = None
            self.kf_dir = None
            self._trace_fh = None

        if self.logger:
            self.logger.info("SyncLoRAPlanner reset: 同步模式就绪")

    def push_frame(self, main_rgb: np.ndarray, wrist_rgb: np.ndarray | None = None):
        m_img = Image.fromarray(main_rgb.astype(np.uint8))
        self.frame_store_main[self.step] = m_img
        self.R_main.append(m_img)
        w_img: Image.Image | None = None
        if wrist_rgb is not None and self.use_wrist:
            w_img = Image.fromarray(wrist_rgb.astype(np.uint8))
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
        if self.use_wrist and self.R_wrist and self.R_wrist[-1] is not None:
            current_wrist = self.R_wrist[-1]
            if isinstance(current_wrist, np.ndarray):
                current_wrist = Image.fromarray(current_wrist.astype(np.uint8))
            context_frames.append(current_wrist)
        messages = self._build_messages([], context_frames)

        images = []
        for m in messages:
            content = m.get("content")
            if not isinstance(content, list):
                continue
            for c in content:
                if isinstance(c, dict) and c.get("type") == "image" and "image" in c:
                    images.append(c["image"])

        if self.vlm_model_type == "qwen3_vl":
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            if isinstance(text, list):
                text = text[0]
            inputs = self.processor(
                text=[text], images=images if images else None,
                return_tensors="pt", padding=False,
            )
        else:
            tokenizer = self.processor.tokenizer
            prompt = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
                enable_thinking=self.enable_thinking,
            )
            if isinstance(prompt, list):
                prompt = prompt[0]
            inputs = self.processor(
                text=[prompt], images=images if images else None,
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

        vlm_subtask = _parse_output(out_text)
        cur_idx = SUBTASK_SEQUENCE.index(self._current_subtask) if self._current_subtask in SUBTASK_SEQUENCE else 0

        if vlm_subtask and vlm_subtask in SUBTASK_SEQUENCE:
            vlm_idx = SUBTASK_SEQUENCE.index(vlm_subtask)
            if vlm_subtask in self._completed_subtasks:
                if self.logger:
                    self.logger.info(f"  [已完成] 忽略 {vlm_subtask}，保持 {self._current_subtask}")
            elif vlm_idx > cur_idx:
                self._advance_votes += 1
                if self._advance_votes >= self._advance_required:
                    self._completed_subtasks.add(self._current_subtask)
                    self._current_subtask = vlm_subtask
                    self._advance_votes = 0
                    if self.logger:
                        self.logger.info(f"  [推进] 已完成 {self._completed_subtasks} -> 当前 {vlm_subtask}")
            elif vlm_idx == cur_idx:
                self._advance_votes = 0
            else:
                self._advance_votes = 0
                if self.logger:
                    self.logger.info(f"  [忽略旧] VLM 输出 {vlm_subtask}，保持 {self._current_subtask}")

        subtask = self._current_subtask

        if self.run_dir is not None:
            vlm_frames_dir = self.run_dir / "vlm_frames"
            vlm_frames_dir.mkdir(parents=True, exist_ok=True)
            safe_subtask = subtask.replace(" ", "_") if subtask else "unknown"
            current_frame = context_frames[0] if context_frames else current_main
            img_name = f"frame_t{step_idx:04d}_{safe_subtask}.png"
            img_path = vlm_frames_dir / img_name
            current_frame.save(img_path)
            image_rel = f"vlm_frames/{img_name}"
        else:
            image_rel = None

        self._append_trace({
            "t": int(step_idx),
            "subtask": subtask,
            "out_text": out_text.strip()[:600],
            "image": image_rel,
        })

        if self.logger:
            self.logger.info(f"VLM @t={step_idx}: subtask='{subtask}'")
            self.logger.info(f"  VLM raw: {out_text[:200]}")

        return self._current_subtask

    def get_current_subtask(self) -> str:
        return self._current_subtask

    def _build_messages(self, memory_frames, context_frames):
        user_content = [{"type": "text", "text": self.instruction}]
        for img in context_frames:
            user_content.append({"type": "image", "image": img})
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": user_content},
        ]

    def _append_trace(self, record):
        if self._trace_fh is not None:
            self._trace_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._trace_fh.flush()

    def close(self):
        if self._trace_fh is not None:
            self._trace_fh.close()


def make_episode_logger(run_dir: pathlib.Path) -> logging.Logger:
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"task1_sync_{run_dir.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(run_dir / "sync_vlm.log", mode="w")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)
    logger.propagate = False
    return logger


def run_episode_sync(
    env,
    client: _websocket_client_policy.WebsocketClientPolicy,
    prompt: str,
    planner: SyncLoRAPlanner,
    args: Args,
    logger: Optional[logging.Logger] = None,
) -> tuple[bool, list[np.ndarray]]:
    obs = env.reset()
    current_subtask_prompt = ""
    replay = []

    try:
        t = 0
        action_plan: deque[np.ndarray] = deque()

        while t < args.max_steps + args.num_steps_wait:
            if t < args.num_steps_wait:
                obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue

            effective_t = t - args.num_steps_wait

            element = obs_to_pi_element(
                obs, resize_size=args.resize_size,
                prompt=current_subtask_prompt or prompt,
            )
            rgb_main_vla = element["observation/image"]
            replay.append(rgb_main_vla)

            raw_img = obs.get("agentview_image", obs.get("agentview_rgb"))
            raw_arr = np.asarray(raw_img)
            if raw_arr.ndim == 3 and raw_arr.shape[0] in (1, 3) and raw_arr.shape[-1] != 3:
                raw_arr = np.transpose(raw_arr, (1, 2, 0))
            if raw_arr.dtype != np.uint8:
                raw_arr = (np.clip(raw_arr, 0, 255) if raw_arr.max() > 1.0 else np.clip(raw_arr, 0.0, 1.0) * 255).astype(np.uint8)
            rgb_main_vlm = np.flipud(raw_arr)
            rgb_wrist_vlm = None
            raw_wrist = obs.get("robot0_eye_in_hand_image", obs.get("wrist_image", None))
            if raw_wrist is not None:
                w_arr = np.asarray(raw_wrist)
                if w_arr.ndim == 3 and w_arr.shape[0] in (1, 3) and w_arr.shape[-1] != 3:
                    w_arr = np.transpose(w_arr, (1, 2, 0))
                if w_arr.dtype != np.uint8:
                    w_arr = (np.clip(w_arr, 0, 255) if w_arr.max() > 1.0 else np.clip(w_arr, 0.0, 1.0) * 255).astype(np.uint8)
                rgb_wrist_vlm = np.flipud(w_arr)
            planner.push_frame(rgb_main_vlm, rgb_wrist_vlm)

            if effective_t % args.vlm_interval == 0:
                new_prompt = planner.infer_sync(step_idx=effective_t)
                if new_prompt and new_prompt != current_subtask_prompt:
                    current_subtask_prompt = new_prompt
                    action_plan.clear()
                    element = obs_to_pi_element(
                        obs, resize_size=args.resize_size,
                        prompt=current_subtask_prompt,
                    )
                    if logger:
                        logger.info(f"[t={t}] 子任务切换: {current_subtask_prompt}")

            if not action_plan:
                out = client.infer(element)
                actions = out["actions"]
                assert len(actions) >= args.replan_steps
                action_plan.extend(actions[:args.replan_steps])

            action = action_plan.popleft()
            obs, _, done, info = env.step(action.tolist())

            if done:
                if logger:
                    logger.info(f"[DONE] t={t}, 任务完成！")
                return True, replay

            t += 1

    except KeyError as e:
        logging.error(f"KeyError: {e}")
        return False, replay
    except Exception as e:
        logging.error(f"Episode 失败: {e}", exc_info=True)
        return False, replay

    return False, replay


def eval_task1(args: Args):
    """Task1 同频评估入口 — 独立 log 目录 logs_task1_sync/task1_sync/"""
    rid = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = pathlib.Path(args.log_base) / "task1_sync" / rid
    run_root.mkdir(parents=True, exist_ok=True)
    logging.info(f"本次 run_id: {rid}，输出目录: {run_root}")
    if not args.video_out_path:
        args.video_out_path = str(run_root / "videos")
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO)
    _seed_everywhere(args.seed)

    logging.info("连接 VLA server: ws://%s:%d ...", args.host, args.port)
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

    logging.info(f"使用 BDDL: {args.bddl_file}")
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
        logging.error(f"环境初始化失败: {e}")
        return

    prompt = args.task_prompt
    total_success = 0

    for ep in tqdm.tqdm(range(args.num_trials_per_task), desc="task1"):
        run_dir = run_root / f"ep{ep}"
        episode_logger = make_episode_logger(run_dir)

        planner.reset_episode(
            instruction=prompt,
            run_dir=run_dir,
            logger=episode_logger,
        )

        try:
            success, replay = run_episode_sync(
                env, client, prompt, planner, args,
                logger=episode_logger,
            )
        except Exception as e:
            logging.exception(f"Episode {ep} 崩溃: {e}")
            success, replay = False, []

        suffix = "success" if success else "failure"
        out_name = f"task1_{suffix}_ep{ep}.mp4"
        if replay:
            imageio.mimwrite(
                pathlib.Path(args.video_out_path) / out_name,
                [np.asarray(x) for x in replay],
                fps=10,
            )

        total_success += int(success)
        episode_logger.info(f"Episode {ep}: {'SUCCESS' if success else 'FAILURE'}")

    try:
        env.close()
    except Exception:
        pass

    planner.close()

    success_rate = total_success / max(1, args.num_trials_per_task)
    logging.warning(
        f"[Task1 结果] 成功率={total_success}/{args.num_trials_per_task} ({success_rate:.2%})"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = tyro.cli(Args)
    eval_task1(args)
