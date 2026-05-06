"""
Task9 评估脚本 — VLM+VLA 同频模式
每步: VLM 推理(同步阻塞) -> VLA 执行一个 action chunk -> 重复
使用训练好的 VLM v3 LoRA + VLA checkpoint.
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
from keyframe_selection import build_visual_memory, get_frames_from_indices

# VLA client
from openpi_client import websocket_client_policy as _websocket_client_policy
from robocerebra_adapter import obs_to_pi_element, _process_image_match_training

# Libero 环境（路径优先用环境变量 TARGET_LIBERO_PATH，否则用本机默认）
_libero_path = os.environ.get(
    "TARGET_LIBERO_PATH",
    "/data/LFT-W01_data/lhs_data/MEM/openpi/third_party/libero"
)
if _libero_path not in sys.path:
    sys.path.append(_libero_path)
from libero.libero.envs import OffScreenRenderEnv

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]

# ========================
# System prompt (与训练数据 task_info.json task9 完全一致)
# ========================
SYSTEM_PROMPT = """You are controlling a robot arm. Look at the image and decide what the robot should do next.

RULE: Your reply must be EXACTLY one of these 9 phrases, nothing else, no punctuation, no explanation:
open top drawer
close top drawer
open middle drawer
close middle drawer
open bottom drawer
close bottom drawer
open middle drawer again
place butter into middle drawer
close middle drawer final

Do NOT write any other words. Do NOT explain. Just output one of the 9 phrases above."""

GLOBAL_PROMPT = """SCENE DESCRIPTION:
- The image shows a table with a robot arm. Focus on the RIGHT SIDE of the image.
- On the right side there is a brown wooden cabinet. It has THREE handles arranged vertically — one on top, one in the middle, one at the bottom — corresponding to three drawers: top drawer, middle drawer, and bottom drawer.
- Each handle sticks out from the front panel of its drawer.

TASK DESCRIPTION:
The robot arm must open and close each drawer from top to bottom in order, one at a time:
  Step 1: Open the TOP drawer (pull it out more than halfway)
  Step 2: Immediately close the TOP drawer (push it fully back in)
  Step 3: Open the MIDDLE drawer (pull it out more than halfway)
  Step 4: Immediately close the MIDDLE drawer (push it fully back in)
  Step 5: Open the BOTTOM drawer (pull it out more than halfway)
  Step 6: Immediately close the BOTTOM drawer (push it fully back in)
  Step 7: Open the MIDDLE drawer again (pull it out more than halfway)
  Step 8: Place the butter object into the open middle drawer
  Step 9: Close the MIDDLE drawer for the final time (push it fully back in)

HOW TO JUDGE DRAWER STATE (look at the right-side brown cabinet):
- A drawer is OPEN: its handle has moved forward/outward, and you can see the interior or a clear gap. It is pulled out MORE THAN HALFWAY.
- A drawer is CLOSED: its handle is flush with the cabinet front, no visible gap.
- Do NOT consider a drawer "open" if it has only moved slightly. Wait until it is clearly pulled out more than halfway.

TRANSITION RULES:
- "open X drawer" → advance to NEXT step only when that drawer is pulled out more than halfway.
- "close X drawer" → advance to NEXT step only when the drawer is fully closed (flush, no gap).
- "place butter into middle drawer" → advance when the butter object is visibly inside the open middle drawer.
- When in doubt, output the CURRENT step. Do not rush forward.

You must output EXACTLY one of these 9 phrases that matches the current situation:
open top drawer
close top drawer
open middle drawer
close middle drawer
open bottom drawer
close bottom drawer
open middle drawer again
place butter into middle drawer
close middle drawer final"""


@dataclasses.dataclass
class Args:
    # ===== 环境 =====
    bddl_file: str = "/data/LFT-W01_data/lhs_data/MEM/case2/task9.bddl"
    env_img_height: int = 480
    env_img_width: int = 640

    # ===== VLA 服务 =====
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5    # 与 vlm_interval 对齐，每 5 步重新规划

    # ===== VLM 模型 =====
    base_model_dir: str = "/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen3-VL-8B-Instruct"
    lora_path: str = "none"
    vlm_device: str = "cuda:1"
    max_new_tokens: int = 512
    vlm_model_type: str = "qwen3_vl"  # 统一使用 Qwen3-VL
    enable_thinking: bool = False  # Qwen3.5 thinking 模式
    crop_right_half: bool = False  # 只传右半边给 VLM，专注柜子

    # ===== 同步参数 (与训练数据 v6 对齐: 每5帧采样) =====
    vlm_interval: int = 5    # 每隔 5 步做一次 VLM 推理（匹配训练数据 FRAME_SUBSAMPLE=5）
    n_recent: int = 5         # 短期记忆帧数（匹配训练数据 N_CONTEXT=5）
    k_max: int = 8            # 最大关键帧数
    d_merge: int = 6          # 关键帧合并距离

    # ===== 评估 =====
    num_steps_wait: int = 5
    num_trials_per_task: int = 3
    max_steps: int = 2000
    seed: int = 42

    # ===== 日志 =====
    log_base: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/data/robocerebra/logs_task9_sync"
    run_id: str = ""  # 空则自动用时间戳，每次运行新建文件夹
    video_out_path: str = ""
    task_prompt: str = GLOBAL_PROMPT


def _seed_everywhere(seed: int) -> None:
    np.random.seed(seed)


# 已知子任务列表 (与训练数据 task9 task_info.json 一致，长字符串在前)
# 用于文本匹配（长字符串在前避免误匹配）
KNOWN_SUBTASKS = [
    "open middle drawer again",
    "place butter into middle drawer",
    "close middle drawer final",
    "open top drawer",
    "close top drawer",
    "open middle drawer",
    "close middle drawer",
    "open bottom drawer",
    "close bottom drawer",
]

# 严格执行顺序的子任务序列（状态机依据）
SUBTASK_SEQUENCE = [
    "open top drawer",
    "close top drawer",
    "open middle drawer",
    "close middle drawer",
    "open bottom drawer",
    "close bottom drawer",
    "open middle drawer again",
    "place butter into middle drawer",
    "close middle drawer final",
]


def _parse_output(output_text: str):
    """解析 VLM 输出，支持 thinking 模式（提取 </think> 后内容），优先精确匹配"""
    s = output_text.strip()

    # thinking 模式：提取 </think> 后的最终答案
    if "</think>" in s:
        idx = s.rfind("</think>")
        s = s[idx + len("</think>"):].strip()

    # 1. 精确匹配（长字符串在前，避免 "open middle drawer" 误匹配 "open middle drawer again"）
    s_lower = s.lower()
    for known in KNOWN_SUBTASKS:
        if s_lower == known:
            return known
    # 2. 包含匹配
    for known in KNOWN_SUBTASKS:
        if known in s_lower:
            return known
    # 3. JSON fallback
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
    """裁剪图像右半边，用于 VLM 专注柜子"""
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img.astype(np.uint8))
    w, h = img.size
    return img.crop((w // 2, 0, w, h))


class SyncLoRAPlanner:
    """
    同步模式的 LoRA VLM Planner
    支持 Qwen3.5 / Qwen3-VL，可选 thinking、右半裁剪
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
        vlm_model_type: str = "qwen3.5",
        enable_thinking: bool = False,
        crop_right_half: bool = False,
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

        # 加载模型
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
        self.model.eval()
        logging.info(f"模型加载完毕！(thinking={enable_thinking}, crop_right_half={crop_right_half})")

        # 状态变量
        self._subtask_idx: int = 0                          # 当前在 SUBTASK_SEQUENCE 中的位置
        self._current_subtask = SUBTASK_SEQUENCE[0]         # 始终从第一步开始
        self._advance_votes: int = 0                        # 连续输出「新任务」的次数
        self._advance_required: int = 2                     # 连续 2 次确认才推进
        self._completed_subtasks: set[str] = set()          # 已完成的子任务，不再执行（在 reset 中初始化）
        self.R_main: list[Image.Image] = []
        self.K_main_frames: list[Image.Image] = []
        self.K_indices_abs: list[int] = []
        self.J_hist: list[list[int]] = []
        self.step: int = 0
        self.frame_store_main: dict[int, Image.Image] = {}
        self._saved_k_indices: set = set()

        # 日志
        self._trace_fh = None
        self.run_dir: Optional[pathlib.Path] = None
        self.kf_dir: Optional[pathlib.Path] = None

    def reset_episode(
        self,
        instruction: Optional[str] = None,
        run_dir=None,
        logger=None,
    ):
        """新 episode 重置"""
        if self._trace_fh is not None:
            self._trace_fh.close()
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

    def push_frame(self, main_rgb: np.ndarray):
        """存储一帧到记忆（累积所有帧，不设上限）"""
        m_img = Image.fromarray(main_rgb.astype(np.uint8))
        self.frame_store_main[self.step] = m_img
        self.R_main.append(m_img)
        self.step += 1

    def infer_sync(self, step_idx: int) -> str:
        """
        同步 VLM 推理 — 阻塞直到完成
        只传当前帧（不积累历史），可选右半裁剪
        """
        if not self.R_main:
            return self._current_subtask

        # 只取最新一帧，可选裁剪右半边
        current_frame = self.R_main[-1]
        if isinstance(current_frame, np.ndarray):
            current_frame = Image.fromarray(current_frame.astype(np.uint8))
        if self.crop_right_half:
            current_frame = _crop_right_half(current_frame)
        messages = self._build_messages([], [current_frame])

        images = []
        for m in messages:
            content = m.get("content")
            if not isinstance(content, list):
                continue
            for c in content:
                if isinstance(c, dict) and c.get("type") == "image" and "image" in c:
                    images.append(c["image"])

        if self.vlm_model_type == "qwen3_vl":
            # Qwen3-VL 标准 API（无 thinking）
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
            # Qwen3.5：tokenizer 支持 enable_thinking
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

        # thinking 模式下需从 <think> 后解析最终答案
        vlm_subtask = _parse_output(out_text)

        # 状态机：已完成的任务不再执行；连续 2 次输出「新任务」才推进
        cur_idx = SUBTASK_SEQUENCE.index(self._current_subtask) if self._current_subtask in SUBTASK_SEQUENCE else 0

        if vlm_subtask and vlm_subtask in SUBTASK_SEQUENCE:
            vlm_idx = SUBTASK_SEQUENCE.index(vlm_subtask)
            if vlm_subtask in self._completed_subtasks:
                # 已完成的任务：忽略，不回溯
                if self.logger:
                    self.logger.info(f"  [已完成] 忽略 {vlm_subtask}，保持 {self._current_subtask}")
            elif vlm_idx > cur_idx:
                # VLM 输出的是更新一步：连续 2 次确认才推进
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
                # vlm_idx < cur_idx：VLM 输出旧任务，忽略
                self._advance_votes = 0
                if self.logger:
                    self.logger.info(f"  [忽略旧] VLM 输出 {vlm_subtask}，保持 {self._current_subtask}")

        subtask = self._current_subtask

        # 保存传给 VLM 的图片及对应 subtask（全部保存，不限制数量）
        if self.run_dir is not None:
            vlm_frames_dir = self.run_dir / "vlm_frames"
            vlm_frames_dir.mkdir(parents=True, exist_ok=True)
            safe_subtask = subtask.replace(" ", "_") if subtask else "unknown"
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
        # 无状态机：不告诉 VLM 当前步骤，只给 GLOBAL_PROMPT + 图像，让 VLM 自己判断
        user_content = [{"type": "text", "text": self.instruction}]
        for img in context_frames:
            user_content.append({"type": "image", "image": img})
        # 无 context_hint，VLM 纯看图像和 GLOBAL_PROMPT 发挥

        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": user_content},
        ]

    def _dump_new_keyframes(self):
        if self.kf_dir is None:
            return
        new_indices = [idx for idx in self.K_indices_abs if idx not in self._saved_k_indices]
        for idx in new_indices:
            gm = self.frame_store_main.get(idx)
            if gm is not None:
                gm.save(self.kf_dir / f"kf_abs{idx:06d}_main.jpg")
        self._saved_k_indices.update(new_indices)

    def _append_trace(self, record):
        if self._trace_fh is not None:
            self._trace_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._trace_fh.flush()

    def close(self):
        if self._trace_fh is not None:
            self._trace_fh.close()


def make_episode_logger(run_dir: pathlib.Path) -> logging.Logger:
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"task9_sync_{run_dir.name}")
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
    """
    单次同频 rollout:
    每 vlm_interval 步做一次 VLM 推理(阻塞)，每步 VLA 执行
    """
    obs = env.reset()
    current_subtask_prompt = ""
    replay = []

    try:
        t = 0
        action_plan: deque[np.ndarray] = deque()

        while t < args.max_steps + args.num_steps_wait:
            # 初始等待
            if t < args.num_steps_wait:
                obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                t += 1
                continue

            effective_t = t - args.num_steps_wait

            # 获取观测
            element = obs_to_pi_element(
                obs, resize_size=args.resize_size,
                prompt=current_subtask_prompt or prompt,
            )
            rgb_main_vla = element["observation/image"]
            replay.append(rgb_main_vla)

            # VLM 处理：只 resize，不翻转（VLM 需要正向图像理解场景）
            raw_img = obs.get("agentview_image", obs.get("agentview_rgb"))
            raw_arr = np.asarray(raw_img)
            if raw_arr.ndim == 3 and raw_arr.shape[0] in (1, 3) and raw_arr.shape[-1] != 3:
                raw_arr = np.transpose(raw_arr, (1, 2, 0))
            if raw_arr.dtype != np.uint8:
                raw_arr = (np.clip(raw_arr, 0, 255) if raw_arr.max() > 1.0 else np.clip(raw_arr, 0.0, 1.0) * 255).astype(np.uint8)
            # Robosuite 图像上下颠倒，需要 flipud 修正（与 VLA 训练数据预处理保持一致）
            rgb_main_vlm = np.flipud(raw_arr)

            # 存帧到短期记忆（VLM 图片在 infer_sync 内保存到 vlm_frames/）
            planner.push_frame(rgb_main_vlm)

            # === 同频 VLM 推理 ===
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

            # === VLA 执行 ===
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


def eval_task9(args: Args):
    """Task9 同频评估入口"""
    # 创建日志目录（每次运行用新 run_id 避免覆盖旧结果）
    rid = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = pathlib.Path(args.log_base) / "task9_sync" / rid
    run_root.mkdir(parents=True, exist_ok=True)
    logging.info(f"本次 run_id: {rid}，输出目录: {run_root}")
    if not args.video_out_path:
        args.video_out_path = str(run_root / "videos")
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO)
    _seed_everywhere(args.seed)

    # 连接 VLA server
    logging.info("连接 VLA server: ws://%s:%d ...", args.host, args.port)
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    # 初始化同步 VLM planner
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
    )

    # 直接使用指定的 bddl 文件初始化环境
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

    for ep in tqdm.tqdm(range(args.num_trials_per_task), desc="task9"):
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

        # 保存视频
        suffix = "success" if success else "failure"
        out_name = f"task9_{suffix}_ep{ep}.mp4"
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
        f"[Task9 结果] 成功率={total_success}/{args.num_trials_per_task} ({success_rate:.2%})"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = tyro.cli(Args)
    eval_task9(args)
