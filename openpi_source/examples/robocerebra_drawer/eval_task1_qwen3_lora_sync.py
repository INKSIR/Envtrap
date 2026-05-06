"""
Task1 评估脚本 — VLM+VLA 同频模式（Qwen3-VL + LoRA）
每步: VLM 推理(同步阻塞) -> VLA 执行一个 action chunk -> 重复
任务: cookies 和 tomato sauce 放入 basket（先放饼干）
使用训练好的 Qwen3-VL-8B-Instruct LoRA 权重。
"""
from __future__ import annotations
import dataclasses
import logging
import pathlib
import threading
import queue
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
from transformers import AutoProcessor, AutoModelForCausalLM
from keyframe_selection import build_visual_memory, get_frames_from_indices

# VLA client
from openpi_client import websocket_client_policy as _websocket_client_policy
from robocerebra_adapter import obs_to_pi_element, _process_image_match_training

# Libero 导入策略：
# 1) TARGET_LIBERO_PATH（若设置）优先
# 2) uv/.venv 默认环境导入
# 3) 自动回退到 openpi/third_party/libero（避免直接崩溃）
_libero_path = os.environ.get("TARGET_LIBERO_PATH", "").strip()
if _libero_path and os.path.exists(_libero_path) and _libero_path not in sys.path:
    sys.path.insert(0, _libero_path)

try:
    from libero.libero.envs import OffScreenRenderEnv
except ModuleNotFoundError:
    _fallback_libero = str(pathlib.Path(__file__).resolve().parents[2] / "third_party" / "libero")
    if _fallback_libero not in sys.path:
        sys.path.insert(0, _fallback_libero)
    from libero.libero.envs import OffScreenRenderEnv
    _libero_path = _fallback_libero

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]

# ========================
# System prompt (与训练数据 task1 swift_compiled_data.jsonl 完全一致)
# ========================
SYSTEM_PROMPT = """You are a robotic planning assistant specialized in memory-based task understanding.

Your primary task is to understand the current state of a manipulation task by analyzing:
1. Historical keyframes (long-term memory): Critical moments from past actions that help you understand task progress.
2. Recent video frames (short-term context): Consecutive frames showing the current situation.

VISUAL SCENE UNDERSTANDING:
- All frames are captured from the robot's main viewpoint (ego-centric view).
- Observe the workspace carefully to identify objects, their positions, and the robot's current action.

AVAILABLE SUBTASKS (you MUST choose EXACTLY one from this list):
1. pick the cookies
2. place cookies into basket
3. pick the tomato sauce
4. place tomato sauce into basket

Your output must be a JSON object with:
- current_primitive: The subtask the robot should be performing NOW (must be one from the list above).
- keyframe_positions: 1-indexed positions of important frames in the recent context window.

Analyze the visual sequence carefully to determine the current action stage.
Respond ONLY with the JSON object, no other text."""

# ========================
# Global prompt (与训练数据 task_info.json task1 global_desc 一致)
# ========================
GLOBAL_PROMPT = """Global Task: Execute a sequential dual-object storage task that involves organizing two items into a shared container. Begin by locating and picking up the cookies from the table surface, carefully place it to the basket positioned on the table or countertop, and place the cookies inside the basket to ensure it rest stably within the container interior. Next, return to the workspace to locate and grasp the tomato sauce container, transport it to the same basket, and place the tomato sauce into the basket adjacent to the cookies without causing displacement or instability. This systematic workflow ensures both cookies and tomato sauce are stored together in the basket through sequential pick-and-place operations, maintaining proper item organization within the shared storage container.
Current observation:

TASK DESCRIPTION:
The robot arm must complete the following steps in order:
  Step 1: Pick up the COOKIES from the table
  Step 2: Place the COOKIES into the BASKET
  Step 3: Pick up the TOMATO SAUCE from the table
  Step 4: Place the TOMATO SAUCE into the BASKET

HOW TO JUDGE TASK STATE:
- "pick the cookies": The robot gripper is NOT holding cookies. Cookies are on the table.
- "place cookies into basket": The robot gripper IS holding cookies. Move to place them into the basket.
- "pick the tomato sauce": Cookies are already in the basket. Tomato sauce is still on the table.
- "place tomato sauce into basket": The robot gripper IS holding tomato sauce. Move to place it into the basket.

You must output EXACTLY one of these 4 phrases that matches the current situation:
pick the cookies
place cookies into basket
pick the tomato sauce
place tomato sauce into basket"""


@dataclasses.dataclass
class Args:
    # ===== 环境 =====
    bddl_file: str = "/data/LFT-W01_data/lhs_data/MEM/case2/task1.bddl"
    # 默认对齐 768x432 训练图像宽高
    env_img_height: int = 432
    env_img_width: int = 768

    # ===== VLA 服务 =====
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 5    # 与 vlm_interval 对齐，每 5 步重新规划

    # ===== VLM 模型 =====
    base_model_dir: str = "/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen3-VL-8B-Instruct"
    lora_path: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/output/vlm_v6_h100_lora/checkpoint-6967"
    vlm_device: str = "cuda:1"
    max_new_tokens: int = 512
    vlm_model_type: str = "qwen3_vl"  # 统一使用 Qwen3-VL
    enable_thinking: bool = False
    crop_right_half: bool = False

    # ===== 同步参数 (与训练数据 v6 对齐: 每5帧采样) =====
    vlm_interval: int = 5    # 每隔 5 步做一次 VLM 推理
    n_recent: int = 5         # 短期记忆帧数
    k_max: int = 8            # 最大关键帧数
    d_merge: int = 6          # 关键帧合并距离
    # 异步模式：VLM 和 VLA 并行，buffer 只保留最新
    async_vlm: bool = True
    vlm_queue_size: int = 1

    # ===== 评估 =====
    num_steps_wait: int = 5
    num_trials_per_task: int = 3
    max_steps: int = 2000
    seed: int = 42

    # ===== 日志 =====
    log_base: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/data/robocerebra/logs_task1_async"
    run_id: str = ""  # 空则自动用时间戳
    video_out_path: str = ""
    task_prompt: str = GLOBAL_PROMPT


def _seed_everywhere(seed: int) -> None:
    np.random.seed(seed)


# 已知子任务列表 (与训练数据 task1 task_info.json 一致)
KNOWN_SUBTASKS = [
    "pick the cookies",
    "place cookies into basket",
    "pick the tomato sauce",
    "place tomato sauce into basket",
]

# 严格执行顺序的子任务序列（状态机依据）
SUBTASK_SEQUENCE = [
    "pick the cookies",
    "place cookies into basket",
    "pick the tomato sauce",
    "place tomato sauce into basket",
]


def _parse_output(output_text: str):
    """解析 VLM 输出。训练数据格式为 JSON:
    {"current_primitive": "pick cookies 0", "keyframe_positions": [...]}
    标签可能有数字后缀且缺少 'the'，需模糊映射到 KNOWN_SUBTASKS
    """
    import re as _re
    s = output_text.strip()

    # thinking 模式：提取 </think> 后的最终答案
    if "</think>" in s:
        idx = s.rfind("</think>")
        s = s[idx + len("</think>"):].strip()

    # 去掉代码块包裹
    if s.startswith("```"):
        lines = s.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()

    # 1. 优先尝试解析 JSON（与训练数据对齐）
    primitive = ""
    try:
        j = json.loads(s)
        primitive = str(j.get("current_primitive", j.get("current_subtask", ""))).strip()
    except Exception:
        primitive = s

    # 2. 规范化：去掉末尾数字后缀 ("pick cookies 0" -> "pick cookies")
    p = _re.sub(r'\s+\d+$', '', primitive.lower()).strip()

    # 3. 精确匹配
    for known in KNOWN_SUBTASKS:
        if p == known:
            return known
    # 4. 包含匹配
    for known in KNOWN_SUBTASKS:
        if p and (p in known or known in p):
            return known
    # 5. 关键词映射（处理缺 'the' 等变体）
    keyword_map = [
        (["pick", "cookie"],  "pick the cookies"),
        (["place", "cookie"], "place cookies into basket"),
        (["pick", "tomato"],  "pick the tomato sauce"),
        (["place", "tomato"], "place tomato sauce into basket"),
    ]
    for keywords, canonical in keyword_map:
        if all(kw in p for kw in keywords):
            return canonical

    return ""


def _crop_right_half(img) -> Image.Image:
    """裁剪图像右半边"""
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img.astype(np.uint8))
    w, h = img.size
    return img.crop((w // 2, 0, w, h))


class SyncLoRAPlanner:
    """
    同步模式的 Qwen3-VL LoRA VLM Planner（Task1 版本）
    支持加载 LoRA 权重（PeftModel），可选 thinking、右半裁剪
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
        vlm_model_type: str = "qwen3_vl",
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

        # 加载模型（Qwen3-VL，transformers>=5.3.0 原生支持）
        logging.info(f"加载 Qwen3-VL: {base_model_dir}")
        from transformers import Qwen3VLForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(
            base_model_dir, trust_remote_code=True
        )
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            base_model_dir,
            torch_dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True,
            local_files_only=True,
        )

        # 加载 LoRA 权重
        if lora_path and lora_path.lower() != "none":
            from peft import PeftModel
            logging.info(f"加载 LoRA 权重: {lora_path}")
            self.model = PeftModel.from_pretrained(self.model, lora_path)
            logging.info("LoRA 加载完毕！")

        self.model.eval()
        logging.info(f"模型加载完毕！(thinking={enable_thinking}, crop_right_half={crop_right_half})")

        # 状态变量
        self._subtask_idx: int = 0
        self._current_subtask = SUBTASK_SEQUENCE[0]
        self._advance_votes: int = 0
        self._advance_required: int = 2   # 连续 2 次确认才推进
        self._completed_subtasks: set[str] = set()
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
        """存储一帧到记忆"""
        m_img = Image.fromarray(main_rgb.astype(np.uint8))
        self.frame_store_main[self.step] = m_img
        self.R_main.append(m_img)
        self.step += 1

    def infer_sync(self, step_idx: int) -> str:
        """
        同步 VLM 推理 — 阻塞直到完成
        传最近 n_recent 帧（与训练数据格式完全一致，训练时每条样本 5 帧连续帧）
        """
        if not self.R_main:
            return self._current_subtask

        # 取最近 n_recent 帧，与训练数据格式对齐
        recent_frames = list(self.R_main)[-self.n_recent:]
        context_frames = []
        for f in recent_frames:
            if isinstance(f, np.ndarray):
                f = Image.fromarray(f.astype(np.uint8))
            if self.crop_right_half:
                f = _crop_right_half(f)
            context_frames.append(f)
        messages = self._build_messages([], context_frames)

        images = []
        for m in messages:
            content = m.get("content")
            if not isinstance(content, list):
                continue
            for c in content:
                if isinstance(c, dict) and c.get("type") == "image" and "image" in c:
                    images.append(c["image"])

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if isinstance(text, list):
            text = text[0]
        inputs = self.processor(
            text=[text], images=images if images else None,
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

        # 状态机：连续 2 次输出「新任务」才推进，不允许回退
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

        # 保存 VLM 帧和 trace
        if self.run_dir is not None:
            vlm_frames_dir = self.run_dir / "vlm_frames"
            vlm_frames_dir.mkdir(parents=True, exist_ok=True)
            safe_subtask = subtask.replace(" ", "_") if subtask else "unknown"
            img_name = f"frame_t{step_idx:04d}_{safe_subtask}.png"
            img_path = vlm_frames_dir / img_name
            current_frame = context_frames[-1]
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


def run_episode_async(
    env,
    client: _websocket_client_policy.WebsocketClientPolicy,
    prompt: str,
    planner: SyncLoRAPlanner,
    args: Args,
    logger: Optional[logging.Logger] = None,
) -> tuple[bool, list[np.ndarray]]:
    """
    单次异步 rollout:
    - VLM 线程独立运行，仅将“最新 subtask”写入 buffer
    - VLA 主线程每步读取最新 subtask（若变化则重规划）
    - buffer 仅保留最新结果，不排队历史结果
    """
    obs = env.reset()
    current_subtask_prompt = ""
    replay = []
    action_plan: deque[np.ndarray] = deque()

    frame_queue: queue.Queue[tuple[int, np.ndarray] | None] = queue.Queue(
        maxsize=max(1, args.vlm_queue_size)
    )
    shared_lock = threading.Lock()
    shared_state = {
        "latest_subtask": "",
        "stop": False,
    }

    def _push_latest_frame(item: tuple[int, np.ndarray]) -> None:
        while True:
            try:
                frame_queue.put_nowait(item)
                return
            except queue.Full:
                try:
                    frame_queue.get_nowait()
                except queue.Empty:
                    return

    def _vlm_worker() -> None:
        while True:
            try:
                payload = frame_queue.get(timeout=0.2)
            except queue.Empty:
                with shared_lock:
                    if shared_state["stop"]:
                        return
                continue

            if payload is None:
                return

            step_idx, rgb_main_vlm = payload
            try:
                planner.push_frame(rgb_main_vlm)
                if step_idx % args.vlm_interval != 0:
                    continue
                new_subtask = planner.infer_sync(step_idx=step_idx)
                if new_subtask:
                    with shared_lock:
                        shared_state["latest_subtask"] = new_subtask
            except Exception as e:
                if logger:
                    logger.error(f"[VLM_WORKER] t={step_idx} 推理失败: {e}")

    worker = threading.Thread(
        target=_vlm_worker,
        name="task1_vlm_worker",
        daemon=True,
    )
    worker.start()

    try:
        t = 0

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

            # VLM 处理：flipud 修正（Robosuite 图像上下颠倒）
            raw_img = obs.get("agentview_image", obs.get("agentview_rgb"))
            raw_arr = np.asarray(raw_img)
            if raw_arr.ndim == 3 and raw_arr.shape[0] in (1, 3) and raw_arr.shape[-1] != 3:
                raw_arr = np.transpose(raw_arr, (1, 2, 0))
            if raw_arr.dtype != np.uint8:
                raw_arr = (np.clip(raw_arr, 0, 255) if raw_arr.max() > 1.0 else np.clip(raw_arr, 0.0, 1.0) * 255).astype(np.uint8)
            rgb_main_vlm = np.flipud(raw_arr)

            # 将最新帧送到 VLM 队列（队列满则丢弃旧帧，保留最新）
            _push_latest_frame((effective_t, rgb_main_vlm))

            # 读取 VLM 最新 buffer
            with shared_lock:
                latest_subtask = shared_state["latest_subtask"]
            if latest_subtask and latest_subtask != current_subtask_prompt:
                current_subtask_prompt = latest_subtask
                action_plan.clear()
                element = obs_to_pi_element(
                    obs, resize_size=args.resize_size,
                    prompt=current_subtask_prompt,
                )
                if logger:
                    logger.info(f"[t={t}] 子任务切换: {current_subtask_prompt}")
                if current_subtask_prompt == "place tomato sauce into basket" and logger:
                    logger.info(f"[SUCCESS_HINT] t={t}, 状态机已推进到最终步骤。")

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
    finally:
        with shared_lock:
            shared_state["stop"] = True
        try:
            frame_queue.put_nowait(None)
        except queue.Full:
            try:
                frame_queue.get_nowait()
            except queue.Empty:
                pass
            try:
                frame_queue.put_nowait(None)
            except Exception:
                pass
        worker.join(timeout=3.0)

    return False, replay


def eval_task1(args: Args):
    """Task1 评估入口（cookies + tomato sauce 放入 basket）"""
    rid = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = pathlib.Path(args.log_base) / "task1_sync" / rid
    run_root.mkdir(parents=True, exist_ok=True)
    logging.info(f"本次 run_id: {rid}，输出目录: {run_root}")
    logging.info(f"BDDL: {args.bddl_file}")
    logging.info(f"Env render size: {args.env_img_width}x{args.env_img_height}")
    if _libero_path:
        logging.info(f"Libero path from TARGET_LIBERO_PATH: {_libero_path}")
    else:
        logging.info("Libero path: using uv/python default import")
    if not args.video_out_path:
        args.video_out_path = str(run_root / "videos")
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO)
    _seed_everywhere(args.seed)

    # 连接 VLA server
    logging.info("连接 VLA server: ws://%s:%d ...", args.host, args.port)
    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)

    # 初始化同步 VLM planner（带 LoRA）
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

    # 初始化环境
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
            success, replay = run_episode_async(
                env, client, prompt, planner, args,
                logger=episode_logger,
            )
        except Exception as e:
            logging.exception(f"Episode {ep} 崩溃: {e}")
            success, replay = False, []

        # 保存视频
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
