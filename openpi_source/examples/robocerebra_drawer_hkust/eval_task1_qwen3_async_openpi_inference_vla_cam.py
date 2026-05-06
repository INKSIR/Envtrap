"""
Task1 评估脚本（HKUST）

- VLM 与 VLA 都使用 RoboMemArena LIBERO 默认 agentview
- 调度逻辑改为：VLM 推理一次 -> VLA 执行 10 步 -> 停下来等待下一次 VLM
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
import re
import websockets.sync.client
import websockets.exceptions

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
from transformers import AutoProcessor, AutoModelForCausalLM
from keyframe_selection import build_visual_memory, get_frames_from_indices

# VLA client
from openpi_client import websocket_client_policy as _websocket_client_policy
from robocerebra_adapter import obs_to_pi_element, _process_image_match_training

# Libero 导入策略：
# 1) TARGET_LIBERO_PATH（若设置）优先
# 2) uv/.venv 默认环境导入
# 3) 自动回退到 openpi/third_party/libero（避免直接崩溃）
_libero_path = os.environ.get("TARGET_LIBERO_PATH", "/data/user/hlei573/RoboMemArena_github/LIBERO/libero").strip()
if _libero_path and os.path.exists(_libero_path) and _libero_path not in sys.path:
    sys.path.insert(0, _libero_path)

from libero.libero.envs import OffScreenRenderEnv

LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]

# ========================
# System prompt profiles
# ========================
SYSTEM_PROMPT_TASK1_KF5 = """You are a robotic planning assistant specialized in memory-based task understanding.

Your task is to understand the current stage of a long-horizon manipulation task by analyzing:
1. Historical keyframes from earlier in the episode. These keyframes are listed in chronological order from earliest to latest.
2. The recent short-term visual context, which always contains 5 consecutive frames ending at the current frame.

Important rules:
- Historical keyframes come from earlier times in the same long task.
- The recent 5-frame context is the primary evidence for what is happening now.
- Some samples have no keyframe inside the recent 5-frame context. In that case, keyframe_positions must be an empty list.
- If a keyframe happened earlier in time and is no longer inside the recent 5-frame context, it can still appear in the historical keyframe section.
- If the robot gripper is clearly holding an object, treat the pickup as already completed.
- Once the cookies object is already grasped or lifted by the gripper, you must immediately output "place cookies into basket". Do not output "pick cookies" anymore.
- Once the cylindrical tomato sauce object is already grasped or lifted by the gripper, you must immediately output "place tomato into basket". Do not output "pick tomato sauce" anymore.
- "pick cookies" is only valid when the gripper is empty and the cookies object is still on the table.
- "pick tomato sauce" is only valid when the gripper is empty and the tomato sauce object is still on the table.
- Return only a JSON object with exactly these fields:
  - current_primitive: the current subtask name, written with spaces instead of underscores
  - keyframe_positions: a 1-indexed list of keyframe positions inside the recent 5-frame context
- Do not output any explanation outside the JSON object."""

SYSTEM_PROMPT_TASK1_PLACEIT_NOKF = """You are a visual reasoning assistant for robotic manipulation tasks.
Given the current visual observation, determine the current subtask.

AVAILABLE SUBTASKS (you MUST choose EXACTLY one from this list):
- pick the cookies
- place it into the basket
- pick the tomato sauce

Respond in JSON: {"current_primitive": "<subtask>"}"""

# 默认保持旧行为（5 帧 + 关键帧）
SYSTEM_PROMPT = SYSTEM_PROMPT_TASK1_KF5

# ========================
# Global prompt (与训练数据 task_info.json task1 global_desc 一致)
# ========================
GLOBAL_PROMPT = """Global Task: Execute a sequential dual-object storage task that involves organizing two items into a shared container. Begin by locating and picking up the cookies from the table surface, carefully place it to the basket positioned on the table or countertop, and place the cookies inside the basket to ensure it rest stably within the container interior. Next, return to the workspace to locate and grasp the tomato sauce container, transport it to the same basket, and place the tomato sauce into the basket adjacent to the cookies without causing displacement or instability. This systematic workflow ensures both cookies and tomato sauce are stored together in the basket through sequential pick-and-place operations, maintaining proper item organization within the shared storage container."""

GLOBAL_PROMPT_TASK1_PLACEIT_NOKF = """Global Task: Execute a sequential dual-object storage task that involves organizing two items into a shared container.
Begin by locating and picking up the cookies from the table surface, then place it into the basket positioned
on the table or countertop so the item rests stably within the container interior. Next, return to the workspace
to locate and grasp the tomato sauce container, transport it to the same basket, and place it into the basket
adjacent to the cookies without causing displacement or instability. This workflow ensures both cookies and
tomato sauce are stored together in the basket through sequential pick-and-place operations while maintaining
proper item organization within the shared storage container."""

SCENE_DESCRIPTION = """Scene description:
- The scene shows a tabletop workspace.
- On the right side of the table there is a basket.
- Near the middle of the table, the square object is the cookies item.
- Near the middle of the table, the cylindrical object is the tomato sauce container."""


@dataclasses.dataclass
class Args:
    # ===== 环境 =====
    bddl_file: str = "/data/user/hlei573/Memory_Execution/case2/task1.bddl"
    # 环境保持 640x480 原始渲染。
    # VLA 侧随后走 obs_to_pi_element -> flipud + resize_size。
    env_img_height: int = 480
    env_img_width: int = 640
    # VLM 侧按 q3vl_fv_r1 训练数据链路对齐：
    # 先构造 fullvlm 风格的 256x256 中间态，再 resize 到 768x432。
    vlm_render_height: int = 720
    vlm_render_width: int = 1280
    vlm_use_openpi_camera_pose: bool = False
    # VLM 输入处理 profile:
    # - fullvlm_256:   flipud -> 256x256(square) -> 256x256
    # - task1_768:     flipud -> 768x432
    # - task1_1080:    flipud -> 1080x1080
    # - custom:        使用下方显式参数
    vlm_input_profile: str = "fullvlm_256"
    vlm_match_fullvlm_source_square: bool = True
    vlm_source_square_size: int = 256
    vlm_resize_for_training: bool = True
    vlm_train_width: int = 256
    vlm_train_height: int = 256
    # VLM prompt profile:
    # - task1_kf5:           5-frame recent context + 历史关键帧 + keyframe_positions
    # - task1_placeit_nokf:  单帧 + 无关键帧记忆 + {"current_primitive": "..."}
    vlm_prompt_profile: str = "task1_kf5"
    vlm_use_keyframe_memory: bool = True

    # ===== VLA 服务 =====
    host: str = "0.0.0.0"
    port: int = 8000
    resize_size: int = 224
    replan_steps: int = 10   # 每次 VLM 输出后，VLA 固定执行 10 步再停下等待

    # ===== VLM 模型 =====
    base_model_dir: str = "/data/user/hlei573/models/Qwen3-VL-8B-Instruct"
    lora_path: str = "/data/user/hlei573/openpi/output/task1_qwen3_vl_768_hkust_openvit_20260318_010236/v0-20260318-010340/checkpoint-190"
    vlm_device: str = "cuda:1"
    max_new_tokens: int = 512
    vlm_model_type: str = "qwen3_vl"  # 统一使用 Qwen3-VL
    enable_thinking: bool = False
    crop_right_half: bool = False

    # ===== VLM / VLA 调度参数 =====
    vlm_interval: int = 5    # 保留 5 帧连续上下文；在当前 barrier 模式下不再单独控频
    n_recent: int = 5         # 短期记忆帧数
    k_max: int = 4            # 与训练数据对齐：最多保留 4 张历史关键帧
    d_merge: int = 6          # 关键帧合并距离
    # 逻辑已改成 barrier 模式：VLM 一次 -> VLA 十步 -> 等下一次 VLM
    async_vlm: bool = False
    vlm_queue_size: int = 1

    # ===== 评估 =====
    num_steps_wait: int = 5
    num_trials_per_task: int = 3
    max_steps: int = 2000
    seed: int = 42
    websocket_ping_interval: float | None = None
    websocket_ping_timeout: float | None = None
    websocket_close_timeout: float = 30.0

    # ===== 日志 =====
    log_base: str = "/data/user/hlei573/openpi_inference/logs_task1_async"
    run_id: str = ""  # 空则自动用时间戳
    video_out_path: str = ""
    task_prompt: str = GLOBAL_PROMPT


def _seed_everywhere(seed: int) -> None:
    np.random.seed(seed)


def _extract_problem_name_from_bddl(bddl_file: str) -> str:
    try:
        with open(bddl_file, "r", encoding="utf-8") as f:
            head = f.read(512)
    except OSError:
        return ""
    m = re.search(r"\(define\s+\(problem\s+([^)]+)\)", head)
    return m.group(1).strip() if m else ""


def _resolve_openpi_agentview_pose(bddl_file: str):
    _ = _extract_problem_name_from_bddl(bddl_file)
    return None


def _get_camera_pose(env, camera_name: str = "agentview"):
    cam_id = env.sim.model.camera_name2id(camera_name)
    return (
        env.sim.model.cam_pos[cam_id].copy(),
        env.sim.model.cam_quat[cam_id].copy(),
    )


def _render_agentview_with_pose(
    env,
    *,
    height: int,
    width: int,
    camera_pose: Optional[dict],
):
    if camera_pose is None:
        raw_img = env.sim.render(height=height, width=width, camera_name="agentview")
        return np.asarray(raw_img)

    cam_id = env.sim.model.camera_name2id("agentview")
    orig_pos = env.sim.model.cam_pos[cam_id].copy()
    orig_quat = env.sim.model.cam_quat[cam_id].copy()
    try:
        env.sim.model.cam_pos[cam_id] = np.asarray(camera_pose["pos"], dtype=np.float64)
        env.sim.model.cam_quat[cam_id] = np.asarray(camera_pose["quat"], dtype=np.float64)
        env.sim.forward()
        raw_img = env.sim.render(height=height, width=width, camera_name="agentview")
        return np.asarray(raw_img)
    finally:
        env.sim.model.cam_pos[cam_id] = orig_pos
        env.sim.model.cam_quat[cam_id] = orig_quat
        env.sim.forward()


def _extract_vlm_frame(
    env,
    obs,
    args: Args,
    vlm_camera_pose: Optional[dict],
) -> np.ndarray:
    if args.vlm_use_openpi_camera_pose and vlm_camera_pose is not None:
        raw_img = _render_agentview_with_pose(
            env,
            height=args.vlm_render_height,
            width=args.vlm_render_width,
            camera_pose=vlm_camera_pose,
        )
    else:
        raw_img = obs.get("agentview_image", obs.get("agentview_rgb"))
    raw_arr = np.asarray(raw_img)
    if raw_arr.ndim == 3 and raw_arr.shape[0] in (1, 3) and raw_arr.shape[-1] != 3:
        raw_arr = np.transpose(raw_arr, (1, 2, 0))
    if raw_arr.dtype != np.uint8:
        raw_arr = (
            np.clip(raw_arr, 0, 255)
            if raw_arr.max() > 1.0
            else np.clip(raw_arr, 0.0, 1.0) * 255
        ).astype(np.uint8)

    # LIBERO 环境原始渲染是倒置的；fullvlm 训练样本使用的是翻正后的图像。
    # 因此评测时 VLM 也需要先 flipud，再构造 fullvlm 风格的 256x256 中间态，
    # 最后按生成脚本逻辑 resize 到 768x432。
    rgb_main_vlm = np.flipud(raw_arr)
    if args.vlm_match_fullvlm_source_square:
        rgb_main_vlm = _resize_vlm_like_training(
            rgb_main_vlm,
            args.vlm_source_square_size,
            args.vlm_source_square_size,
        )
    if args.vlm_resize_for_training:
        rgb_main_vlm = _resize_vlm_like_training(
            rgb_main_vlm, args.vlm_train_width, args.vlm_train_height
        )
    return rgb_main_vlm


def _apply_vlm_input_profile(args: Args) -> None:
    profile = (args.vlm_input_profile or "").strip().lower()
    if profile == "custom":
        return
    if profile == "fullvlm_256":
        args.vlm_match_fullvlm_source_square = True
        args.vlm_source_square_size = 256
        args.vlm_resize_for_training = True
        args.vlm_train_width = 256
        args.vlm_train_height = 256
        return
    if profile == "task1_768":
        args.vlm_match_fullvlm_source_square = False
        args.vlm_source_square_size = 256
        args.vlm_resize_for_training = True
        args.vlm_train_width = 768
        args.vlm_train_height = 432
        return
    if profile == "task1_1080":
        args.vlm_match_fullvlm_source_square = False
        args.vlm_source_square_size = 256
        args.vlm_resize_for_training = True
        args.vlm_train_width = 1080
        args.vlm_train_height = 1080
        return
    raise ValueError(
        f"Unknown vlm_input_profile={args.vlm_input_profile!r}. "
        f"Choose from: fullvlm_256 | task1_768 | task1_1080 | custom"
    )


def _apply_vlm_prompt_profile(args: Args) -> None:
    profile = (args.vlm_prompt_profile or "").strip().lower()
    if profile == "task1_kf5":
        return
    if profile == "task1_placeit_nokf":
        # 与 no-kf 训练样本一致：单帧 + 无关键帧记忆
        args.n_recent = 1
        args.k_max = 0
        args.vlm_use_keyframe_memory = False
        args.task_prompt = GLOBAL_PROMPT_TASK1_PLACEIT_NOKF
        return
    raise ValueError(
        f"Unknown vlm_prompt_profile={args.vlm_prompt_profile!r}. "
        f"Choose from: task1_kf5 | task1_placeit_nokf"
    )


# 默认（task1 kf5）子任务集合
KNOWN_SUBTASKS_TASK1_KF5 = [
    "pick cookies",
    "place cookies into basket",
    "pick tomato sauce",
    "place tomato into basket",
]

# no-kf placeit 子任务集合
KNOWN_SUBTASKS_TASK1_PLACEIT_NOKF = [
    "pick the cookies",
    "place it into the basket",
    "pick the tomato sauce",
]

# 默认序列（兼容旧行为）
SUBTASK_SEQUENCE_TASK1_KF5 = [
    "pick cookies",
    "place cookies into basket",
    "pick tomato sauce",
    "place tomato into basket",
]

# no-kf placeit 序列
SUBTASK_SEQUENCE_TASK1_PLACEIT_NOKF = [
    "pick the cookies",
    "place it into the basket",
    "pick the tomato sauce",
]

# 保持兼容的别名
KNOWN_SUBTASKS = KNOWN_SUBTASKS_TASK1_KF5
SUBTASK_SEQUENCE = SUBTASK_SEQUENCE_TASK1_KF5


class StableWebsocketClientPolicy(_websocket_client_policy.WebsocketClientPolicy):
    """Eval-local websocket client wrapper.

    Keep openpi read-only. We only relax keepalive behavior here because
    the first VLA request may block for a long time during JAX/XLA warmup.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: Optional[int] = None,
        api_key: Optional[str] = None,
        *,
        ping_interval: float | None = None,
        ping_timeout: float | None = None,
        close_timeout: float = 30.0,
    ) -> None:
        self._ping_interval = ping_interval
        self._ping_timeout = ping_timeout
        self._close_timeout = close_timeout
        super().__init__(host=host, port=port, api_key=api_key)

    def _wait_for_server(self):
        logging.info(f"Waiting for server at {self._uri}...")
        while True:
            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                conn = websockets.sync.client.connect(
                    self._uri,
                    compression=None,
                    max_size=None,
                    additional_headers=headers,
                    proxy=None,
                    ping_interval=self._ping_interval,
                    ping_timeout=self._ping_timeout,
                    close_timeout=self._close_timeout,
                )
                metadata = _websocket_client_policy.msgpack_numpy.unpackb(conn.recv())
                return conn, metadata
            except (
                ConnectionRefusedError,
                OSError,
                EOFError,
                websockets.exceptions.InvalidMessage,
            ) as e:
                logging.info("Still waiting for server... (%s: %s)", type(e).__name__, e)
                import time
                time.sleep(5)


def _write_video(path: pathlib.Path, frames: list[np.ndarray], fps: int = 10) -> None:
    """Write mp4 robustly.

    `imageio` may fail with pyav codec detection on some nodes. Fall back to
    OpenCV VideoWriter instead of aborting the whole eval.
    """

    if not frames:
        return

    norm_frames = []
    for frame in frames:
        arr = np.asarray(frame)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        if arr.dtype != np.uint8:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
        norm_frames.append(arr)

    path.parent.mkdir(parents=True, exist_ok=True)

    try:
        imageio.mimwrite(
            path,
            norm_frames,
            fps=fps,
            codec="libx264",
        )
        return
    except Exception as e:
        logging.warning("imageio 写视频失败，回退到 cv2: %s", e)

    h, w = norm_frames[0].shape[:2]
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(fps),
        (w, h),
    )
    if not writer.isOpened():
        raise RuntimeError(f"无法创建视频写入器: {path}")
    try:
        for frame in norm_frames:
            cur = frame
            if cur.shape[:2] != (h, w):
                cur = cv2.resize(cur, (w, h), interpolation=cv2.INTER_AREA)
            writer.write(cv2.cvtColor(cur, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()


def _normalize_primitive(primitive: str, allowed_subtasks: Optional[list[str]] = None) -> str:
    import re as _re
    allowed = allowed_subtasks or KNOWN_SUBTASKS
    allowed_norm = [a.lower().strip() for a in allowed]

    p = _re.sub(r"\s+\d+$", "", primitive.lower()).strip()
    p = p.replace("_", " ")
    p = _re.sub(r"\s+", " ", p)
    p_wo_the = _re.sub(r"\bthe\b", "", p)
    p_wo_the = _re.sub(r"\s+", " ", p_wo_the).strip()

    def _pick_first(candidates: list[str]) -> str:
        for c in candidates:
            if c in allowed_norm:
                return c
        return ""

    for known in allowed_norm:
        if p == known:
            return known
    for known in allowed_norm:
        if p and (p in known or known in p):
            return known
    for known in allowed_norm:
        known_wo_the = _re.sub(r"\bthe\b", "", known)
        known_wo_the = _re.sub(r"\s+", " ", known_wo_the).strip()
        if p_wo_the == known_wo_the:
            return known

    if "pick" in p and "cookie" in p:
        return _pick_first(["pick the cookies", "pick cookies"])
    if "pick" in p and "tomato" in p:
        return _pick_first(["pick the tomato sauce", "pick tomato sauce"])
    if "place" in p and "basket" in p:
        if "it" in p:
            sub = _pick_first(["place it into the basket"])
            if sub:
                return sub
        if "cookie" in p:
            sub = _pick_first(["place cookies into basket"])
            if sub:
                return sub
        if "tomato" in p:
            sub = _pick_first(["place tomato into basket"])
            if sub:
                return sub
        return _pick_first(
            ["place it into the basket", "place cookies into basket", "place tomato into basket"]
        )
    return ""


def _parse_output(
    output_text: str,
    max_pos: int,
    allowed_subtasks: Optional[list[str]] = None,
):
    """解析训练数据风格输出:
    {"current_primitive": "...", "keyframe_positions": [...]}
    """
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
    keyframe_positions = []
    try:
        j = json.loads(s)
        primitive = str(j.get("current_primitive", j.get("current_subtask", ""))).strip()
        keyframe_positions = [
            int(p)
            for p in j.get("keyframe_positions", [])
            if isinstance(p, (int, float))
        ]
    except Exception:
        primitive = s

    keyframe_positions = [p for p in keyframe_positions if 1 <= p <= max_pos]
    return _normalize_primitive(primitive, allowed_subtasks=allowed_subtasks), keyframe_positions


def _crop_right_half(img) -> Image.Image:
    """裁剪图像右半边"""
    if isinstance(img, np.ndarray):
        img = Image.fromarray(img.astype(np.uint8))
    w, h = img.size
    return img.crop((w // 2, 0, w, h))


def _resize_for_training(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """将 VLM 输入压缩到训练分辨率（W,H），不改 LIBERO 相机参数。"""
    if img.shape[:2] == (height, width):
        return img
    return cv2.resize(img, (width, height), interpolation=cv2.INTER_AREA)


def _resize_vlm_like_training(img: np.ndarray, width: int, height: int) -> np.ndarray:
    """匹配 q3vl_fv_r1 的 fullvlm 生成逻辑：PIL + LANCZOS resize。"""
    if img.shape[:2] == (height, width):
        return img
    pil = Image.fromarray(img.astype(np.uint8))
    if hasattr(Image, "Resampling"):
        resample = Image.Resampling.LANCZOS
    else:
        resample = Image.LANCZOS
    return np.asarray(pil.resize((width, height), resample))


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
        system_prompt: str = SYSTEM_PROMPT,
        prompt_profile: str = "task1_kf5",
        n_recent: int = 8,
        d_merge: int = 6,
        k_max: int = 8,
        use_keyframe_memory: bool = True,
        max_new_tokens: int = 128,
        device: str = "cuda:0",
        logger: Optional[logging.Logger] = None,
        vlm_model_type: str = "qwen3_vl",
        enable_thinking: bool = False,
        crop_right_half: bool = False,
    ):
        self.device = device
        self.instruction = instruction
        self.system_prompt = system_prompt
        self.prompt_profile = (prompt_profile or "task1_kf5").strip().lower()
        self.n_recent = n_recent
        self.d_merge = d_merge
        self.k_max = k_max
        self.use_keyframe_memory = use_keyframe_memory
        self.max_new_tokens = max_new_tokens
        self.logger = logger
        self.vlm_model_type = vlm_model_type
        self.enable_thinking = enable_thinking
        self.crop_right_half = crop_right_half

        if self.prompt_profile == "task1_placeit_nokf":
            self.allowed_subtasks = list(SUBTASK_SEQUENCE_TASK1_PLACEIT_NOKF)
        else:
            self.allowed_subtasks = list(SUBTASK_SEQUENCE_TASK1_KF5)

        self.processor = AutoProcessor.from_pretrained(
            base_model_dir, trust_remote_code=True
        )
        if vlm_model_type == "qwen3_vl":
            logging.info(f"加载 Qwen3-VL: {base_model_dir}")
            from transformers import Qwen3VLForConditionalGeneration

            self.model = Qwen3VLForConditionalGeneration.from_pretrained(
                base_model_dir,
                torch_dtype=torch.bfloat16,
                device_map=device,
                trust_remote_code=True,
                local_files_only=True,
            )
        elif vlm_model_type == "qwen2_5_vl":
            logging.info(f"加载 Qwen2.5-VL: {base_model_dir}")
            from transformers import Qwen2_5_VLForConditionalGeneration

            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                base_model_dir,
                torch_dtype=torch.bfloat16,
                device_map=device,
                trust_remote_code=True,
                local_files_only=True,
            )
        else:
            logging.info(f"加载 Qwen3.5: {base_model_dir}")
            from transformers import Qwen3_5ForConditionalGeneration

            self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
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
        self._current_subtask = self.allowed_subtasks[0]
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
        self._current_subtask = self.allowed_subtasks[0]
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
        """保留旧接口；当前异步实现改为按 5 帧窗口直接推理。"""
        m_img = Image.fromarray(main_rgb.astype(np.uint8))
        self.frame_store_main[self.step] = m_img
        self.R_main.append(m_img)
        self.step += 1

    def infer_sync(self, step_idx: int, context_frames_np: list[np.ndarray]) -> str:
        """
        同步 VLM 推理 — 阻塞直到完成。
        输入窗口格式由 prompt_profile 决定：
        - task1_kf5: 5 帧 + 关键帧记忆
        - task1_placeit_nokf: 单帧 + 无关键帧记忆
        """
        if not context_frames_np:
            return self._current_subtask

        recent_start = step_idx - len(context_frames_np) + 1
        context_frames = []
        for offset, frame in enumerate(context_frames_np):
            abs_idx = recent_start + offset
            f = frame
            if isinstance(frame, np.ndarray):
                f = Image.fromarray(frame.astype(np.uint8))
            if self.crop_right_half:
                f = _crop_right_half(f)
            self.frame_store_main[abs_idx] = f
            context_frames.append(f)
        self.step = max(self.step, step_idx + 1)

        if self.use_keyframe_memory:
            memory_frames = list(self.K_main_frames)
            memory_indices = list(self.K_indices_abs)
        else:
            memory_frames = []
            memory_indices = []
        messages = self._build_messages(memory_frames, context_frames)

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
                messages,
                tokenize=False,
                add_generation_prompt=True,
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

        vlm_subtask, j_rel = _parse_output(
            out_text,
            max_pos=len(context_frames),
            allowed_subtasks=self.allowed_subtasks,
        )
        j_abs = [recent_start + (p - 1) for p in j_rel]

        if self.use_keyframe_memory:
            self.J_hist.append(j_abs)
            raw_k_indices = build_visual_memory(
                self.J_hist, t=self.step, N=len(context_frames), d=self.d_merge
            )
            self.K_indices_abs = [idx for idx in raw_k_indices if idx < recent_start]
            self.K_main_frames = get_frames_from_indices(
                self.K_indices_abs, self.frame_store_main
            )
            if len(self.K_indices_abs) > self.k_max:
                self.K_indices_abs = self.K_indices_abs[-self.k_max:]
                self.K_main_frames = self.K_main_frames[-self.k_max:]
        else:
            j_rel = []
            j_abs = []
            self.J_hist = []
            self.K_indices_abs = []
            self.K_main_frames = []

        self._dump_new_keyframes()

        # 纯 VLM 模式：只要输出是合法子任务，就直接采用。
        if vlm_subtask and vlm_subtask in self.allowed_subtasks:
            self._current_subtask = vlm_subtask

        subtask = self._current_subtask

        # 保存 VLM 帧和 trace
        if self.run_dir is not None:
            image_rel = self._save_vlm_input_bundle(
                step_idx=step_idx,
                memory_frames=memory_frames,
                memory_indices=memory_indices,
                context_frames=context_frames,
                subtask=subtask,
            )
        else:
            image_rel = None

        self._append_trace({
            "t": int(step_idx),
            "subtask": subtask,
            "keyframe_positions": j_rel,
            "J_abs": j_abs,
            "K_indices_abs": list(self.K_indices_abs),
            "out_text": out_text.strip()[:600],
            "image": image_rel,
        })

        if self.logger:
            self.logger.info(f"VLM @t={step_idx}: subtask='{subtask}'")
            self.logger.info(f"  keyframe_positions={j_rel}, J_abs={j_abs}, K={self.K_indices_abs}")
            self.logger.info(f"  VLM raw: {out_text[:200]}")

        return self._current_subtask

    def get_current_subtask(self) -> str:
        return self._current_subtask

    def _build_messages(self, memory_frames, context_frames):
        if self.prompt_profile == "task1_placeit_nokf":
            current_frame = context_frames[-1]
            user_content = [
                {
                    "type": "text",
                    "text": (
                        f"{self.instruction}\n"
                        "Current observation:"
                    ),
                },
                {"type": "image", "image": current_frame},
                {
                    "type": "text",
                    "text": "Based on the visual information, determine the current subtask.",
                },
            ]
            return [
                {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
                {"role": "user", "content": user_content},
            ]

        user_content = [
            {
                "type": "text",
                "text": (
                    f"{self.instruction}\n"
                    f"{SCENE_DESCRIPTION}\n"
                    "Current observation:"
                ),
            }
        ]
        if memory_frames:
            user_content.append(
                {
                    "type": "text",
                    "text": (
                        f"Historical keyframes from earlier in the same long task, "
                        f"ordered from earliest to latest ({len(memory_frames)} images):"
                    ),
                }
            )
            for img in memory_frames:
                user_content.append({"type": "image", "image": img})
        user_content.append(
            {
                "type": "text",
                "text": "Recent video context: 5 consecutive frames ending at the current frame:",
            }
        )
        for img in context_frames:
            user_content.append({"type": "image", "image": img})
        user_content.append(
            {
                "type": "text",
                "text": "Predict the current subtask and the keyframe positions inside the recent 5-frame context.",
            }
        )
        return [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
            {"role": "user", "content": user_content},
        ]

    def _dump_new_keyframes(self):
        if self.kf_dir is None:
            return
        for idx in self.K_indices_abs:
            if idx in self._saved_k_indices:
                continue
            frame = self.frame_store_main.get(idx)
            if frame is None:
                continue
            out = self.kf_dir / f"kf_abs{idx:04d}.png"
            frame.save(out)
            self._saved_k_indices.add(idx)

    def _save_vlm_input_bundle(
        self,
        step_idx: int,
        memory_frames: list[Image.Image],
        memory_indices: list[int],
        context_frames: list[Image.Image],
        subtask: str,
    ) -> dict[str, list[str]]:
        if self.run_dir is None:
            return {}
        bundle_dir = self.run_dir / "vlm_inputs" / f"t{step_idx:04d}"
        bundle_dir.mkdir(parents=True, exist_ok=True)

        safe_subtask = subtask.replace(" ", "_") if subtask else "unknown"
        memory_paths = []
        for order, (idx, frame) in enumerate(zip(memory_indices, memory_frames), start=1):
            out = bundle_dir / f"memory_{order:02d}_abs{idx:04d}_{safe_subtask}.png"
            frame.save(out)
            memory_paths.append(str(out.relative_to(self.run_dir)))

        context_paths = []
        for order, frame in enumerate(context_frames, start=1):
            out = bundle_dir / f"recent_{order:02d}_{safe_subtask}.png"
            frame.save(out)
            context_paths.append(str(out.relative_to(self.run_dir)))

        return {
            "memory": memory_paths,
            "recent": context_paths,
        }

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
    vlm_camera_pose: Optional[dict] = None,
    logger: Optional[logging.Logger] = None,
) -> tuple[bool, list[np.ndarray]]:
    """
    单次 rollout（barrier 模式）:
    - 收集最近 5 帧
    - VLM 推理一次
    - VLA 基于 VLM 当前输出子任务规划并执行固定 N 步
    - VLA 停下，等待下一次 VLM
    """
    obs = env.reset()
    current_subtask_prompt = ""
    replay = []
    recent_vlm_frames: deque[np.ndarray] = deque(maxlen=args.n_recent)

    try:
        t = 0

        while t < args.max_steps + args.num_steps_wait:
            if t < args.num_steps_wait:
                obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                recent_vlm_frames.append(
                    _extract_vlm_frame(env, obs, args, vlm_camera_pose)
                )
                t += 1
                continue

            effective_t = t - args.num_steps_wait
            if len(recent_vlm_frames) < args.n_recent:
                obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                recent_vlm_frames.append(
                    _extract_vlm_frame(env, obs, args, vlm_camera_pose)
                )
                t += 1
                continue

            latest_subtask = planner.infer_sync(
                step_idx=effective_t,
                context_frames_np=[frame.copy() for frame in recent_vlm_frames],
            )
            if latest_subtask and latest_subtask != current_subtask_prompt:
                current_subtask_prompt = latest_subtask
                if logger:
                    logger.info(f"[t={t}] VLM 更新子任务: {current_subtask_prompt}")
                if current_subtask_prompt == "place tomato into basket" and logger:
                    logger.info(f"[FINAL_HINT] t={t}, VLM 已输出最终阶段。")

            element = obs_to_pi_element(
                obs,
                resize_size=args.resize_size,
                prompt=current_subtask_prompt or prompt,
            )
            out = client.infer(element)
            actions = out["actions"]
            assert len(actions) >= args.replan_steps

            if logger:
                logger.info(
                    f"[t={t}] VLA 执行 chunk: {args.replan_steps} steps | prompt={current_subtask_prompt or prompt}"
                )

            for chunk_idx, action in enumerate(actions[:args.replan_steps], start=1):
                element_step = obs_to_pi_element(
                    obs,
                    resize_size=args.resize_size,
                    prompt=current_subtask_prompt or prompt,
                )
                replay.append(element_step["observation/image"])

                obs, _, done, info = env.step(action.tolist())
                recent_vlm_frames.append(
                    _extract_vlm_frame(env, obs, args, vlm_camera_pose)
                )
                t += 1

                # 以任务成功谓词为主判定成功，避免仅依赖 done 标志。
                try:
                    if env.check_success():
                        if logger:
                            logger.info(f"[SUCCESS] t={t}, env.check_success()=True")
                        return True, replay
                except Exception:
                    # 某些环境可能未暴露 check_success，静默回退到 done 判定
                    pass

                if done:
                    if logger:
                        logger.info(f"[DONE] t={t}, 任务完成！")
                    return True, replay

                if t >= args.max_steps + args.num_steps_wait:
                    break

    except KeyError as e:
        logging.error(f"KeyError: {e}")
        return False, replay
    except Exception as e:
        logging.error(f"Episode 失败: {e}", exc_info=True)
        return False, replay

    return False, replay


def eval_task1(args: Args):
    """Task1 评估入口（cookies + tomato sauce 放入 basket）"""
    rid = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = pathlib.Path(args.log_base) / "task1_sync" / rid
    run_root.mkdir(parents=True, exist_ok=True)
    logging.info(f"本次 run_id: {rid}，输出目录: {run_root}")
    logging.info(f"BDDL: {args.bddl_file}")
    logging.info(
        "VLA env render size: %sx%s | VLM render size: %sx%s",
        args.env_img_width,
        args.env_img_height,
        args.vlm_render_width,
        args.vlm_render_height,
    )
    logging.info(
        "VLA preprocess: obs_to_pi_element -> flipud + resize_size=%s | "
        "VLM preprocess: raw agentview -> flipud -> fullvlm_square=%sx%s -> train_size=%sx%s",
        args.resize_size,
        args.vlm_source_square_size,
        args.vlm_source_square_size,
        args.vlm_train_width,
        args.vlm_train_height,
    )
    if _libero_path:
        logging.info(f"Libero path from TARGET_LIBERO_PATH: {_libero_path}")
    else:
        logging.info("Libero path: using uv/python default import")
    if not args.video_out_path:
        args.video_out_path = str(run_root / "videos")
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO)
    _seed_everywhere(args.seed)
    _apply_vlm_prompt_profile(args)
    _apply_vlm_input_profile(args)
    logging.info(
        "VLM prompt profile: %s | use_keyframe_memory=%s | n_recent=%s",
        args.vlm_prompt_profile,
        args.vlm_use_keyframe_memory,
        args.n_recent,
    )
    logging.info(
        "VLM input profile: %s",
        args.vlm_input_profile,
    )
    if args.vlm_match_fullvlm_source_square and args.vlm_resize_for_training:
        if (
            args.vlm_source_square_size == args.vlm_train_width
            and args.vlm_source_square_size == args.vlm_train_height
        ):
            logging.info(
                "VLM second resize is effectively no-op: source_square=%sx%s == train_size=%sx%s",
                args.vlm_source_square_size,
                args.vlm_source_square_size,
                args.vlm_train_width,
                args.vlm_train_height,
            )

    # 连接 VLA server
    logging.info("连接 VLA server: ws://%s:%d ...", args.host, args.port)
    client = StableWebsocketClientPolicy(
        args.host,
        args.port,
        ping_interval=args.websocket_ping_interval,
        ping_timeout=args.websocket_ping_timeout,
        close_timeout=args.websocket_close_timeout,
    )

    system_prompt = (
        SYSTEM_PROMPT_TASK1_PLACEIT_NOKF
        if args.vlm_prompt_profile.strip().lower() == "task1_placeit_nokf"
        else SYSTEM_PROMPT_TASK1_KF5
    )

    # 初始化同步 VLM planner（带 LoRA）
    planner = SyncLoRAPlanner(
        base_model_dir=args.base_model_dir,
        lora_path=args.lora_path,
        instruction=args.task_prompt,
        system_prompt=system_prompt,
        prompt_profile=args.vlm_prompt_profile,
        n_recent=args.n_recent,
        d_merge=args.d_merge,
        k_max=args.k_max,
        use_keyframe_memory=args.vlm_use_keyframe_memory,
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

    vlm_camera_pose = _resolve_openpi_agentview_pose(args.bddl_file)
    try:
        vla_cam_pos, vla_cam_quat = _get_camera_pose(env, "agentview")
        logging.info(
            "VLA agentview (RoboMemArena default): pos=%s quat=%s",
            np.asarray(vla_cam_pos).tolist(),
            np.asarray(vla_cam_quat).tolist(),
        )
    except Exception as e:
        logging.warning(f"读取 RoboMemArena agentview 位姿失败: {e}")

    if args.vlm_use_openpi_camera_pose and vlm_camera_pose is not None:
        logging.info(
            "VLM agentview override (eval fixed pose): pos=%s quat=%s source=%s",
            vlm_camera_pose["pos"],
            vlm_camera_pose["quat"],
            vlm_camera_pose["source"],
        )
    elif args.vlm_use_openpi_camera_pose:
        logging.warning(
            "未找到与当前 BDDL 对应的 openpi 相机位姿，VLM 将回退到 RoboMemArena 默认 agentview。"
        )
    else:
        logging.info("VLM agentview: use the same RoboMemArena default pose as VLA.")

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
                vlm_camera_pose=vlm_camera_pose,
                logger=episode_logger,
            )
        except Exception as e:
            logging.exception(f"Episode {ep} 崩溃: {e}")
            success, replay = False, []

        # 保存视频
        suffix = "success" if success else "failure"
        out_name = f"task1_{suffix}_ep{ep}.mp4"
        if replay:
            try:
                _write_video(pathlib.Path(args.video_out_path) / out_name, replay, fps=10)
            except Exception:
                logging.exception("写视频失败: %s", pathlib.Path(args.video_out_path) / out_name)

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
