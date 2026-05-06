"""
Task27-like pour evaluation aligned with the real fullvlm task27 training prompt.

- VLM sees optional historical keyframes + current observation
- Each VLM image matches training: agentview stacked over wrist view
- VLM outputs JSON with current_primitive only
- No hard-coded state machine
- VLA executes the current VLM subtask for a fixed action chunk
"""
from __future__ import annotations

import dataclasses
from datetime import datetime
import json
import logging
import os
import pathlib
import sys
from typing import Optional

import imageio
import numpy as np
from PIL import Image
import torch
import tyro

THIS_DIR = os.path.dirname(__file__)
REPO_ROOT = os.path.abspath(os.path.join(THIS_DIR, "../.."))
DRAWER_DIR = os.path.join(REPO_ROOT, "examples", "robocerebra_drawer")
HIGH_QWEN_DIR = os.path.join(DRAWER_DIR, "high_qwen")
OPENPI_CLIENT_SRC = os.path.join(REPO_ROOT, "packages", "openpi-client", "src")
OPENPI_SRC = os.path.join(REPO_ROOT, "packages", "openpi", "src")
for path in [DRAWER_DIR, HIGH_QWEN_DIR, OPENPI_CLIENT_SRC, OPENPI_SRC, REPO_ROOT]:
    if path not in sys.path:
        sys.path.insert(0, path)

from peft import PeftModel
from transformers import AutoProcessor
try:
    from transformers import Qwen3VLForConditionalGeneration as QWEN3_VL_MODEL_CLS
except ImportError:
    from transformers import AutoModelForVision2Seq as QWEN3_VL_MODEL_CLS

from openpi_client import websocket_client_policy as _websocket_client_policy
from robocerebra_adapter import obs_to_pi_element

_libero_path = os.environ.get(
    "TARGET_LIBERO_PATH",
    "/data/LFT-W01_data/lhs_data/MEM/openpi/third_party/libero",
)
_libero_path = os.path.abspath(_libero_path)
if os.path.isfile(os.path.join(_libero_path, "__init__.py")):
    _libero_root = os.path.dirname(_libero_path)
else:
    _libero_root = _libero_path
if _libero_root not in sys.path:
    sys.path.insert(0, _libero_root)
try:
    from libero.envs import OffScreenRenderEnv
except Exception:
    from libero.libero.envs import OffScreenRenderEnv


LIBERO_DUMMY_ACTION = [0.0] * 6 + [-1.0]

TASK27_SUBTASKS = [
    "pick up the milk",
    "pour the milk into the red coffee mug first time",
    "pour the mlik into red coffee mug second time",
    "place milk into the bowl drainer",
]

SYSTEM_PROMPT = """You are a visual reasoning assistant for robotic manipulation tasks.
Given the current visual observation, determine the current subtask.

AVAILABLE SUBTASKS (you MUST choose EXACTLY one from this list):
- pick up the milk
- pour the milk into the red coffee mug first time
- pour the mlik into red coffee mug second time
- place milk into the bowl drainer

Respond in JSON: {"current_primitive": "<subtask>"}"""

GLOBAL_PROMPT = """Global Task: Execute a sequential beverage preparation and storage task that involves pouring liquid into a target container
    with precise counting control, followed by organized placement. Begin by locating and picking up the milk container from the
    table surface, then approaching the red coffee mug positioned on the table or countertop with the milk held in a pouring-ready
    orientation. Execute the first pouring action by tilting the milk container over the red coffee mug to dispense liquid into it,
    maintaining controlled flow to avoid spillage and ensuring the liquid enters the mug opening accurately. After completing
    the first pour, keep the milk container in hand and execute the second pouring action by repeating the tilting motion over the
    same red coffee mug to add more milk, ensuring the two-count pouring requirement is satisfied. Once both pours are completed,
    transition to the storage phase by approaching the bowl drainer area with the milk container still in hand, then carefully
    place the milk container into the bowl drainer compartment to complete the organized storage sequence. This systematic workflow
    ensures both precise dual-pouring into the red coffee mug and proper milk container storage are executed accurately with counting
    verification, maintaining table organization after the beverage preparation task."""


def _normalize_primitive(primitive: str) -> str:
    p = primitive.lower().strip().replace("_", " ")
    p = " ".join(p.split())

    for known in TASK27_SUBTASKS:
        if p == known:
            return known
    for known in TASK27_SUBTASKS:
        if p and (p in known or known in p):
            return known

    keyword_map = [
        (["pick", "milk"], TASK27_SUBTASKS[0]),
        (["pour", "milk", "first"], TASK27_SUBTASKS[1]),
        (["pour", "milk", "second"], TASK27_SUBTASKS[2]),
        (["pour", "mlik", "second"], TASK27_SUBTASKS[2]),
        (["place", "milk", "bowl", "drainer"], TASK27_SUBTASKS[3]),
    ]
    for keywords, canonical in keyword_map:
        if all(kw in p for kw in keywords):
            return canonical
    return ""


def _parse_output(output_text: str) -> str:
    s = output_text.strip()

    if "</think>" in s:
        idx = s.rfind("</think>")
        s = s[idx + len("</think>"):].strip()

    if s.startswith("```"):
        lines = s.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()

    primitive = ""
    try:
        payload = json.loads(s)
        primitive = str(
            payload.get("current_primitive", payload.get("current_subtask", ""))
        ).strip()
    except Exception:
        primitive = s

    return _normalize_primitive(primitive)


def _to_uint8_hwc(image) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 3 and arr.shape[0] in (1, 3) and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    if arr.dtype != np.uint8:
        arr = (
            np.clip(arr, 0, 255)
            if arr.max() > 1.0
            else np.clip(arr, 0.0, 1.0) * 255
        ).astype(np.uint8)
    return arr


def _extract_vlm_frame(obs) -> np.ndarray:
    agent = _to_uint8_hwc(obs.get("agentview_image", obs.get("agentview_rgb")))
    wrist = _to_uint8_hwc(
        obs.get("robot0_eye_in_hand_image", obs.get("eye_in_hand_image", obs.get("wrist_image")))
    )
    # Match the runtime camera orientation used by the VLA adapter.
    agent = np.flipud(agent)
    wrist = np.flipud(wrist)
    return np.concatenate([agent, wrist], axis=0)


@dataclasses.dataclass
class Args:
    bddl_file: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/RoboCerebra_Bench/Memory_Execution/case1/COFFEE_TABLESCENE_prepare_the_coffee_serving_area_by_organizing_tableware_and_cleaning_out_any_residual_liquid.bddl"
    env_img_height: int = 480
    env_img_width: int = 640

    host: str = "0.0.0.0"
    port: int = 8015
    resize_size: int = 224
    replan_steps: int = 5

    base_model_dir: str = "/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen3-VL-8B-Instruct"
    lora_path: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/output/hkust_ckpt_mirror/fullvlm_eval_ckpts/fullvlm_v7_4gpu_ckpt6000"
    vlm_device: str = "cuda:1"
    max_new_tokens: int = 128

    vlm_interval: int = 5
    k_max: int = 4
    memory_commit_gap: int = 5

    num_steps_wait: int = 5
    num_trials_per_task: int = 1
    max_steps: int = 600
    seed: int = 42

    log_base: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/output/logs_task27_pour_sync"
    run_id: str = ""
    video_out_path: str = ""
    task_prompt: str = GLOBAL_PROMPT


class Task27SyncPlanner:
    def __init__(
        self,
        base_model_dir: str,
        lora_path: str,
        instruction: str,
        memory_commit_gap: int,
        k_max: int,
        max_new_tokens: int,
        device: str,
        logger: Optional[logging.Logger] = None,
    ):
        self.device = device
        self.instruction = instruction
        self.k_max = k_max
        self.memory_commit_gap = memory_commit_gap
        self.max_new_tokens = max_new_tokens
        self.logger = logger

        self.processor = AutoProcessor.from_pretrained(
            base_model_dir, trust_remote_code=True
        )
        logging.info(f"加载 Qwen3-VL: {base_model_dir}")
        self.model = QWEN3_VL_MODEL_CLS.from_pretrained(
            base_model_dir,
            torch_dtype=torch.bfloat16,
            device_map=device,
            trust_remote_code=True,
            local_files_only=True,
        )
        if lora_path and lora_path.lower() != "none":
            logging.info(f"加载 LoRA 权重: {lora_path}")
            self.model = PeftModel.from_pretrained(self.model, lora_path)
        self.model.eval()

        self._current_subtask = TASK27_SUBTASKS[0]
        self.K_main_frames: list[Image.Image] = []
        self.K_indices_abs: list[int] = []
        self.step: int = 0
        self.frame_store_main: dict[int, Image.Image] = {}
        self._saved_k_indices: set[int] = set()
        self._segment_subtask: Optional[str] = None
        self._segment_start_idx: Optional[int] = None
        self._segment_anchor_committed: bool = False
        self._last_frame_img: Optional[Image.Image] = None
        self._last_step_idx: Optional[int] = None

        self._trace_fh = None
        self.run_dir: Optional[pathlib.Path] = None
        self.kf_dir: Optional[pathlib.Path] = None

    def reset_episode(self, run_dir: pathlib.Path, logger: logging.Logger):
        if self._trace_fh is not None:
            self._trace_fh.close()
            self._trace_fh = None

        self.logger = logger
        self._current_subtask = TASK27_SUBTASKS[0]
        self.K_main_frames = []
        self.K_indices_abs = []
        self.step = 0
        self.frame_store_main = {}
        self._saved_k_indices = set()
        self._segment_subtask = None
        self._segment_start_idx = None
        self._segment_anchor_committed = False
        self._last_frame_img = None
        self._last_step_idx = None

        self.run_dir = pathlib.Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.kf_dir = self.run_dir / "keyframes"
        self.kf_dir.mkdir(parents=True, exist_ok=True)
        self._trace_fh = open(self.run_dir / "sync_vlm_trace.jsonl", "w", encoding="utf-8")

    def _build_messages(
        self,
        memory_frames: list[Image.Image],
        current_frame: Image.Image,
    ):
        user_content = [
            {
                "type": "text",
                "text": self.instruction,
            }
        ]
        if memory_frames:
            user_content.append(
                {
                    "type": "text",
                    "text": f"Historical keyframes ({len(memory_frames)} images):",
                }
            )
            for img in memory_frames:
                user_content.append({"type": "image", "image": img})
        user_content.append(
            {
                "type": "text",
                "text": "Current observation:",
            }
        )
        user_content.append({"type": "image", "image": current_frame})
        user_content.append(
            {
                "type": "text",
                "text": "Based on the visual information, determine the current subtask.",
            }
        )
        return [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": user_content},
        ]

    def _append_memory_keyframe(self, idx: int, frame: Image.Image) -> None:
        if idx in self.K_indices_abs:
            return
        self.K_indices_abs.append(idx)
        self.K_main_frames.append(frame)
        if len(self.K_indices_abs) > self.k_max:
            self.K_indices_abs = self.K_indices_abs[-self.k_max:]
            self.K_main_frames = self.K_main_frames[-self.k_max:]
        self._dump_new_keyframes()

    def _update_memory_after_prediction(
        self,
        step_idx: int,
        current_img: Image.Image,
        vlm_subtask: str,
    ) -> None:
        if not vlm_subtask:
            self._last_frame_img = current_img.copy()
            self._last_step_idx = step_idx
            return

        if self._segment_subtask is None:
            self._segment_subtask = vlm_subtask
            self._segment_start_idx = step_idx
            self._segment_anchor_committed = False
        elif vlm_subtask != self._segment_subtask:
            if (
                not self._segment_anchor_committed
                and self._last_frame_img is not None
                and self._last_step_idx is not None
            ):
                self._append_memory_keyframe(self._last_step_idx, self._last_frame_img.copy())
            self._segment_subtask = vlm_subtask
            self._segment_start_idx = step_idx
            self._segment_anchor_committed = False
        elif (
            not self._segment_anchor_committed
            and self._segment_start_idx is not None
            and step_idx - self._segment_start_idx >= self.memory_commit_gap
        ):
            self._append_memory_keyframe(step_idx, current_img.copy())
            self._segment_anchor_committed = True

        self._last_frame_img = current_img.copy()
        self._last_step_idx = step_idx

    def infer_sync(self, step_idx: int, current_frame_np: np.ndarray) -> str:
        current_img = Image.fromarray(current_frame_np.astype(np.uint8))
        self.frame_store_main[step_idx] = current_img
        self.step = max(self.step, step_idx + 1)

        memory_frames = list(self.K_main_frames)
        memory_indices = list(self.K_indices_abs)
        messages = self._build_messages(memory_frames, current_img)

        images = []
        for message in messages:
            content = message.get("content")
            if not isinstance(content, list):
                continue
            for item in content:
                if isinstance(item, dict) and item.get("type") == "image" and "image" in item:
                    images.append(item["image"])

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        if isinstance(text, list):
            text = text[0]
        inputs = self.processor(
            text=[text],
            images=images if images else None,
            return_tensors="pt",
            padding=False,
        )

        model_device = next(self.model.parameters()).device
        inputs = {
            key: value.to(model_device) if hasattr(value, "to") else value
            for key, value in inputs.items()
        }

        with torch.inference_mode():
            gen = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,
            )

        trimmed = [out[len(inp):] for inp, out in zip(inputs["input_ids"], gen)]
        out_text = self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        vlm_subtask = _parse_output(out_text)
        self._update_memory_after_prediction(step_idx, current_img, vlm_subtask)

        if vlm_subtask and vlm_subtask in TASK27_SUBTASKS:
            self._current_subtask = vlm_subtask

        image_rel = self._save_vlm_input_bundle(
            step_idx=step_idx,
            memory_frames=memory_frames,
            memory_indices=memory_indices,
            current_frame=current_img,
            subtask=self._current_subtask,
        )
        self._append_trace(
            {
                "t": int(step_idx),
                "subtask": self._current_subtask,
                "num_keyframes_prompt": len(memory_frames),
                "K_indices_abs": list(self.K_indices_abs),
                "out_text": out_text.strip()[:800],
                "image": image_rel,
            }
        )

        if self.logger:
            self.logger.info(f"VLM @t={step_idx}: subtask='{self._current_subtask}'")
            self.logger.info(f"  num_keyframes_prompt={len(memory_frames)}, K={self.K_indices_abs}")
            self.logger.info(f"  VLM raw: {out_text[:300]}")

        return self._current_subtask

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
        current_frame: Image.Image,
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

        current_out = bundle_dir / f"current_{safe_subtask}.png"
        current_frame.save(current_out)

        return {"memory": memory_paths, "current": [str(current_out.relative_to(self.run_dir))]}

    def _append_trace(self, record):
        if self._trace_fh is not None:
            self._trace_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._trace_fh.flush()

    def close(self):
        if self._trace_fh is not None:
            self._trace_fh.close()
            self._trace_fh = None


def make_episode_logger(run_dir: pathlib.Path) -> logging.Logger:
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"task27_sync_{run_dir.name}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(run_dir / "sync_vlm.log", mode="w")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)
    logger.propagate = False
    return logger


def _seed_everywhere(seed: int):
    np.random.seed(seed)


def run_episode(env, client, planner: Task27SyncPlanner, args: Args, logger: logging.Logger):
    obs = env.reset()
    current_prompt = TASK27_SUBTASKS[0]
    replay: list[np.ndarray] = []

    t = 0
    while t < args.max_steps + args.num_steps_wait:
        if t < args.num_steps_wait:
            obs, _, _, _ = env.step(LIBERO_DUMMY_ACTION)
            t += 1
            continue

        effective_t = t - args.num_steps_wait
        latest_subtask = planner.infer_sync(
            step_idx=effective_t,
            current_frame_np=_extract_vlm_frame(obs).copy(),
        )
        if latest_subtask and latest_subtask != current_prompt:
            current_prompt = latest_subtask
            logger.info(f"[t={t}] VLM 更新子任务: {current_prompt}")

        element = obs_to_pi_element(obs, resize_size=args.resize_size, prompt=current_prompt)
        out = client.infer(element)
        actions = out["actions"]
        assert len(actions) >= args.replan_steps
        logger.info(f"[t={t}] VLA 执行 chunk: {args.replan_steps} steps | prompt={current_prompt}")

        for action in actions[:args.replan_steps]:
            element_step = obs_to_pi_element(
                obs, resize_size=args.resize_size, prompt=current_prompt
            )
            replay.append(element_step["observation/image"])

            obs, _, done, _ = env.step(action.tolist())
            t += 1

            try:
                if env.check_success():
                    logger.info(f"[SUCCESS] t={t}, env.check_success()=True")
                    return True, replay
            except Exception:
                pass

            if done:
                logger.info(f"[DONE] t={t}")
                return True, replay

            if t >= args.max_steps + args.num_steps_wait:
                break

    logger.info(f"[TIMEOUT] max_steps={args.max_steps}")
    return False, replay


def eval_task27(args: Args):
    rid = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S")
    run_root = pathlib.Path(args.log_base) / rid
    run_root.mkdir(parents=True, exist_ok=True)
    if not args.video_out_path:
        args.video_out_path = str(run_root / "videos")
    pathlib.Path(args.video_out_path).mkdir(parents=True, exist_ok=True)

    logging.basicConfig(level=logging.INFO)
    _seed_everywhere(args.seed)
    logging.info(f"run_id={rid}")
    logging.info(f"bddl={args.bddl_file}")
    logging.info(f"lora={args.lora_path}")

    client = _websocket_client_policy.WebsocketClientPolicy(args.host, args.port)
    planner = Task27SyncPlanner(
        base_model_dir=args.base_model_dir,
        lora_path=args.lora_path,
        instruction=args.task_prompt,
        memory_commit_gap=args.memory_commit_gap,
        k_max=args.k_max,
        max_new_tokens=args.max_new_tokens,
        device=args.vlm_device,
    )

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

    total_success = 0
    for ep in range(args.num_trials_per_task):
        run_dir = run_root / f"ep{ep}"
        logger = make_episode_logger(run_dir)
        planner.reset_episode(run_dir=run_dir, logger=logger)
        success, replay = run_episode(env, client, planner, args, logger)
        total_success += int(success)
        suffix = "success" if success else "failure"
        if replay:
            imageio.mimwrite(
                pathlib.Path(args.video_out_path) / f"task27_{suffix}_ep{ep}.mp4",
                [np.asarray(x) for x in replay],
                fps=10,
            )
        logger.info(f"Episode {ep}: {'SUCCESS' if success else 'FAILURE'}")

    try:
        env.close()
    except Exception:
        pass
    planner.close()
    logging.warning(f"[Task27-like pour 结果] 成功率={total_success}/{args.num_trials_per_task}")


if __name__ == "__main__":
    args = tyro.cli(Args)
    eval_task27(args)
