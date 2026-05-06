#!/usr/bin/env python3
"""逐帧测试视频：每隔 N 帧采样，传给 VLM 看输出的子任务（thinking 关）"""
import argparse, time
import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

SUBTASK_SEQUENCE = [
    "open top drawer", "close top drawer",
    "open middle drawer", "close middle drawer",
    "open bottom drawer", "close bottom drawer",
    "open middle drawer again",
    "place butter into middle drawer",
    "close middle drawer final",
]
KNOWN_SUBTASKS = [
    "open middle drawer again", "place butter into middle drawer",
    "close middle drawer final", "open top drawer", "close top drawer",
    "open middle drawer", "close middle drawer",
    "open bottom drawer", "close bottom drawer",
]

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

GLOBAL_PROMPT = """The robot must complete these 9 steps in order:
1. open top drawer  2. close top drawer  3. open middle drawer
4. close middle drawer  5. open bottom drawer  6. close bottom drawer
7. open middle drawer again  8. place butter into middle drawer  9. close middle drawer final

HOW TO JUDGE DRAWER STATE:
- Each drawer has a handle on its front panel. Use the handle position to determine the state:
  - If a drawer is OPEN: its handle is pulled forward (toward the camera), and a gap or interior space is visible below/above the handle.
  - If a drawer is CLOSED: its handle is flush with the cabinet body, no gap visible.
- The top/middle/bottom drawers are stacked vertically. Identify which drawer the robot is interacting with by the handle that is displaced or pulled outward.

TRANSITION RULES (very important):
- If the current step is "open X drawer" and the drawer is visibly open at all (even slightly ajar, handle pulled forward, or any gap visible), output the NEXT step instead.
- If the current step is "close X drawer" and the drawer is visibly more closed than open (handle flush or nearly flush, gap is small), output the NEXT step instead.
- If the butter is already inside the drawer, skip "place butter into middle drawer" and output the next step.
- Otherwise, output the current step.

Look at the current image and output EXACTLY one of the 9 phrases. Nothing else."""


def parse_output(text: str) -> str:
    s = text.strip().lower()
    for k in KNOWN_SUBTASKS:
        if s == k:
            return k
    for k in KNOWN_SUBTASKS:
        if k in s:
            return k
    return f"(unparsed: {text.strip()[:60]})"


def build_messages(image: Image.Image, subtask_idx: int) -> list:
    cur_name = SUBTASK_SEQUENCE[subtask_idx]
    next_name = SUBTASK_SEQUENCE[min(subtask_idx + 1, len(SUBTASK_SEQUENCE) - 1)]
    hint = (
        f'Currently executing step {subtask_idx+1}/9: "{cur_name}".\n'
        f'The NEXT step would be: "{next_name}".\n'
        f'IMPORTANT: If there is ANY visible sign that the current action has started '
        f'(e.g. drawer is open even slightly), output the NEXT step "{next_name}" immediately. '
        f'Only output "{cur_name}" if the drawer looks completely unchanged.'
    )
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "text", "text": GLOBAL_PROMPT},
            {"type": "image", "image": image},
            {"type": "text", "text": hint},
        ]},
    ]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--video", default="/data/LFT-W01_data/lhs_data/MEM/openpi/data/robocerebra/logs_task9_sync/task9_sync/task9_put_butter_into_middle_drawer.avi")
    p.add_argument("--model", default="/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen3.5-9B")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--sample_every", type=int, default=20, help="每隔多少帧采样一次")
    p.add_argument("--max_new_tokens", type=int, default=64)
    args = p.parse_args()

    print("加载模型...")
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map=args.device,
        trust_remote_code=True, local_files_only=True,
    )
    model.eval()
    tokenizer = processor.tokenizer
    print("模型加载完毕\n")

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"视频: {total} 帧, {fps:.0f}fps, 采样间隔={args.sample_every}帧 (~{args.sample_every/fps:.1f}s)\n")
    print(f"{'帧号':>6} {'时间':>6} {'VLM 输出'}")
    print("-" * 60)

    subtask_idx = 0   # 状态机跟踪
    advance_votes = 0 # 连续要求前进的次数
    ADVANCE_REQUIRED = 2  # 需要连续 N 次确认才推进
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % args.sample_every != 0:
            frame_idx += 1
            continue

        # BGR→RGB, numpy→PIL
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        t_sec = frame_idx / fps

        messages = build_messages(pil_img, subtask_idx)

        # thinking 关
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        )
        if isinstance(prompt, list):
            prompt = prompt[0]
        inputs = processor(text=[prompt], images=[pil_img], return_tensors="pt", padding=False)
        inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

        # 保存前10张传给 VLM 的图片
        if frame_idx // args.sample_every < 10:
            import pathlib
            _d = pathlib.Path("/tmp/vlm_video_frames")
            _d.mkdir(exist_ok=True)
            pil_img.save(_d / f"frame_{frame_idx:04d}_{t_sec:.1f}s.png")

        t0 = time.perf_counter()
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        elapsed = (time.perf_counter() - t0) * 1000

        out = processor.batch_decode(
            [g[len(i):] for i, g in zip(inputs["input_ids"], gen)],
            skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )[0]

        parsed = parse_output(out)

        # 状态机更新（需连续 ADVANCE_REQUIRED 次才推进）
        changed = ""
        if parsed in SUBTASK_SEQUENCE:
            idx = SUBTASK_SEQUENCE.index(parsed)
            if idx == subtask_idx + 1:
                advance_votes += 1
                if advance_votes >= ADVANCE_REQUIRED:
                    subtask_idx = idx
                    advance_votes = 0
                    changed = f" ← 推进(确认{ADVANCE_REQUIRED}次)"
                else:
                    changed = f" ← 待确认({advance_votes}/{ADVANCE_REQUIRED})"
            else:
                if advance_votes > 0:
                    advance_votes = 0
                if idx != subtask_idx:
                    changed = f" ← 跳跃到{idx+1}"

        print(f"{frame_idx:>6} {t_sec:>5.1f}s  {parsed}{changed}  [{elapsed:.0f}ms]")
        frame_idx += 1

    cap.release()
    print("\n完成")


if __name__ == "__main__":
    main()
