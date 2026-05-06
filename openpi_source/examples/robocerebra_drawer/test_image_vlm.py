#!/usr/bin/env python3
"""单图 VLM 测试：支持 Qwen2.5-VL / Qwen3-VL / Qwen3.5"""
import argparse
import time
import torch
from PIL import Image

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
- IGNORE the left half. Look ONLY at the RIGHT HALF of the image — that is where the cabinet is.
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
- "open X drawer" -> advance to NEXT step only when that drawer is pulled out more than halfway.
- "close X drawer" -> advance to NEXT step only when the drawer is fully closed (flush, no gap).
- "place butter into middle drawer" -> advance when the butter object is visibly inside the open middle drawer.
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

def _detect_model_type(model_path: str) -> str:
    if "Qwen2.5-VL" in model_path or "Qwen2_5_VL" in model_path:
        return "qwen2.5_vl"
    if "Qwen3-VL" in model_path or "Qwen3_VL" in model_path:
        return "qwen3_vl"
    return "qwen3.5"


def _load_and_run_qwen25_vl(model_path: str, messages: list, image: Image.Image, device: str, max_new_tokens: int, lora_path: str | None = None):
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
    from qwen_vl_utils import process_vision_info

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map=device,
        trust_remote_code=True, local_files_only=True,
    )
    if lora_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_path)
        print(f"  已加载 LoRA: {lora_path}")
    model.eval()

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt",
    )
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

    def run():
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        trimmed = gen[0][len(inputs["input_ids"][0]):]
        return processor.decode(trimmed, skip_special_tokens=True).strip()

    out = run()
    return out, run, model, inputs


def _load_and_run_qwen3_vl(model_path: str, messages: list, image: Image.Image, device: str, max_new_tokens: int, lora_path: str | None = None):
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map=device,
        trust_remote_code=True, local_files_only=True,
    )
    if lora_path:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, lora_path)
        print(f"  已加载 LoRA: {lora_path}")
    model.eval()

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    if isinstance(text, list):
        text = text[0]
    inputs = processor(text=[text], images=[image], return_tensors="pt", padding=False)
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

    def run():
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return processor.batch_decode(
            [g[len(i):] for i, g in zip(inputs["input_ids"], gen)],
            skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )[0].strip()

    out = run()
    return out, run, model, inputs


def _load_and_run_qwen35(model_path: str, messages: list, image: Image.Image, device: str, max_new_tokens: int):
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path, torch_dtype=torch.bfloat16, device_map=device,
        trust_remote_code=True, local_files_only=True,
    )
    model.eval()

    tokenizer = processor.tokenizer
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    if isinstance(prompt, list):
        prompt = prompt[0]
    inputs = processor(text=[prompt], images=[image], return_tensors="pt", padding=False)
    inputs = {k: v.to(model.device) if hasattr(v, "to") else v for k, v in inputs.items()}

    def run():
        with torch.inference_mode():
            gen = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return processor.batch_decode(
            [g[len(i):] for i, g in zip(inputs["input_ids"], gen)],
            skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )[0].strip()

    out = run()
    return out, run, model, inputs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", default="/data/LFT-W01_data/lhs_data/2ecbfcf6c632854b293f594fea98cc5c.png")
    p.add_argument("--model", default="/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen3.5-9B")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max_new_tokens", type=int, default=64)
    p.add_argument("--n_warmup", type=int, default=1)
    p.add_argument("--n_times", type=int, default=5)
    p.add_argument("--crop-right-half", action="store_true", help="只保留图像右半边，让 VLM 专注柜子")
    p.add_argument("--lora-path", default="", help="LoRA checkpoint 路径，如 output/drawer_butter_vlm_lora/.../checkpoint-3000")
    args = p.parse_args()
    args.lora_path = args.lora_path.strip() or None

    image = Image.open(args.image).convert("RGB")
    if args.crop_right_half:
        w, h = image.size
        image = image.crop((w // 2, 0, w, h))
        print(f"[裁剪] 只保留右半边，尺寸: {image.size}\n")

    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "text", "text": GLOBAL_PROMPT},
            {"type": "image", "image": image},
        ]},
    ]

    model_type = _detect_model_type(args.model)
    print(f"加载模型 ({model_type}): {args.model}")
    if model_type == "qwen2.5_vl":
        out_text, run_fn, _, _ = _load_and_run_qwen25_vl(
            args.model, messages, image, args.device, args.max_new_tokens, args.lora_path
        )
    elif model_type == "qwen3_vl":
        out_text, run_fn, _, _ = _load_and_run_qwen3_vl(
            args.model, messages, image, args.device, args.max_new_tokens, args.lora_path
        )
    else:
        out_text, run_fn, _, _ = _load_and_run_qwen35(
            args.model, messages, image, args.device, args.max_new_tokens
        )

    print("模型加载完毕\n")
    print("=" * 50)
    print("单次推理输出:")
    t0 = time.perf_counter()
    out_text = run_fn()
    t1 = time.perf_counter()
    print(repr(out_text))
    print(f"耗时: {(t1-t0)*1000:.0f} ms\n")

    # 测速
    for _ in range(args.n_warmup):
        run_fn()
    print("=" * 50)
    print(f"推理速度 ({args.n_times} 次):")
    times = []
    for _ in range(args.n_times):
        t0 = time.perf_counter()
        run_fn()
        times.append((time.perf_counter() - t0) * 1000)
    avg = sum(times) / len(times)
    std = (sum((t - avg) ** 2 for t in times) / len(times)) ** 0.5
    print(f"  平均: {avg:.0f} ± {std:.1f} ms/次")


if __name__ == "__main__":
    main()
