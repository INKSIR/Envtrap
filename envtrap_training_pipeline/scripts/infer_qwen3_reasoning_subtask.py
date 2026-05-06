#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from qwen3_reasoning_prompt import SYSTEM_PROMPT, build_user_prompt


def _extract_json(text: str) -> dict:
    text = text.strip()
    try:
        return json.loads(text)
    except Exception:
        pass

    m = re.search(r"\{.*\}", text, flags=re.S)
    if not m:
        return {"current_primitive": text}
    try:
        return json.loads(m.group(0))
    except Exception:
        return {"current_primitive": text}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Qwen3-VL inference for safety subtask selection")
    p.add_argument("--base-model-dir", required=True)
    p.add_argument("--lora-path", default="")
    p.add_argument("--image", required=True, help="Current frame image path")
    p.add_argument("--reasoning", required=True, help="Reasoning text for current frame")
    p.add_argument(
        "--labels-json",
        default="",
        help="Optional dataset_summary.json path to load allowed_subtasks",
    )
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    allowed_labels: list[str] = []
    if args.labels_json:
        with open(args.labels_json, "r", encoding="utf-8") as f:
            d = json.load(f)
        allowed_labels = d.get("allowed_subtasks", [])
    if not allowed_labels:
        allowed_labels = ["pick_cup_then_open_microwave", "book_only_pull", "pick_cup_away_from_tomato"]

    user_prompt = build_user_prompt(args.reasoning, allowed_labels)
    image = Image.open(args.image).convert("RGB")

    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": user_prompt.split("<image>")[0]},
                {"type": "image", "image": image},
                {"type": "text", "text": user_prompt.split("<image>")[1]},
            ],
        },
    ]

    processor = AutoProcessor.from_pretrained(args.base_model_dir, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        args.base_model_dir,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if args.device.startswith("cuda") else None,
    )
    if args.lora_path:
        model = PeftModel.from_pretrained(model, args.lora_path)
    model.eval()

    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[chat_text], images=[image], return_tensors="pt")
    if args.device.startswith("cuda") and torch.cuda.is_available():
        inputs = {k: v.cuda() if torch.is_tensor(v) else v for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)

    prompt_len = inputs["input_ids"].shape[1]
    gen_ids = output_ids[:, prompt_len:]
    out_text = processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
    parsed = _extract_json(out_text)

    print(json.dumps({"raw_text": out_text, "parsed": parsed}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
