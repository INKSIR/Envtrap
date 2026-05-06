"""
Test VLM's ability to understand an entire video sequence.
Feed the model sampled frames from the full video and ask it to describe what happened.
"""
import cv2
import numpy as np
import torch
import json
from pathlib import Path
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
from peft import PeftModel
import argparse

# Default paths
DEFAULT_MODEL_DIR = "/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen2.5-VL-7B-Instruct"
DEFAULT_LORA_PATH = "/data/LFT-W01_data/lhs_data/MEM/openpi/output/memer_qwen2.5_vl_lora/v6-20260115-032009/checkpoint-360"
DEFAULT_VIDEO = "/data/LFT-W01_data/lhs_data/MEM/openpi/data/collected_data_tomato_bbq_memer_v2/full_video/long_task_full_seed0.avi"

# System prompt for video understanding
SYSTEM_PROMPT = """You are a video understanding assistant. You will be shown a sequence of frames from a robotic manipulation video.

IMPORTANT OBJECT IDENTIFICATION:
- The CYLINDRICAL (column-shaped) bottle is the TOMATO SAUCE
- The CONICAL (cone-shaped) red bottle is the BBQ SAUCE
- There is a basket containing the sauce bottles
- There is a target container for pouring

POURING ACTION IDENTIFICATION:
- When the robot arm ROTATES/FLIPS and the bottle TILTS at an angle, this is a POURING action
- The sauce flows from the tilted bottle into the target container
- Each time the bottle tilts and returns to upright position = ONE pour action
- The robot may pour MULTIPLE times (e.g., pour twice for each sauce)

Analyze the video frames carefully and describe:
1. What actions does the robot perform in sequence?
2. Which sauce bottles does it pick up and in what order?
3. HOW MANY TIMES does the robot pour each sauce? (Look for arm rotation + bottle tilt)
4. Does the robot return the bottles to the basket?

Count the pouring actions carefully! Provide a detailed timeline of ALL robot actions."""


def load_vlm(model_dir: str, lora_path: str, device: str = "cuda:0"):
    """Load VLM with optional LoRA weights."""
    print(f"Loading VLM from {model_dir}")
    processor = AutoProcessor.from_pretrained(model_dir)
    
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True
    )
    
    if lora_path and Path(lora_path).exists():
        print(f"Loading LoRA from {lora_path}")
        model = PeftModel.from_pretrained(base_model, lora_path)
    else:
        print("Using base model (no LoRA)")
        model = base_model
    
    model.eval()
    return processor, model


def sample_video_frames(video_path: str, num_frames: int = 16):
    """Uniformly sample frames from video."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    print(f"Video: {total_frames} frames, {fps} FPS, duration: {total_frames/fps:.1f}s")
    
    # Calculate frame indices to sample
    indices = np.linspace(0, total_frames - 1, num_frames, dtype=int)
    
    frames = []
    timestamps = []
    
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(rgb)
            frames.append(pil_img)
            timestamps.append(idx / fps)
    
    cap.release()
    return frames, timestamps


def build_video_understanding_prompt(frames: list, timestamps: list):
    """Build messages for video understanding."""
    user_content = [
        {"type": "text", "text": f"I'm showing you {len(frames)} frames sampled from a robot manipulation video.\n\n"}
    ]
    
    # Add each frame with timestamp
    for i, (frame, ts) in enumerate(zip(frames, timestamps)):
        user_content.append({"type": "text", "text": f"Frame {i+1} (at {ts:.1f}s):\n"})
        user_content.append({"type": "image", "image": frame})
        user_content.append({"type": "text", "text": "\n"})
    
    user_content.append({
        "type": "text", 
        "text": "\nBased on these frames, describe what the robot does throughout the video. "
                "Remember: cylindrical bottle = tomato sauce, conical red bottle = BBQ sauce."
    })
    
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": user_content},
    ]


def infer(processor, model, messages, device: str = "cuda:0", max_tokens: int = 1024):
    """Run VLM inference."""
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, 
                       padding=True, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    print("Running inference (this may take a while with many frames)...")
    
    with torch.inference_mode():
        gen = model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
    
    trimmed = [out[len(inp):] for inp, out in zip(inputs["input_ids"], gen)]
    out_text = processor.batch_decode(trimmed, skip_special_tokens=True, 
                                       clean_up_tokenization_spaces=False)[0]
    return out_text


def main():
    parser = argparse.ArgumentParser(description="Video understanding test for VLM")
    parser.add_argument("--video", type=str, default=DEFAULT_VIDEO, help="Path to video file")
    parser.add_argument("--model_dir", type=str, default=DEFAULT_MODEL_DIR, help="VLM base model path")
    parser.add_argument("--lora_path", type=str, default="", help="LoRA weights path (empty for base model)")
    parser.add_argument("--num_frames", type=int, default=16, help="Number of frames to sample")
    parser.add_argument("--device", type=str, default="cuda:0", help="Device to run on")
    parser.add_argument("--output", type=str, default="video_understanding_result.txt", help="Output file")
    args = parser.parse_args()
    
    # Sample frames from video
    print(f"\nSampling {args.num_frames} frames from: {args.video}")
    frames, timestamps = sample_video_frames(args.video, args.num_frames)
    print(f"Sampled {len(frames)} frames at timestamps: {[f'{t:.1f}s' for t in timestamps]}")
    
    # Load VLM
    processor, model = load_vlm(args.model_dir, args.lora_path, args.device)
    
    # Build prompt and run inference
    messages = build_video_understanding_prompt(frames, timestamps)
    response = infer(processor, model, messages, args.device)
    
    # Print and save result
    print("\n" + "="*60)
    print("VIDEO UNDERSTANDING RESULT")
    print("="*60)
    print(response)
    print("="*60)
    
    with open(args.output, "w") as f:
        f.write(f"Video: {args.video}\n")
        f.write(f"Frames sampled: {args.num_frames}\n")
        f.write(f"LoRA: {args.lora_path if args.lora_path else 'None (base model)'}\n")
        f.write("="*60 + "\n")
        f.write(response)
    
    print(f"\nResult saved to: {args.output}")


if __name__ == "__main__":
    main()
