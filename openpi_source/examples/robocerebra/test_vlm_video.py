"""
Test VLM on a recorded video to verify subtask prediction.
Uses the trained Qwen2.5-VL LoRA model.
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

# === 必须与训练时完全一致！===
GLOBAL_PROMPT = "Pick up the tomato sauce, pour it twice and put it into the basket, then pick up the BBQ sauce, pour it twice and put it into the same container."

SYSTEM_PROMPT = """You are a robotic planning assistant.
Given historical keyframes (long-term memory) and recent video frames (short-term context), you must:
1. Identify the current subtask (current_primitive).
2. Mark 1-indexed positions of any keyframes within the recent video context (keyframe_positions).
Output your answer as a JSON object."""


def load_vlm(model_dir: str, lora_path: str, device: str = "cuda:0"):
    """Load VLM with LoRA weights."""
    print(f"Loading VLM from {model_dir}")
    processor = AutoProcessor.from_pretrained(model_dir)
    
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir, torch_dtype=torch.bfloat16, device_map=device, trust_remote_code=True
    )
    
    if lora_path and Path(lora_path).exists():
        print(f"Loading LoRA from {lora_path}")
        model = PeftModel.from_pretrained(base_model, lora_path)
    else:
        print("No LoRA found, using base model")
        model = base_model
    
    model.eval()
    return processor, model


def build_messages(current_instruction: str, memory_frames: list, context_frames: list):
    """Build messages for VLM inference - MUST match training format exactly!
    
    Training format:
    - user_text: "Global Task: ...\nHere are N historical keyframes: <image>...\nCurrent Instruction: ...\nHere is the recent video context (M frames): <image>..."
    - images are passed separately via process_vision_info
    """
    all_images = []
    
    user_text = f"Global Task: {GLOBAL_PROMPT}\n"
    
    # Long-term memory (keyframes)
    if memory_frames:
        user_text += f"Here are {len(memory_frames)} historical keyframes (long-term memory): "
        for img in memory_frames:
            all_images.append(img)
        user_text += " ".join(["<image>"] * len(memory_frames))
        user_text += "\n"
    
    # Current instruction - during inference we use the previous prediction or empty
    # (training uses the actual subtask label here, but we're predicting it)
    if current_instruction:
        user_text += f"Current Instruction: {current_instruction}\n"
    
    # Short-term context
    user_text += f"Here is the recent video context ({len(context_frames)} frames): "
    for img in context_frames:
        all_images.append(img)
    user_text += " ".join(["<image>"] * len(context_frames))
    
    # Build Qwen format messages
    user_content = [{"type": "text", "text": user_text}]
    for img in all_images:
        user_content.append({"type": "image", "image": img})
    
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": user_content},
    ]


def infer(processor, model, messages, device: str = "cuda:0"):
    """Run VLM inference."""
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, 
                       padding=True, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.inference_mode():
        gen = model.generate(**inputs, max_new_tokens=256, do_sample=False)
    
    trimmed = [out[len(inp):] for inp, out in zip(inputs["input_ids"], gen)]
    out_text = processor.batch_decode(trimmed, skip_special_tokens=True, 
                                       clean_up_tokenization_spaces=False)[0]
    return out_text


def parse_response(text: str) -> tuple:
    """Parse subtask and keyframe positions from JSON response.
    Training format output: {"current_primitive": "...", "keyframe_positions": [1,2,...]}
    """
    s = text.strip()
    if s.startswith("```"):
        lines = s.splitlines()[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        s = "\n".join(lines).strip()
    
    try:
        j = json.loads(s)
        # Training format uses "current_primitive", not "current_subtask"
        subtask = j.get("current_primitive", j.get("current_subtask", ""))
        kf_positions = j.get("keyframe_positions", [])
        kf_positions = [int(p) for p in kf_positions if isinstance(p, (int, float))]
        return subtask, kf_positions
    except:
        return "", []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=str, default=DEFAULT_VIDEO)
    parser.add_argument("--model_dir", type=str, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--lora_path", type=str, default=DEFAULT_LORA_PATH)
    parser.add_argument("--sample_interval", type=int, default=30, help="Sample every N frames")
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--output", type=str, default="vlm_video_test_results.json")
    parser.add_argument("--n_recent", type=int, default=8, help="Number of recent frames in sliding window")
    parser.add_argument("--k_max", type=int, default=8, help="Max number of keyframes to keep")
    args = parser.parse_args()
    
    # Load video
    print(f"Loading video: {args.video}")
    cap = cv2.VideoCapture(args.video)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Total frames: {total_frames}, FPS: {fps}")
    
    # Load VLM
    processor, model = load_vlm(args.model_dir, args.lora_path, args.device)
    
    results = []
    
    # Memer-style memory
    keyframes = []           # Long-term memory (selected keyframes)
    recent_frames = []       # Short-term sliding window
    all_frames = {}          # Store all frames for keyframe retrieval
    
    frame_idx = 0
    infer_count = 0
    last_subtask = ""  # Track previous prediction for context
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Convert BGR to RGB
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        
        # Store frame for potential keyframe use
        all_frames[frame_idx] = pil_img
        
        # Add to sliding window
        recent_frames.append(pil_img)
        if len(recent_frames) > args.n_recent:
            recent_frames.pop(0)
        
        if frame_idx % args.sample_interval == 0 and len(recent_frames) >= 1:
            # Extract just images from keyframes (which are (idx, img) tuples)
            memory_frames = [kf[1] for kf in keyframes] if keyframes else []
            
            # Use all recent frames as context
            context_frames = list(recent_frames)
            
            # For inference, use previous prediction as current instruction (or empty for first)
            # This matches training where Current Instruction is the actual subtask
            current_instruction = last_subtask if 'last_subtask' in dir() and last_subtask else ""
            messages = build_messages(current_instruction, memory_frames, context_frames)
            response = infer(processor, model, messages, args.device)
            subtask, kf_positions = parse_response(response)
            last_subtask = subtask  # Store for next iteration
            
            # Add new keyframes based on VLM output
            if kf_positions:
                for pos in kf_positions:
                    # Convert relative pos to absolute frame index
                    # pos is 1-indexed position in context_frames
                    if 1 <= pos <= len(context_frames):
                        abs_idx = frame_idx - len(context_frames) + pos
                        if abs_idx in all_frames and abs_idx not in [kf[0] for kf in keyframes]:
                            keyframes.append((abs_idx, all_frames[abs_idx]))
                            print(f"  -> Added keyframe at frame {abs_idx}")
                
                # Keep only k_max keyframes (most recent)
                if len(keyframes) > args.k_max:
                    keyframes = keyframes[-args.k_max:]
            
            timestamp = frame_idx / fps
            print(f"[{timestamp:.1f}s] Frame {frame_idx}: {subtask} (keyframes: {len(keyframes)})")
            
            results.append({
                "frame": frame_idx,
                "timestamp": timestamp,
                "subtask": subtask,
                "keyframe_positions": kf_positions,
                "total_keyframes": len(keyframes),
                "raw_response": response[:500]
            })
            
            infer_count += 1
        
        frame_idx += 1
        
        # Clean up old frames to save memory (keep recent + keyframe indices)
        keyframe_indices = set([kf[0] for kf in keyframes])
        oldest_needed = max(0, frame_idx - args.n_recent - 100)
        for old_idx in list(all_frames.keys()):
            if old_idx < oldest_needed and old_idx not in keyframe_indices:
                del all_frames[old_idx]
    
    cap.release()
    
    # Save results
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nResults saved to {args.output}")
    
    # Print summary
    print("\n=== Summary ===")
    subtask_counts = {}
    for r in results:
        st = r["subtask"] or "(empty)"
        subtask_counts[st] = subtask_counts.get(st, 0) + 1
    
    for st, cnt in sorted(subtask_counts.items(), key=lambda x: -x[1]):
        print(f"  {st}: {cnt} frames")
    
    print(f"\nTotal keyframes accumulated: {len(keyframes)}")





if __name__ == "__main__":
    main()
