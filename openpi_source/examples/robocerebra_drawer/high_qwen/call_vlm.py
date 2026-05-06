# offline_stream_demo.py
# Simulate an online stream with an offline video to drive the high-level policy.
# Cold-start: K_0 = [], R_0 = [first_frame] * N_RECENT

import json
import cv2
import numpy as np
from PIL import Image
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info
from keyframe_selection import build_visual_memory,get_frames_from_indices
MODEL_DIR = "/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen2.5-VL-7B-Instruct"
VIDEO_PATH = "/data/LFT-W01_data/lhs_data/MEM/openpi/src/high_qwen/test.mp4"  # <-- change

INSTRUCTION = "Pick up the alphabet soup and place it in the basket."
N_RECENT = 8        # recent window size
K_MAX = 6           # max memory keyframes kept
MIN_VIS_DIFF = 8.0  # simple MSE threshold for image dedup (very rough)

# ------------------- utilities -------------------

def bgr_to_pil(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)

def mse(a: Image.Image, b: Image.Image) -> float:
    a32 = np.array(a.resize((64, 64)).convert("L"), dtype=np.float32)
    b32 = np.array(b.resize((64, 64)).convert("L"), dtype=np.float32)
    return float(((a32 - b32) ** 2).mean())

def not_duplicate(img: Image.Image, bank: list, thr: float) -> bool:
    for x in bank:
        if mse(img, x) < thr:
            return False
    return True

def build_messages(instruction: str, keyframes: list, recent: list):
    sys_text = (
        "You are a robot program that predicts actions.\n"
        "The video input from the camera shows the most recent actions the robot has executed. "
        "The images are selected frames of particular importance from all the actions the robot has executed so far.\n"
        "Based on these, output the current subtask the robot should execute and nothing else.\n\n"
        "Return a JSON with:\n"
        "- current_subtask: the action that should be executed at the current timestep\n"
        "- keyframe_positions: list of frame positions (1-indexed) from the video input where actions change\n"
    )
    user_content = [{"type": "text", "text": f"Task: {instruction}\nHere are selected keyframes (memory):"}]
    for img in keyframes:
        user_content.append({"type": "image", "image": img})
    user_content.append({"type": "text", "text": "\nHere are the most recent frames the robot has executed:"})
    for img in recent:
        user_content.append({"type": "image", "image": img})

    return [
        {"role": "system", "content": [{"type": "text", "text": sys_text}]},
        {"role": "user", "content": user_content},
    ]

def parse_json(output_text: str, max_pos: int):
    """Robust JSON parser. Falls back to empty positions on failure."""
    try:
        j = json.loads(output_text.strip())
        sub = str(j.get("current_subtask", "")).strip()
        pos = [int(p) for p in j.get("keyframe_positions", []) if isinstance(p, (int, float))]
        # clamp to [1, max_pos]
        pos = [p for p in pos if 1 <= p <= max_pos]
        return sub, pos
    except Exception:
        return "", []

def update_memory(K: list, R: list, J_rel: list, kmax: int, dedup_thr: float):
    """Convert relative positions to frames in R, deduplicate, cap length."""
    for p in J_rel:
        img = R[p - 1]  # 1-indexed
        if not_duplicate(img, K, dedup_thr):
            K.append(img)
            if len(K) > kmax:
                K.pop(0)  # drop oldest
    return K

# ------------------- load model -------------------

processor = AutoProcessor.from_pretrained(MODEL_DIR)
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    MODEL_DIR,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    trust_remote_code=True,
    local_files_only=True,
)

# ------------------- simulate stream -------------------

cap = cv2.VideoCapture(VIDEO_PATH)
ok, first = cap.read()
assert ok, f"Cannot read video: {VIDEO_PATH}"
first_pil = bgr_to_pil(first)

#initial
R: list[Image.Image] = []
N_RECENT = 8                      
K_frames: list[Image.Image] = []  # keyframe images
K_indices_abs: list[int] = []     # keyframe idx
J_hist: list[list[int]] = []      # history J, set of lists
frame_store: dict[int, Image.Image] = {}  # global store
D_MERGE = 6                       
K_MAX = 16                        

step = 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    img = bgr_to_pil(frame)

    frame_store[step]=img
    ######## HIGH-LEVLE ########
    # step1: update recent window
    R = (R + [img])[-N_RECENT:]

    # step2: build messages and run VLM
    messages = build_messages(INSTRUCTION, K_frames, R)
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs,
                       padding=True, return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    with torch.inference_mode():
        gen = model.generate(**inputs, max_new_tokens=128, do_sample=False)
    # trim the prompt part
    trimmed = [out[len(inp):] for inp, out in zip(inputs["input_ids"], gen)]
    out_text = processor.batch_decode(trimmed, skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)[0]

    # parse JSON and update memory
    # step3: output the subtaska and candidate keyframes
    subtask, J_rel = parse_json(out_text, max_pos=len(R))
    
    recent_start = step - len(R) + 1
    J_abs = []
    for p in J_rel:
        if 1 <= p <= len(R):
            J_abs.append(recent_start + (p - 1))
    J_hist.append(J_abs)

    #step4: hold the memory
    K_indices_abs = build_visual_memory(J_hist, d=D_MERGE)
    K_frames = get_frames_from_indices(K_indices_abs, frame_store)

    # log
    print(f"[step {step:04d}] subtask={subtask!r} | J_rel={J_rel} | "
          f"K_abs={K_indices_abs[-5:]} (show last 5) | |K|={len(K_frames)}")
    


    step += 1

cap.release()
print("Done.")
