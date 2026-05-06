"""
Test if 32B VLM can recognize task completion with detailed prompt.
Uses the successful prompt from DRAWER_RECOGNITION_TEST.md.
"""
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

# Test image path
TEST_IMAGE = "/data/LFT-W01_data/lhs_data/MEM/openpi/data/8_drawer_butter_test_dataset_subtask_data_sft_output/butter_to_drawer_seed100_8/keyframes/keyframe_034.png"

# Detailed prompt for drawer recognition (from DRAWER_RECOGNITION_TEST.md)
SYSTEM_PROMPT = """You are a robot assistant controlling a robotic arm to interact with drawers.

TASK: Check if the current subtask is completed.

HOW TO DETERMINE WHICH DRAWER IS OPEN:
- The cabinet has THREE drawer levels: UPPER (top), MIDDLE (center), BOTTOM.
- To identify which drawer is open, look at what is ABOVE the open drawer:
  * If there is NO drawer structure above the open drawer (just wall/ceiling) = UPPER drawer
  * If there is ONE closed drawer above = MIDDLE drawer  
  * If there are TWO closed drawers above = BOTTOM drawer

CURRENT SUBTASK: open upper drawer

ANALYSIS STEPS:
1. Can you see an open drawer (extended outward with visible interior)?
2. Is there any drawer-like structure (closed drawer panel) ABOVE the open drawer?
3. If NO drawer structure is above the open part, then it must be the UPPER (first) drawer.
4. Is the UPPER drawer currently OPEN?

OUTPUT FORMAT - Return ONLY a JSON object:
{
  "observation": "<describe what you see, especially drawer states>",
  "upper_drawer_is_open": true or false,
  "current_subtask_completed": true or false,
  "reasoning": "<explain your analysis following the steps above>",
  "next_subtask": "<if completed, suggest next action; otherwise keep current task>"
}"""

def crop_for_vlm(img: Image.Image) -> Image.Image:
    """Crop image - keep only upper half (remove bottom wrist camera view)."""
    w, h = img.size
    left = 0
    right = w
    top = 0
    bottom = h // 2  # Only keep upper half
    return img.crop((left, top, right, bottom))

def main():
    print("Loading 32B VLM model...")
    model_dir = "/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen2.5-VL-32B-Instruct"
    
    processor = AutoProcessor.from_pretrained(model_dir)
    
    max_memory = {
        0: "22GiB",
        1: "22GiB",
        2: "22GiB",
    }
    
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_dir, 
        torch_dtype=torch.bfloat16, 
        device_map="auto",
        max_memory=max_memory,
        trust_remote_code=True,
        local_files_only=True
    )
    model.eval()
    print("Model loaded!")
    
    # Load and process image
    print(f"\nLoading test image: {TEST_IMAGE}")
    img = Image.open(TEST_IMAGE).convert("RGB")
    cropped = crop_for_vlm(img)
    print(f"Original size: {img.size}, Cropped size: {cropped.size}")
    
    # Build messages
    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [
            {"type": "text", "text": "Analyze this image. Is the UPPER drawer open?"},
            {"type": "image", "image": cropped},
            {"type": "text", "text": "\nPlease analyze following the steps and return JSON."}
        ]}
    ]
    
    # Process
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text], images=image_inputs, videos=video_inputs,
        padding=True, return_tensors="pt"
    )
    inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
    
    # Generate
    print("\nRunning VLM inference...")
    with torch.inference_mode():
        gen = model.generate(**inputs, max_new_tokens=512, do_sample=False)
    
    trimmed = gen[0][len(inputs["input_ids"][0]):]
    out_text = processor.decode(trimmed, skip_special_tokens=True)
    
    print("\n" + "="*60)
    print("VLM OUTPUT:")
    print("="*60)
    print(out_text)
    print("="*60)

if __name__ == "__main__":
    main()
