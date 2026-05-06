"""
Test if 32B VLM can recognize task completion with detailed prompt.
Uses the successful prompt from DRAWER_RECOGNITION_TEST.md.
"""
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

# Test image path
TEST_IMAGE = "/data/LFT-W01_data/lhs_data/MEM/openpi/data/robocerebra/logs_history_vlm/20260122_134439-LFT-4090-3-641cab0.dirty/Memory_Execution/case2/Memory_Execution_case2_ep0/vlm_images/vlm_step_000.png"

# Detailed prompt for drawer recognition (from HistoryPlannerWithVerification)
SYSTEM_PROMPT = """You are a robotic task monitor. Your job is to visually verify if a drawer is open or closed.

DRAWER LAYOUT:
- UPPER: Top drawer. Look for the top edge of the cabinet.
- MIDDLE: Center drawer. Look for the blue butter container inside if open.
- BOTTOM: Lowest drawer.

VERIFICATION RULES:
1. LOOK PAST THE ROBOT ARM: The arm often obscures the view. Focus on the SIDE EDGES and the HANDLE.
2. CHECK ALIGNMENT: An OPEN drawer will be further forward than the others. Compare its front face to the drawers above or below it.
3. LOOK FOR GAPS: A vertical dark gap between the drawer front and the cabinet frame indicates it is OPEN.
4. LOOK FOR DEPTH: If you can see the side surface of the drawer sliding out, it is OPEN.
5. ⚠️ SUFFICIENT OPENING: Only mark COMPLETED = true if the drawer is opened SIGNIFICANTLY (at least 5-10cm). A tiny crack or slightly loose alignment is NOT enough. If it is only slightly open, return COMPLETED = false.

OUTPUT JSON:
{
  "observation": "<describe the alignment, gaps, and any side surfaces visible for each drawer>",
  "current_subtask_completed": true or false,
  "reasoning": "<explain based on alignment, gaps, and depth while looking past the arm. specifically mention if the opening is SIGNIFICANT or just a tiny crack.>",
  "next_subtask": "<suggest next action>"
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
    # THE IMAGE IS ALREADY CROPPED in vlm_images
    cropped = img 
    print(f"Image size: {img.size}")
    
    # Match the message structure from history_planner.py
    current_subtask = "open upper drawer"
    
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
