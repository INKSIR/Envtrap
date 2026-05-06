"""
Test script for VLMPlanner7B.
"""
import numpy as np
import torch
import logging
from vlm_planner_7b import VLMPlanner7B

def test_planner():
    model_dir = "/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen2.5-VL-7B-Instruct"
    
    # Matching SFT prompts
    global_p = "Scan the three-level cabinet systematically..."
    sys_p = '''You are a visual reasoning assistant for robotic manipulation tasks.
Given the current visual observation, determine the current subtask.
Respond in JSON: {"current_primitive": "<subtask>"}'''

    print("Initializing Planner...")
    # NOTE: No LoRA weights yet, just testing base model flow
    planner = VLMPlanner7B(
        model_dir=model_dir,
        lora_dir=None,
        global_prompt=global_p,
        system_prompt=sys_p,
        device="cuda:2"
    )
    
    # Create fake RGB images (256, 256, 3)
    main_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    wrist_rgb = np.zeros((256, 256, 3), dtype=np.uint8)
    
    # Test episode reset and start worker
    subtasks = ["open top drawer", "close top drawer", "pick up the butter"]
    planner.reset_episode(global_prompt=global_p, subtasks=subtasks)
    print("Episode reset.")
    
    # Push some frames
    print("Pushing frames...")
    for i in range(5):
        planner.push_rgb(main_rgb, wrist_rgb)
    
    # Test inference (async buffer)
    import time
    print("Waiting for inference...")
    time.sleep(10) # Give it time to run at least one loop
    
    subtask = planner.infer()
    print(f"Current subtask from buffer: {subtask}")
    
    # Test keyframe addition
    print("Adding keyframe...")
    planner.add_keyframe(main_rgb, wrist_rgb)
    print(f"Num keyframes: {len(planner.history_keyframes)}")
    
    planner._stop_vlm_thread()
    print("Test complete.")

if __name__ == "__main__":
    test_planner()
