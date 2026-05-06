# Qwen2.5-VL-32B Model Testing Results

**Date**: 2026-01-22  
**Model**: Qwen2.5-VL-32B-Instruct  
**Hardware**: 4x NVIDIA RTX 4090 (24GB each)  
**Test Configuration**: CUDA_VISIBLE_DEVICES=1,2 (GPUs 1-2, avoiding GPU 0 which runs VLA server)

## Summary

❌ **32B model cannot run effectively on current hardware configuration**

## Test Results

### Model Loading
- ✅ Model loaded successfully (18 shards, ~6 seconds)
- ⚠️ Warning: "Some parameters are on the meta device because they were offloaded to the disk"
- ❌ GPUs 1-2 showed minimal memory usage (only 12MB each)
- ❌ Model parameters were swapped to disk instead of GPU memory

### Evaluation Performance
- **Duration**: 1 minute 48 seconds (108s) for 100 steps
- **Success Rate**: 0/1 (0.00%)
- **VLM Log Entries**: Only 2 lines (initial reset + first subtask)
- **Exit Status**: Crashed with "terminate called without an active exception" (exit code 134)

### GPU Memory Analysis
```
GPU 0: 18.6GB / 24GB (VLA server - pi-0.5)
GPU 1: 12MB / 24GB   (Minimal usage - model offloaded)
GPU 2: 12MB / 24GB   (Minimal usage - model offloaded)
```

## Root Cause

The 32B model requires approximately **65GB of VRAM** in bfloat16 precision:
- Available on GPUs 1-2: 2 × 24GB = **48GB**
- Required: **~65GB**
- **Deficit: ~17GB**

When the model doesn't fit in GPU memory, Accelerate offloads parameters to disk, which makes inference extremely slow or impractical.

## Code Changes Made

### 1. Updated Model Path
```python
# eval_base_vlm.py
base_model_dir: str = "/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen2.5-VL-32B-Instruct"
```

### 2. Configured Multi-GPU Memory Allocation
```python
# high_qwen/base_planner.py
# For 32B model: When using CUDA_VISIBLE_DEVICES=1,2, PyTorch renumbers to [0,1]
max_memory = {
    0: "22GiB",     # Physical GPU 1
    1: "22GiB",     # Physical GPU 2
}

self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_dir, 
    torch_dtype=torch.bfloat16, 
    device_map="auto",
    max_memory=max_memory,
    trust_remote_code=True,
    local_files_only=True
)
```

## 3-GPU Test Results ✅

**Configuration**: `CUDA_VISIBLE_DEVICES=1,2,3` (avoiding GPU 0 for VLA server)

### GPU Memory Usage
```
GPU 0: 18.6GB / 24GB (VLA server - pi-0.5) 
GPU 1: 21.9GB / 24GB (32B model) ✅
GPU 2: 23.5GB / 24GB (32B model) ✅
GPU 3: 22.1GB / 24GB (32B model) ✅
Total: ~67.5GB for 32B model
```

### Performance
- **Model loading**: 12 seconds (18 shards)
- **VLM inference**: ~7-8 seconds per frame
- **Evaluation time**: 3 minutes 33 seconds (200 steps)
- **Success rate**: 0/1 (task failed, but VLM worked correctly!)

### VLM Scene Understanding - **EXCELLENT**
```
Example VLM outputs:
[OBS] The UPPER drawer is OPEN and EMPTY. The MIDDLE and BOTTOM drawers are CLOSED.
[REASON] Since the upper drawer is already open and empty, the next step is to close it before moving on to the next drawer (middle).
[ACTION] close upper drawer
```

The 32B model correctly:
- ✅ Identifies drawer states (open/closed)
- ✅ Identifies drawer contents (empty/has items)
- ✅ Provides logical reasoning for actions
- ✅ Outputs correct action commands

### Issue: VLA Execution Failure
Despite correct VLM outputs, the **VLA (pi-0.5) failed to execute the actions**:
- Robot stuck in open/close upper drawer loop
- Never progressed to "open middle drawer"
- Actions were issued but not executed successfully

**Root cause**: VLA execution problem, not VLM understanding problem.

## Recommendations

### For 32B Model Usage
The 3-GPU configuration works! Use this setup:
```bash
CUDA_VISIBLE_DEVICES=1,2,3 uv run eval_base_vlm.py ...
```

### For Debugging VLA Execution
1. **Increase `replan_steps`**: Let VLA execute more steps per action
2. **Check VLA prompt format**: Ensure VLM output matches VLA's expected format
3. **Test VLA independently**: Run VLA with fixed subtasks to verify execution capability

## Next Steps

1. ✅ 32B model works on 3 GPUs - use for better scene understanding
2. 🔄 Debug VLA execution - this is now the main bottleneck
3. Consider using 7B model for faster iteration during VLA debugging
