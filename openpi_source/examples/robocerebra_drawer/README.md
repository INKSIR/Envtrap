# RoboCerebra Drawer Task

This is a modified version of the RoboCerebra evaluation framework, specifically designed for **drawer manipulation tasks**.

## Task Description

The robot needs to:
1. **Open and close** the top and bottom drawers to explore their contents
2. **Identify** which drawer is NOT empty (contains items)
3. **Pick up** the butter from the table
4. **Place** the butter INTO the non-empty drawer

## Key Differences from Original RoboCerebra

### 1. Modified System Prompt (planner.py)
- Added drawer-specific action templates: `open the <DRAWER>`, `close the <DRAWER>`
- Added new object/location vocabulary for drawers
- Updated rules for drawer exploration and memory-based reasoning
- Typical task flow guidance for drawer tasks

### 2. Modified Default Configuration (qwen_test.py)
- Default prompt: "Open and close the top and bottom drawers to find which one is not empty, then place the butter into the non-empty drawer"
- Video output path: `data/drawer_task/videos/eval_with_qwen`
- Increased max_steps to 1000 for longer drawer manipulation sequences
- Removed irrelevant distractor removal logic

## Action Templates

| Action | Template | Example |
|--------|----------|---------|
| Open drawer | `open the <DRAWER>` | `open the top drawer` |
| Close drawer | `close the <DRAWER>` | `close the bottom drawer` |
| Pick up object | `pick up the <OBJECT> from the <LOCATION>` | `pick up the butter from the table` |
| Place into drawer | `place the <OBJECT> into the <DRAWER>` | `place the butter into the bottom drawer` |
| Place onto surface | `place the <OBJECT> onto the <LOCATION>` | `place the butter onto the counter` |

## Running the Evaluation

1. **Start the Pi0.5 policy server** (on GPU 0):
```bash
CUDA_VISIBLE_DEVICES=0 uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_libero_withoutplace_dataset \
    --policy.dir=/path/to/your/checkpoint
```

2. **Run the drawer task evaluation** (Qwen on GPU 1):
```bash
uv run /data/LFT-W01_data/lhs_data/MEM/openpi/examples/robocerebra_drawer/qwen_test.py
```

3. **Custom task directory**:
```bash
uv run /data/LFT-W01_data/lhs_data/MEM/openpi/examples/robocerebra_drawer/qwen_test.py \
    --task-dir /path/to/your/drawer/task/bddl
```

## Output

- **Videos**: `data/drawer_task/videos/eval_with_qwen/`
  - Main view: `qwen_pi05_<task>_seed<N>_ep<M>_<success/failure>.mp4`
  - Wrist view: `qwen_pi05_<task>_seed<N>_ep<M>_<success/failure>_wrist.mp4`
- **Logs**: `data/drawer_task/logs/<task>_ep<M>/qwen_memer.log`

## Architecture

The evaluation uses an **asynchronous architecture**:
- **Main thread**: Runs Pi0.5 policy for low-level control
- **Background thread**: Runs Qwen VLM for high-level planning
- **Single-task buffer**: Stores the latest subtask from Qwen, read by Pi0.5 each step

This allows Qwen inference to run in parallel with Pi0.5 execution, improving overall throughput.