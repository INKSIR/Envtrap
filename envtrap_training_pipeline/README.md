# EnvTrap Training Workflow (VLM)

This folder contains the code path used to train a consequence-aware VLM head from EnvTrap-style reasoning data.

## Included Scripts

- `scripts/build_qwen3_reasoning_dataset.py`
  - Builds Swift JSONL from HDF5 trajectories that contain `frame_reasoning` and `frame_subtask`.
- `scripts/train_qwen3_reasoning_swift.sh`
  - Full fine-tuning training launcher (no LoRA).
- `scripts/infer_qwen3_reasoning_subtask.py`
  - Inference entry point for single image + reasoning prompt.
- `scripts/qwen3_reasoning_prompt.py`
  - System/user prompt template used by both training data builder and inference.

## Dataset Generation (JSONL)

```bash
python scripts/build_qwen3_reasoning_dataset.py \
  --root /path/to/combined_multitask_datasets_v1 \
  --out-dir /path/to/combined_multitask_datasets_v1/qwen3_reasoning_dataset_v1 \
  --frame-stride 5 \
  --image-width 256 \
  --image-height 256
```

Expected outputs:
- `swift_compiled_data.jsonl`
- `dataset_summary.json`
- `prompt_preview.txt`

## Full Fine-Tuning

```bash
export MODEL_DIR=/path/to/Qwen3-VL-8B-Instruct
export DATASET_JSONL=/path/to/qwen3_reasoning_dataset_v1/swift_compiled_data.jsonl
export SWIFT_PY=/path/to/python
export SWIFT_SFT=/path/to/swift/cli/sft.py
export CUDA_VISIBLE_DEVICES=0

bash scripts/train_qwen3_reasoning_swift.sh
```

## Inference Check

```bash
python scripts/infer_qwen3_reasoning_subtask.py \
  --base-model-dir /path/to/Qwen3-VL-8B-Instruct \
  --lora-path /path/to/adapter_or_empty \
  --image /path/to/frame.png \
  --reasoning "Move obstacle first to avoid collision." \
  --labels-json /path/to/dataset_summary.json
```

## Notes

- This handoff folder is code-only and does not include training data or model checkpoints.
- Use `docs/data_catalog.md` as the task-definition reference for scenario semantics.

