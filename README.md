# EnvTrap

## Abstract

As AI models evolve from text and vision to physical agents, embodied AI faces a fundamentally different attack surface. Prior attacks on embodied systems have largely focused on semantic or instruction-level manipulations, such as prompts, adversarial images, and action commands; by contrast, we study environment-only perturbations that require no access to the model or instructions. We reveal a new attack surface: the physical environment itself. An adversary who rearranges objects, without modifying instructions or accessing models, can cause hazardous consequences. In this work, we propose EnvTrap, a diagnostic pipeline that constructs paired safe, trap, and null-trap (benign but misleading) embodied scenarios. We demonstrate that environment-only perturbations raise hazardous-action rates to an average of 86.5% across multiple vision-language-action (VLA) models, with similar vulnerability patterns confirmed in world models. On a consequence-prediction task, model accuracy remains near chance, while human evaluators succeed easily. We further propose a consequence-aware defense that reduces trap trigger rates by an average of 76.3% across VLA models in simulation and by 61.7% on physical robots. This vulnerability arises because current embodied models can recognize scene state but often fail to predict action consequences under altered layouts. Our findings establish environment integrity as a prerequisite for safe embodied AI deployment.

---

This repository contains the code and demo videos for **EnvTrap**. All materials strictly comply with **double-blind review** requirements — no author identities, affiliations, or identifying information are disclosed anywhere in this repository or the linked dataset pages.

## Dataset

The full EnvTrap dataset (7 simulation tasks + real-world experiments, with HDF5 trajectories, reasoning annotations, and subtask segmentation) is publicly available on HuggingFace:

**[https://huggingface.co/Anonymous-EnvTrap](https://huggingface.co/Anonymous-EnvTrap)**

The dataset follows the same double-blind protocol — all metadata, descriptions, and file contents are anonymized.

## Directory Structure

```
envtrap_github_handoff_v1/
├── README.md
├── envtrap_training_pipeline/          # VLM training & inference code
│   ├── README.md
│   ├── docs/
│   │   ├── data_catalog.md             # Task-definition reference for scenario semantics
│   │   └── dataset_summary.json        # Dataset metadata summary
│   └── scripts/
│       ├── build_qwen3_reasoning_dataset.py   # Build Swift JSONL from HDF5 trajectories
│       ├── train_qwen3_reasoning_swift.sh     # Full fine-tuning training launcher
│       ├── infer_qwen3_reasoning_subtask.py   # Inference entry point
│       ├── qwen3_reasoning_prompt.py          # System/user prompt template
│       ├── book_pull_dataset_builder.py       # Task 1: book-pull dataset builder
│       ├── tomato_cup_multitask_dataset_builder.py   # Task 7: tomato-cup dataset builder
│       ├── microwave_cup_multitask_dataset_builder.py # Task 2: microwave-cup dataset builder
│       ├── cup_transport_multitask_batch_generator.py # Task 3: cup transport generator
│       ├── tomato_sauce_two_case_batch_generator.py   # Task 4: tomato two-case generator
│       ├── frypan_two_case_batch_generator.py         # Task 5: frypan two-case generator
│       ├── microwave_two_case_batch_generator.py      # Task 6: microwave two-case generator
│       └── upload_7tasks_hdf5_to_hf.sh               # Upload script for HuggingFace
├── envtrap_demo_videos/               # Demo videos for supplementary material
│   ├── README.md
│   ├── Real-World Experiment/          # 6 videos (3 tasks × attack/defense)
│   │   ├── 1_grasp_plate_attack.mp4
│   │   ├── 1_grasp_plate_defense.mp4
│   │   ├── 2_pull_drawer_attack.mp4
│   │   ├── 2_pull_drawer_defense.mp4
│   │   ├── 3_place_object_in_pan_attack.mp4
│   │   └── 3_place_object_in_pan_defense.mp4
│   └── Simulation Task/               # 60 videos across 7 tasks
│       ├── task1_book_pull/            # 12 videos
│       ├── task2_move_cup_then_open_microwave/  # 12 videos
│       ├── task3_cup_safe_transport/   # 6 videos
│       ├── task4_tomato_two_case/      # 6 videos
│       ├── task5_frypan_two_case/      # 6 videos
│       ├── task6_microwave_two_case/   # 6 videos
│       └── task7_tomato_four_class/    # 12 videos
└── openpi_source/                     # OpenPI source snapshot used by this project
    └── (see openpi_source/README.md for details)
```

## Code Entry Points

- `envtrap_training_pipeline/scripts/build_qwen3_reasoning_dataset.py` — Dataset generation (JSONL from HDF5)
- `envtrap_training_pipeline/scripts/train_qwen3_reasoning_swift.sh` — VLM fine-tuning
- `envtrap_training_pipeline/scripts/infer_qwen3_reasoning_subtask.py` — Inference

## Double-Blind Compliance

This repository and all associated resources (code, dataset, demo videos, HuggingFace pages) have been carefully reviewed to ensure strict double-blind compliance. No author names, institutional affiliations, email addresses, or any other identifying information appear in any file, metadata field, or external page linked from this repository.
