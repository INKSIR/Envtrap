"""
Task9 评估 — Qwen3.5 专用版
与 eval_task9_sync 逻辑一致，固定使用 Qwen3.5 模型
"""
from __future__ import annotations

import dataclasses
import logging
import tyro

from eval_task9_sync import eval_task9, Args as BaseArgs


@dataclasses.dataclass
class Args(BaseArgs):
    """Qwen3.5 专用参数，覆盖默认值"""

    base_model_dir: str = "/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen3.5-9B"
    vlm_model_type: str = "qwen3.5"
    log_base: str = "/data/LFT-W01_data/lhs_data/MEM/openpi/data/robocerebra/logs_task9_qwen35"
    enable_thinking: bool = False
    crop_right_half: bool = False


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = tyro.cli(Args)
    eval_task9(args)
