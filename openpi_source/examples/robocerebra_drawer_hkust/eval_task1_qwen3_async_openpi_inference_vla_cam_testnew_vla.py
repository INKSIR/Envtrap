from __future__ import annotations

import dataclasses
import logging

import tyro

try:
    from eval_task1_qwen3_async_openpi_inference_vla_cam import Args as BaseArgs
    from eval_task1_qwen3_async_openpi_inference_vla_cam import eval_task1
except ModuleNotFoundError:
    from eval_task1_qwen3_async_hkust_vla_cam import Args as BaseArgs
    from eval_task1_qwen3_async_hkust_vla_cam import eval_task1


@dataclasses.dataclass
class Args(BaseArgs):
    # Match testnew.py on the VLA side:
    # - obs_to_pi_element resize_size=224
    # - replan_steps=5
    # - num_steps_wait=10
    resize_size: int = 224
    replan_steps: int = 5
    num_steps_wait: int = 10


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    args = tyro.cli(Args)
    eval_task1(args)
