#!/usr/bin/env python3
"""测量 VLM 与 VLA 推理延迟，输出频率差"""

import os
import sys
import time
import numpy as np

THIS_DIR = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(THIS_DIR, "..", ".."))

from openpi_client import websocket_client_policy
from robocerebra_adapter import _process_image_match_training

# 构造 VLA 所需的 dummy element（与 obs_to_pi_element 格式一致）
def make_dummy_element(prompt: str = "open top drawer", resize_size: int = 224):
    img = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)  # 简化：直接用 224
    processed = _process_image_match_training(img, resize_size)
    state = np.zeros(7, dtype=np.float32)  # eef_pos(3) + axis_angle(3) + gripper(1)
    state[-1] = -1.0  # gripper open
    return {
        "observation/image": processed,
        "observation/wrist_image": processed,
        "base_0_rgb": processed,
        "left_wrist_0_rgb": np.zeros_like(processed),
        "right_wrist_0_rgb": processed,
        "observation/state": state,
        "prompt": prompt,
    }


def benchmark_vla(host: str = "0.0.0.0", port: int = 8000, n_warmup: int = 2, n_run: int = 10):
    """测量 VLA 单次 infer 延迟"""
    client = websocket_client_policy.WebsocketClientPolicy(host, port)
    elem = make_dummy_element()
    for _ in range(n_warmup):
        client.infer(elem)
    times = []
    for _ in range(n_run):
        t0 = time.perf_counter()
        client.infer(elem)
        times.append(time.perf_counter() - t0)
    return times


def benchmark_vlm(base_model_dir: str, device: str = "cuda:1", n_warmup: int = 1, n_run: int = 5):
    """测量 VLM 单次 infer_sync 延迟（需加载 Qwen3.5）"""
    from eval_task9_sync import SyncLoRAPlanner, GLOBAL_PROMPT
    planner = SyncLoRAPlanner(
        base_model_dir=base_model_dir,
        lora_path="none",
        instruction=GLOBAL_PROMPT,
        n_recent=5,
        d_merge=6,
        k_max=8,
        max_new_tokens=512,
        device=device,
    )
    # 用 480x640 的 dummy 图（与环境一致）
    dummy_rgb = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    for _ in range(n_warmup):
        planner.reset_episode()
        planner.push_frame(dummy_rgb)
        planner.infer_sync(step_idx=0)
    times = []
    for i in range(n_run):
        planner.reset_episode()
        planner.push_frame(dummy_rgb)
        t0 = time.perf_counter()
        planner.infer_sync(step_idx=0)
        times.append(time.perf_counter() - t0)
    return times


def main():
    import tyro
    from dataclasses import dataclass
    @dataclass
    class Args:
        host: str = "0.0.0.0"
        port: int = 8000
        base_model_dir: str = "/data/LFT-W01_data/lhs_data/MEM/data/models/Qwen3.5-9B"
        vlm_device: str = "cuda:1"
        n_vla: int = 10
        n_vlm: int = 5
    args = tyro.cli(Args)

    print("=" * 60)
    print("VLM vs VLA 推理频率测试")
    print("=" * 60)

    # 1. VLA
    print("\n[1] VLA 推理 (连接 ws://%s:%d)..." % (args.host, args.port))
    try:
        vla_times = benchmark_vla(args.host, args.port, n_warmup=2, n_run=args.n_vla)
        vla_mean = np.mean(vla_times) * 1000  # ms
        vla_std = np.std(vla_times) * 1000
        vla_hz = 1000.0 / vla_mean
        print(f"    VLA: {vla_mean:.0f} ± {vla_std:.0f} ms/次  →  {vla_hz:.2f} Hz")
    except Exception as e:
        print(f"    VLA 失败: {e}")
        vla_mean = None

    # 2. VLM
    print(f"\n[2] VLM 推理 (Qwen3.5 @ {args.vlm_device}, {args.n_vlm} 次)...")
    try:
        vlm_times = benchmark_vlm(args.base_model_dir, args.vlm_device, n_warmup=1, n_run=args.n_vlm)
        vlm_mean = np.mean(vlm_times) * 1000
        vlm_std = np.std(vlm_times) * 1000
        vlm_hz = 1000.0 / vlm_mean
        print(f"    VLM: {vlm_mean:.0f} ± {vlm_std:.0f} ms/次  →  {vlm_hz:.4f} Hz")
    except Exception as e:
        print(f"    VLM 失败: {e}")
        import traceback
        traceback.print_exc()
        vlm_mean = None

    # 3. 差值
    print("\n" + "=" * 60)
    if vla_mean is not None and vlm_mean is not None:
        ratio = vlm_mean / vla_mean
        diff_hz = (1000.0 / vla_mean) - (1000.0 / vlm_mean)
        print(f"推理延迟比:  VLM / VLA = {ratio:.1f}x  (VLM 慢 {ratio:.1f} 倍)")
        print(f"频率差:     VLA {1000/vla_mean:.2f} Hz  vs  VLM {1000/vlm_mean:.4f} Hz  (差 {diff_hz:.2f} Hz)")
        print(f"结论:       VLM 每 {vlm_mean:.0f}ms 一次，VLA 每 {vla_mean:.0f}ms 一次")
    print("=" * 60)


if __name__ == "__main__":
    main()
