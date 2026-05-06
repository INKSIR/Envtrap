# examples/robocerebra/robocerebra_adapter.py
# -*- coding: utf-8 -*-
"""
Adapter utilities to bridge RoboCerebra env observations to pi-0.5 policy inputs.
mirror the keys used in openpi's LIBERO eval:
  - "observation/image"        : main RGB image (uint8, HxWx3)
  - "observation/wrist_image"  : wrist RGB image (uint8, HxWx3) or fallback to main
  - "observation/state"        : low-dim proprio (eef pos + axis-angle rot + gripper qpos)
  - "prompt"                   : a string task description (optional for pi-0.5, but supported)
"""

from __future__ import annotations
from typing import Dict, Any, Tuple
import numpy as np
import cv2


def _quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert quaternion [x,y,z,w] to axis-angle (robosuite-compatible)."""
    quat = quat.astype(np.float64).copy()
    quat[3] = np.clip(quat[3], -1.0, 1.0)
    den = np.sqrt(max(1e-12, 1.0 - quat[3] * quat[3]))
    if np.isclose(den, 0.0):
        return np.zeros(3, dtype=np.float32)
    out = (quat[:3] * 2.0 * np.arccos(quat[3])) / den
    return out.astype(np.float32)


def _to_uint8_img(x: np.ndarray, size: int, rotate_180: bool = True) -> np.ndarray:
    """
    Ensure HWC RGB uint8 and resize with letterbox padding (keep aspect).
    For compatibility with how OpenPI trained/evaluated on LIBERO, also rotate 180° by default.
    """
    # Convert CHW->HWC if needed
    if x.ndim == 3 and x.shape[0] in (1, 3) and x.shape[-1] != 3:
        x = np.transpose(x, (1, 2, 0))
    # To uint8 [0,255]
    if x.dtype != np.uint8:
        if x.max() <= 1.0:
            x = (np.clip(x, 0.0, 1.0) * 255).astype(np.uint8)
        else:
            x = x.astype(np.uint8)

    # Optional 180° rotation 
    if rotate_180:
        x = x[::-1, ::-1]

    # Letterbox to square (size x size)
    h, w = x.shape[:2]
    scale = min(size / max(1, h), size / max(1, w))
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(x, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    top = (size - nh) // 2
    left = (size - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    return canvas


def obs_to_pi_element(
    obs: Dict[str, Any],
    resize_size: int,
    prompt: str | None = None,
) -> Dict[str, Any]:
    """
    Build the single policy input element for pi-0.5 server:
        {
          "observation/image": uint8[H,W,3],
          "observation/wrist_image": uint8[H,W,3],
          "observation/state": float32[D],
          "prompt": str
        }
    """
    # Camera keys may vary across tasks; try multiple fallbacks.
    img_main = obs.get("agentview_image", None)
    if img_main is None:
        img_main = obs.get("agentview_rgb", None)
    if img_main is None:
        raise KeyError("Neither 'agentview_image' nor 'agentview_rgb' found in obs")

    img_wrist = obs.get("robot0_eye_in_hand_image", None)
    if img_wrist is None:
        img_wrist = obs.get("wrist_image", None)
    if img_wrist is None:
        raise KeyError("Neither 'robot0_eye_in_hand_image' nor 'wrist_image' found in obs")


    # Proprio keys;  All are numpy arrays.
    eef_pos = obs.get("robot0_eef_pos")  # (3,)
    eef_quat = obs.get("robot0_eef_quat")  # (4,) xyzw
    gripper = obs.get("robot0_gripper_qpos")  # (1,) or (2,)

    # If not present, try other names or zeros as a last resort.
    if eef_pos is None:
        eef_pos = obs.get("eef_pos") or np.zeros(3, dtype=np.float32)
    if eef_quat is None:
        eef_quat = obs.get("eef_quat") or np.array([0, 0, 0, 1], dtype=np.float32)
    if gripper is None:
        gripper = obs.get("gripper_qpos") or np.zeros(1, dtype=np.float32)

    state = np.concatenate(
        [np.asarray(eef_pos, dtype=np.float32),
         _quat2axisangle(np.asarray(eef_quat, dtype=np.float32)),
         np.asarray(gripper, dtype=np.float32)]
    )

    element = {
        "observation/image": _to_uint8_img(np.asarray(img_main), resize_size, rotate_180=True),
        "observation/wrist_image": _to_uint8_img(np.asarray(img_wrist), resize_size, rotate_180=True),
        "observation/state": state,
        "prompt": "" if prompt is None else str(prompt),
    }
    return element
