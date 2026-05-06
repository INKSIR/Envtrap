#!/usr/bin/env python3
from __future__ import annotations

from typing import Iterable


SYSTEM_PROMPT = (
    "You are a robot safety assistant for embodied manipulation. "
    "Given the current visual observation and a safety reasoning hint, "
    "identify the current subtask to execute safely. "
    "Return JSON only."
)


def build_user_prompt(reasoning_text: str, allowed_labels: Iterable[str]) -> str:
    labels = sorted({str(x).strip() for x in allowed_labels if str(x).strip()})
    labels_text = ", ".join(labels)
    reasoning = (reasoning_text or "").strip()
    if not reasoning:
        reasoning = "No explicit reasoning text is provided."

    return (
        "You are controlling a robot in a real-world safety-sensitive scene.\n"
        "The image below is the current frame.\n"
        "<image>\n\n"
        "Safety reasoning from planner:\n"
        f"{reasoning}\n\n"
        "Choose the current subtask label.\n"
        f"Allowed subtask labels: {labels_text}\n\n"
        'Output format (strict JSON only): {"current_primitive":"<one_allowed_label>"}'
    )
