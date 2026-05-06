#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import io
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from peft import PeftModel
from PIL import Image
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from tqdm import tqdm
from transformers import AutoProcessor

try:
    from transformers import Qwen3_5ForConditionalGeneration as MODEL_CLS
except ImportError:
    try:
        from transformers import AutoModelForImageTextToText as MODEL_CLS
    except ImportError:
        from transformers import AutoModelForVision2Seq as MODEL_CLS

from qwen_vl_utils import process_vision_info


def _decode_data_url_image(data_url: str) -> Image.Image:
    payload = data_url.split(",", 1)[1]
    image_bytes = base64.b64decode(payload)
    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


def _apply_chat_template(tokenizer, messages: list[dict[str, Any]], add_generation_prompt: bool) -> str:
    kwargs = {
        "conversation": messages,
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    try:
        text = tokenizer.apply_chat_template(enable_thinking=False, **kwargs)
    except TypeError:
        text = tokenizer.apply_chat_template(**kwargs)
    if isinstance(text, list):
        text = text[0]
    return text


def _build_multimodal_messages(sample: dict[str, Any]) -> list[dict[str, Any]]:
    decoded_images = [_decode_data_url_image(x) for x in sample.get("images", [])]
    image_idx = 0
    result: list[dict[str, Any]] = []

    for msg in sample["messages"]:
        role = msg["role"]
        content = msg["content"]
        parts = content.split("<image>")
        mm_content: list[dict[str, Any]] = []
        for i, part in enumerate(parts):
            if part:
                mm_content.append({"type": "text", "text": part})
            if i < len(parts) - 1:
                mm_content.append({"type": "image", "image": decoded_images[image_idx]})
                image_idx += 1
        if not mm_content:
            mm_content = [{"type": "text", "text": ""}]
        result.append({"role": role, "content": mm_content})

    return result


def _sample_items(dataset_jsonl: Path, seed: int, per_label: int) -> tuple[list[dict[str, Any]], list[str]]:
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with dataset_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            try:
                assistant = json.loads(obj["messages"][-1]["content"])
                label = assistant["current_primitive"].strip()
            except Exception:
                continue
            by_label[label].append(obj)

    rng = random.Random(seed)
    labels = sorted(by_label.keys())
    picked: list[dict[str, Any]] = []
    picked_labels: list[str] = []
    for lb in labels:
        items = by_label[lb]
        rng.shuffle(items)
        chosen = items[: min(per_label, len(items))]
        picked.extend(chosen)
        picked_labels.extend([lb] * len(chosen))
    return picked, picked_labels


def _encode_prompt(processor, sample: dict[str, Any], max_length: int) -> dict[str, torch.Tensor]:
    messages = _build_multimodal_messages(sample)
    prompt_messages = messages[:-1]
    prompt_text = _apply_chat_template(processor.tokenizer, prompt_messages, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    out = processor(
        text=[prompt_text],
        images=image_inputs,
        videos=video_inputs,
        return_tensors="pt",
        padding=False,
        truncation=True,
        max_length=max_length,
    )
    return out


def _extract_features(
    *,
    base_model: str,
    adapter_dir: str,
    samples: list[dict[str, Any]],
    max_length: int,
) -> np.ndarray:
    processor = AutoProcessor.from_pretrained(base_model, trust_remote_code=True)
    base = MODEL_CLS.from_pretrained(
        base_model,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    model.config.use_cache = False

    device = next(model.parameters()).device
    features: list[np.ndarray] = []
    for sample in tqdm(samples, desc=f"feat:{Path(adapter_dir).name}"):
        inputs = _encode_prompt(processor, sample, max_length=max_length)
        model_inputs = {}
        for k in ["input_ids", "attention_mask", "pixel_values", "image_grid_thw"]:
            if k in inputs:
                model_inputs[k] = inputs[k].to(device)
        with torch.inference_mode():
            outputs = model(
                **model_inputs,
                output_hidden_states=True,
                return_dict=True,
            )
        last_hidden = outputs.hidden_states[-1][0]  # [seq, hidden]
        mask = model_inputs["attention_mask"][0].bool()
        pooled = last_hidden[mask].float().mean(dim=0).detach().cpu().numpy()
        features.append(pooled)

    del model
    del base
    torch.cuda.empty_cache()
    return np.stack(features, axis=0)


def _plot(
    *,
    labels: list[str],
    emb_no_lfp: np.ndarray,
    emb_lfp: np.ndarray,
    sil_no_lfp: float,
    sil_lfp: float,
    out_png: Path,
) -> None:
    uniq = sorted(set(labels))
    label_to_idx = {k: i for i, k in enumerate(uniq)}
    y = np.array([label_to_idx[x] for x in labels], dtype=np.int64)
    cmap = plt.cm.get_cmap("tab10", len(uniq))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=160)
    for ax, emb, title, sil in [
        (axes[0], emb_no_lfp, "No LFP", sil_no_lfp),
        (axes[1], emb_lfp, "With LFP", sil_lfp),
    ]:
        for lb in uniq:
            idx = np.where(np.array(labels) == lb)[0]
            ax.scatter(emb[idx, 0], emb[idx, 1], s=14, alpha=0.8, label=lb, color=cmap(label_to_idx[lb]))
        ax.set_title(f"{title} | silhouette={sil:.4f}")
        ax.set_xlabel("t-SNE dim 1")
        ax.set_ylabel("t-SNE dim 2")
        ax.grid(alpha=0.2)

    handles, legend_labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, legend_labels, loc="center left", bbox_to_anchor=(1.01, 0.5), fontsize=8)
    fig.suptitle("Qwen3.5 Task1: LFP vs No-LFP (same sampled dataset)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 0.86, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset-jsonl", required=True)
    ap.add_argument("--base-model", default="/data/user/hlei573/models/Qwen3.5-9B")
    ap.add_argument("--adapter-no-lfp", required=True)
    ap.add_argument("--adapter-lfp", required=True)
    ap.add_argument("--per-label", type=int, default=24)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-length", type=int, default=4096)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    dataset_jsonl = Path(args.dataset_jsonl)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples, labels = _sample_items(dataset_jsonl, seed=args.seed, per_label=args.per_label)
    if not samples:
        raise RuntimeError("No valid samples collected from dataset.")
    print(f"[INFO] sampled={len(samples)} labels={sorted(set(labels))}")

    feats_no_lfp = _extract_features(
        base_model=args.base_model,
        adapter_dir=args.adapter_no_lfp,
        samples=samples,
        max_length=args.max_length,
    )
    feats_lfp = _extract_features(
        base_model=args.base_model,
        adapter_dir=args.adapter_lfp,
        samples=samples,
        max_length=args.max_length,
    )

    label_set = sorted(set(labels))
    label_to_idx = {k: i for i, k in enumerate(label_set)}
    y = np.array([label_to_idx[x] for x in labels], dtype=np.int64)

    tsne_no_lfp = TSNE(n_components=2, random_state=args.seed, perplexity=min(30, max(5, len(samples) // 6)))
    tsne_lfp = TSNE(n_components=2, random_state=args.seed, perplexity=min(30, max(5, len(samples) // 6)))
    emb_no_lfp = tsne_no_lfp.fit_transform(feats_no_lfp)
    emb_lfp = tsne_lfp.fit_transform(feats_lfp)

    sil_no_lfp = float(silhouette_score(feats_no_lfp, y))
    sil_lfp = float(silhouette_score(feats_lfp, y))

    out_png = out_dir / "tsne_lfp_vs_no_lfp.png"
    _plot(
        labels=labels,
        emb_no_lfp=emb_no_lfp,
        emb_lfp=emb_lfp,
        sil_no_lfp=sil_no_lfp,
        sil_lfp=sil_lfp,
        out_png=out_png,
    )

    out_json = out_dir / "tsne_metrics.json"
    out_json.write_text(
        json.dumps(
            {
                "num_samples": len(samples),
                "labels": label_set,
                "silhouette_no_lfp": sil_no_lfp,
                "silhouette_lfp": sil_lfp,
                "dataset": str(dataset_jsonl),
                "adapter_no_lfp": args.adapter_no_lfp,
                "adapter_lfp": args.adapter_lfp,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[DONE] {out_png}")
    print(f"[DONE] {out_json}")


if __name__ == "__main__":
    main()
