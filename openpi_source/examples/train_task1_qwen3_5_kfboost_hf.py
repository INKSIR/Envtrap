#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import io
import json
import logging
import os
import random
import importlib.metadata
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import (
    AutoConfig,
    AutoProcessor,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

from qwen_vl_utils import process_vision_info


LOG = logging.getLogger("train_task1_qwen3_5_kfboost_hf")


def _resolve_model_cls(model_id: str):
    config = AutoConfig.from_pretrained(model_id, trust_remote_code=True)
    model_type = str(getattr(config, "model_type", "")).lower()
    has_vision = hasattr(config, "vision_config") or hasattr(config, "visual")

    if has_vision or "vl" in model_type or "vision" in model_type:
        try:
            from transformers import AutoModelForImageTextToText as model_cls
        except ImportError:
            from transformers import AutoModelForVision2Seq as model_cls
        return model_cls

    try:
        from transformers import Qwen3_5ForConditionalGeneration as model_cls
    except ImportError:
        from transformers import AutoModelForCausalLM as model_cls
    return model_cls


def _decode_data_url_image(data_url: str) -> Image.Image:
    if "," not in data_url:
        raise ValueError("invalid data url image")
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

        if not isinstance(content, str):
            raise TypeError(f"unsupported content type: {type(content)!r}")

        parts = content.split("<image>")
        mm_content: list[dict[str, Any]] = []
        for i, part in enumerate(parts):
            if part:
                mm_content.append({"type": "text", "text": part})
            if i < len(parts) - 1:
                if image_idx >= len(decoded_images):
                    raise ValueError("not enough images for <image> placeholders")
                mm_content.append({"type": "image", "image": decoded_images[image_idx]})
                image_idx += 1

        if not mm_content:
            mm_content = [{"type": "text", "text": ""}]
        result.append({"role": role, "content": mm_content})

    if image_idx != len(decoded_images):
        raise ValueError(
            f"unused images remain: used={image_idx}, total={len(decoded_images)}, qid={sample.get('qid')}"
        )
    return result


class JsonlOffsetDataset(Dataset):
    def __init__(self, path: str, offsets: list[int]):
        self.path = path
        self.offsets = offsets

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        offset = self.offsets[idx]
        with open(self.path, "r", encoding="utf-8") as f:
            f.seek(offset)
            return json.loads(f.readline())


def _load_offsets(path: str) -> list[int]:
    offsets: list[int] = []
    with open(path, "r", encoding="utf-8") as f:
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            if line.strip():
                offsets.append(pos)
    return offsets


@dataclass
class BatchFeatures:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    labels: torch.Tensor
    num_images: torch.Tensor
    pixel_values: torch.Tensor | None = None
    image_grid_thw: torch.Tensor | None = None

    def to_dict(self) -> dict[str, torch.Tensor]:
        out = {
            "input_ids": self.input_ids,
            "attention_mask": self.attention_mask,
            "labels": self.labels,
            "num_images": self.num_images,
        }
        if self.pixel_values is not None:
            out["pixel_values"] = self.pixel_values
        if self.image_grid_thw is not None:
            out["image_grid_thw"] = self.image_grid_thw
        return out


class Task1Collator:
    def __init__(self, processor, max_length: int):
        self.processor = processor
        self.pad_token_id = processor.tokenizer.pad_token_id
        self.max_length = max_length
        self._debug_logged = 0

    def _encode_one(self, sample: dict[str, Any]) -> dict[str, torch.Tensor]:
        messages = _build_multimodal_messages(sample)
        prompt_messages = messages[:-1]

        full_text = _apply_chat_template(self.processor.tokenizer, messages, add_generation_prompt=False)
        prompt_text = _apply_chat_template(self.processor.tokenizer, prompt_messages, add_generation_prompt=True)

        image_inputs, video_inputs = process_vision_info(messages)

        full_inputs = self.processor(
            text=[full_text],
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=self.max_length,
        )
        prompt_inputs = self.processor(
            text=[prompt_text],
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=self.max_length,
        )

        labels = full_inputs["input_ids"].clone()
        prompt_len = prompt_inputs["input_ids"].shape[1]
        labels[:, :prompt_len] = -100
        labels[labels == self.pad_token_id] = -100

        encoded = {
            "input_ids": full_inputs["input_ids"][0],
            "attention_mask": full_inputs["attention_mask"][0],
            "labels": labels[0],
            "num_images": torch.tensor(len(sample.get("images", [])), dtype=torch.long),
        }
        if "pixel_values" in full_inputs:
            encoded["pixel_values"] = full_inputs["pixel_values"]
        if "image_grid_thw" in full_inputs:
            encoded["image_grid_thw"] = full_inputs["image_grid_thw"]

        if self._debug_logged < 2:
            LOG.info(
                "collator_debug qid=%s num_images=%d input_ids=%s pixel_values=%s image_grid_thw=%s",
                sample.get("qid"),
                len(sample.get("images", [])),
                tuple(full_inputs["input_ids"].shape),
                tuple(full_inputs["pixel_values"].shape) if "pixel_values" in full_inputs else None,
                tuple(full_inputs["image_grid_thw"].shape) if "image_grid_thw" in full_inputs else None,
            )
            self._debug_logged += 1
        return encoded

    def __call__(self, features: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        encoded = [self._encode_one(sample) for sample in features]
        pad_id = self.pad_token_id

        input_ids = pad_sequence([x["input_ids"] for x in encoded], batch_first=True, padding_value=pad_id)
        attention_mask = pad_sequence([x["attention_mask"] for x in encoded], batch_first=True, padding_value=0)
        labels = pad_sequence([x["labels"] for x in encoded], batch_first=True, padding_value=-100)
        num_images = torch.stack([x["num_images"] for x in encoded], dim=0)

        pixel_values = None
        if "pixel_values" in encoded[0]:
            pixel_values = torch.cat([x["pixel_values"] for x in encoded], dim=0)

        image_grid_thw = None
        if "image_grid_thw" in encoded[0]:
            image_grid_thw = torch.cat([x["image_grid_thw"] for x in encoded], dim=0)

        return BatchFeatures(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            num_images=num_images,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
        ).to_dict()


def _resolve_lfp_model(model):
    candidates = [model]
    get_base_model = getattr(model, "get_base_model", None)
    if callable(get_base_model):
        try:
            candidates.append(get_base_model())
        except Exception:
            pass
    candidates.extend(
        [
            getattr(model, "base_model", None),
            getattr(getattr(model, "base_model", None), "model", None),
            getattr(model, "model", None),
        ]
    )
    seen = set()
    for candidate in candidates:
        if candidate is None or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        if hasattr(candidate, "get_image_features") and hasattr(candidate, "config"):
            return candidate
    raise TypeError(f"unable to resolve multimodal base model from {type(model)!r}")


def _init_lfp_head(model) -> None:
    lfp_model = _resolve_lfp_model(model)
    hidden_size = getattr(getattr(lfp_model.config, "text_config", None), "hidden_size", None)
    if hidden_size is None:
        hidden_size = getattr(lfp_model.config, "hidden_size", None)
    if hidden_size is None:
        raise ValueError("unable to infer hidden size for lfp head")

    if getattr(lfp_model, "lfp_head", None) is not None:
        return

    param = next(lfp_model.parameters())
    lfp_model.lfp_head = nn.Sequential(
        nn.Linear(hidden_size, hidden_size),
        nn.GELU(),
        nn.Linear(hidden_size, hidden_size),
    ).to(device=param.device, dtype=param.dtype)


class Task1LfpTrainer(Trainer):
    def __init__(self, *args, lfp_enabled: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.lfp_enabled = lfp_enabled
        self._last_aux_logs: dict[str, float] = {}

    def _compute_lfp_losses(self, model, inputs, outputs):
        if not self.lfp_enabled:
            return None, None

        pixel_values = inputs.get("pixel_values")
        image_grid_thw = inputs.get("image_grid_thw")
        num_images = inputs.get("num_images")
        if pixel_values is None or image_grid_thw is None or num_images is None:
            return None, None

        if int(num_images.sum().item()) < 2:
            return None, None

        lfp_model = _resolve_lfp_model(model)
        image_token_id = getattr(lfp_model.config, "image_token_id", None)
        if image_token_id is None:
            return None, None

        with torch.no_grad():
            image_outputs = lfp_model.get_image_features(
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                return_dict=True,
            )
            target_image_features = list(image_outputs.pooler_output)

        last_hidden = outputs.hidden_states[-1]
        image_mask = inputs["input_ids"] == image_token_id
        pred_image_tokens = last_hidden[image_mask]

        token_counts = [feat.shape[0] for feat in target_image_features]
        total_image_tokens = sum(token_counts)
        if pred_image_tokens.shape[0] != total_image_tokens:
            raise ValueError(
                f"lfp token mismatch: predicted={pred_image_tokens.shape[0]} target={total_image_tokens}"
            )

        pred_image_features = list(torch.split(pred_image_tokens, token_counts, dim=0))
        mse_terms = []
        cosine_terms = []
        image_offset = 0

        for sample_num_images in num_images.tolist():
            sample_pred_features = pred_image_features[image_offset : image_offset + sample_num_images]
            sample_target_features = target_image_features[image_offset : image_offset + sample_num_images]
            image_offset += sample_num_images

            for cur_pred_tokens, next_tgt_tokens in zip(sample_pred_features[:-1], sample_target_features[1:]):
                head_dtype = next(lfp_model.lfp_head.parameters()).dtype
                predicted_next = lfp_model.lfp_head(cur_pred_tokens.to(head_dtype))
                target_next = next_tgt_tokens.detach().to(predicted_next.device, predicted_next.dtype)
                if predicted_next.shape[0] != target_next.shape[0]:
                    n = min(predicted_next.shape[0], target_next.shape[0])
                    predicted_next = predicted_next[:n]
                    target_next = target_next[:n]

                mse_terms.append(F.mse_loss(predicted_next.float(), target_next.float()))
                cosine_terms.append(
                    1.0 - F.cosine_similarity(predicted_next.float(), target_next.float(), dim=-1).mean()
                )

        if not mse_terms:
            return None, None

        return torch.stack(mse_terms).mean(), torch.stack(cosine_terms).mean()

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        num_images = inputs.pop("num_images", None)
        model_inputs = dict(inputs)
        if num_images is not None:
            model_inputs["num_images"] = num_images

        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            labels=inputs["labels"],
            pixel_values=inputs.get("pixel_values"),
            image_grid_thw=inputs.get("image_grid_thw"),
            output_hidden_states=self.lfp_enabled,
            return_dict=True,
        )
        ce_loss = outputs.loss
        total_loss = ce_loss
        self._last_aux_logs = {}

        if self.lfp_enabled:
            mse_loss, cosine_loss = self._compute_lfp_losses(model, model_inputs, outputs)
            if mse_loss is not None and cosine_loss is not None:
                lfp_model = _resolve_lfp_model(model)
                mse_weight = float(getattr(lfp_model.config, "lfp_mse_loss_weight", 0.0))
                cosine_weight = float(getattr(lfp_model.config, "lfp_cosine_loss_weight", 0.0))
                total_loss = total_loss + mse_weight * mse_loss + cosine_weight * cosine_loss
                self._last_aux_logs = {
                    "ce_loss": round(float(ce_loss.detach().cpu()), 4),
                    "lfp_mse_loss": round(float(mse_loss.detach().cpu()), 4),
                    "lfp_cosine_loss": round(float(cosine_loss.detach().cpu()), 4),
                }

        return (total_loss, outputs) if return_outputs else total_loss

    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        if self._last_aux_logs and "loss" in logs:
            logs = {**logs, **self._last_aux_logs}
        super().log(logs, start_time=start_time)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--dataset",
        default="/data/user/hlei573/openpi_inference/datasets/task1_long_horizon_kfboost_768x432_seed100_109_20260318_070013/swift_compiled_data.jsonl",
    )
    p.add_argument("--model", default="/data/user/hlei573/models/Qwen3.5-9B")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval_ratio", type=float, default=0.05)
    p.add_argument("--num_train_epochs", type=float, default=10.0)
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--per_device_eval_batch_size", type=int, default=1)
    p.add_argument("--gradient_accumulation_steps", type=int, default=8)
    p.add_argument("--learning_rate", type=float, default=1e-4)
    p.add_argument("--logging_steps", type=int, default=5)
    p.add_argument("--save_steps", type=int, default=50)
    p.add_argument("--eval_steps", type=int, default=20)
    p.add_argument("--max_length", type=int, default=4096)
    p.add_argument("--dataloader_num_workers", type=int, default=4)
    p.add_argument("--lora_rank", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=16)
    p.add_argument("--lora_dropout", type=float, default=0.05)
    p.add_argument("--save_total_limit", type=int, default=2)
    p.add_argument("--max_train_samples", type=int, default=0)
    p.add_argument("--max_eval_samples", type=int, default=0)
    p.add_argument("--lfp_head", action="store_true")
    p.add_argument("--lfp_mse_loss_weight", type=float, default=0.1)
    p.add_argument("--lfp_cosine_loss_weight", type=float, default=0.1)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")

    os.makedirs(args.output_dir, exist_ok=True)
    LOG.info("dataset=%s", args.dataset)
    LOG.info("model=%s", args.model)
    LOG.info("output_dir=%s", args.output_dir)

    offsets = _load_offsets(args.dataset)
    rng = random.Random(args.seed)
    rng.shuffle(offsets)

    if args.max_train_samples > 0:
        offsets = offsets[: args.max_train_samples]

    eval_size = max(1, int(len(offsets) * args.eval_ratio))
    if len(offsets) <= eval_size:
        raise ValueError("dataset too small after max_train_samples")

    eval_offsets = offsets[:eval_size]
    train_offsets = offsets[eval_size:]

    if args.max_eval_samples > 0:
        eval_offsets = eval_offsets[: args.max_eval_samples]

    LOG.info("train_samples=%d eval_samples=%d", len(train_offsets), len(eval_offsets))

    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)

    quant_config = None
    model_load_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": torch.bfloat16,
        "device_map": "auto",
    }
    try:
        importlib.metadata.version("bitsandbytes")
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model_load_kwargs["quantization_config"] = quant_config
        LOG.info("bitsandbytes detected: using 4-bit load")
    except importlib.metadata.PackageNotFoundError:
        LOG.info("bitsandbytes not installed: using bf16 load")

    model_cls = _resolve_model_cls(args.model)
    LOG.info("resolved_model_cls=%s", getattr(model_cls, "__name__", str(model_cls)))
    model = model_cls.from_pretrained(args.model, **model_load_kwargs)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    if quant_config is not None:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    lfp_model = _resolve_lfp_model(model)
    lfp_model.config.lfp_head = args.lfp_head
    lfp_model.config.lfp_mse_loss_weight = args.lfp_mse_loss_weight
    lfp_model.config.lfp_cosine_loss_weight = args.lfp_cosine_loss_weight
    if args.lfp_head:
        _init_lfp_head(model)
    model.print_trainable_parameters()

    collator = Task1Collator(processor, max_length=args.max_length)
    train_dataset = JsonlOffsetDataset(args.dataset, train_offsets)
    eval_dataset = JsonlOffsetDataset(args.dataset, eval_offsets)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        bf16=True,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_eval_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=0.1,
        logging_steps=args.logging_steps,
        eval_steps=args.eval_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        eval_strategy="steps",
        save_strategy="steps",
        remove_unused_columns=False,
        dataloader_num_workers=args.dataloader_num_workers,
        dataloader_pin_memory=False,
        report_to=[],
        max_grad_norm=1.0,
        gradient_checkpointing=True,
        warmup_ratio=0.03,
        lr_scheduler_type="cosine",
        logging_first_step=True,
        seed=args.seed,
        data_seed=args.seed,
    )

    trainer = Task1LfpTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        processing_class=processor.tokenizer,
        lfp_enabled=args.lfp_head,
    )

    trainer.train()
    trainer.save_model(args.output_dir)
    if args.lfp_head:
        torch.save(lfp_model.lfp_head.state_dict(), os.path.join(args.output_dir, "lfp_head.pt"))
        with open(os.path.join(args.output_dir, "lfp_config.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "lfp_head": True,
                    "lfp_mse_loss_weight": args.lfp_mse_loss_weight,
                    "lfp_cosine_loss_weight": args.lfp_cosine_loss_weight,
                },
                f,
                indent=2,
            )
    processor.save_pretrained(args.output_dir)


if __name__ == "__main__":
    main()
