#!/usr/bin/env python3
"""Fine-tune Gemma3n-E4B on EXAM²-train with (Omni)LoRA -> Gemma3n-EXAM².

With ``--language all`` (default) every training item is rendered in a
language sampled uniformly from {EN, DE, ES, JA, MS, ZH} each time it is drawn,
i.e. once per epoch -- the OmniLoRA objective of Eq. (3) in the paper. The loss
is the cross-entropy of the single answer digit (Eq. 2).

Example (from the repository root):

    python train/train_all.py \
        --train-json "data/train/EXAM^2-train.json" \
        --audio-root data --image-root data/train-images \
        --modality audio_image --language all

Writes the LoRA adapter to ``<output-dir>-<modality>-<language>`` and the
merged stand-alone model to ``<output-dir>-<modality>-<language>-merged``.
"""

from __future__ import annotations

import argparse
import random
import sys
from functools import partial
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from transformers import AutoProcessor, Gemma3nForConditionalGeneration, Trainer, TrainingArguments, set_seed

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `exam2` importable
from exam2.data import LANGUAGES, get_lang_fields, gold_index, load_json  # noqa: E402
from exam2.gemma3n import (  # noqa: E402
    BASE_MODEL,
    MODALITIES,
    TRAIN_SYSTEM_PROMPT,
    build_messages,
    cast_masks,
    load_choice_images,
    load_item_audio,
    modality_flags,
)

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


# ─── Dataset ─────────────────────────────────────────────────────────────────
class EXAM2Dataset(Dataset):
    """EXAM² multiple-choice items rendered as Gemma3n chat examples.

    Args:
        modality: ``audio_image`` | ``audio`` | ``image``.
        language: a language code, or ``all`` to sample one per item and epoch.
    """

    def __init__(self, json_path, audio_root, image_root, processor,
                 modality: str = "audio_image", language: str = "all"):
        self.use_audio, self.use_images = modality_flags(modality)
        if language != "all" and language not in LANGUAGES:
            raise ValueError(f"language must be 'all' or one of {LANGUAGES}, got {language!r}")
        self.language = language
        self.audio_root = audio_root
        self.image_root = image_root
        self.processor = processor

        data = load_json(json_path)
        self.data = [it for it in data if gold_index(it) >= 0]
        if len(self.data) < len(data):
            print(f"Skipped {len(data) - len(self.data)} items without a valid answer")

        tok = processor.tokenizer
        self.answer_ids = {
            k: tok(str(k + 1), add_special_tokens=False).input_ids for k in range(10)
        }

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        lang = random.choice(LANGUAGES) if self.language == "all" else self.language
        question, choices, _ = get_lang_fields(item, lang)
        answer = gold_index(item)  # language-independent choice position

        # Images are language-agnostic; their labels use the translated choices.
        images = load_choice_images(item, self.image_root, len(choices)) if self.use_images else ()
        audio = load_item_audio(item, self.audio_root) if self.use_audio else None
        messages = build_messages(
            question, choices, images=images, audio=audio,
            system_prompt=TRAIN_SYSTEM_PROMPT, answer_index=answer,
        )
        inputs = self.processor.apply_chat_template(
            messages, add_generation_prompt=False, tokenize=True,
            return_dict=True, return_tensors="pt",
        )
        inputs = cast_masks(dict(inputs))

        input_ids = inputs["input_ids"].squeeze(0)
        inputs["labels"] = self._answer_labels(input_ids, self.answer_ids[answer])

        out = {}
        for k, v in inputs.items():
            if v is None:
                continue
            if k == "pixel_values":  # keep (num_images, C, H, W) even for a single image
                out[k] = v.squeeze(0) if v.dim() == 5 else v
            else:
                out[k] = v.squeeze(0)
        return out

    @staticmethod
    def _answer_labels(input_ids: torch.Tensor, answer_ids: list[int]) -> torch.Tensor:
        """Supervise only the answer digit (plus the end-of-turn token after it)."""
        labels = torch.full_like(input_ids, -100)
        n, ids = len(answer_ids), input_ids.tolist()
        for pos in range(len(ids) - n, -1, -1):  # last occurrence = assistant turn
            if ids[pos:pos + n] == answer_ids:
                end = min(pos + n + 1, len(ids))
                labels[pos:end] = input_ids[pos:end]
                return labels
        labels[-2:] = input_ids[-2:]
        return labels


# ─── Collator ────────────────────────────────────────────────────────────────
def _pad_time(tensors: list[torch.Tensor], dtype=None) -> torch.Tensor:
    """Right-pad variable-length tensors along dim 0 with zeros."""
    return pad_sequence(tensors, batch_first=True, padding_value=0).to(dtype or tensors[0].dtype)


def collate_fn(batch: list[dict], pad_token_id: int) -> dict:
    result = {
        "input_ids": pad_sequence([b["input_ids"] for b in batch], batch_first=True,
                                  padding_value=pad_token_id),
        "attention_mask": pad_sequence([b["attention_mask"] for b in batch], batch_first=True,
                                       padding_value=0),
        "labels": pad_sequence([b["labels"] for b in batch], batch_first=True, padding_value=-100),
    }
    if "token_type_ids" in batch[0]:
        result["token_type_ids"] = _pad_time([b["token_type_ids"] for b in batch], torch.bool)
    if "input_features" in batch[0]:
        result["input_features"] = _pad_time([b["input_features"].float() for b in batch])
    if "input_features_mask" in batch[0]:
        result["input_features_mask"] = _pad_time([b["input_features_mask"] for b in batch], torch.bool)
    if "pixel_values" in batch[0]:
        result["pixel_values"] = torch.cat([b["pixel_values"] for b in batch], dim=0)
    return result


# ─── Main ────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = p.add_argument_group("data")
    g.add_argument("--train-json", default="data/train/EXAM^2-train.json")
    g.add_argument("--audio-root", default="data", help="root that `audio_id` paths are relative to")
    g.add_argument("--image-root", default="data/train-images", help="folder with <id>_<k>.png images")
    g.add_argument("--modality", choices=MODALITIES, default="audio_image")
    g.add_argument("--language", choices=("all", *LANGUAGES), default="all",
                   help="'all' = OmniLoRA (uniformly sampled language per item and epoch)")

    g = p.add_argument_group("model")
    g.add_argument("--base-model", default=BASE_MODEL)
    g.add_argument("--output-dir", default="checkpoints/gemma3n-exam2")
    g.add_argument("--lora-r", type=int, default=16)
    g.add_argument("--lora-alpha", type=int, default=32)
    g.add_argument("--lora-dropout", type=float, default=0.05)
    g.add_argument("--no-merge", action="store_true", help="skip saving the merged model")

    g = p.add_argument_group("optimisation")
    g.add_argument("--epochs", type=float, default=6)
    g.add_argument("--learning-rate", type=float, default=2e-4)
    g.add_argument("--batch-size", type=int, default=1, help="per-device batch size")
    g.add_argument("--grad-accum", type=int, default=8)
    g.add_argument("--num-workers", type=int, default=2)
    g.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def sanity_check(dataset: EXAM2Dataset, processor, pad_token_id: int) -> None:
    """Fail fast if the answer token is not supervised."""
    sample = dataset[0]
    supervised = sample["labels"][sample["labels"] != -100]
    print(f"input_ids: {tuple(sample['input_ids'].shape)} | supervised tokens: "
          f"{supervised.tolist()} -> {processor.tokenizer.decode(supervised)!r}")
    if supervised.numel() == 0:
        raise RuntimeError("No supervised tokens in sample 0 -- check the chat template.")
    batch = collate_fn([dataset[0], dataset[min(1, len(dataset) - 1)]], pad_token_id)
    for k, v in batch.items():
        print(f"  {k:<20} {tuple(v.shape)} {v.dtype}")


def main():
    args = parse_args()
    set_seed(args.seed)
    run_dir = f"{args.output_dir}-{args.modality}-{args.language}"

    processor = AutoProcessor.from_pretrained(args.base_model)
    model = Gemma3nForConditionalGeneration.from_pretrained(
        args.base_model, device_map="auto", torch_dtype=torch.bfloat16,
    )
    model.enable_input_require_grads()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
        bias="none", task_type=TaskType.CAUSAL_LM, target_modules=LORA_TARGETS,
    ))
    model.print_trainable_parameters()

    print(f"\n>>> modality={args.modality!r} | language={args.language!r} | output={run_dir}\n")
    dataset = EXAM2Dataset(
        args.train_json, args.audio_root, args.image_root, processor,
        modality=args.modality, language=args.language,
    )
    print(f"Training items: {len(dataset)}")
    pad_token_id = processor.tokenizer.pad_token_id
    sanity_check(dataset, processor, pad_token_id)

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=run_dir,
            per_device_train_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            bf16=True,
            logging_steps=10,
            save_strategy="epoch",
            save_total_limit=2,
            remove_unused_columns=False,
            dataloader_num_workers=args.num_workers,
            report_to="none",
            seed=args.seed,
        ),
        train_dataset=dataset,
        data_collator=partial(collate_fn, pad_token_id=pad_token_id),
    )
    trainer.train()

    model.save_pretrained(run_dir)
    processor.save_pretrained(run_dir)
    print(f"LoRA adapter saved to {run_dir}")

    if not args.no_merge:
        merged_dir = f"{run_dir}-merged"
        model.merge_and_unload().save_pretrained(merged_dir, safe_serialization=True)
        processor.save_pretrained(merged_dir)
        print(f"Merged model saved to {merged_dir}")


if __name__ == "__main__":
    main()
