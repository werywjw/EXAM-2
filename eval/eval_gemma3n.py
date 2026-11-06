#!/usr/bin/env python3
"""Evaluate Gemma3n (zero-shot) or Gemma3n-EXAM² on EXAM²-test.

The model is loaded once and evaluated on every requested language. Raw
outputs are stored in a copy of the test set under ``<key>_<lang>`` (the run
resumes automatically if ``--output`` exists) and an accuracy table is printed.

Examples (from the repository root):

    # Gemma3n-EXAM² (LoRA adapter produced by train/train_all.py)
    python eval/eval_gemma3n.py --model lora \
        --checkpoint checkpoints/gemma3n-exam2-audio_image-all

    # zero-shot Gemma3n baseline, audio only, two languages
    python eval/eval_gemma3n.py --model base --modality audio --langs en de
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from transformers import AutoProcessor, Gemma3nForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `exam2` importable
from exam2.data import LANGUAGES, get_lang_fields, load_or_resume, run_predictions  # noqa: E402
from exam2.gemma3n import (  # noqa: E402
    BASE_MODEL,
    EVAL_SYSTEM_PROMPT,
    MODALITIES,
    build_messages,
    cast_masks,
    load_choice_images,
    load_item_audio,
    modality_flags,
)
from exam2.metrics import format_table, score  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=("base", "lora", "merged"), default="lora",
                   help="base = zero-shot Gemma3n; lora = base + adapter; merged = merged checkpoint")
    p.add_argument("--checkpoint", help="LoRA adapter dir (--model lora) or merged model dir (--model merged)")
    p.add_argument("--base-model", default=BASE_MODEL)
    p.add_argument("--modality", choices=MODALITIES, default="audio_image")
    p.add_argument("--langs", nargs="+", choices=LANGUAGES, default=list(LANGUAGES))
    p.add_argument("--data", default="data/test/EXAM^2-test.json")
    p.add_argument("--audio-root", default="data", help="root that `audio_id` paths are relative to")
    p.add_argument("--image-root", default="data/test-mini-images", help="folder with <id>_<k>.png images")
    p.add_argument("--output", help="default: results/gemma3n-<model>_<modality>.json")
    p.add_argument("--key", help="prediction field prefix (default: gemma3n-<model>_<modality>)")
    p.add_argument("--limit", type=int, help="evaluate only the first N items (debugging)")
    p.add_argument("--save-every", type=int, default=50)
    args = p.parse_args()
    if args.model != "base" and not args.checkpoint:
        p.error(f"--checkpoint is required for --model {args.model}")
    return args


def load_model(args):
    path = args.checkpoint if args.model == "merged" else args.base_model
    model = Gemma3nForConditionalGeneration.from_pretrained(
        path, torch_dtype=torch.bfloat16, device_map="auto",
    )
    if args.model == "lora":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.checkpoint)
    return model.eval()


def main():
    args = parse_args()
    use_audio, use_images = modality_flags(args.modality)
    name = f"gemma3n-{args.model}_{args.modality}"
    key = args.key or name
    output = args.output or f"results/{name}{f'_first{args.limit}' if args.limit else ''}.json"

    items = load_or_resume(args.data, output)
    if args.limit:
        items = items[: args.limit]

    print(f"Loading {args.model} model ({args.checkpoint or args.base_model})")
    processor = AutoProcessor.from_pretrained(args.base_model)
    model = load_model(args)

    def predict(item: dict, lang: str) -> str:
        question, choices, _ = get_lang_fields(item, lang)
        images = load_choice_images(item, args.image_root, len(choices)) if use_images else ()
        audio = load_item_audio(item, args.audio_root) if use_audio else None
        messages = build_messages(question, choices, images=images, audio=audio,
                                  system_prompt=EVAL_SYSTEM_PROMPT)
        inputs = processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=True, return_tensors="pt",
        )
        inputs = {k: v.to(model.device) for k, v in cast_masks(dict(inputs)).items()}
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=5, do_sample=False,
                                 temperature=None, top_p=None, top_k=None)
        return processor.decode(out[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()

    rows = []
    for lang in args.langs:
        field = f"{key}_{lang}"
        run_predictions(items, field, lambda it, lang=lang: predict(it, lang), output,
                        save_every=args.save_every, desc=f"{name} [{lang}]")
        rows.append((field, lang, score(items, field, lang, style="index")))

    print("\n" + format_table(rows))
    print(f"\nPredictions saved to {output}")


if __name__ == "__main__":
    main()
