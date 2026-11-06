"""Gemma3n input construction shared by training (OmniLoRA) and evaluation.

Keeping the chat format in one place guarantees that the fine-tuned model is
evaluated with exactly the prompt it was trained on (Eq. 1 of the paper:
choice images, then audio, then question and choices).
"""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np
import soundfile as sf
import torch
import torchaudio
from PIL import Image

from .data import audio_path, find_choice_image

BASE_MODEL = "google/gemma-3n-e4b-it"
SAMPLE_RATE = 16_000
MODALITIES = ("audio_image", "audio", "image")

TRAIN_SYSTEM_PROMPT = "You are a helpful assistant."
EVAL_SYSTEM_PROMPT = "You are an expert in multimodal audio understanding."
INSTRUCTION = (
    "Select the SINGLE best answer.\n"
    "Return ONLY the exact choice number.\n"
    "Do not explain. Do not output anything else."
)


def modality_flags(modality: str) -> tuple[bool, bool]:
    """``(use_audio, use_images)`` for ``audio_image`` / ``audio`` / ``image``."""
    if modality not in MODALITIES:
        raise ValueError(f"modality must be one of {MODALITIES}, got {modality!r}")
    return modality in ("audio_image", "audio"), modality in ("audio_image", "image")


def load_audio(path: str | os.PathLike) -> np.ndarray:
    """Load an audio file as a mono float32 waveform at 16 kHz."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)  # (frames, channels)
        wav = torch.from_numpy(data.T.copy())
    except Exception:  # formats libsndfile cannot decode
        wav, sr = torchaudio.load(str(path))
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != SAMPLE_RATE:
        wav = torchaudio.functional.resample(wav, sr, SAMPLE_RATE)
    return wav.squeeze(0).numpy()


def load_item_audio(item: dict, audio_root: str | os.PathLike) -> np.ndarray:
    return load_audio(audio_path(item, audio_root))


def load_choice_images(
    item: dict, image_root: str | os.PathLike, num_choices: int
) -> list[tuple[int, Image.Image]]:
    """``[(k, image), ...]`` for every choice ``k`` (0-based) whose image exists."""
    images = []
    for k in range(num_choices):
        p = find_choice_image(image_root, item["id"], k + 1)
        if p is not None:
            with Image.open(p) as img:
                images.append((k, img.convert("RGB")))
    return images


def build_messages(
    question: str,
    choices: Sequence[str],
    *,
    images: Sequence[tuple[int, Image.Image]] = (),
    audio: np.ndarray | None = None,
    system_prompt: str = EVAL_SYSTEM_PROMPT,
    answer_index: int | None = None,
) -> list[dict]:
    """Chat messages for one multiple-choice question.

    ``images`` are labelled with the (translated) choice they depict. When
    ``answer_index`` is given, the 1-based choice number is appended as the
    assistant turn (training target).
    """
    content: list[dict] = []
    for k, img in images:
        content.append({"type": "text", "text": f"Image {k + 1} ({choices[k]}):"})
        content.append({"type": "image", "image": img})
    if audio is not None:
        content.append({"type": "audio", "audio": audio})

    choices_text = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(choices))
    content.append({
        "type": "text",
        "text": f"Question: {question}\nChoices:\n{choices_text}\n\n{INSTRUCTION}",
    })

    messages = [
        {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
        {"role": "user", "content": content},
    ]
    if answer_index is not None:
        messages.append(
            {"role": "assistant", "content": [{"type": "text", "text": str(answer_index + 1)}]}
        )
    return messages


def cast_masks(inputs: dict) -> dict:
    """Gemma3n expects boolean attention / feature masks and token-type ids."""
    for k, v in inputs.items():
        if v is not None and ("mask" in k or k == "token_type_ids"):
            inputs[k] = v.bool()
    return inputs
