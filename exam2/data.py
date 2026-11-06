"""Dataset access helpers for EXAM² (pure Python, no heavy dependencies)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Callable, Iterable

from tqdm import tqdm

LANGUAGES = ("en", "de", "es", "ja", "ms", "zh")
LANGUAGE_NAMES = {
    "en": "English",
    "de": "German",
    "es": "Spanish",
    "ja": "Japanese",
    "ms": "Malay",
    "zh": "Chinese",
}
TASKS = ("speech", "sound", "music")

# Per-choice images are stored as ``<image_root>/<id>_<k><ext>`` (k is 1-based).
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp", "")

# Placeholder predictions written when a request fails; retried on resume.
ERROR = "ERROR"


# ─── JSON I/O ────────────────────────────────────────────────────────────────
def load_json(path: str | os.PathLike):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_json(data, path: str | os.PathLike) -> None:
    """Write JSON atomically so an interrupted run never corrupts the file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


def load_or_resume(data_path: str | os.PathLike, output_path: str | os.PathLike) -> list:
    """Load ``output_path`` if it exists (to resume a run), else ``data_path``."""
    if Path(output_path).exists():
        print(f"Resuming from {output_path}")
        return load_json(output_path)
    return load_json(data_path)


# ─── Item fields ─────────────────────────────────────────────────────────────
def get_lang_fields(item: dict, lang: str) -> tuple[str, list[str], str]:
    """Return ``(question, choices, answer)`` of ``item`` in language ``lang``.

    Falls back to English when the translation is missing or does not have the
    same number of choices as the English original (choice *k* must always
    correspond to image *k*).
    """
    if lang != "en":
        q = item.get(f"question_{lang}")
        c = item.get(f"choices_{lang}")
        a = item.get(f"answer_{lang}")
        if q and c and a is not None and len(c) == len(item["choices"]):
            return q, c, a
    return item["question"], item["choices"], item["answer"]


def gold_index(item: dict) -> int:
    """0-based index of the correct choice, or -1 if it cannot be determined.

    Choice order is identical across languages, so the position of the English
    answer is the language-independent ground truth. Using it (instead of
    matching ``answer_<lang>`` against ``choices_<lang>``) makes training and
    scoring robust to the few translations whose answer string does not match
    any translated choice.
    """
    choices, answer = item["choices"], item["answer"]
    if answer in choices:
        return choices.index(answer)
    folded = [c.strip().casefold() for c in choices]
    if answer.strip().casefold() in folded:
        return folded.index(answer.strip().casefold())
    try:
        k = int(item.get("answer_id")) - 1
    except (TypeError, ValueError):
        return -1
    return k if 0 <= k < len(choices) else -1


def get_task(item: dict) -> str:
    """Audio domain of an item: ``speech`` / ``sound`` / ``music`` (or ``mix-*``)."""
    task = item.get("task") or item.get("modality") or "unknown"
    if isinstance(task, list):
        task = task[0] if task else "unknown"
    return str(task)


# ─── Media paths ─────────────────────────────────────────────────────────────
def audio_path(item: dict, audio_root: str | os.PathLike) -> Path:
    """Absolute path of an item's audio (``audio_id`` is relative to ``audio_root``)."""
    return Path(audio_root) / item["audio_id"]  # pathlib drops a leading "./"


def find_choice_image(image_root: str | os.PathLike, item_id: str, k: int) -> Path | None:
    """Path of the image for choice ``k`` (1-based) of ``item_id``, or ``None``."""
    base = Path(image_root) / f"{item_id}_{k}"
    for ext in IMAGE_EXTENSIONS:
        p = Path(str(base) + ext)
        if p.is_file():
            return p
    return None


# ─── Prediction loop ─────────────────────────────────────────────────────────
def run_predictions(
    items: list[dict],
    key: str,
    predict: Callable[[dict], str],
    output_path: str | os.PathLike,
    save_every: int = 10,
    desc: str | None = None,
) -> list[dict]:
    """Store ``predict(item)`` under ``item[key]`` for every item, resumably.

    Items that already hold a prediction are skipped, except failed ones
    (``"ERROR"``), which are retried. Progress is saved every ``save_every``
    items so long API runs can be interrupted safely.
    """
    todo = [it for it in items if it.get(key) in (None, ERROR)]
    if not todo:
        print(f"[{key}] all {len(items)} items already done")
        return items

    for i, item in enumerate(tqdm(todo, desc=desc or key, unit="q"), start=1):
        try:
            item[key] = predict(item)
        except Exception as e:  # keep going; the item is retried on resume
            item[key] = ERROR
            tqdm.write(f"[{key}] {item.get('id')}: {type(e).__name__}: {str(e)[:200]}")
        if i % save_every == 0:
            save_json(items, output_path)

    save_json(items, output_path)
    return items


def prediction_keys(items: Iterable[dict], key: str, lang: str | None = None) -> list[tuple[str, str]]:
    """Resolve ``key`` to the ``[(lang, field), ...]`` pairs present in ``items``.

    ``key`` is either a prefix whose per-language fields are ``<key>_<lang>``
    (e.g. ``gpt4o`` -> ``gpt4o_de``, ``gpt4o_ja``, ...) or an exact field name.
    For an exact field the language is ``lang``, else inferred from a
    ``_<lang>`` suffix, else English.
    """
    fields = set().union(*(it.keys() for it in items))
    per_lang = [(l, f"{key}_{l}") for l in LANGUAGES if f"{key}_{l}" in fields]
    if per_lang:
        return per_lang
    if key in fields:
        suffix = key.rsplit("_", 1)[-1]
        return [(lang or (suffix if suffix in LANGUAGES else "en"), key)]
    return []
