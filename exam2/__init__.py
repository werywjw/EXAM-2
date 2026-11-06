"""Shared utilities for the EXAM² benchmark.

* ``exam2.data``    – dataset I/O, language fields, gold labels, media paths
* ``exam2.metrics`` – answer parsing and accuracy (per audio domain / language)
* ``exam2.gemma3n`` – Gemma3n prompt and audio/image loading (needs PyTorch)
* ``exam2.api``     – Azure OpenAI / Ollama clients for API baselines
"""

from .data import LANGUAGE_NAMES, LANGUAGES, TASKS, gold_index, get_lang_fields, load_json, save_json
from .metrics import parse_prediction, score

__all__ = [
    "LANGUAGES",
    "LANGUAGE_NAMES",
    "TASKS",
    "gold_index",
    "get_lang_fields",
    "load_json",
    "parse_prediction",
    "save_json",
    "score",
]
