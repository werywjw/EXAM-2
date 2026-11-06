"""Answer parsing and accuracy computation for EXAM²."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict

from .data import TASKS, get_lang_fields, get_task, gold_index

# "2. foo", "(2) foo", "B) foo", "Choice 2: foo", "选项2" ...
_LABEL = re.compile(
    r"^\s*(?:\(?\s*(?P<num>[1-9])\s*[\).:：、]|\(?(?P<let>[A-Ha-h])\s*[\).:：]|"
    r"(?:choice|option|answer)\s*(?P<word>[1-9]))\s*",
    re.IGNORECASE,
)
_STRIP = " \t\n\r\"'`*“”‘’「」『』.。,，!！?？;；:："


def normalize(text: str) -> str:
    """Case-fold, unify Unicode width and drop surrounding quotes/punctuation."""
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return " ".join(text.split()).strip(_STRIP)


ANSWER_FORMATS = ("auto", "text", "index")


def parse_prediction(pred, choices: list[str], *alt_choices: list[str], style: str = "text") -> int:
    """Map a raw model output to a 0-based choice index (-1 if unparseable).

    ``style`` is the answer format the model was asked for: ``"index"`` (the
    choice *number*, e.g. Gemma3n) or ``"text"`` (the choice *text*, API and
    cascaded models). It only matters when choices are themselves numbers,
    e.g. ``["2", "4", "5", "3"]``. Matching order:

    1. ``index``: a bare number ``1..K``; ``text``: the exact (normalised)
       text of a choice in ``choices`` or any ``alt_choices`` (e.g. English,
       in case a model answers in English) -- then the other of the two;
    2. a leading label such as ``"2. ..."``, ``"B) ..."`` or ``"Choice 2"``;
    3. the longest choice contained in the output (must be unique), or the
       single choice that contains the output;
    4. the first digit ``1..K`` anywhere in the output.
    """
    if pred is None:
        return -1
    raw = str(pred).strip()
    k = len(choices)
    if not raw or k == 0:
        return -1

    text = normalize(raw)
    options = [[normalize(c) for c in opts] for opts in (choices, *alt_choices) if len(opts) == k]

    def as_number() -> int | None:
        if text.isdigit():
            return int(text) - 1 if 1 <= int(text) <= k else -1
        return None

    def as_text() -> int | None:
        for opts in options:
            if text in opts:
                return opts.index(text)
        return None

    for match in ((as_number, as_text) if style == "index" else (as_text, as_number)):
        idx = match()
        if idx is not None:
            return idx

    m = _LABEL.match(raw)
    if m:
        rest = normalize(raw[m.end():])
        for opts in options:
            if rest and rest in opts:
                return opts.index(rest)
        if m.group("let"):
            n = ord(m.group("let").lower()) - ord("a") + 1
        else:
            n = int(m.group("num") or m.group("word"))
        if 1 <= n <= k:
            return n - 1

    for opts in options:
        inside = [(len(c), i) for i, c in enumerate(opts) if c and c in text]
        if inside:
            inside.sort(reverse=True)
            if len(inside) == 1 or inside[0][0] > inside[1][0]:
                return inside[0][1]
        if len(text) >= 3:
            around = [i for i, c in enumerate(opts) if text in c]
            if len(around) == 1:
                return around[0]

    for ch in text:
        if ch.isdigit() and 1 <= int(ch) <= k:
            return int(ch) - 1
    return -1


def detect_style(predictions: list) -> str:
    """``"index"`` if (almost) all outputs are bare numbers, else ``"text"``."""
    preds = [normalize(p) for p in predictions if p is not None]
    if not preds:
        return "text"
    return "index" if sum(p.isdigit() for p in preds) >= 0.9 * len(preds) else "text"


def score(items: list[dict], key: str, lang: str = "en", style: str = "auto") -> dict:
    """Accuracy (%) of the predictions stored under ``item[key]``.

    Returns per-task accuracies, the paper's ``avg`` (unweighted mean over the
    audio domains, as in Tables 3–5), the micro ``overall`` accuracy, and the
    number of scored / unparseable items. Items without the key are skipped.
    ``style`` is the answer format (see :func:`parse_prediction`); ``auto``
    detects it from the predictions.
    """
    scored = [it for it in items if key in it]
    if style == "auto":
        style = detect_style([it[key] for it in scored])

    hits: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    unparsed = 0
    for item in scored:
        _, choices, _ = get_lang_fields(item, lang)
        pred = parse_prediction(item[key], choices, item["choices"], style=style)
        unparsed += pred == -1
        h = hits[get_task(item)]
        h[0] += pred == gold_index(item)
        h[1] += 1

    per_task = {t: 100.0 * c / n for t, (c, n) in hits.items()}
    ordered = {t: per_task[t] for t in TASKS if t in per_task}
    ordered.update({t: v for t, v in sorted(per_task.items()) if t not in ordered})
    n = sum(n for _, n in hits.values())
    return {
        "style": style,
        "n": n,
        "unparsed": unparsed,
        "per_task": ordered,
        "avg": sum(ordered.values()) / len(ordered) if ordered else 0.0,
        "overall": 100.0 * sum(c for c, _ in hits.values()) / n if n else 0.0,
    }


def format_table(rows: list[tuple[str, str, dict]]) -> str:
    """Render ``[(name, lang, score_dict), ...]`` as a Markdown table."""
    tasks = [t for t in TASKS if any(t in r[2]["per_task"] for r in rows)]
    extra = sorted({t for r in rows for t in r[2]["per_task"]} - set(tasks))
    cols = tasks + extra
    head = ["Prediction", "Lang", "N", *(c.capitalize() for c in cols), "Avg.", "Unparsed"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, lang, s in rows:
        cells = [f"{s['per_task'][c]:.2f}" if c in s["per_task"] else "–" for c in cols]
        lines.append(
            f"| {name} | {lang} | {s['n']} | " + " | ".join(cells)
            + f" | **{s['avg']:.2f}** | {s['unparsed']} |"
        )
    if len(rows) > 1:
        mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
        cells = []
        for c in cols:
            vals = [r[2]["per_task"][c] for r in rows if c in r[2]["per_task"]]
            cells.append(f"{mean(vals):.2f}" if vals else "–")
        lines.append(
            "| *mean over languages* | | | " + " | ".join(cells)
            + f" | **{mean([r[2]['avg'] for r in rows]):.2f}** | |"
        )
    return "\n".join(lines)
