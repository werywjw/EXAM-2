#!/usr/bin/env python3
"""Score EXAM² predictions (accuracy per audio domain and language).

Works on any JSON produced by the scripts in ``eval/``: a copy of the test set
in which every item carries the raw model output under a prediction field.

    python eval/score.py results/gpt4o.json --key gpt4o            # gpt4o_en, gpt4o_de, ...
    python eval/score.py results/preds.json --key my_model --lang ja

``--key`` is either a prefix of per-language fields (``<key>_<lang>``) or an
exact field name. Outputs may be choice numbers (``--format index``, e.g.
Gemma3n) or choice texts (``--format text``, API models); ``auto`` detects
this per field. ``Avg.`` is the unweighted mean over Speech / Sound / Music,
as reported in the paper.

Human ceiling:  python eval/score.py "data/test/EXAM^2-test-human.json" --key human
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `exam2` importable
from exam2.data import LANGUAGES, load_json, prediction_keys  # noqa: E402
from exam2.metrics import ANSWER_FORMATS, format_table, score  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("predictions", help="JSON file with predictions")
    p.add_argument("--key", nargs="+", required=True, help="prediction field(s) or prefix(es)")
    p.add_argument("--lang", choices=LANGUAGES, help="language of an exact field (default: from suffix, else en)")
    p.add_argument("--format", choices=ANSWER_FORMATS, default="auto",
                   help="answer format of the predictions: choice text or choice number")
    p.add_argument("--json", metavar="PATH", help="also write the scores to this JSON file")
    args = p.parse_args()

    items = load_json(args.predictions)
    report = {}
    for key in args.key:
        pairs = prediction_keys(items, key, args.lang)
        if not pairs:
            sys.exit(f"No field '{key}' or '{key}_<lang>' found in {args.predictions}")
        rows = [(field, lang, score(items, field, lang, args.format)) for lang, field in pairs]
        print(format_table(rows) + "\n")
        report.update({field: {"lang": lang, **s} for field, lang, s in rows})

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Scores written to {args.json}")


if __name__ == "__main__":
    main()
