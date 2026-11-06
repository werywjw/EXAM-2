#!/usr/bin/env python3
"""Evaluate GPT-4o† (choice images + transcript + caption) on EXAM²-test via Azure OpenAI.

The audio is given in cascaded form (GPT-4o-transcribe transcript and audio
caption, see ``preprocess/``) together with one image per answer choice.

    export AZURE_OPENAI_API_KEY=...  AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com/
    python eval/eval_azure_gpt4o.py --deployment gpt-4o --langs en de

Predictions are stored under ``<key>_<lang>``; re-running resumes and retries
failed requests. Score with ``python eval/score.py results/gpt4o.json --key gpt4o``.
"""

from __future__ import annotations

import argparse
import base64
import mimetypes
import sys
import time
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `exam2` importable
from exam2.api import azure_client, is_content_filtered  # noqa: E402
from exam2.data import (  # noqa: E402
    LANGUAGES,
    find_choice_image,
    get_lang_fields,
    load_or_resume,
    run_predictions,
)
from exam2.metrics import format_table, score  # noqa: E402

PROMPT = """
You are solving a multimodal question.

Image 1 -> Choice 1
Image 2 -> Choice 2
Image 3 -> Choice 3
Image 4 -> Choice 4

Use ALL inputs:
- Question
- Choices
- Transcript
- Caption
- Images

Instructions:
- Select the SINGLE best answer.
- Return ONLY the exact choice text.
- Do not output the choice number.
- Do not explain.
- Do not output anything else.

Question:
{question}

Choices:
{choices}

Transcript:
{transcript}

Caption:
{caption}
"""


def image_part(path: Path) -> dict:
    mime = mimetypes.guess_type(path.name)[0] or "image/png"
    data = base64.b64encode(path.read_bytes()).decode("utf-8")
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}"}}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--deployment", default="gpt-4o", help="Azure deployment name")
    p.add_argument("--langs", nargs="+", choices=LANGUAGES, default=list(LANGUAGES))
    p.add_argument("--data", default="data/test/EXAM^2-test.json")
    p.add_argument("--image-root", default="data/test-mini-images", help="folder with <id>_<k>.png images")
    p.add_argument("--output", default="results/gpt4o.json")
    p.add_argument("--key", default="gpt4o", help="prediction field prefix")
    p.add_argument("--save-every", type=int, default=1)
    return p.parse_args()


def main():
    args = parse_args()
    client = azure_client()
    items = load_or_resume(args.data, args.output)

    def predict(item: dict, lang: str) -> str:
        question, choices, _ = get_lang_fields(item, lang)
        text = PROMPT.format(
            question=question,
            choices="\n".join(f"{i + 1}. {c}" for i, c in enumerate(choices)),
            transcript=item.get("transcript", ""),
            caption=item.get("caption", ""),
        )
        content = [{"type": "text", "text": text}]
        for k in range(1, len(choices) + 1):
            path = find_choice_image(args.image_root, item["id"], k)
            if path is None:
                tqdm.write(f"Missing image: {item['id']}_{k}")
            else:
                content.append(image_part(path))
        try:
            response = client.chat.completions.create(
                model=args.deployment,
                messages=[{"role": "user", "content": content}],
                temperature=0,
                max_tokens=256,
            )
        except Exception as e:
            if is_content_filtered(e):
                return "FILTERED"  # counted as wrong; not retried
            time.sleep(1)
            raise
        return (response.choices[0].message.content or "").strip()

    rows = []
    for lang in args.langs:
        field = f"{args.key}_{lang}"
        run_predictions(items, field, lambda it, lang=lang: predict(it, lang), args.output,
                        save_every=args.save_every, desc=f"{args.deployment} [{lang}]")
        rows.append((field, lang, score(items, field, lang, style="text")))

    print("\n" + format_table(rows))
    print(f"\nPredictions saved to {args.output}")


if __name__ == "__main__":
    main()
