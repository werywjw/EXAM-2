#!/usr/bin/env python3
"""Translate questions, choices and answers into DE / ES / JA / MS / ZH with GPT-5-mini.

Uses the translation prompt of the paper (Appendix A.3, Figure 3) and writes
``question_<lang>``, ``choices_<lang>`` and ``answer_<lang>`` into each item,
so translations stay aligned with the original English item.

    export OPENAI_API_KEY=...
    python preprocess/translation.py --input in.json --output out.json --langs de es ja ms zh

Already translated items are skipped and progress is saved periodically --
re-run with the same arguments to resume. Items whose translated answer does
not match a translated choice (or whose number of choices changed) are
reported for manual review, as done for the expert review step of EXAM².
"""

import argparse
import json
import os
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm

LANGUAGE_NAMES = {"de": "German", "es": "Spanish", "ja": "Japanese", "ms": "Malay", "zh": "Chinese"}

SYSTEM_PROMPT = (
    "You are a translation expert and output only valid JSON with keys "
    "'question', 'choices', 'answer'."
)
PROMPT = """
Translate the following audio understanding/reasoning question, its choices, and its answer into {language}.
Keep technical/music notation unchanged. Keep the English words in the choices unchanged if they are asked which word appears first in the question or something similar.
Make sure the translated answer matches one of the translated choices.

Question:
{question}

Choices:
{choices}

Answer:
{answer}
"""


def save(data, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def translate(client, model, item, lang):
    prompt = PROMPT.format(
        language=LANGUAGE_NAMES[lang],
        question=item["question"],
        choices="\n".join(item["choices"]),
        answer=item["answer"],
    )
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
    )
    out = json.loads(response.choices[0].message.content)
    return out["question"], out["choices"], out["answer"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--langs", nargs="+", choices=sorted(LANGUAGE_NAMES), default=sorted(LANGUAGE_NAMES))
    p.add_argument("--model", default="gpt-5-mini")
    p.add_argument("--save-every", type=int, default=20)
    args = p.parse_args()

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    source = args.output if Path(args.output).exists() else args.input  # resume
    with open(source, encoding="utf-8") as f:
        data = json.load(f)

    for lang in args.langs:
        q_key, c_key, a_key = f"question_{lang}", f"choices_{lang}", f"answer_{lang}"
        todo = [it for it in data if not it.get(c_key)]
        review = []
        for i, item in enumerate(tqdm(todo, desc=f"Translating -> {lang}"), start=1):
            try:
                item[q_key], item[c_key], item[a_key] = translate(client, args.model, item, lang)
                if len(item[c_key]) != len(item["choices"]) or item[a_key] not in item[c_key]:
                    review.append(item.get("id"))
            except Exception as e:
                tqdm.write(f"[{lang}] {item.get('id')}: {e}")
            if i % args.save_every == 0:
                save(data, args.output)
        save(data, args.output)
        if review:
            print(f"[{lang}] {len(review)} items need manual review: {review}")

    print(f"Saved translations to {args.output}")


if __name__ == "__main__":
    main()
