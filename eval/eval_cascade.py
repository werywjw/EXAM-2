#!/usr/bin/env python3
"""Evaluate text-only LLMs on EXAM²-test in the cascaded (†) setting.

The audio is replaced by its GPT-4o-transcribe transcript and/or audio caption
(see ``preprocess/``), so any text LLM can answer the question. Two backends:

* ``azure``  -- an Azure OpenAI / Azure AI deployment (GPT-5-mini, GPT-5.2, Llama-3.3-70B-Instruct, ...)
* ``ollama`` -- a model served by a local Ollama instance (e.g. ``phi4``)

    export AZURE_OPENAI_API_KEY=...  AZURE_OPENAI_ENDPOINT=...
    python eval/eval_cascade.py --backend azure --model gpt-5-mini --inputs transcript_caption
    python eval/eval_cascade.py --backend ollama --model phi4 --langs en

Predictions are stored under ``<key>_<lang>`` and the run resumes if
``--output`` exists. Score with ``python eval/score.py <output> --key <key>``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # make `exam2` importable
from exam2.data import LANGUAGES, get_lang_fields, load_or_resume, run_predictions  # noqa: E402
from exam2.metrics import format_table, score  # noqa: E402

SYSTEM_PROMPT = "You are a precise QA assistant."
INSTRUCTIONS = """Instructions:
- Select the SINGLE best answer.
- Return ONLY the exact choice text.
- Do not output the choice number.
- Do not explain.
- Do not output anything else.
"""
INPUTS = ("transcript", "caption", "transcript_caption")


def build_prompt(question: str, choices: list[str], transcript: str, caption: str, inputs: str) -> str:
    context = ""
    if "transcript" in inputs:
        context += f"Audio Transcript:\n{transcript}\n\n"
    if "caption" in inputs:
        context += f"Audio Caption:\n{caption}\n\n"
    choices_text = "\n".join(f"{i + 1}. {c}" for i, c in enumerate(choices))
    return (
        f"\nYou are given:\n\n{context}"
        f"Question:\n{question}\n\nChoices:\n{choices_text}\n\n{INSTRUCTIONS}"
    )


def optional_float(value: str) -> float | None:
    return None if value.lower() == "none" else float(value)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--backend", choices=("azure", "ollama"), default="azure")
    p.add_argument("--model", required=True, help="Azure deployment name or Ollama model tag")
    p.add_argument("--inputs", choices=INPUTS, default="transcript_caption",
                   help="which textual audio description(s) to give the model")
    p.add_argument("--langs", nargs="+", choices=LANGUAGES, default=list(LANGUAGES))
    p.add_argument("--data", default="data/test/EXAM^2-test.json")
    p.add_argument("--output", help="default: results/<model>_<inputs>.json")
    p.add_argument("--key", help="prediction field prefix (default: <model>_<inputs>)")
    p.add_argument("--temperature", type=optional_float, default=0.0,
                   help="sampling temperature; 'none' omits it (required by reasoning models)")
    p.add_argument("--max-tokens", type=int, default=256,
                   help="max completion tokens (Azure); 0 omits the limit")
    p.add_argument("--ollama-url", default="http://localhost:11434")
    p.add_argument("--save-every", type=int, default=1)
    return p.parse_args()


def make_backend(args):
    """Return ``ask(prompt) -> str`` for the selected backend."""
    if args.backend == "ollama":
        from exam2.api import ollama_generate

        return lambda prompt: ollama_generate(
            prompt, args.model, url=args.ollama_url, temperature=args.temperature
        ).replace("\n", "")

    from exam2.api import azure_client

    client = azure_client()
    extra = {}
    if args.temperature is not None:
        extra["temperature"] = args.temperature
    if args.max_tokens:
        extra["max_completion_tokens"] = args.max_tokens

    def ask(prompt: str) -> str:
        response = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "system", "content": SYSTEM_PROMPT},
                      {"role": "user", "content": prompt}],
            **extra,
        )
        return (response.choices[0].message.content or "").strip()

    return ask


def main():
    args = parse_args()
    name = re.sub(r"[^\w.-]+", "-", args.model.lower()) + f"_{args.inputs}"
    key = args.key or name
    output = args.output or f"results/{name}.json"

    ask = make_backend(args)
    items = load_or_resume(args.data, output)

    def predict(item: dict, lang: str) -> str:
        question, choices, _ = get_lang_fields(item, lang)
        prompt = build_prompt(question, choices, item.get("transcript") or "",
                              item.get("caption") or "", args.inputs)
        return ask(prompt)

    rows = []
    for lang in args.langs:
        field = f"{key}_{lang}"
        run_predictions(items, field, lambda it, lang=lang: predict(it, lang), output,
                        save_every=args.save_every, desc=f"{args.model} [{lang}]")
        rows.append((field, lang, score(items, field, lang, style="text")))

    print("\n" + format_table(rows))
    print(f"\nPredictions saved to {output}")


if __name__ == "__main__":
    main()
