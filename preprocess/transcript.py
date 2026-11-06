#!/usr/bin/env python3
"""Transcribe every audio clip with GPT-4o-transcribe (``transcript`` field).

Transcripts are the textual audio input of the cascaded (†) baselines.

    export OPENAI_API_KEY=...
    python preprocess/transcript.py --input in.json --output out.json --audio-root data

Items that already have a transcript are skipped (resume by passing the
previous output as ``--input``). Failed items keep ``transcript: null`` and
get a ``transcription_error`` field; no item is ever dropped.
"""

import argparse
import json
import os
from pathlib import Path

from openai import OpenAI
from tqdm import tqdm


def save(data, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--audio-root", default="data", help="root that `audio_id` paths are relative to")
    p.add_argument("--model", default="gpt-4o-transcribe")
    p.add_argument("--save-every", type=int, default=20)
    args = p.parse_args()

    client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    with open(args.input, encoding="utf-8") as f:
        data = json.load(f)

    todo = [it for it in data if it.get("transcript") is None]
    for i, item in enumerate(tqdm(todo, desc="Transcribing"), start=1):
        path = Path(args.audio_root) / item.get("audio_id", "")
        try:
            with open(path, "rb") as audio:
                item["transcript"] = client.audio.transcriptions.create(
                    model=args.model, file=audio
                ).text
            item.pop("transcription_error", None)
        except Exception as e:
            item["transcript"] = None
            item["transcription_error"] = str(e)
            tqdm.write(f"{item.get('id')}: {e}")
        if i % args.save_every == 0:
            save(data, args.output)

    save(data, args.output)
    print(f"Saved transcripts to {args.output}")


if __name__ == "__main__":
    main()
