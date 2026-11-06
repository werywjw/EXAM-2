#!/usr/bin/env python3
"""Caption every audio clip with an EfficientNet-B2 + Transformer captioner.

Captions are the second textual audio input of the cascaded (†) baselines.
The default AudioCaps-trained model fills the ``caption`` field; the
Clotho-trained variant (``wsntxxn/effb2-trm-clotho-captioning``) was used for
the ``clotho`` field of EXAM²-test (pass the matching tokenizer from its model card).

    python preprocess/audio_caption.py --input in.json --output out.json --audio-root data

Items that already have the target field are skipped, and progress is saved
to ``--output`` periodically -- re-run with the same arguments to resume.
"""

import argparse
import json
from pathlib import Path

import torch
import torchaudio
from tqdm import tqdm
from transformers import AutoModel, PreTrainedTokenizerFast


def save(data, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--audio-root", default="data", help="root that `audio_id` paths are relative to")
    p.add_argument("--model", default="wsntxxn/effb2-trm-audiocaps-captioning")
    p.add_argument("--tokenizer", default="wsntxxn/audiocaps-simple-tokenizer")
    p.add_argument("--field", default="caption", help="field to write the caption to")
    p.add_argument("--save-every", type=int, default=50)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AutoModel.from_pretrained(args.model, trust_remote_code=True).to(device).eval()
    tokenizer = PreTrainedTokenizerFast.from_pretrained(args.tokenizer)

    source = args.output if Path(args.output).exists() else args.input  # resume
    with open(source, encoding="utf-8") as f:
        data = json.load(f)

    todo = [it for it in data if args.field not in it]
    for i, item in enumerate(tqdm(todo, desc="Captioning"), start=1):
        try:
            wav, sr = torchaudio.load(str(Path(args.audio_root) / item["audio_id"]))
            wav = torchaudio.functional.resample(wav, sr, model.config.sample_rate)
            wav = wav.mean(0, keepdim=True).to(device)  # mono
            with torch.no_grad():
                word_idxs = model(audio=wav, audio_length=[wav.size(1)])
            item[args.field] = tokenizer.decode(word_idxs[0], skip_special_tokens=True)
        except Exception as e:
            item[args.field] = "ERROR"
            tqdm.write(f"{item.get('id')}: {e}")
        if i % args.save_every == 0:
            save(data, args.output)

    save(data, args.output)
    print(f"Saved captions to {args.output}")


if __name__ == "__main__":
    main()
