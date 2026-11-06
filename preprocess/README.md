# Benchmark Construction

These scripts implement the automated steps of the EXAM<sup>2</sup> construction pipeline (Section 3.2 of the paper). The released annotations in [`data/`](../data) already contain all of their outputs. You only need these scripts to download the MMAR audio, or to extend the benchmark to new data or languages.

| Pipeline step | Script | Output |
|---|---|---|
| Source selection | [`audio_extract.py`](audio_extract.py) | MMAR clips downloaded from YouTube / Bilibili and cut to 16 kHz WAV |
| Cascaded audio inputs | [`transcript.py`](transcript.py) | `transcript` (GPT-4o-transcribe) |
| | [`audio_caption.py`](audio_caption.py) | `caption` (EfficientNet-B2 + Transformer audio captioner) |
| Language translation | [`translation.py`](translation.py) | `question_<lang>`, `choices_<lang>`, `answer_<lang>` (GPT-5-mini, prompt of Fig. 3) |
| Image generation | [`image_generation.py`](image_generation.py) | `<id>_<k>.png` per answer choice (Stable Diffusion v1.5) |
| Human validation | [`image_resize.py`](image_resize.py) | Manually created screenshots resized to 512×512 |

The other steps were done by hand and are not scripted: quality control and filtering, human validation of the images, and expert review of the translations. The GPT-image-2 images of EXAM<sup>2</sup>-Clotho were also generated outside this repository.

## Usage

Run every command from the repository root. All scripts can resume: re-running one skips the items that are already processed.

```bash
# 1. MMAR audio for EXAM²-train (needs ffmpeg on PATH)
python preprocess/audio_extract.py --input "data/train/EXAM^2-train.json" --audio-root data

# 2. Transcripts and captions for the cascaded baselines
export OPENAI_API_KEY=...
python preprocess/transcript.py    --input items.json --output items_transcript.json --audio-root data
python preprocess/audio_caption.py --input items_transcript.json --output items_caption.json --audio-root data

# 3. Translate into the five target languages
python preprocess/translation.py --input items_caption.json --output items_translated.json --langs de es ja ms zh

# 4. One image per answer choice
python preprocess/image_generation.py --input items_translated.json --output-dir data/test-mini-images --seed 0

# 5. Resize manually created replacement screenshots
python preprocess/image_resize.py --input-dir screenshots/ --output-dir data/test-mini-images
```

Notes:
- `translation.py` lists items whose translated answer does not match a translated choice, or whose number of choices changed. Check these by hand, as was done in the expert review step.
- `image_generation.py` uses the choice text as the prompt by default. To use the paper's template (Fig. 4), pass `--prompt-template "A real-world and precise visual representation of the audio: {choice}"`.
- `audio_caption.py --field clotho --model wsntxxn/effb2-trm-clotho-captioning` produces the `clotho` captions of EXAM<sup>2</sup>-test. Pass the tokenizer listed on that model's card via `--tokenizer`.
