# Evaluation

These scripts run models on EXAM<sup>2</sup>-test in all six languages and score them as in the paper. Run every command from the repository root.

| Script | Models | Input |
|---|---|---|
| [`eval_gemma3n.py`](eval_gemma3n.py) | Gemma3n-EXAM<sup>2</sup> (LoRA or merged), zero-shot Gemma3n | audio and/or choice images (local GPU) |
| [`eval_azure_gpt4o.py`](eval_azure_gpt4o.py) | GPT-4o† (Azure OpenAI) | choice images + transcript + caption |
| [`eval_cascade.py`](eval_cascade.py) | any text LLM via Azure (GPT-5-mini†, GPT-5.2†, Llama-3.3-70B†, …) or Ollama (e.g. `phi4`) | transcript and/or caption |
| [`score.py`](score.py) | scores any prediction file | – |
| [`eval_gemma3n.sh`](eval_gemma3n.sh) | SLURM job: Gemma3n-EXAM<sup>2</sup> + zero-shot baselines for all three modalities | – |

† = cascaded setting: the audio is replaced by its transcript and/or caption (see [`preprocess/`](../preprocess)).

## Gemma3n and Gemma3n-EXAM<sup>2</sup>

```bash
# Gemma3n-EXAM² (adapter from train/train_all.py); --model merged takes the "-merged" folder
python eval/eval_gemma3n.py --model lora --checkpoint checkpoints/gemma3n-exam2-audio_image-all

# Zero-shot Gemma3n rows of Table 3: image only / audio only / audio + image
python eval/eval_gemma3n.py --model base --modality image
python eval/eval_gemma3n.py --model base --modality audio
python eval/eval_gemma3n.py --model base --modality audio_image
```

Useful flags: `--langs en de` (default: all six), `--limit 20` (quick test), and `--audio-root` / `--image-root` (default `data` and `data/test-mini-images`). Gemma3n is asked to output the choice *number*, using exactly the prompt it was trained with (`exam2/gemma3n.py`).

## API Baselines

Credentials come from environment variables. Nothing is hard-coded.

```bash
export AZURE_OPENAI_API_KEY=...
export AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com/
# optional: export AZURE_OPENAI_API_VERSION=2025-01-01-preview

# GPT-4o† with choice images
python eval/eval_azure_gpt4o.py --deployment gpt-4o

# Text-only cascaded LLMs: --inputs transcript | caption | transcript_caption
python eval/eval_cascade.py --backend azure  --model gpt-5-mini --inputs transcript_caption
python eval/eval_cascade.py --backend azure  --model Llama-3.3-70B-Instruct
python eval/eval_cascade.py --backend ollama --model phi4          # local Ollama server
```

`--model` is the Azure *deployment name*. Some reasoning models only accept the default temperature; for those, pass `--temperature none`.

Scripts for the remaining Table 3 baselines (GPT-4o(-mini)-audio, Phi-4-multimodal-instruct with audio, Qwen2-Audio, Qwen2.5-Omni, and cascaded Gemma3n†) are not included in this repository.

## Outputs and Resuming

Each script writes a copy of the test set to `results/<name>.json`, with the raw model output of each language stored in a field `<key>_<lang>` (for example `gpt4o_de`). If the output file already exists, the run resumes: finished items are skipped and failed requests (`"ERROR"`) are retried. Content-filtered GPT-4o requests are stored as `"FILTERED"` and count as wrong.

## Scoring

Each evaluation script prints its table when it finishes. To re-score a file:

```bash
python eval/score.py results/gpt4o.json --key gpt4o                 # all languages found
python eval/score.py results/gemma3n-lora_audio_image.json --key gemma3n-lora_audio_image
python eval/score.py "data/test/EXAM^2-test-human.json" --key human  # human ceiling
```

```
| Prediction | Lang | N   | Speech | Sound | Music | Avg.      | Unparsed |
|---|---|---|---|---|---|---|---|
| human      | en   | 998 | 91.59  | 84.08 | 65.66 | **80.45** | 0        |
```

- **Gold label.** The correct choice is the position of the English answer, which is the same in every language (`exam2.data.gold_index`).
- **Answer parsing.** `exam2.metrics.parse_prediction` maps a raw output to a choice. It tries, in order: a choice number; the exact choice text (case-, width- and punctuation-insensitive, in the question's language or in English); a leading label such as `2.`, `B)` or `Choice 2`; and the longest choice text contained in the output. `--format index|text` sets whether a bare number is read as a choice *number* or as a choice *text* (this matters for numeric choices such as `["2", "4", "5", "3"]`). The default `auto` decides per field.
- **Avg.** is the unweighted mean of the Speech, Sound and Music accuracies, as in Tables 3–5 of the paper. The paper averaged values already rounded to two decimals, so its last digit can differ by 0.01. `--json scores.json` also saves the micro-averaged accuracy.
