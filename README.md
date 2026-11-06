<div align="center">

# EXAM<sup>2</sup>: <ins>Ex</ins>tending <ins>A</ins>udio Understanding in <ins>M</ins>ultilingual and <ins>M</ins>ultimodal Analysis

**Jiawen Wang**<sup>1</sup> · **Xiaoxue Gao**<sup>2†</sup> · **Zi Haur Pang**<sup>3</sup> · **Nancy F. Chen**<sup>4</sup>

<sup>1</sup>University of Munich &nbsp; <sup>2</sup>The Chinese University of Hong Kong, Shenzhen &nbsp; <sup>3</sup>Kyoto University &nbsp; <sup>4</sup>A\*STAR, Singapore
<br><sup>†</sup>Corresponding author

[![arXiv](https://img.shields.io/badge/arXiv-2608.23758-b31b1b.svg)](https://arxiv.org/abs/2608.23758)
![Languages](https://img.shields.io/badge/languages-EN%20%7C%20DE%20%7C%20ES%20%7C%20JA%20%7C%20MS%20%7C%20ZH-4c8bf5)
![Modalities](https://img.shields.io/badge/modalities-speech%20%7C%20sound%20%7C%20music%20%7C%20mix%20%7C%20image-2ea44f)

</div>

<p align="center">
  <img src="assets/overview.png" width="92%" alt="An EXAM² item: an English audio question whose four answer choices each come with an image, translated into German, Spanish, Japanese, Malay and Chinese">
</p>

## Abstract

Recent large audio language models (LALMs) have achieved impressive progress in audio understanding. However, existing evaluations remain largely constrained to English and narrow audio domains. Prior benchmarks typically focus on a single audio modality, i.e., speech, sound, or music, limiting the systematic investigation into how these models generalize across diverse visual scenarios. In this paper, we introduce **EXAM<sup>2</sup>**, a benchmark for multilingual and multimodal audio understanding spanning six languages and multiple modalities, including speech, sound, music, mixed-audio settings, and visual images. By incorporating visual information alongside heterogeneous audio inputs, EXAM<sup>2</sup> enables more realistic evaluation of scene-aware audio reasoning and cross-modal comprehension. EXAM<sup>2</sup> comprises **5,667** multiple-choice questions, **22,614** image instances, and **135,684** multilingual translations. We evaluate state-of-the-art open-source and proprietary LALMs as well as multimodal LLMs, revealing substantial performance gaps in multilingual and cross-modal understanding. Furthermore, we propose **Gemma3n-EXAM<sup>2</sup>**, a lightweight fusion model fine-tuned on EXAM<sup>2</sup>-train, which achieves up to **15.8%** improvement in multilingual settings and **16.5%** gains in multimodal evaluation over a strong baseline. Empirical results establish EXAM<sup>2</sup> as a challenging benchmark and pioneer future multilingual and multimodal audio intelligence research.

## Highlights

- **Multilingual.** Every question and answer choice is available in English, German, Spanish, Japanese, Malay and Chinese. Translations were made with GPT-5-mini and reviewed by native or long-term fluent speakers (Cohen's κ = 0.983).
- **Multimodal.** Every answer choice comes with an image (Stable Diffusion / GPT-image-2). The images were checked by humans, and 25.05% of them were replaced with real-world screenshots.
- **Broad audio coverage.** Speech, sound, music and mixed audio, drawn from MMAU-test-mini, MMAR and AudioMCQ-Clotho.
- **OmniLoRA.** Omni-language uniform LoRA tuning: each training item is shown in a randomly sampled language in every epoch. Applied to Gemma3n-E4B, it yields **Gemma3n-EXAM<sup>2</sup>**, the best open-source model on the benchmark.

## The Benchmark

| | EXAM<sup>2</sup>-test | EXAM<sup>2</sup>-train | **EXAM<sup>2</sup>** |
|---|:---:|:---:|:---:|
| Source | MMAU-test-mini | MMAR + AudioMCQ-Clotho | |
| Questions | 998 | 4,669 | **5,667** |
| Domains (speech : sound : music : mix) | 333 : 333 : 332 : – | 396 : 3,737 : 243 : 293 | 729 : 4,070 : 575 : 293 |
| Visual choices | 3,938 | 18,676 | **22,614** |
| Multilingual instances | 23,628 | 112,056 | **135,684** |
| Languages | EN / DE / ES / JA / MS / ZH | EN / DE / ES / JA / MS / ZH | 6 |

On average, a question has 10.7 words, an option has 3.2 words, and an audio clip lasts 12.9 s. The benchmark was built in seven steps:

<p align="center">
  <img src="assets/pipeline.png" width="92%" alt="Construction pipeline: source selection, quality control and filtering, image generation with human validation, and language translation with expert review">
</p>

The annotations are in [`data/`](data/). See [data/README.md](data/README.md) for the file format and for how to get the audio and images.

## Results

Accuracy (%) on EXAM<sup>2</sup>-test, averaged over the six languages (Table 3 of the paper). In the *Audio* column, ✓ means the raw waveform and *text* means a transcript and/or caption (the cascaded setting, marked †). **Bold** marks the best open-source result.

| Model | Image | Audio | Speech | Sound | Music | Avg. |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| ***Closed-source*** | | | | | | |
| GPT-4o-mini-audio | ✗ | ✓ | 73.67 | 61.01 | 57.13 | 63.94 |
| GPT-4o-audio | ✗ | ✓ | 77.93 | 73.17 | 70.38 | 73.83 |
| GPT-4o† | ✓ | text | 66.67 | 69.17 | 57.13 | 64.32 |
| GPT-5-mini† | ✗ | text | 71.82 | 51.25 | 54.29 | 59.12 |
| GPT-5.2† | ✗ | text | 71.47 | 50.25 | 50.10 | 57.27 |
| ***Open-source*** | | | | | | |
| Phi-4-multimodal-instruct | ✗ | ✓ | 59.91 | 54.47 | 55.02 | 56.47 |
| Phi-4-multimodal-instruct† | ✗ | text | 47.05 | 60.81 | 56.21 | 54.69 |
| Phi-4-multimodal-instruct† | ✓ | text | 51.30 | 59.91 | 44.08 | 51.76 |
| Qwen2-Audio | ✗ | ✓ | 34.29 | 34.33 | 40.36 | 36.33 |
| Qwen2.5-Omni† | ✗ | text | 53.60 | 64.17 | 56.52 | 58.10 |
| Qwen2.5-Omni† | ✓ | text | 53.25 | 61.11 | 55.37 | 56.58 |
| Qwen2.5-Omni | ✗ | ✓ | 39.64 | 49.90 | 32.58 | 40.71 |
| Qwen2.5-Omni | ✓ | ✓ | 52.20 | 61.61 | 54.97 | 56.26 |
| Gemma3n† | ✗ | text | 58.41 | **67.12** | 54.22 | 59.91 |
| Gemma3n† | ✓ | text | 57.16 | 66.37 | 53.46 | 59.00 |
| Gemma3n | ✓ | ✗ | 42.14 | 48.70 | 46.64 | 45.83 |
| Gemma3n | ✗ | ✓ | 42.84 | 43.04 | 48.34 | 44.74 |
| Gemma3n | ✓ | ✓ | 41.99 | 47.35 | 46.99 | 45.44 |
| **Gemma3n-EXAM<sup>2</sup> (ours)** | ✓ | ✓ | **64.31** | 59.26 | **60.14** | **61.24** |
| Random guess | | | 27.18 | 24.97 | 25.02 | 25.72 |
| Human ceiling | ✓ | ✓ | 91.59 | 84.08 | 65.66 | 80.44 |

OmniLoRA improves Gemma3n (audio + image) in every language:

| Avg. accuracy (%) | EN | DE | ES | JA | MS | ZH |
|---|:---:|:---:|:---:|:---:|:---:|:---:|
| Gemma3n | 46.69 | 44.79 | 45.69 | 44.79 | 45.29 | 45.39 |
| **Gemma3n-EXAM<sup>2</sup>** | **62.22** | **63.02** | **61.42** | **59.92** | **61.22** | **59.62** |
| Δ | +15.53 | +18.23 | +15.73 | +15.13 | +15.93 | +14.23 |

**Key findings**
- **Images help audio understanding.** Visual context helps most on sound questions; for example, Qwen2.5-Omni gains +15.55 points from audio + image over audio only.
- **Cascaded systems get confused by images.** When modalities are processed separately before reasoning, adding images can hurt accuracy (late-fusion interference).
- **Western languages beat East Asian ones.** German, English and Spanish score higher than Japanese and Chinese for most models, especially on sound and music.
- **Multilingual training helps every language, English included.** Training on English only costs 12.39 points on average, and multilingual training even adds +3.4 on English.

## Repository Structure

```
EXAM-2/
├── data/         EXAM²-test / EXAM²-train annotations in six languages   → data/README.md
├── preprocess/   benchmark construction (audio, transcripts, captions,
│                 translation, images)                                     → preprocess/README.md
├── train/        OmniLoRA fine-tuning of Gemma3n-E4B (Gemma3n-EXAM²)
├── eval/         evaluation of Gemma3n and API baselines + scoring        → eval/README.md
├── exam2/        shared code: data access, Gemma3n prompt, answer parsing and metrics
└── assets/       figures
```

## Getting Started

### Installation

```bash
git clone https://github.com/werywjw/EXAM-2.git
cd EXAM-2
pip install -r requirements.txt        # Python >= 3.10
```

Gemma3n is a gated model. Before the first run, accept its license on the [Hugging Face model page](https://huggingface.co/google/gemma-3n-E4B-it) and run `hf auth login`.

### Data

The question/answer annotations for all six languages are included in [`data/`](data/). Audio and images are not stored in git. Place them as follows (details in [data/README.md](data/README.md)):

```
data/
├── test-mini-audios/   MMAU test-mini audio         (EXAM²-test)
├── audio/              MMAR clips                   (EXAM²-train, preprocess/audio_extract.py)
├── clotho_audios/      Clotho audio                 (EXAM²-train)
├── test-mini-images/   <id>_<k>.png choice images   (EXAM²-test)
└── train-images/       <id>_<k>.png choice images   (EXAM²-train)
```

### Training Gemma3n-EXAM<sup>2</sup>

```bash
python train/train_all.py --modality audio_image --language all     # OmniLoRA (paper setting)
sbatch train/train_all.sh                                           # same, on a SLURM cluster
```

Training writes the LoRA adapter to `checkpoints/gemma3n-exam2-<modality>-<language>` and a merged stand-alone model to `…-merged`. The ablations in Table 5 of the paper use the same script:

| Setting | Flags |
|---|---|
| OmniLoRA, audio + image (Gemma3n-EXAM<sup>2</sup>) | `--modality audio_image --language all` |
| English-only training | `--modality audio_image --language en` |
| Audio only / image only | `--modality audio` / `--modality image` |

Default hyperparameters: bf16, learning rate 2e-4, 6 epochs, per-device batch size 1 with 8 gradient-accumulation steps, LoRA r = 16, α = 32, dropout 0.05 on all attention and MLP projections. Run `python train/train_all.py -h` to see every option. The paper's model was trained on 4× NVIDIA A40.

### Evaluation

```bash
# Gemma3n-EXAM² and the zero-shot Gemma3n baseline, all six languages
python eval/eval_gemma3n.py --model lora --checkpoint checkpoints/gemma3n-exam2-audio_image-all
python eval/eval_gemma3n.py --model base --modality audio_image

# Re-score any prediction file
python eval/score.py results/gemma3n-lora_audio_image.json --key gemma3n-lora_audio_image
```

API baselines (GPT-4o†, GPT-5-mini†, GPT-5.2†, Llama-3.3, Phi-4 via Ollama) and the scoring rules are documented in [eval/README.md](eval/README.md).

## Citation

If you find EXAM<sup>2</sup> useful, please cite:

```bibtex
@article{wang2026exam,
  title   = {{EXAM$^2$}: Extending Audio Understanding in Multilingual and Multimodal Analysis},
  author  = {Wang, Jiawen and Gao, Xiaoxue and Pang, Zi Haur and Chen, Nancy F.},
  journal = {arXiv preprint arXiv:2608.23758},
  year    = {2026}
}
```

## Acknowledgements

EXAM<sup>2</sup> builds on [MMAU](https://github.com/Sakshi-DS/MMAU), [MMAR](https://github.com/ddlBoJack/MMAR), [Clotho](https://zenodo.org/records/4783391) and [AudioMCQ](https://arxiv.org/abs/2509.21060), and fine-tunes [Gemma 3n](https://huggingface.co/google/gemma-3n-E4B-it). We thank their authors for releasing them.

This research is supported by UDF01004676 and the National Research Foundation, Singapore under its National Large Language Models Funding Initiative (AISG Award No: AISG-NMLP-2024-004), and by A\*STAR under its RIE2025 Japan-Singapore Joint Call: Japan Science and Technology Agency (JST) and Agency for Science, Technology and Research (A\*STAR) 2024 (Award R24I6IR136).
