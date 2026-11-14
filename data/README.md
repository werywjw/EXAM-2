# EXAM<sup>2</sup> Data

This folder contains the question/answer annotations of EXAM<sup>2</sup> in six languages. Audio and images are distributed separately (see [Audio and images](#audio-and-images) below).

| File | Items | Content |
|---|---:|---|
| `test/EXAM^2-test.json` | 998 | **EXAM<sup>2</sup>-test**, built from MMAU-test-mini: questions in 6 languages, transcripts, captions |
| `test/EXAM^2-test-human.json` | 998 | Human answers (`human`) on EXAM<sup>2</sup>-test, used for the human ceiling |
| `train/EXAM^2-train.json` | 4,669 | **EXAM<sup>2</sup>-train**: 871 MMAR and 3,798 AudioMCQ-Clotho questions in 6 languages |
| `train/train-<lang>.json` | 4,669 each | Per-language views (question / choices / answer only), aligned by index with `EXAM^2-train.json` |

> The file names contain `^`. Quote them in the shell, e.g. `"data/test/EXAM^2-test.json"`; zsh may otherwise treat `^` as a glob operator.

## Statistics

| | EXAM<sup>2</sup>-test | EXAM<sup>2</sup>-train |
|---|:---:|:---:|
| Questions | 998 | 4,669 |
| Domains | speech 333 · sound 333 · music 332 | speech 396 · sound 3,737 · music 243 · mix 293 |
| Choices per question | 4 (947), 2 (27), 3 (13), 5 (10), 7 (1) | 4 (4,508), 2 (152), 3 (9) |
| Answer choices (= images) | 3,938 | 18,363 |

## Item Format

Each file is a JSON list. Every item has English fields plus a translated copy for each of `de`, `es`, `ja`, `ms` and `zh`:

```jsonc
{
  "id": "3fe64f3d-282c-4bc8-a753-68f8f6c35652",
  "audio_id": "./test-mini-audios/3fe64f3d-282c-4bc8-a753-68f8f6c35652.wav",
  "question": "Based on the given audio, identify the source of the speaking voice.",
  "choices": ["Man", "Woman", "Child", "Robot"],
  "answer": "Man",
  "answer_id": "1",
  "task": "sound",
  "question_de": "Bestimme anhand der angegebenen Audioaufnahme die Quelle der sprechenden Stimme.",
  "choices_de": ["Mann", "Frau", "Kind", "Roboter"],
  "answer_de": "Mann",
  // ... question_/choices_/answer_ for es, ja, ms, zh
  "transcript": "Boom! I smashed both of them with one hit. Very nice.",
  "caption": "a man speaks music plays and a crowd cheers"
}
```

| Field | Description |
|---|---|
| `id` | Unique item id. It also names the choice images (`<id>_<k>.png`). |
| `audio_id` | Audio path relative to the audio root (`data/` by default) |
| `question`, `choices`, `answer` | English multiple-choice question |
| `question_<lang>`, `choices_<lang>`, `answer_<lang>` | Expert-reviewed translation. **Choice order is the same in every language.** |
| `answer_id` | 1-based index of the correct choice (EXAM<sup>2</sup>-test and MMAR items) |
| `task` | Audio domain: `speech` / `sound` / `music` (MMAR items use `modality`, which also has `mix-*` values) |
| `transcript` | GPT-4o-transcribe transcript, used by the cascaded (†) baselines |
| `caption` | Audio caption from an AudioCaps-trained EfficientNet-B2 + Transformer captioner |
| `clotho` | *(test)* Caption from the Clotho-trained variant of the same captioner |
| `dataset`, `split`, `category`, `sub-category`, `difficulty` | *(test)* Original MMAU metadata |
| `source`, `url`, `timestamp`, `language` | *(train, MMAR)* Where the audio clip comes from (see `preprocess/audio_extract.py`) |
| `source_dataset`, `structured_cot`, `unstructured_cot`, `audio-contribution` | *(train, AudioMCQ-Clotho)* Original AudioMCQ metadata |
| `gpt_52_trans`, `gpt_52_cap`, `gpt_52_trans_cap`, `gemma3n`, `phi4`, `phi4_audio`, `llama33` | *(train, MMAR)* Stored zero-shot baseline predictions |
| `human` | *(human file)* Answer given by the human annotators |

## Audio and Images

The training and evaluation scripts expect this layout (all paths can be changed with `--audio-root` and `--image-root`):

```
data/
├── test-mini-audios/<id>.wav            EXAM²-test audio (MMAU test-mini)
├── audio/<video-id>_<start>_<end>.wav   EXAM²-train, MMAR clips
├── clotho_audios/<file name>.wav        EXAM²-train, Clotho clips
├── test-mini-images/<id>_<k>.png        EXAM²-test choice images
└── train-images/<id>_<k>.png            EXAM²-train choice images
```

The image for answer choice *k* (1-based, English choice order) of item `id` is `<id>_<k>.png`; `.jpg`, `.jpeg` and `.webp` also work. Note that Clotho ids contain spaces, e.g. `Distorted AM Radio noise_1.png`.

**Audio**
- **EXAM<sup>2</sup>-test**: download the MMAU test-mini audio from the [MMAU repository](https://github.com/Sakshi-DS/MMAU) into `data/test-mini-audios/`.
- **EXAM<sup>2</sup>-train (MMAR)**: run `python preprocess/audio_extract.py`, which downloads and cuts the clips from their YouTube / Bilibili URLs. Videos can disappear over time; 129 of the original 1,000 MMAR items were already unavailable when EXAM<sup>2</sup> was built.
- **EXAM<sup>2</sup>-train (Clotho)**: download [Clotho](https://zenodo.org/records/4783391) and put all of its audio files, from every split, flat into `data/clotho_audios/`.

**Images.** The 22,614 human-validated choice images are released separately from this git repository.
<!-- TODO: add the download link for the image archives (test-mini-images / train-images). -->
The generation step can be re-run with `preprocess/image_generation.py` (Stable Diffusion). The manually created screenshots, which replace 25.05% of the generated images, and the GPT-image-2 images for EXAM<sup>2</sup>-Clotho cannot be regenerated. Use the released images to reproduce the paper.

## Known Issues

A few translations are incomplete or inconsistent:

| | DE | ES | JA | MS | ZH |
|---|:---:|:---:|:---:|:---:|:---:|
| Train items without translated choices (`choices_<lang>` is `null`) | 67 | 27 | 56 | 66 | 64 |
| Train items whose `answer_<lang>` is not one of `choices_<lang>` | 2 | 5 | 4 | 6 | 3 |
| Test items whose `answer_<lang>` names a different choice than `answer` | – | – | – | – | 1 |

The test item is `7722117e-32fc-4786-813a-3a5666e449e0`: its `answer_zh` should be choice 4. The code in this repository handles all of these cases:
- **Missing translations** fall back to English (`exam2.data.get_lang_fields`).
- **The gold label is always the position of the English answer** (`exam2.data.gold_index`), which is valid in every language. Training labels and evaluation scores are therefore unaffected by the inconsistent translated answer strings.

## Licenses

The annotations in this folder (questions, answer choices and their translations) are released under [CC BY 4.0](LICENSE). The code in this repository is under the [MIT License](../LICENSE).

The EXAM<sup>2</sup> questions are adapted from MMAU and AudioMCQ, both released under the [Apache License 2.0](https://www.apache.org/licenses/LICENSE-2.0), and from MMAR, which builds on MMAU. We modified them by filtering, adding an image to every answer choice and translating them into five more languages. The audio comes from MMAU, MMAR and Clotho and keeps the license of its source. The Stable Diffusion images are subject to the CreativeML Open RAIL-M license. Please respect the licenses of the original datasets when using the audio and images.
