import json
import random
import torch
import torchaudio
import numpy as np
import soundfile as sf

from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    Gemma3nForConditionalGeneration,
    TrainingArguments,
    Trainer,
)
from peft import LoraConfig, get_peft_model, TaskType

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_ID   = "google/gemma-3n-e4b-it"
JSON_PATH  = "/home/stud/jwang/AudioMCQ_mmar_clotho_all.json"
IMAGE_ROOT = "/home/stud/jwang/clotho-train-images"
AUDIO_ROOT = "/home/stud/jwang"
OUTPUT_DIR = "/home/stud/jwang/gemma3n-clotho-lora-all"

# ── Modality selector ─────────────────────────────────────────────────────────
# "audio_image" -- use both audio + images (original behaviour)
# "audio"       -- audio only, no images
# "image"       -- images only, no audio
MODALITY = "audio_image"

# ── Language selector ─────────────────────────────────────────────────────────
# "en"  -- English (default, uses "question" / "choices" / "answer")
# "de"  -- German
# "es"  -- Spanish
# "ja"  -- Japanese
# "ms"  -- Malay
# "zh"  -- Chinese
# "all" -- sample one random language per item each epoch (multilingual training)
LANGUAGE = "all" #TODO

# All supported language codes (must match JSON key suffixes)
SUPPORTED_LANGS = ["en", "de", "es", "ja", "ms", "zh"]


# ─── Language helper ──────────────────────────────────────────────────────────
def get_lang_fields(item: dict, lang: str) -> tuple:
    """
    Return (question, choices, answer) for the requested language.

    Falls back to English silently if the requested language keys are
    absent from the item (e.g. partially annotated dataset).
    """
    if lang == "en":
        return item["question"], item["choices"], item["answer"]

    q_key, c_key, a_key = f"question_{lang}", f"choices_{lang}", f"answer_{lang}"

    if q_key in item and c_key in item and a_key in item:
        q, c, a = item[q_key], item[c_key], item[a_key]
        # Only use translated fields if all three are non-None
        if q is not None and c is not None and a is not None:
            return q, c, a

    # Graceful fallback to English
    return item["question"], item["choices"], item["answer"]


# ─── Dataset ──────────────────────────────────────────────────────────────────
class MMARDataset(Dataset):
    """
    Multi-modal Audio/Image MCQ dataset with modality and language control.

    modality:
      "audio_image" -- audio + images (original)
      "audio"       -- audio only
      "image"       -- images only

    language:
      "en" / "de" / "es" / "ja" / "ms" / "zh" -- fixed language per run
      "all" -- random language sampled per item per epoch (multilingual training)
    """

    VALID_MODALITIES = {"audio_image", "audio", "image"}

    def __init__(self, json_path, image_root, audio_root, processor,
                 modality: str = "audio_image", language: str = "en"):
        if modality not in self.VALID_MODALITIES:
            raise ValueError(
                f"modality must be one of {self.VALID_MODALITIES}, got '{modality}'"
            )
        self.modality   = modality
        self.use_audio  = modality in ("audio_image", "audio")
        self.use_images = modality in ("audio_image", "image")
        self.language   = language  # fixed code or "all"

        with open(json_path) as f:
            self.data = json.load(f)
        self.image_root = Path(image_root)
        self.audio_root = Path(audio_root)
        self.processor  = processor

    def __len__(self):
        return len(self.data)

    # ── Loaders ───────────────────────────────────────────────────────────────
    def _load_audio(self, audio_path) -> np.ndarray:
        clean = audio_path.lstrip("./")
        full  = self.audio_root / clean
        try:
            waveform, sr = torchaudio.load(str(full))
        except RuntimeError:
            data, sr = sf.read(str(full))
            waveform = torch.tensor(data).unsqueeze(0).float()
        if sr != 16000:
            waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        return waveform.squeeze().numpy()

    def _load_images(self, sample_id, num_choices) -> list:
        images = []
        for i in range(1, num_choices + 1):
            base = self.image_root / f"{sample_id}_{i}"
            for ext in [".jpg", ".jpeg", ".png", ".webp", ""]:
                p = Path(str(base) + ext)
                if p.exists():
                    images.append(Image.open(p).convert("RGB"))
                    break
        return images

    # ── Item builder ──────────────────────────────────────────────────────────
    def __getitem__(self, idx):
        item = self.data[idx]

        # ── Resolve language ──────────────────────────────────────────────────
        lang = (
            random.choice(SUPPORTED_LANGS)
            if self.language == "all"
            else self.language
        )
        question, choices, answer = get_lang_fields(item, lang)

        # Guard against None fields from partial/missing language annotation.
        # Fall back to English; if English is also broken, use safe dummy values.
        if not choices or answer is None:
            question, choices, answer = item["question"], item["choices"], item["answer"]
        if not choices:
            choices = ["unknown"]
        if answer is None:
            answer = choices[0]

        # Resolve answer index (case-insensitive fallback)
        if answer in choices:
            answer_idx = choices.index(answer)
        else:
            answer_idx = next(
                (i for i, c in enumerate(choices) if c.lower() == answer.lower()), 0
            )
        label_str    = str(answer_idx + 1)      # "1", "2", "3", "4"
        choices_text = "\n".join(
            [f"{i+1}. {c}" for i, c in enumerate(choices)]
        )

        # ── Build multimodal content list ─────────────────────────────────────
        content = []

        if self.use_images:
            # Images are language-agnostic; labels shown are the translated choices
            images = self._load_images(item["id"], len(choices))
            for i, img in enumerate(images):
                content.append({"type": "text",  "text": f"Image {i+1} ({choices[i]}):"})
                content.append({"type": "image", "image": img})

        if self.use_audio:
            audio = self._load_audio(item["audio_id"])
            content.append({"type": "audio", "audio": audio})

        content.append({
            "type": "text",
            "text": (
                f"Question: {question}\n"
                f"Choices:\n{choices_text}\n\n"
                "Select the SINGLE best answer.\n"
                "Return ONLY the exact choice number.\n"
                "Do not explain. Do not output anything else."
            )
        })

        messages = [
            {"role": "system",    "content": [{"type": "text", "text": "You are a helpful assistant."}]},
            {"role": "user",      "content": content},
            {"role": "assistant", "content": [{"type": "text", "text": label_str}]},
        ]

        inputs = self.processor.apply_chat_template(
            messages,
            add_generation_prompt=False,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        )

        if "pixel_values" in inputs and inputs["pixel_values"] is not None:
            inputs["pixel_values"] = inputs["pixel_values"].squeeze(0)

        # ── Label construction ────────────────────────────────────────────────
        # The label is always a digit "1"-"4" regardless of language,
        # so token search logic is unchanged.
        input_ids = inputs["input_ids"].squeeze(0)

        answer_token_ids = self.processor.tokenizer(
            label_str, add_special_tokens=False
        ).input_ids

        labels = torch.full_like(input_ids, -100)

        n     = len(answer_token_ids)
        found = False
        for pos in range(len(input_ids) - 1, n - 2, -1):
            if input_ids[pos - n + 1: pos + 1].tolist() == answer_token_ids:
                labels[pos - n + 1: pos + 1] = input_ids[pos - n + 1: pos + 1]
                if pos + 1 < len(input_ids):
                    labels[pos + 1] = input_ids[pos + 1]
                found = True
                break

        if not found:
            labels[-2:] = input_ids[-2:]

        inputs["labels"] = labels.unsqueeze(0)

        for k in list(inputs.keys()):
            if inputs[k] is not None and ("mask" in k or k == "token_type_ids"):
                inputs[k] = inputs[k].bool()

        return {k: v.squeeze(0) for k, v in inputs.items()}


# ─── Collator ─────────────────────────────────────────────────────────────────
def collate_fn(batch, processor):
    pad_id = processor.tokenizer.pad_token_id

    input_ids = torch.nn.utils.rnn.pad_sequence(
        [b["input_ids"] for b in batch], batch_first=True, padding_value=pad_id)
    attention_mask = torch.nn.utils.rnn.pad_sequence(
        [b["attention_mask"] for b in batch], batch_first=True, padding_value=0)
    labels = torch.nn.utils.rnn.pad_sequence(
        [b["labels"] for b in batch], batch_first=True, padding_value=-100)
    token_type_ids = torch.nn.utils.rnn.pad_sequence(
        [b["token_type_ids"] for b in batch], batch_first=True, padding_value=0
    ).bool()

    result = {
        "input_ids":      input_ids,
        "attention_mask": attention_mask,
        "labels":         labels,
        "token_type_ids": token_type_ids,
    }

    if "input_features" in batch[0] and batch[0]["input_features"] is not None:
        feats = [b["input_features"] for b in batch]
        max_T = max(f.shape[0] for f in feats)
        F_dim = feats[0].shape[-1]
        padded = torch.zeros(len(feats), max_T, F_dim)
        for i, f in enumerate(feats):
            padded[i, :f.shape[0]] = f
        result["input_features"] = padded

    if "input_features_mask" in batch[0] and batch[0]["input_features_mask"] is not None:
        masks = [b["input_features_mask"] for b in batch]
        max_T = max(m.shape[0] for m in masks)
        padded = torch.zeros(len(masks), max_T, dtype=torch.bool)
        for i, m in enumerate(masks):
            padded[i, :m.shape[0]] = m.bool()
        result["input_features_mask"] = padded

    if "pixel_values" in batch[0] and batch[0]["pixel_values"] is not None:
        result["pixel_values"] = torch.cat(
            [b["pixel_values"] for b in batch], dim=0
        )

    return result


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    processor = AutoProcessor.from_pretrained(MODEL_ID)

    model = Gemma3nForConditionalGeneration.from_pretrained(
        MODEL_ID,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print(f"\n>>> Training modality: '{MODALITY}' | language: '{LANGUAGE}'\n")
    dataset = MMARDataset(
        JSON_PATH, IMAGE_ROOT, AUDIO_ROOT, processor,
        modality=MODALITY,
        language=LANGUAGE,
    )
    print(f"Dataset size: {len(dataset)}")

    # ── Sanity checks ─────────────────────────────────────────────────────────
    sample = dataset[0]
    print("Sample keys:", list(sample.keys()))
    print("input_ids shape:", sample["input_ids"].shape)

    non_masked = (sample["labels"] != -100).sum().item()
    print(f"Supervised tokens in sample[0]: {non_masked}  (should be > 0!)")
    supervised_ids = sample["labels"][sample["labels"] != -100]
    print(f"Supervised token IDs: {supervised_ids.tolist()}")
    print(f"Supervised tokens decoded: '{processor.tokenizer.decode(supervised_ids)}'")

    print("\n=== Batch shape debug ===")
    sample_batch = collate_fn([dataset[0], dataset[1]], processor)
    for k, v in sample_batch.items():
        print(f"  {k}: {v.shape} | dtype: {v.dtype}")

    batch_non_masked = (sample_batch["labels"] != -100).sum().item()
    print(f"\nSupervised tokens in batch: {batch_non_masked}  (should be > 0!)")

    # ── Training args ─────────────────────────────────────────────────────────
    # Output dir encodes both modality and language for easy comparison
    run_name = OUTPUT_DIR + f"-{MODALITY}-{LANGUAGE}"
    training_args = TrainingArguments(
        output_dir=run_name,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        num_train_epochs=6,
        learning_rate=2e-4,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=lambda b: collate_fn(b, processor),
    )

    trainer.train()

    model.save_pretrained(run_name)
    processor.save_pretrained(run_name)
    print(f"LoRA adapter saved to {run_name}")

    merged_dir = run_name + "-merged"
    merged_model = model.merge_and_unload()
    merged_model.save_pretrained(merged_dir, safe_serialization=True)
    processor.save_pretrained(merged_dir)
    print(f"Merged model saved to {merged_dir}")


if __name__ == "__main__":
    main()