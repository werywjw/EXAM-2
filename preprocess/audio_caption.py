import os
import json
import torch
import torchaudio
from transformers import AutoModel, PreTrainedTokenizerFast

# =========================
# CONFIG
# =========================
INPUT_JSON = "AudioMCQ_clotho.json"
OUTPUT_JSON = "AudioMCQ_clotho_captions.json"
TEMP_JSON = "AudioMCQ_clotho_cap.json"  # intermediate save

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# LOAD MODEL
# =========================
model = AutoModel.from_pretrained(
    # "wsntxxn/effb2-trm-audio-captioning", # they are basically same
    "wsntxxn/effb2-trm-audiocaps-captioning",
    # "wsntxxn/effb2-trm-clotho-captioning",
    trust_remote_code=True
).to(device)

tokenizer = PreTrainedTokenizerFast.from_pretrained(
    "wsntxxn/audiocaps-simple-tokenizer"
)

model.eval()

# =========================
# LOAD DATA
# =========================
with open(INPUT_JSON, "r") as f:
    data = json.load(f)

# If resuming, load existing progress
if os.path.exists(TEMP_JSON):
    print("Resuming from existing progress...")
    with open(TEMP_JSON, "r") as f:
        data = json.load(f)

# =========================
# PROCESS LOOP
# =========================
for i, item in enumerate(data):
    if "caption" in item:
        continue  # skip already processed

    audio_path = item["audio_id"]

    try:
        # Load audio
        wav, sr = torchaudio.load(audio_path)

        # Resample
        wav = torchaudio.functional.resample(
            wav, sr, model.config.sample_rate
        )

        # Convert to mono
        if wav.size(0) > 1:
            wav = wav.mean(0).unsqueeze(0)

        wav = wav.to(device)

        # Inference
        with torch.no_grad():
            word_idxs = model(
                audio=wav,
                audio_length=[wav.size(1)],
            )

        caption = tokenizer.decode(
            word_idxs[0], skip_special_tokens=True
        )

    except Exception as e:
        print(f"Error processing {audio_path}: {e}")
        caption = "ERROR"

    # Add caption
    item["caption_"] = caption

    print(f"[{i+1}/{len(data)}] {audio_path}")
    print("Caption:", caption)

    # =========================
    # SAVE PROGRESS (IMPORTANT)
    # =========================
    with open(TEMP_JSON, "w") as f:
        json.dump(data, f, indent=2)

# =========================
# FINAL SAVE
# =========================
with open(OUTPUT_JSON, "w") as f:
    json.dump(data, f, indent=2)

print("Done! Saved to:", OUTPUT_JSON)