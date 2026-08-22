import os
import json
import base64
import time
from openai import AzureOpenAI
from tqdm import tqdm
import argparse


# ─── Config ───────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser(description="Multimodal evaluation with GPT-4o")
parser.add_argument(
    "--json_path",
    type=str,
    required=True,
    help="Path to input JSON file"
)
parser.add_argument(
    "--image_folder",
    type=str,
    default="./test-mini-images",
    help="Folder containing images"
)

args = parser.parse_args()

JSON_PATH = args.json_path
IMAGE_FOLDER = args.image_folder

# JSON_PATH = "mmau-test-mini-en-en_music_llama33.json" ###
# IMAGE_FOLDER = "./test-mini-images"

SAVE_EVERY = 1  # save after each item (safe mode)

client = AzureOpenAI(
    api_key="REPLACE_WITH_YOUR_API_KEY",
    api_version="2025-01-01-preview",
    azure_endpoint="REPLACE_WITH_YOUR_AZURE_ENDPOINT"
)

def encode_image(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def save_json(data):
    with open(JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

with open(JSON_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

for idx, item in enumerate(tqdm(data, desc="Processing", unit="q")):
    qid = item["id"]

    # Skip already processed
    if "llama32_image_de" in item: ###
        continue

    try:
        question = item["question_de"] ###
        choices = item["choices_de"] ###
        transcript = item.get("transcript", "")
        caption = item.get("caption", "")

        choices_text = "\n".join([f"{i+1}. {c}" for i, c in enumerate(choices)])

        prompt_text = f"""
You are solving a multimodal question.

Image 1 -> Choice 1
Image 2 -> Choice 2
Image 3 -> Choice 3
Image 4 -> Choice 4

Use ALL inputs:
- Question
- Choices
- Transcript
- Caption
- Images

Instructions:
- Select the SINGLE best answer.
- Return ONLY the exact choice text.
- Do not output the choice number.
- Do not explain.
- Do not output anything else.

Question:
{question}

Choices:
{choices_text}

Transcript:
{transcript}

Caption:
{caption}
"""

        content = [{"type": "text", "text": prompt_text}]

        for i in range(len(choices)):
            image_filename = f"{qid}_{i+1}.png"
            image_path = os.path.join(IMAGE_FOLDER, image_filename)

            if os.path.exists(image_path):
                base64_img = encode_image(image_path)
                content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{base64_img}"
                    }
                })
            else:
                tqdm.write(f"⚠️ Missing image: {image_path}")

        response = client.chat.completions.create(
            model=DEPLOYMENT_NAME,
            messages=[{"role": "user", "content": content}],
            temperature=0,
            max_tokens=256
        )

        answer = response.choices[0].message.content.strip()
        item["llama32_image_de"] = answer ###

        tqdm.write(f"✅ {qid} → {answer}")

    except Exception as e:
        error_msg = str(e)

        if "content management policy" in error_msg.lower():
            item["llama32_image_de"] = "FILTERED" ###
            tqdm.write(f"🚫 {qid} → FILTERED (content policy)")
        else:
            item["llama32_image_de"] = "ERROR" ###
            tqdm.write(f"❌ {qid} → ERROR: {error_msg[:100]}")

        # Optional: small delay to avoid rapid failures
        time.sleep(1)

    if (idx + 1) % SAVE_EVERY == 0:
        save_json(data)

# Final save
save_json(data)

print("\n✅ Done. Safe + resumable + robust.")
# python eval_azure_gpt4o.py --json_path mmau-test-mini-en-de_speech_llama33.json