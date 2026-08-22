import json
import subprocess
import string
from tqdm import tqdm
import os
import requests
import argparse

# ====== CONFIG ======
BASE_NAME = "mmau-test-mini-en"
# ====================


# ====== FILE PATH BUILDER ======
# def build_paths(lang, task):
#     input_file = f"{BASE_NAME}-{lang}_{task}_caps_.json"
#     output_file = f"{BASE_NAME}-{lang}_{task}_phi4.json"
#     return input_file, output_file


# ====== LOAD / SAVE ======
# def load_existing_results(output_file):
#     try:
#         with open(output_file, "r", encoding="utf-8") as f:
#             return json.load(f)
#     except FileNotFoundError:
#         return None


# def save_results(data, output_file):
#     with open(output_file, "w", encoding="utf-8") as f:
#         json.dump(data, f, indent=2, ensure_ascii=False)

# ====== PROMPT BUILDER ======
# def build_prompt(item, lang):
#     transcript = item.get("transcript")
#     caption = item.get("caption")
#     question = item.get(f"question_{lang}")
#     choices = item.get(f"choices_{lang}")

#     if not transcript or not question or not choices:
#         return None

#     formatted_choices = "\n".join(
#         [f"{i+1}. {choice}" for i, choice in enumerate(choices)]
#     )

#     prompt = f"""
# You are given:

# Audio Transcript:
# {transcript}

# Audio caption:
# {caption}

# Question:
# {question}

# Choices:
# {formatted_choices}

# Instructions:
# - Select the SINGLE best answer.
# - Return ONLY the exact choice text.
# - Do not output the choice number.
# - Do not explain.
# - Do not output anything else.
# """
#     return prompt

# def main():
#     parser = argparse.ArgumentParser(description="Run QA with phi4 (Ollama)")

#     parser.add_argument(
#         "--lang",
#         type=str,
#         required=True,
#         choices=["de", "es", "zh", "ja", "ms"],
#         help="Language"
#     )

#     parser.add_argument(
#         "--task",
#         type=str,
#         required=True,
#         choices=["music", "sound", "speech"],
#         help="Task type"
#     )

#     args = parser.parse_args()

#     input_file, output_file = build_paths(args.lang, args.task)

#     print(f"Input: {input_file}")
#     print(f"Output: {output_file}")
#     print(f"Lang: {args.lang}, Task: {args.task}")

#     # Load input
#     with open(input_file, "r", encoding="utf-8") as f:
#         data = json.load(f)

#     # Resume support
#     existing_data = load_existing_results(output_file)
#     if existing_data:
#         print("Resuming from existing output...")
#         data = existing_data

#     output_key = f"phi4_{args.lang}"

#     for item in tqdm(data, desc="Processing"):
#         # Skip already processed
#         if output_key in item:
#             continue

#         prompt = build_prompt(item, args.lang)

#         if prompt is None:
#             print(f"Skipping item {item.get('id')} (missing fields)")
#             item[output_key] = None
#             continue

#         try:
#             response = ask_ollama(prompt)

#             # cleanup
#             response = response.strip().replace("\n", "")

#             item[output_key] = response

#         except Exception as e:
#             print(f"Error on item {item.get('id')}: {e}")
#             item[output_key] = "ERROR"

#         # Save after each step (safe checkpointing)
#         save_results(data, output_file)

#     print("Done!")


def load_existing_results():
    """Resume if output file exists"""
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, "r") as f:
            return json.load(f)
    return None


def save_results(data):
    """Save intermediate results"""
    with open(OUTPUT_FILE, "w") as f:
        json.dump(data, f, indent=2)  

def ask_ollama(prompt):
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": "phi4",
            "prompt": prompt,
            "stream": False
        }
    )
    return response.json()["response"].strip()


def build_prompt(item):
    transcript = item.get("transcript")
    caption = item.get("caption")
    question = item.get(f"question")
    choices = item.get(f"choices")

    if not transcript or not question or not choices:
        return None

    formatted_choices = "\n".join(
        [f"{i+1}. {choice}" for i, choice in enumerate(choices)]
    )

    prompt = f"""
You are given:

Audio Transcript:
{transcript}

Audio caption:
{caption}

Question:
{question}

Choices:
{formatted_choices}

Instructions:
- Select the SINGLE best answer.
- Return ONLY the exact choice text.
- Do not output the choice number.
- Do not explain.
- Do not output anything else.
"""
    return prompt


def main():
    with open(INPUT_FILE, "r") as f:
        data = json.load(f)

    # Resume support
    existing_data = load_existing_results()
    if existing_data:
        print("Resuming from existing output...")
        data = existing_data

    for item in tqdm(data, desc="Processing"):
        if "phi4" in item: ###
            continue

        prompt = build_prompt(item)

        try:
            response = ask_ollama(prompt)

            # Optional cleanup
            response = response.strip().replace("\n", "")

            item["phi4"] = response ###

        except Exception as e:
            print(f"Error on item {item.get('id')}: {e}")
            item["phi4"] = "ERROR" ###

        save_results(data)

    print("Done!")

if __name__ == "__main__":
    INPUT_FILE = "mmau-test-mini-en-en_speech_caps_.json"
    OUTPUT_FILE = "mmau-test-mini-en-en_speech_phi4.json"
    main() # python3 eval_phi4.py --lang de --task music