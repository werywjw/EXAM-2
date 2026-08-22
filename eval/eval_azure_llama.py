import json
import argparse
from openai import AzureOpenAI
from tqdm import tqdm
import os
import base64

#TODO: Replace these values with your Azure OpenAI credentials
client = AzureOpenAI(
    api_key="REPLACE_WITH_YOUR_API_KEY",
    api_version="2025-01-01-preview",
    azure_endpoint="REPLACE_WITH_YOUR_AZURE_ENDPOINT"
)

deployment = "Llama-3.3-70B-Instruct"
# deployment = "gpt-5.2"


"""
Only
Transcript: 
{transcript}
"""
def ask_gpt_5_mini(transcript, question, choices):
    formatted_choices = "\n".join(
        [f"{i+1}. {choice}" for i, choice in enumerate(choices)]
    )

    prompt = f"""
You are given:

Audio Transcript:
{transcript}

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

    response = client.chat.completions.create(
        model=deployment,  # current working deployment: "gpt-5.2"
        messages=[
            {"role": "system", "content": "You are a precise QA assistant."},
            {"role": "user", "content": prompt}
        ],
        # max_completion_tokens=256,
        temperature=0.0,  # TODO for deterministic MCQ
    )

    return response.choices[0].message.content.strip()


"""
Transcript + Caption:  
Audio Transcript:
{transcript}
"""
def ask_llama33(transcript, caption, question, choices):
    formatted_choices = "\n".join(
        [f"{i+1}. {choice}" for i, choice in enumerate(choices)]
    )

    prompt = f"""
You are given:

Audio Transcript:
{transcript}

Audio Caption:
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

    response = client.chat.completions.create(
        model=deployment,  # current deployment: "Llama-3.3-70B-Instruct"
        messages=[
            {"role": "system", "content": "You are a precise QA assistant."},
            {"role": "user", "content": prompt}
        ],
        max_completion_tokens=256,
        temperature=0.0,  # TODO for deterministic MCQ
    )

    return response.choices[0].message.content.strip()

def build_paths(lang, task):
    input_json = f"mmau-test-mini-en-{lang}_{task}_phi4.json"
    output_json = f"mmau-test-mini-en-{lang}_{task}_llama33.json"
    return input_json, output_json

def process_qa_en(input_path, output_path): # for english only
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []

    for idx, item in enumerate(data):
        transcript = item.get("transcript") # change transcript 
        caption = item.get("caption") # change caption 
        question = item.get("question") # change languages 
        choices = item.get("choices") # change choices

        # if not transcript or not caption or not question or not choices:
        # if not transcript or not question or not choices:
        #     print(f"[{idx}] Missing required fields, skipping.")
        #     results.append(item)
        #     continue

        print(f"[{idx}] Processing Q&A for ID: {item.get('id')}")

        try:
            # prediction = ask_gpt_5_mini(transcript, question, choices)
            prediction = ask_llama33(transcript, caption, question, choices)
            item["llama33"] = prediction ###
            # item["gpt_52_trans_cap"] = prediction ###
        except Exception as e:
            print(f"[{idx}] Error: {e}")
            item["llama33"] = None ###
            item["llama33"] = str(e) ###

        results.append(item)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nDone! Saved results to: {output_path}")
    
def process_qa(input_path, output_path, lang):
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = []

    question_key = f"question_{lang}"
    choices_key = f"choices_{lang}"
    # output_key = f"gpt_52_trans_{lang}"
    output_key = f"llama33_{lang}"

    for idx, item in enumerate(data):
        transcript = item.get("transcript")
        caption = item.get("caption")
        question = item.get(question_key)
        choices = item.get(choices_key)

        # if not transcript or not caption or not question or not choices:
        if not question or not choices:
            print(f"[{idx}] Missing required fields, skipping.")
            results.append(item)
            continue

        print(f"[{idx}] Processing Q&A for ID: {item.get('id')}")

        try:
            # prediction = ask_gpt_5_mini(transcript, question, choices)
            prediction = ask_llama33(transcript, caption, question, choices)
            item[output_key] = prediction
        except Exception as e:
            print(f"[{idx}] Error: {e}")
            item[output_key] = None
            item[f"{output_key}_error"] = str(e)

        results.append(item)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nDone! Saved results to: {output_path}")
    
    
def main():
    parser = argparse.ArgumentParser(description="Process multilingual QA with GPT")

    parser.add_argument(
        "--lang",
        type=str,
        required=True,
        choices=["de", "en", "es", "zh", "ja", "ms"],
        help="Target language"
    )

    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["music", "sound", "speech"],
        help="Task type"
    )

    args = parser.parse_args()

    input_json, output_json = build_paths(args.lang, args.task)

    print(f"Input: {input_json}")
    print(f"Output: {output_json}")
    print(f"Language: {args.lang}, Task: {args.task}")

    process_qa(input_json, output_json, args.lang)


if __name__ == "__main__":
    # main() # python3 eval_azure_llama.py --lang zh --task speech
    
    input_json = "mmar-train_phi4.json"
    output_json = "mmar-train_llama33.json"
    process_qa_en(input_json, output_json)