#!/usr/bin/env python3

import json
import argparse
from openai import OpenAI

# from deep_translator import GoogleTranslator

# translator = GoogleTranslator(source='en', target='hi') # change target language here

# with open("mmau-test-mini.json", "r", encoding="utf-8") as f:
#     data = json.load(f)


# def safe_translate(text, translator):
#     try:
#         result = translator.translate(text)
#         if result is None or result.strip() == "":
#             return text
#         return result
#     except Exception:
#         return text

# for item in data:
#     item["question"] = safe_translate(item["question"], translator)
#     item["choices"] = [safe_translate(choice, translator) for choice in item["choices"]]
#     item["answer"] = safe_translate(item["answer"], translator)


# with open("mmau-test-mini_hi.json", "w", encoding="utf-8") as f: # change output file name here
#     json.dump(data, f, ensure_ascii=False, indent=2)


def main():
    parser = argparse.ArgumentParser(
        description="Translate AudioMCQ dataset into Spanish using OpenAI API."
    )
    parser.add_argument(
        "--api-key",
        required=True,
        help="OpenAI API key"
    )
    parser.add_argument(
        "--input",
        default="AudioMCQ_QCA.json",
        help="Input JSON file (default: AudioMCQ_QCA.json)"
    )
    parser.add_argument(
        "--output",
        default="AudioMCQ_QCA-es.json",
        help="Output JSON file (default: AudioMCQ_QCA-es.json)"
    )

    args = parser.parse_args()

    client = OpenAI(api_key=args.api_key)

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    translated_data = []

    for idx, item in enumerate(data):
        question = item["question"]
        choices = item["choices"]
        answer = item["answer"]
# TODO: modify the prompt for different languages
        prompt = f"""
Translate the following audio understanding/reasoning question, its choices, and its answer into Spanish.
Keep technical/music notation unchanged. Keep the English words in the choices unchanged if they are asked which word appears first in the question or something similar.
Make sure the translated answer matches one of the translated choices.

Question:
{question}

Choices:
{chr(10).join(choices)}

Answer:
{answer}
"""

        try:
            response = client.chat.completions.create(
                model="gpt-5-mini",
                messages=[ ### 
                    {
                        "role": "system",
                        "content": "You are a translation expert and output only valid JSON with keys 'question', 'choices', 'answer'."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                response_format={"type": "json_object"}
            )

            translated_json = json.loads(response.choices[0].message.content)
            translated_data.append(translated_json)

            print(f"Translated item {idx + 1}/{len(data)}")

        except Exception as e:
            print(f"Error translating item {idx + 1}: {e}")

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(translated_data, f, indent=2, ensure_ascii=False)

    print("Translation completed successfully.")


if __name__ == "__main__":
    main()