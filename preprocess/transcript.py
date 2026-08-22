import json
import os
from openai import OpenAI

client = OpenAI(api_key="API_KEY") # TODO: replace with your OpenAI API key

def transcribe_audio(audio_path):
    with open(audio_path, "rb") as audio_file:
        transcript = client.audio.transcriptions.create(
            model="gpt-4o-transcribe", 
            file=audio_file
        )
    return transcript.text

def process_transcriptions(input_path, output_path):

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Expected a list of JSON objects.")

    results = []

    for idx, item in enumerate(data):
        audio_path = item.get("audio_id")

        if not audio_path:
            print(f"[{idx}] Missing audio_id, skipping.")
            continue

        if not os.path.exists(audio_path):
            print(f"[{idx}] File not found: {audio_path}, skipping.")
            continue

        print(f"[{idx}] Transcribing: {audio_path}")

        try:
            transcript_text = transcribe_audio(audio_path)
            item["transcript"] = transcript_text
        except Exception as e:
            print(f"[{idx}] Error transcribing {audio_path}: {e}")
            item["transcript"] = None
            item["transcription_error"] = str(e)

        results.append(item)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print(f"\nDone! Saved transcriptions to: {output_path}")


if __name__ == "__main__":
    input_json = "AudioMCQ_clotho.json"          
    output_json = "AudioMCQ_clotho_transcript.json"
    process_transcriptions(input_json, output_json)