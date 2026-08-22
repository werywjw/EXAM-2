import os
import json
import subprocess
import yt_dlp
from tqdm import tqdm

# Ensure audio folder exists
os.makedirs("./audio", exist_ok=True)


# -----------------------------
# Download audio (robust config)
# -----------------------------
def download_audio(url):
    ydl_opts = {
        'format': 'bestaudio[protocol!=m3u8]/bestaudio/best',
        'outtmpl': 'temp_audio.%(ext)s',
        'noplaylist': True,
        'retries': 5,
        'quiet': True,
        'extractor_args': {
            'youtube': {
                'player_client': ['android']
            }
        }
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])


# -----------------------------
# Cut + convert audio
# -----------------------------
def cut_audio(input_file, start, end, output_path):
    subprocess.run([
        "ffmpeg",
        "-y",
        "-i", input_file,
        "-ss", start,
        "-to", end,
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        output_path
    ], check=True)


# -----------------------------
# Main processing function
# -----------------------------
def process_sample(sample):
    url = sample["url"]
    start, end = sample["timestamp"].split(",")
    output_path = sample["audio_path"]

    # Skip if already done
    if os.path.exists(output_path):
        return True

    try:
        # Step 1: Download
        download_audio(url)

        # Step 2: Find downloaded file
        downloaded_file = None
        for f in os.listdir():
            if f.startswith("temp_audio"):
                downloaded_file = f
                break

        if not downloaded_file:
            print(f"❌ No file for {sample['id']}")
            return False

        # Step 3: Cut + convert
        cut_audio(downloaded_file, start, end, output_path)

        # Step 4: Cleanup
        os.remove(downloaded_file)

        return True

    except Exception as e:
        print(f"❌ Failed {sample['id']} → {e}")

        # cleanup temp files if exist
        for f in os.listdir():
            if f.startswith("temp_audio"):
                os.remove(f)

        return False


# -----------------------------
# Load JSON and run
# -----------------------------
with open("mmar-train.json") as f:
    data = json.load(f)

success, failed = 0, 0

for sample in tqdm(data):
    ok = process_sample(sample)
    if ok:
        success += 1
    else:
        failed += 1

print(f"\n✅ Done: {success} success, ❌ {failed} failed")