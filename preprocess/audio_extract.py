#!/usr/bin/env python3
"""Download the MMAR audio clips of EXAM²-train (YouTube / Bilibili).

For every item with a ``url`` and ``timestamp`` ("HH:MM:SS,HH:MM:SS"), the
source is fetched with yt-dlp and the segment is cut and converted to 16 kHz
16-bit PCM WAV with ffmpeg, saved at ``<audio-root>/<audio_id>``. Existing
files are skipped, so the script can be re-run to retry failures.

    python preprocess/audio_extract.py --input "data/train/EXAM^2-train.json" --audio-root data

Requires ``yt-dlp`` and an ``ffmpeg`` binary on PATH.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import yt_dlp
from tqdm import tqdm


def download(url: str, out_dir: Path) -> Path:
    opts = {
        "format": "bestaudio[protocol!=m3u8]/bestaudio/best",
        "outtmpl": str(out_dir / "source.%(ext)s"),
        "noplaylist": True,
        "retries": 5,
        "quiet": True,
        "no_warnings": True,
        "extractor_args": {"youtube": {"player_client": ["android"]}},
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])
    files = list(out_dir.glob("source.*"))
    if not files:
        raise FileNotFoundError("yt-dlp produced no file")
    return files[0]


def cut(src: Path, start: str, end: str, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-ss", start, "-to", end,
         "-acodec", "pcm_s16le", "-ar", "16000", str(dst)],
        check=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default="data/train/EXAM^2-train.json")
    p.add_argument("--audio-root", default="data", help="root that `audio_id` paths are relative to")
    args = p.parse_args()

    with open(args.input, encoding="utf-8") as f:
        items = [it for it in json.load(f) if it.get("url") and it.get("timestamp")]

    ok, failed = 0, []
    for item in tqdm(items, desc="Downloading"):
        dst = Path(args.audio_root) / (item.get("audio_id") or item["audio_path"])
        if dst.exists():
            ok += 1
            continue
        try:
            start, end = item["timestamp"].split(",")
            with tempfile.TemporaryDirectory() as tmp:
                cut(download(item["url"], Path(tmp)), start.strip(), end.strip(), dst)
            ok += 1
        except Exception as e:
            failed.append(item["id"])
            tqdm.write(f"Failed {item['id']}: {e}")

    print(f"\nDone: {ok} available, {len(failed)} failed")
    if failed:
        print("Failed ids:", ", ".join(failed))


if __name__ == "__main__":
    main()
