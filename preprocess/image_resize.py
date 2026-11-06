#!/usr/bin/env python3
"""Resize images (e.g. manually created screenshots) to a fixed square size.

During human validation, 25.05% of the generated images were replaced by
real-world screenshots; this script brings them to the 512x512 resolution of
the generated images. Note: images are stretched if not square.

    python preprocess/image_resize.py --input-dir screenshots/ --output-dir data/test-mini-images
"""

import argparse
from pathlib import Path

from PIL import Image

EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input-dir", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--prefix", default="", help="optional prefix for output file names")
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in Path(args.input_dir).iterdir() if f.suffix.lower() in EXTENSIONS)

    for f in files:
        try:
            with Image.open(f) as img:
                img.resize((args.size, args.size), Image.Resampling.LANCZOS).save(out_dir / f"{args.prefix}{f.name}")
            print(f"Resized: {f.name}")
        except Exception as e:
            print(f"Error processing {f.name}: {e}")

    print(f"Processed {len(files)} images -> {out_dir}")


if __name__ == "__main__":
    main()
