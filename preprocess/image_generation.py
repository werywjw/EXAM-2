#!/usr/bin/env python3
"""Generate one image per answer choice with Stable Diffusion v1.5.

Used for the EXAM²-MMAU (test) and EXAM²-MMAR (train) subsets. Images are
saved as ``<output-dir>/<id>_<k>.png`` (k = 1-based choice index), the layout
expected by the training and evaluation scripts. Existing images are skipped.

    python preprocess/image_generation.py --input "data/test/EXAM^2-test.json" \
        --output-dir data/test-mini-images

By default the choice text itself is the prompt. To use the paper's template
(Appendix A.3, Figure 4), pass
``--prompt-template "A real-world and precise visual representation of the audio: {choice}"``.
"""

import argparse
import json
from pathlib import Path

import torch
from diffusers import StableDiffusionPipeline
from tqdm import tqdm


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
    p.add_argument("--prompt-template", default="{choice}")
    p.add_argument("--size", type=int, default=512)
    p.add_argument("--guidance-scale", type=float, default=7.5)
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--seed", type=int, help="fix the seed for reproducible images")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipe = StableDiffusionPipeline.from_pretrained(
        args.model,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        safety_checker=None,
    ).to(device)
    pipe.enable_attention_slicing()
    pipe.enable_vae_slicing()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.input, encoding="utf-8") as f:
        data = json.load(f)

    jobs = [
        (out_dir / f"{item['id']}_{k}.png", choice)
        for item in data
        for k, choice in enumerate(item["choices"], start=1)
    ]
    jobs = [(path, choice) for path, choice in jobs if not path.exists()]

    generator = torch.Generator(device).manual_seed(args.seed) if args.seed is not None else None
    for path, choice in tqdm(jobs, desc="Generating images"):
        image = pipe(
            prompt=args.prompt_template.format(choice=choice),
            height=args.size,
            width=args.size,
            guidance_scale=args.guidance_scale,
            num_inference_steps=args.steps,
            generator=generator,
        ).images[0]
        image.save(path)


if __name__ == "__main__":
    main()
