import os
import json
import torch
from diffusers import StableDiffusionPipeline
from tqdm import tqdm

JSON_PATH = "mmau-test.json"
OUTPUT_DIR = "mmau-train-images"

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"

IMAGE_SIZE = 512
GUIDANCE_SCALE = 7.5
NUM_STEPS = 30

os.makedirs(OUTPUT_DIR, exist_ok=True)

pipe = StableDiffusionPipeline.from_pretrained(
    MODEL_ID,
    torch_dtype=torch.float16,
    safety_checker=None
)

pipe = pipe.to("cuda")
pipe.enable_attention_slicing()
pipe.enable_vae_slicing()

with open(JSON_PATH, "r") as f:
    data = json.load(f)

for item in tqdm(data, desc="Generating images"):
    sample_id = item["id"]
    choices = item["choices"]

    for idx, prompt in enumerate(choices, start=1):
        output_name = f"{sample_id}_{idx}.png"
        output_path = os.path.join(OUTPUT_DIR, output_name)

        with torch.autocast("cuda"):
            image = pipe(
                prompt=prompt,
                height=IMAGE_SIZE,
                width=IMAGE_SIZE,
                guidance_scale=GUIDANCE_SCALE,
                num_inference_steps=NUM_STEPS
            ).images[0]

        image.save(output_path)