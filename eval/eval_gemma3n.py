import json
import torch
import torchaudio
import soundfile as sf
import argparse

from pathlib import Path
from PIL import Image
from transformers import AutoProcessor, Gemma3nForConditionalGeneration
from peft import PeftModel
from tqdm import tqdm

# ─── Config ───────────────────────────────────────────────────────────────────
LORA_DIR   = "/home/stud/jwang/gemma3n-mmarclotho-lora-audio-audio"
BASE_MODEL = "google/gemma-3n-e4b-it"
JSON_PATH  = "/home/stud/jwang/mmau-test-mini-deduplicated_caps.json"
IMAGE_ROOT = "/home/stud/jwang/mmarclotho-train-images"
AUDIO_ROOT = "/home/stud/jwang"

# ── Modality selector ─────────────────────────────────────────────────────────
# Options: "audio_image"  -- use both audio + images  (original behaviour)
#          "audio"        -- audio only, no images
#          "image"        -- images only, no audio
MODALITY = "audio"   # ← change this to switch modes

VALID_MODALITIES = {"audio_image", "audio", "image"}


# ─── Helpers ──────────────────────────────────────────────────────────────────
def load_audio(audio_path, audio_root) -> "np.ndarray":
    clean = audio_path.lstrip("./")
    full  = Path(audio_root) / clean
    try:
        waveform, sr = torchaudio.load(str(full))
    except RuntimeError:
        import soundfile as sf
        data, sr = sf.read(str(full))
        waveform = torch.tensor(data).unsqueeze(0).float()
    if sr != 16000:
        waveform = torchaudio.transforms.Resample(sr, 16000)(waveform)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    return waveform.squeeze().numpy()


def load_images(sample_id, num_choices, image_root) -> list:
    images = []
    for i in range(1, num_choices + 1):
        base = Path(image_root) / f"{sample_id}_{i}"
        for ext in [".jpg", ".jpeg", ".png", ".webp", ""]:
            p = Path(str(base) + ext)
            if p.exists():
                images.append(Image.open(p).convert("RGB"))
                break
    return images


def build_inputs(item, processor, image_root, audio_root, device,
                 use_images: bool, use_audio: bool):
    """
    Build processor inputs for one sample.

    Parameters
    ----------
    use_images : include per-choice image blocks in the prompt
    use_audio  : include the audio block in the prompt
    """
    choices      = item["choices"]
    choices_text = "\n".join([f"{i+1}. {c}" for i, c in enumerate(choices)])

    content = []

    if use_images:
        images = load_images(item["id"], len(choices), image_root)
        for i, img in enumerate(images):
            content.append({"type": "text",  "text": f"Image {i+1} ({choices[i]}):"})
            content.append({"type": "image", "image": img})

    if use_audio:
        audio = load_audio(item["audio_id"], audio_root)
        content.append({"type": "audio", "audio": audio})

    content.append({
        "type": "text",
        "text": (
            f"Question: {item['question']}\n"
            f"Choices:\n{choices_text}\n\n"
            "Select the SINGLE best answer.\n"
            "Return ONLY the exact choice number.\n"
            "Do not explain. Do not output anything else."
        )
    })

    messages = [
        {"role": "system", "content": [{"type": "text", "text": "You are an expert in multimodal audio understanding."}]},
        {"role": "user",   "content": content},
    ]

    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )

    for k in list(inputs.keys()):
        if inputs[k] is not None and ("mask" in k or k == "token_type_ids"):
            inputs[k] = inputs[k].bool()

    return {k: v.to(device) for k, v in inputs.items()}


def parse_prediction(decoded, num_choices) -> int:
    """Extract the choice number from model output. Returns -1 if unparseable."""
    decoded = decoded.strip()
    if decoded in [str(i) for i in range(1, num_choices + 1)]:
        return int(decoded)
    for ch in decoded:
        if ch.isdigit() and 1 <= int(ch) <= num_choices:
            return int(ch)
    return -1


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",    choices=["lora", "merged", "base"], default="lora",
                        help="Which model to evaluate")
    parser.add_argument("--modality", choices=list(VALID_MODALITIES), default=MODALITY,
                        help="Modality to evaluate: audio_image | audio | image")
    parser.add_argument("--json",     default=JSON_PATH)
    parser.add_argument("--limit",    type=int, default=None,
                        help="Limit number of samples (for quick testing)")
    parser.add_argument("--output",   default=None,
                        help="Output JSON path (default: eval_results_<modality>.json)")
    args = parser.parse_args()

    modality   = args.modality
    use_audio  = modality in ("audio_image", "audio")
    use_images = modality in ("audio_image", "image")

    output_path = args.output or f"eval_results_{modality}.json"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device:   {device}")
    print(f"Modality:       {modality}")
    print(f"  use_images:   {use_images}")
    print(f"  use_audio:    {use_audio}")

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"\nLoading model: {args.model}")
    processor = AutoProcessor.from_pretrained(BASE_MODEL)

    if args.model == "lora":
        base  = Gemma3nForConditionalGeneration.from_pretrained(
            BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto")
        model = PeftModel.from_pretrained(base, LORA_DIR)
        model.eval()
    elif args.model == "merged":
        model = Gemma3nForConditionalGeneration.from_pretrained(
            "/home/stud/jwang/gemma3n-mmar-lora-merged",
            torch_dtype=torch.bfloat16, device_map="auto")
        model.eval()
    else:  # base — zero-shot baseline
        model = Gemma3nForConditionalGeneration.from_pretrained(
            BASE_MODEL, torch_dtype=torch.bfloat16, device_map="auto")
        model.eval()

    # ── Load data ─────────────────────────────────────────────────────────────
    with open(args.json) as f:
        data = json.load(f)
    if args.limit:
        data = data[:args.limit]
    print(f"Evaluating on {len(data)} samples...\n")

    # ── Evaluate ──────────────────────────────────────────────────────────────
    correct        = 0
    total          = 0
    unparseable    = 0
    results        = []
    category_stats = {}

    for item in tqdm(data):
        choices = item["choices"]

        answer = item["answer"]
        if answer in choices:
            gt_idx = choices.index(answer) + 1
        else:
            gt_idx = next(
                (i + 1 for i, c in enumerate(choices) if c.lower() == answer.lower()), -1
            )

        try:
            inputs    = build_inputs(
                item, processor, IMAGE_ROOT, AUDIO_ROOT, device,
                use_images=use_images, use_audio=use_audio,
            )
            input_len = inputs["input_ids"].shape[-1]

            with torch.inference_mode():
                output = model.generate(
                    **inputs,
                    max_new_tokens=5,
                    do_sample=False,
                    temperature=None,
                    top_p=None,
                )

            generated = output[0][input_len:]
            decoded   = processor.decode(generated, skip_special_tokens=True).strip()
            pred_idx  = parse_prediction(decoded, len(choices))
            is_correct = (pred_idx == gt_idx)
            if pred_idx == -1:
                unparseable += 1

        except Exception as e:
            print(f"  Error on {item['id']}: {e}")
            decoded    = "ERROR"
            pred_idx   = -1
            is_correct = False
            unparseable += 1

        correct += int(is_correct)
        total   += 1

        cat = item.get("task", "unknown")
        if isinstance(cat, list):
            cat = cat[0] if cat else "unknown"
        if cat not in category_stats:
            category_stats[cat] = {"correct": 0, "total": 0}
        category_stats[cat]["correct"] += int(is_correct)
        category_stats[cat]["total"]   += 1

        results.append({
            "id":         item["id"],
            "question":   item["question"],
            "choices":    choices,
            "answer":     answer,
            "gt_idx":     gt_idx,
            "pred_idx":   pred_idx,
            "raw_output": decoded,
            "correct":    is_correct,
            "category":   cat,
            "modality":   item.get("modality", ""),
        })

    # ── Report ────────────────────────────────────────────────────────────────
    accuracy = correct / total * 100 if total > 0 else 0
    print(f"\n{'='*50}")
    print(f"Model:        {args.model}")
    print(f"Modality:     {modality}")
    print(f"Total:        {total}")
    print(f"Correct:      {correct}")
    print(f"Accuracy:     {accuracy:.2f}%")
    print(f"Unparseable:  {unparseable}")
    print(f"\nPer-category accuracy:")
    for cat, stats in sorted(category_stats.items()):
        cat_acc = stats["correct"] / stats["total"] * 100
        print(f"  {cat:<40} {stats['correct']}/{stats['total']}  ({cat_acc:.1f}%)")
    print(f"{'='*50}")

    # ── Save results ──────────────────────────────────────────────────────────
    out = {
        "model":       args.model,
        "modality":    modality,
        "total":       total,
        "correct":     correct,
        "accuracy":    accuracy,
        "unparseable": unparseable,
        "per_category": {
            cat: {
                "correct":  s["correct"],
                "total":    s["total"],
                "accuracy": s["correct"] / s["total"] * 100,
            }
            for cat, s in category_stats.items()
        },
        "results": results,
    }
    with open(output_path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nDetailed results saved to {output_path}")


if __name__ == "__main__":
    main()