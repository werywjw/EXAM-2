#!/usr/bin/env bash
#SBATCH --job-name=gemma3n-exam2
#SBATCH --output=train_%j.log
#SBATCH --ntasks=2
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:nvidia_a40:4
#SBATCH --mem=48G
#
# Train Gemma3n-EXAM² (OmniLoRA, audio + image, all six languages).
#
#   sbatch train/train_all.sh          # on SLURM, submit from the repository root
#   bash   train/train_all.sh          # anywhere else
#
# Paths and settings can be overridden with environment variables, and any
# extra arguments are forwarded to train_all.py, e.g.
#   MODALITY=audio LANGUAGE=en bash train/train_all.sh --epochs 3
set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then cd "$SLURM_SUBMIT_DIR"; else cd "$(dirname "$0")/.."; fi
if [[ -f "${VENV:-$HOME/venv}/bin/activate" ]]; then source "${VENV:-$HOME/venv}/bin/activate"; fi

python3 train/train_all.py \
    --train-json "${TRAIN_JSON:-data/train/EXAM^2-train.json}" \
    --audio-root "${AUDIO_ROOT:-data}" \
    --image-root "${IMAGE_ROOT:-data/train-images}" \
    --output-dir "${OUTPUT_DIR:-checkpoints/gemma3n-exam2}" \
    --modality   "${MODALITY:-audio_image}" \
    --language   "${LANGUAGE:-all}" \
    "$@"
