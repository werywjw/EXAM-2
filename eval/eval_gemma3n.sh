#!/usr/bin/env bash
#SBATCH --job-name=gemma3n-exam2-eval
#SBATCH --output=eval_%j.log
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:nvidia_a40:2
#SBATCH --mem=48G
#
# Evaluate Gemma3n-EXAM² and the zero-shot Gemma3n baselines on EXAM²-test
# (all six languages). Submit from the repository root:
#
#   sbatch eval/eval_gemma3n.sh        # or: bash eval/eval_gemma3n.sh
set -euo pipefail

if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then cd "$SLURM_SUBMIT_DIR"; else cd "$(dirname "$0")/.."; fi
if [[ -f "${VENV:-$HOME/venv}/bin/activate" ]]; then source "${VENV:-$HOME/venv}/bin/activate"; fi

CKPT_PREFIX="${CKPT_PREFIX:-checkpoints/gemma3n-exam2}"   # --output-dir used for training
TRAIN_LANG="${TRAIN_LANG:-all}"
COMMON=(--audio-root "${AUDIO_ROOT:-data}" --image-root "${IMAGE_ROOT:-data/test-mini-images}")

for modality in audio_image audio image; do
    # Gemma3n-EXAM² trained with the same modality (Tables 3-5); skipped if not trained.
    ckpt="${CKPT_PREFIX}-${modality}-${TRAIN_LANG}"
    if [[ -d "$ckpt" ]]; then
        python3 eval/eval_gemma3n.py --model lora --checkpoint "$ckpt" --modality "$modality" \
            --key "gemma3n-exam2-${TRAIN_LANG}_${modality}" "${COMMON[@]}"
    else
        echo "Skipping $ckpt (not found)"
    fi

    # Zero-shot Gemma3n baseline
    python3 eval/eval_gemma3n.py --model base --modality "$modality" "${COMMON[@]}"
done
