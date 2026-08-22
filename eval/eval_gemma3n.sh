#!/usr/bin/env bash
#SBATCH --job-name gemma3n-mmau
#SBATCH --output=/home/stud/jwang/eval_%j.log
#SBATCH --ntasks=1
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:nvidia_a40:2
#SBATCH --mem=48G

source ~/venv/bin/activate

#python3 eval_gemma3n.py
#python3 eval_gemma3n.py --model base --output eval_base_clotho.json
#python3 eval_gemma3n.py --model lora --output eval_lora_clotho.json

# MMAU benchmark
python3 eval_mmau.py --model lora --output eval_mmau_lora_mmarclotho.json
python3 eval_mmau.py --model base --output eval_mmau_base_mmarclotho.json
python3 eval_mmau.py --model merge --output eval_mmau_merge_mmarclotho.json

python3 eval_gemma3n.py --model lora --modality audio 