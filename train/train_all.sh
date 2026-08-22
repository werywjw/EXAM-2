#!/usr/bin/env bash
#SBATCH --job-name gemma3n-all
#SBATCH --output=/home/stud/jwang/train_%j.log
#SBATCH --ntasks=2
#SBATCH --time=12:00:00
#SBATCH --gres=gpu:nvidia_a40:4
#SBATCH --mem=48G

source ~/venv/bin/activate

python3 train_all.py