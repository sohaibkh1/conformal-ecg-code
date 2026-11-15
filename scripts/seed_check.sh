#!/bin/bash
#SBATCH -A COMM514
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -t 03:00:00
#SBATCH -J seed_check
# submit from the repository root: sbatch scripts/seed_check.sh
set -e
source scripts/env.sh
python -m scripts.seed_check --cache-dir "$HOME/ptbxl_cache" --run-dir "$HOME/seed_run"
