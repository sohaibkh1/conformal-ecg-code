#!/bin/bash
#SBATCH -A COMM514
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -t 04:00:00
#SBATCH -J train
# submit from the repository root: sbatch scripts/train.sh
set -e
source scripts/env.sh
python -m src.train --cache-dir "$HOME/ptbxl_cache" --run-dir "$HOME/search_run"
