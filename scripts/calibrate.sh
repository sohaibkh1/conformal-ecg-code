#!/bin/bash
#SBATCH -A COMM514
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -t 00:30:00
#SBATCH -J calibrate
# submit from the repository root: sbatch scripts/calibrate.sh
set -e
source scripts/env.sh
python -m scripts.calibrate --cache-dir "$HOME/ptbxl_cache"
