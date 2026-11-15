#!/bin/bash
#SBATCH -A COMM514
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -t 01:00:00
#SBATCH -J timing
# submit from the repository root: sbatch extra/timing.sh
set -e
source scripts/env.sh
python -m extra.timing --cache-dir "$HOME/ptbxl_cache" --arch resnet1d_wang --determinism both --epochs 4
