#!/bin/bash
#SBATCH -A COMM514
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -t 01:00:00
#SBATCH -J conversion_check
# submit from the repository root: sbatch scripts/conversion_check.sh
set -e
source scripts/env.sh
# the negative control first, then the real check
python -m scripts.conversion_check --ptbxl500 "$HOME/ptbxl500" --control
python -m scripts.conversion_check --ptbxl500 "$HOME/ptbxl500"
