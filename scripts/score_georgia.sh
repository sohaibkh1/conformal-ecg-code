#!/bin/bash
#SBATCH -A COMM514
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -t 02:00:00
#SBATCH -J score_georgia
# submit from the repository root: sbatch scripts/score_georgia.sh
set -e
source scripts/env.sh
python -m scripts.score_georgia --georgia-dir "$HOME/georgia_data"
