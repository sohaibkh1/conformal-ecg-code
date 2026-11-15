#!/bin/bash
#SBATCH -A COMM514
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -t 01:00:00
#SBATCH -J baseline
# submit from the repository root: sbatch scripts/baseline.sh
set -e
source scripts/env.sh
python -m src.train --baseline --cache-dir "$HOME/ptbxl_cache" --run-dir "$HOME/baseline_run"
