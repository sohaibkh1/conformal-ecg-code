#!/bin/bash
#SBATCH -A COMM514
#SBATCH -p gpu-mig
#SBATCH --gres=gpu:1
#SBATCH -t 06:00:00
#SBATCH -J arms
#SBATCH --array=0-15
# submit from the repository root: sbatch scripts/arms.sh
# one task per arm and split, 16 in all
set -e
source scripts/env.sh
ARMS=(unweighted class_weights focal oversampling)
ARM=${ARMS[$((SLURM_ARRAY_TASK_ID / 4))]}
SPLIT=$((SLURM_ARRAY_TASK_ID % 4 + 1))
python -m src.arms --cache-dir "$HOME/ptbxl_cache" --arm "$ARM" --split "$SPLIT" --run-dir "$HOME/arms_run" --out results/arms
