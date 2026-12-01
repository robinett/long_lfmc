#!/usr/bin/env bash
#SBATCH --job-name=sn_train_sentinel
#SBATCH --partition=serc
#SBATCH --time=24:00:00
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/train_sentinel_%j.out
# Site folds + 6-fold CV and all-data fit of the forest LFMC fusion model on Sentinel-1 inputs.
# Submit from this directory: sbatch train_sentinel.sbatch

set -euo pipefail
ENV_ACTIVATE=/home/users/trobinet/uv_activations/activate_lfmc_model_py312.sh

cd "$SLURM_SUBMIT_DIR"
source "$ENV_ACTIVATE"
python -u train_sentinel.py
