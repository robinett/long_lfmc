#!/usr/bin/env bash
#SBATCH --job-name=sn_finetune_nisar
#SBATCH --partition=serc
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --output=logs/finetune_nisar_%j.out
# Fold-wise transfer of the Sentinel models to NISAR.
# Usage (from this directory): sbatch finetune_nisar.sbatch <sentinel run dir printed by train_sentinel.py>

set -euo pipefail
ENV_ACTIVATE=/home/users/trobinet/uv_activations/activate_lfmc_model_py312.sh
RUN_DIR="$1"

cd "$SLURM_SUBMIT_DIR"
source "$ENV_ACTIVATE"
python -u finetune_nisar.py "$RUN_DIR"
